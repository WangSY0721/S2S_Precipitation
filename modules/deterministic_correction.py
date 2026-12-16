"""
DeterministicCorrection: 确定性降水订正模型
Step 2 PIMD版：SimpleUNet + 降水强度感知多分支解码
  - backbone: SimpleUNetBackbone（4层UNet + PIMD模块）
  - PIMD创新：3个专精分支（轻雨/中雨/强雨）+ 温度缩放软门控融合
  - 熵正则损失：防止门控塌缩到单分支
  - 输入: 10通道 ensemble forecast
  - 监督: residual_target = truth_norm - baseline_tp_norm
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

import config_server as config
from modules.simple_unet_backbone import SimpleUNetBackbone
from modules.temporal_unet import TemporalUNetBackbone
from modules.weekly_allocation import WeeklyAllocationBackbone
from modules.location_intensity import daily_heavy_event_loss
from modules.multiscale_losses import (
    accumulation_fss_loss, lead_weighted_tp_loss, soft_csi_loss, spatial_mask,
    multiquantile_strong_event_losses, strong_accumulation_amount_loss,
    weekly_mean_loss,
    weekly_structure_losses)
from modules.lead_adaptive import (
    CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES,
    RISK_QUANTILES, RISK_WINDOWS, RISK_WINDOW_WEIGHTS, RISK_SEASON_BINS, SUBSEASONAL_START,
    category_labels, masked_mean, masked_pairwise_rank_loss, phase_bins_from_context,
    select_thresholds, window_accumulations)


def replace_batchnorm_with_groupnorm(module, max_groups=8):
    """Replace every BN, including PIMD branches/gate; preserve affine values."""
    if max_groups < 1:
        raise ValueError("norm_groups must be positive")
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            groups = min(max_groups, child.num_features)
            while child.num_features % groups:
                groups -= 1
            norm = nn.GroupNorm(groups, child.num_features, eps=child.eps, affine=child.affine)
            if child.affine:
                with torch.no_grad():
                    norm.weight.copy_(child.weight)
                    norm.bias.copy_(child.bias)
            setattr(module, name, norm)
        else:
            replace_batchnorm_with_groupnorm(child, max_groups)


def regional_bias_loss(prediction_mm, truth_mm, land_mask, scale_mm):
    """Square each sample/lead's land-mean bias before averaging (no cancellation)."""
    if scale_mm <= 0:
        raise ValueError('bias_loss_scale_mm must be positive')
    prediction_mm, truth_mm = prediction_mm.float(), truth_mm.float()
    if land_mask is None:
        mask = torch.ones_like(prediction_mm)
    else:
        mask = land_mask.to(device=prediction_mm.device, dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask[None, None]
        elif mask.ndim == 3:
            mask = mask[:, None]
        if mask.shape[-2:] != prediction_mm.shape[-2:]:
            mask = F.interpolate(mask, size=prediction_mm.shape[-2:], mode='nearest')
        mask = mask.expand_as(prediction_mm)
    dims = tuple(range(1, prediction_mm.ndim))
    mass = mask.sum(dim=dims)
    bias = ((prediction_mm-truth_mm)*mask).sum(dim=dims)/mass.clamp_min(1)
    valid = (mass > 0).float()
    loss = ((bias/scale_mm).square()*valid).sum()/valid.sum().clamp_min(1)
    mean_bias = (bias*valid).sum()/valid.sum().clamp_min(1)
    return loss, mean_bias


def _compute_pad_size(dim_mults, H, W):
    """padding到2^(len(dim_mults))倍数，skip connection尺寸对齐"""
    factor = 2 ** len(dim_mults)
    H_pad = ((H + factor - 1) // factor) * factor
    W_pad = ((W + factor - 1) // factor) * factor
    return H_pad, W_pad


def _pad_tensor(x, H_pad, W_pad):
    """对称padding（reflect模式）"""
    H, W = x.shape[-2], x.shape[-1]
    pad_h = H_pad - H
    pad_w = W_pad - W
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    x_padded = F.pad(x, [pad_left, pad_right, pad_top, pad_bottom], mode='reflect')
    return x_padded, (pad_top, pad_left, H, W)


def _crop_tensor(x, pad_top, pad_left, H, W):
    """与_pad_tensor对称，裁剪回原始尺寸"""
    return x[..., pad_top:pad_top + H, pad_left:pad_left + W]


def _pad_thresholds_to_grid(thresholds, target_hw):
    """Align physical risk thresholds by padding, never by interpolation.

    Thresholds are fitted independently at every source-grid cell.  Resizing
    them would invent new threshold values and make ensemble probabilities and
    observed events refer to different definitions.  Use the exact symmetric
    reflect padding applied to all model inputs so a later centre crop is
    bit-for-bit identical to the fitted threshold field.
    """
    target_h, target_w = (int(value) for value in target_hw)
    source_h, source_w = thresholds.shape[-2:]
    if (source_h, source_w) == (target_h, target_w):
        return thresholds
    if target_h < source_h or target_w < source_w:
        raise ValueError(
            'Risk thresholds may only be padded to the model grid, not resized')
    flat = thresholds.reshape(-1, 1, source_h, source_w)
    padded, _ = _pad_tensor(flat, target_h, target_w)
    return padded.reshape(*thresholds.shape[:-2], target_h, target_w)


class DeterministicCorrection(nn.Module):
    """
    Step 2 SimpleUNet + PIMD：降水强度感知的多分支解码
    - 编码器：标准4层UNet
    - 解码器：PIMD多分支融合（3个专精分支 + 软门控）
    - 熵正则损失防止门控塌缩
    """
    def __init__(
        self,
        denoise_fn=None,
        history_fn=None,
        transform_fn=None,
        channels=3,
        timesteps=1000,
        loss_type="l2",
        betas=None,
        pred_mode="pred_true",
        clip_noise=True,
        aux_loss=False,
        spatial_loss_weight=0.0,
        heavy_precip_weight=1.0,
        heavy_precip_threshold=0.35,
        negative_residual_loss_weight=1.0,
        correction_loss_weight=0.0,
        residual_blend_weight=1.0,
        max_abs_residual_norm=1.0,
        positive_residual_clip_value=1.0,
        negative_residual_clip_value=1.0,
        positive_correction_gain=1.0,
        negative_correction_gain=1.0,
        correction_target_weight=0.0,
        huber_delta=1.0,
        use_ensemble_spread=False,
        physical_space_loss_weight=0.0,
        forecast_min=None,
        forecast_max=None,
        truth_min=None,
        truth_max=None,
        simple_unet_dim=64,
        n_ensemble_channels=10,
        n_residual_channels=1,
        # ===== PIMD新增参数 =====
        use_pimd=True,
        pimd_num_branches=3,
        pimd_temperature=1.0,
        pimd_entropy_loss_weight=0.01,
        use_lead_time_encoding=True,
        max_lead_time=46,
        norm_type="batch",
        norm_groups=8,
        temporal_enabled=False,
        temporal_dilations=(1, 2, 4, 8, 16),
        event_loss_weight=0.01,
        weekly_enabled=False,
        weekly_loss_weight=0.01,
        weekly_loss_scale_mm=5.0,
        weekly_csi5_loss_weight=0.0,
        weekly_fss_loss_weight=0.0,
        weekly_tail_loss_weight=0.0,
        physical_event_objective="tp",
        split_mean=False,
        freeze_mean_head=False,
        mean_land_mask=None,
        dual_decoder=False,
        n_tp_members=10,
        n_auxiliary_channels=29,
        circulation_residual_max=0.1,
        decomposition_loss_weight=0.1,
        confidence_gate_enabled=True,
        confidence_gate_min=0.05,
        confidence_loss_weight=0.01,
        confidence_oracle_temperature=0.01,
        confidence_oracle_margin=0.0,
        occurrence_residual_gate_enabled=False,
        occurrence_gate_power=1.0,
        occurrence_loss_weight=0.02,
        dry_amount_loss_weight=0.0,
        wet_intensity_loss_weight=0.02,
        heavy_wet_multiplier=2.0,
        false_alarm_weight=0.7,
        member_set_attention_enabled=False,
        member_attention_heads=4,
        baseline_regret_loss_weight=0.0,
        baseline_regret_margin=0.0,
        baseline_regret_temperature=0.01,
        weekly_allocation_enabled=False,
        weekly_conditioning_enabled=False,
        allocation_reweighting_enabled=False,
        allocation_support_preserving_enabled=False,
        event_conditioned_allocation_enabled=False,
        occurrence_log_weight_scale=2.0,
        heavy_log_weight_scale=0.75,
        event_birth_score_max_mm=0.15,
        hurdle_tail_allocation_enabled=False,
        support_shrink_max_mm=0.5,
        tail_concentration_scale=1.0,
        lead_correction_gating_enabled=False,
        lead_correction_days=(1, 10, 20, 30, 46),
        lead_correction_strengths=(0.35, 0.40, 0.65, 0.85, 1.0),
        support_fraction_loss_weight=0.0,
        daily_tail_mass_loss_weight=0.0,
        weekly_bias_anchor_enabled=False,
        regional_mean_change_limit_mm=0.03,
        allocation_stability_loss_weight=0.0,
        weekly_objective_enabled=False,
        lead_adaptive_enabled=False,
        risk_thresholds=None,
        risk_threshold_shape=None,
        daily_auxiliary_loss_weight=0.05,
        subseasonal_amount_loss_weight=0.20,
        subseasonal_bias_loss_weight=0.05,
        subseasonal_bias_loss_scale_mm=5.0,
        subseasonal_local_regret_weight=0.0,
        subseasonal_local_regret_margin_mm_day=0.25,
        subseasonal_wet_fraction_loss_weight=0.0,
        subseasonal_wet_amount_loss_weight=0.05,
        subseasonal_occurrence_loss_weight=0.02,
        subseasonal_fss_loss_weight=0.05,
        subseasonal_tp_loss_weight=0.0,
        subseasonal_probability_loss_weight=0.20,
        subseasonal_intensity_loss_weight=0.05,
        risk_log_loss_weight=0.05,
        risk_bss_loss_weight=0.0,
        risk_rank_loss_weight=0.05,
        risk_backbone_gradient_scale=0.05,
        risk_rank_preserving_calibration=False,
        risk_window_specific_calibration=False,
        risk_rank_residual_enabled=False,
        risk_rank_residual_max=0.0,
        risk_calibration_window_shrinkage_weight=0.05,
        statistical_probability_calibration_enabled=False,
        risk_minimum_gate=0.35,
        risk_spatial_residual_max=0.50,
        risk_spread_loss_weight=0.0,
        risk_minimum_spread_ratio=0.35,
        risk_spread_skill_temperature=0.005,
        risk_kernel_dressing=False,
        risk_kernel_bandwidth_fraction=0.15,
        risk_kernel_min_bandwidth_mm=0.5,
        ordinal_distribution_enabled=False,
        dynamical_distribution_enabled=False,
        risk_multiclass_log_loss_weight=0.25,
        conditional_amount_observation_weight=0.05,
        conditional_amount_max_adjustment_mm=8.0,
        member_correction_enabled=False,
        direct_event_enabled=False,
        direct_event_amount_adapter_enabled=False,
        direct_event_amount_adapter_max_mm=15.0,
        separate_location_intensity=False,
        daily_heavy_event_loss_weight=0.0,
        rain_redistribution_enabled=False,
        subseasonal_strong_csi_loss_weight=0.0,
        member_crps_loss_weight=0.05,
        member_probability_bandwidth_mm=1.0,
        member_probability_spread_fraction=0.15,
        subseasonal_strong_amount_loss_weight=0.0,
        amount_bias_calibration_enabled=False,
        amount_bias_calibration_max_abs_mm=4.0,
        **kwargs,
    ):
        super().__init__()
        # 兼容参数
        self.denoise_fn = None
        self.history_fn = None
        self.transform_fn = None
        self.pred_mode = pred_mode
        self.loss_type = loss_type
        self.clip_noise = clip_noise
        self.aux_loss = aux_loss
        self.residual_blend_weight = residual_blend_weight
        self.max_abs_residual_norm = max_abs_residual_norm
        self.positive_residual_clip_value = positive_residual_clip_value
        self.negative_residual_clip_value = negative_residual_clip_value
        self.use_ensemble_spread = use_ensemble_spread
        self.huber_delta = huber_delta

        # PIMD参数
        self.use_pimd = use_pimd
        self.pimd_num_branches = pimd_num_branches
        self.pimd_entropy_loss_weight = pimd_entropy_loss_weight
        self.use_lead_time_encoding = use_lead_time_encoding
        self.max_lead_time = max(1, int(max_lead_time))

        # 归一化参数
        self.register_buffer("forecast_min", torch.tensor(forecast_min if forecast_min is not None else -1.0, dtype=torch.float32))
        self.register_buffer("forecast_max", torch.tensor(forecast_max if forecast_max is not None else 1.0, dtype=torch.float32))
        self.register_buffer("truth_min", torch.tensor(truth_min if truth_min is not None else -1.0, dtype=torch.float32))
        self.register_buffer("truth_max", torch.tensor(truth_max if truth_max is not None else 1.0, dtype=torch.float32))

        # SimpleUNet + PIMD backbone
        backbone_input_channels = n_ensemble_channels + int(self.use_lead_time_encoding)
        self.temporal_enabled = bool(temporal_enabled)
        self.dual_decoder = bool(dual_decoder)
        self.weekly_allocation_enabled = bool(weekly_allocation_enabled)
        self.weekly_conditioning_enabled = bool(weekly_conditioning_enabled)
        self.allocation_reweighting_enabled = bool(allocation_reweighting_enabled)
        self.allocation_support_preserving_enabled = bool(allocation_support_preserving_enabled)
        self.event_conditioned_allocation_enabled = bool(event_conditioned_allocation_enabled)
        self.occurrence_log_weight_scale = float(occurrence_log_weight_scale)
        self.heavy_log_weight_scale = float(heavy_log_weight_scale)
        self.event_birth_score_max_mm = float(event_birth_score_max_mm)
        self.hurdle_tail_allocation_enabled = bool(hurdle_tail_allocation_enabled)
        self.support_shrink_max_mm = float(support_shrink_max_mm)
        self.tail_concentration_scale = float(tail_concentration_scale)
        self.lead_correction_gating_enabled = bool(lead_correction_gating_enabled)
        self.lead_correction_days = tuple(int(value) for value in lead_correction_days)
        self.lead_correction_strengths = tuple(float(value) for value in lead_correction_strengths)
        self.support_fraction_loss_weight = float(support_fraction_loss_weight)
        self.daily_tail_mass_loss_weight = float(daily_tail_mass_loss_weight)
        self.weekly_bias_anchor_enabled = bool(weekly_bias_anchor_enabled)
        self.regional_mean_change_limit_mm = float(regional_mean_change_limit_mm)
        self.allocation_stability_loss_weight = float(allocation_stability_loss_weight)
        self.lead_adaptive_enabled = bool(lead_adaptive_enabled)
        self.member_correction_enabled = bool(member_correction_enabled)
        self.direct_event_enabled = bool(direct_event_enabled)
        self.direct_event_amount_adapter_enabled = bool(
            direct_event_amount_adapter_enabled)
        self.direct_event_amount_adapter_max_mm = float(
            direct_event_amount_adapter_max_mm)
        self.separate_location_intensity = bool(separate_location_intensity)
        self.daily_heavy_event_loss_weight = float(daily_heavy_event_loss_weight)
        if rain_redistribution_enabled and not (
                self.lead_adaptive_enabled and self.direct_event_amount_adapter_enabled
                and split_mean and int(n_tp_members) == 11):
            raise ValueError('Rain redistribution requires the legacy 11-field weekly amount branch and land mask')
        if self.separate_location_intensity and not (
                self.weekly_allocation_enabled and self.direct_event_enabled
                and int(n_tp_members) == 11 and not self.direct_event_amount_adapter_enabled):
            raise ValueError('Location/intensity decoding requires 11-field weekly direct-event mode without the old amount adapter')
        if self.daily_heavy_event_loss_weight < 0 or (
                self.daily_heavy_event_loss_weight > 0 and not (
                    self.lead_adaptive_enabled and self.direct_event_enabled)):
            raise ValueError('Daily heavy-event training requires lead-adaptive direct-event mode and a nonnegative weight')
        self.subseasonal_strong_csi_loss_weight = float(
            subseasonal_strong_csi_loss_weight)
        if self.direct_event_amount_adapter_enabled and not self.direct_event_enabled:
            raise ValueError('Weekly amount adapter requires direct event head')
        if self.direct_event_amount_adapter_max_mm <= 0:
            raise ValueError('Weekly amount adapter bound must be positive')
        self.member_crps_loss_weight = float(member_crps_loss_weight)
        self.member_probability_bandwidth_mm = float(member_probability_bandwidth_mm)
        self.member_probability_spread_fraction = float(member_probability_spread_fraction)
        self.subseasonal_strong_amount_loss_weight = float(
            subseasonal_strong_amount_loss_weight)
        if (self.member_probability_bandwidth_mm <= 0
                or self.member_probability_spread_fraction < 0):
            raise ValueError('Member probability bandwidth must be positive')
        if self.member_correction_enabled and not self.lead_adaptive_enabled:
            raise ValueError('Member correction requires lead-adaptive windows')
        if self.direct_event_enabled and not self.lead_adaptive_enabled:
            raise ValueError('Direct event head requires lead-adaptive windows')
        self.daily_auxiliary_loss_weight = float(daily_auxiliary_loss_weight)
        self.subseasonal_amount_loss_weight = float(subseasonal_amount_loss_weight)
        self.subseasonal_bias_loss_weight = float(subseasonal_bias_loss_weight)
        self.subseasonal_bias_loss_scale_mm = float(subseasonal_bias_loss_scale_mm)
        self.subseasonal_local_regret_weight = float(
            subseasonal_local_regret_weight)
        self.subseasonal_local_regret_margin_mm_day = float(
            subseasonal_local_regret_margin_mm_day)
        self.subseasonal_wet_fraction_loss_weight = float(
            subseasonal_wet_fraction_loss_weight)
        self.subseasonal_wet_amount_loss_weight = float(
            subseasonal_wet_amount_loss_weight)
        self.subseasonal_occurrence_loss_weight = float(
            subseasonal_occurrence_loss_weight)
        self.subseasonal_fss_loss_weight = float(subseasonal_fss_loss_weight)
        self.subseasonal_tp_loss_weight = float(subseasonal_tp_loss_weight)
        self.subseasonal_probability_loss_weight = float(
            subseasonal_probability_loss_weight)
        self.subseasonal_intensity_loss_weight = float(
            subseasonal_intensity_loss_weight)
        self.risk_log_loss_weight = float(risk_log_loss_weight)
        self.risk_bss_loss_weight = float(risk_bss_loss_weight)
        self.risk_rank_loss_weight = float(risk_rank_loss_weight)
        self.risk_backbone_gradient_scale = float(risk_backbone_gradient_scale)
        self.risk_rank_preserving_calibration = bool(
            risk_rank_preserving_calibration)
        self.risk_window_specific_calibration = bool(
            risk_window_specific_calibration)
        self.risk_rank_residual_enabled = bool(risk_rank_residual_enabled)
        self.risk_rank_residual_max = float(risk_rank_residual_max)
        self.risk_calibration_window_shrinkage_weight = float(
            risk_calibration_window_shrinkage_weight)
        self.statistical_probability_calibration_enabled = bool(
            statistical_probability_calibration_enabled)
        self.risk_minimum_gate = float(risk_minimum_gate)
        self.risk_spatial_residual_max = float(risk_spatial_residual_max)
        self.risk_spread_loss_weight = float(risk_spread_loss_weight)
        self.risk_minimum_spread_ratio = float(risk_minimum_spread_ratio)
        self.risk_spread_skill_temperature = float(
            risk_spread_skill_temperature)
        self.risk_kernel_dressing = bool(risk_kernel_dressing)
        self.risk_kernel_bandwidth_fraction = float(
            risk_kernel_bandwidth_fraction)
        self.risk_kernel_min_bandwidth_mm = float(
            risk_kernel_min_bandwidth_mm)
        self.ordinal_distribution_enabled = bool(ordinal_distribution_enabled)
        self.dynamical_distribution_enabled = bool(
            dynamical_distribution_enabled)
        self.risk_multiclass_log_loss_weight = float(
            risk_multiclass_log_loss_weight)
        self.conditional_amount_observation_weight = float(
            conditional_amount_observation_weight)
        self.conditional_amount_max_adjustment_mm = float(
            conditional_amount_max_adjustment_mm)
        self.amount_bias_calibration_enabled = bool(
            amount_bias_calibration_enabled)
        self.amount_bias_calibration_max_abs_mm = float(
            amount_bias_calibration_max_abs_mm)
        if self.lead_adaptive_enabled and not self.weekly_allocation_enabled:
            raise ValueError('Lead-adaptive objectives require the physical allocation backbone')
        if min(self.daily_auxiliary_loss_weight, self.subseasonal_amount_loss_weight,
               self.subseasonal_bias_loss_weight,
               self.subseasonal_local_regret_weight,
               self.subseasonal_local_regret_margin_mm_day,
               self.subseasonal_wet_fraction_loss_weight,
               self.subseasonal_wet_amount_loss_weight,
               self.subseasonal_strong_amount_loss_weight,
               self.member_crps_loss_weight,
               self.subseasonal_occurrence_loss_weight,
               self.subseasonal_fss_loss_weight,
               self.subseasonal_strong_csi_loss_weight,
               self.subseasonal_tp_loss_weight,
               self.subseasonal_probability_loss_weight, self.risk_log_loss_weight,
               self.risk_bss_loss_weight,
               self.risk_rank_loss_weight, self.subseasonal_intensity_loss_weight,
               self.risk_spread_loss_weight,
               self.risk_multiclass_log_loss_weight,
               self.conditional_amount_observation_weight) < 0:
            raise ValueError('Lead-adaptive loss weights must be nonnegative')
        if self.subseasonal_bias_loss_scale_mm <= 0:
            raise ValueError('Subseasonal bias loss scale must be positive')
        if not 0 <= self.risk_backbone_gradient_scale <= 1:
            raise ValueError('Risk-backbone gradient scale must be in [0,1]')
        if not 0 <= self.risk_minimum_gate < 1:
            raise ValueError('Risk minimum gate must be in [0,1)')
        if not 0 < self.risk_minimum_spread_ratio <= 1:
            raise ValueError('Risk minimum spread ratio must be in (0,1]')
        if self.risk_spread_skill_temperature <= 0:
            raise ValueError('Risk spread skill temperature must be positive')
        if min(self.risk_kernel_bandwidth_fraction,
               self.risk_kernel_min_bandwidth_mm,
               self.risk_spatial_residual_max,
               self.conditional_amount_max_adjustment_mm,
               self.amount_bias_calibration_max_abs_mm) <= 0:
            raise ValueError('Post-processing scales must be positive')
        if risk_thresholds is not None:
            threshold_tensor = torch.as_tensor(risk_thresholds, dtype=torch.float32)
        elif risk_threshold_shape:
            threshold_tensor = torch.zeros(tuple(int(v) for v in risk_threshold_shape),
                                           dtype=torch.float32)
        else:
            threshold_tensor = torch.empty(0, dtype=torch.float32)
        if self.lead_adaptive_enabled and (
                threshold_tensor.ndim != 5 or threshold_tensor.shape[:3] != (
                    RISK_SEASON_BINS, len(RISK_WINDOWS), len(RISK_QUANTILES))):
            raise ValueError(
                'Risk thresholds must have shape '
                f'({RISK_SEASON_BINS},{len(RISK_WINDOWS)},{len(RISK_QUANTILES)},height,width)')
        if risk_thresholds is not None and (
                not torch.isfinite(threshold_tensor).all() or threshold_tensor.min() < 0):
            raise ValueError('Risk thresholds must be finite and nonnegative')
        self.register_buffer('risk_thresholds', threshold_tensor)
        self.register_buffer(
            'amount_bias_correction_mm',
            torch.zeros(12, len(RISK_WINDOWS), dtype=torch.float32))
        self.register_buffer(
            'amount_bias_calibration_fitted', torch.tensor(False))
        if self.allocation_reweighting_enabled and not self.weekly_conditioning_enabled:
            raise ValueError('Allocation reweighting requires weekly conditioning')
        if self.allocation_support_preserving_enabled and not self.allocation_reweighting_enabled:
            raise ValueError('Support preservation requires allocation reweighting')
        if self.event_conditioned_allocation_enabled and not (
                self.allocation_support_preserving_enabled and self.weekly_conditioning_enabled):
            raise ValueError('Event-conditioned allocation requires conditioned support preservation')
        if min(self.occurrence_log_weight_scale, self.heavy_log_weight_scale,
               self.event_birth_score_max_mm, self.support_shrink_max_mm,
               self.tail_concentration_scale, self.support_fraction_loss_weight,
               self.daily_tail_mass_loss_weight) < 0:
            raise ValueError('Event-conditioned allocation scales must be nonnegative')
        if self.hurdle_tail_allocation_enabled and not self.event_conditioned_allocation_enabled:
            raise ValueError('Hurdle-tail allocation requires event-conditioned allocation')
        if self.weekly_bias_anchor_enabled and not self.allocation_reweighting_enabled:
            raise ValueError('Weekly bias anchor requires allocation reweighting')
        if self.weekly_bias_anchor_enabled and self.regional_mean_change_limit_mm <= 0:
            raise ValueError('Regional weekly-mean change limit must be positive')
        if self.allocation_stability_loss_weight < 0:
            raise ValueError('Allocation stability loss weight must be nonnegative')
        if self.weekly_conditioning_enabled and not self.weekly_allocation_enabled:
            raise ValueError('Weekly conditioning requires weekly allocation')
        self.weekly_objective_enabled = bool(weekly_objective_enabled)
        if self.weekly_allocation_enabled and (not self.dual_decoder or not self.temporal_enabled):
            raise ValueError('Weekly allocation requires temporal dual-decoder inputs')
        if self.weekly_allocation_enabled and (confidence_gate_enabled or
                occurrence_residual_gate_enabled or decomposition_loss_weight > 0):
            raise ValueError('Weekly allocation replaces legacy gates/decomposition')
        if self.weekly_allocation_enabled and positive_residual_clip_value != negative_residual_clip_value:
            raise ValueError('Weekly allocation requires symmetric residual encoding')
        if self.weekly_allocation_enabled and (residual_blend_weight != 1 or positive_residual_clip_value <= 0):
            raise ValueError('Weekly allocation requires unit blending and positive encoding scale')
        self.n_tp_members = int(n_tp_members)
        self.n_auxiliary_channels = int(n_auxiliary_channels)
        self.circulation_residual_max = float(circulation_residual_max)
        self.decomposition_loss_weight = float(decomposition_loss_weight)
        self.confidence_gate_enabled = bool(confidence_gate_enabled)
        self.confidence_gate_min = float(confidence_gate_min)
        self.confidence_loss_weight = float(confidence_loss_weight)
        self.confidence_oracle_temperature = float(confidence_oracle_temperature)
        self.confidence_oracle_margin = float(confidence_oracle_margin)
        self.occurrence_residual_gate_enabled = bool(occurrence_residual_gate_enabled)
        self.occurrence_gate_power = float(occurrence_gate_power)
        self.occurrence_loss_weight = float(occurrence_loss_weight)
        self.dry_amount_loss_weight = float(dry_amount_loss_weight)
        self.wet_intensity_loss_weight = float(wet_intensity_loss_weight)
        self.heavy_wet_multiplier = float(heavy_wet_multiplier)
        self.false_alarm_weight = float(false_alarm_weight)
        self.member_set_attention_enabled = bool(member_set_attention_enabled)
        self.member_attention_heads = int(member_attention_heads)
        self.baseline_regret_loss_weight = float(baseline_regret_loss_weight)
        self.baseline_regret_margin = float(baseline_regret_margin)
        self.baseline_regret_temperature = float(baseline_regret_temperature)
        if min(self.decomposition_loss_weight, self.confidence_loss_weight,
               self.confidence_oracle_margin, self.occurrence_loss_weight,
               self.dry_amount_loss_weight, self.wet_intensity_loss_weight,
               self.baseline_regret_loss_weight, self.baseline_regret_margin) < 0:
            raise ValueError("Auxiliary loss weights must be nonnegative")
        if (self.confidence_oracle_temperature <= 0 or self.occurrence_gate_power <= 0
                or self.baseline_regret_temperature <= 0 or self.member_attention_heads <= 0
                or self.heavy_wet_multiplier < 1):
            raise ValueError("Invalid occurrence/intensity gate configuration")
        if not 0 < self.false_alarm_weight < 1:
            raise ValueError("false_alarm_weight must be in (0, 1)")
        expected_dual_channels = int(n_tp_members) + int(n_auxiliary_channels)
        if self.dual_decoder and (
                not self.temporal_enabled or n_ensemble_channels != expected_dual_channels
                or int(n_tp_members) not in (10, 11) or int(n_auxiliary_channels) not in (29, 32, 34)):
            raise ValueError(
                "Dual-decoder model requires temporal mode, 10 or 11 TP fields, "
                "and 29 atmospheric plus zero, three, or five climate channels")
        self.split_mean = bool(split_mean)
        self.freeze_mean_head = bool(freeze_mean_head)
        if self.freeze_mean_head and not self.split_mean:
            raise ValueError("Freezing the mean head requires split_mean")
        if self.split_mean and positive_residual_clip_value != negative_residual_clip_value:
            raise ValueError("Mean/spatial decomposition requires symmetric residual scales")
        self.mean_land_mask = mean_land_mask
        if self.split_mean and (not self.temporal_enabled or mean_land_mask is None):
            raise ValueError("Split-mean model requires temporal mode and a fixed land mask")
        if self.split_mean:
            mask_check = torch.as_tensor(mean_land_mask)
            if mask_check.ndim != 2 or not torch.isfinite(mask_check).all() or mask_check.sum() <= 0:
                raise ValueError("Fixed mean land mask must be finite, 2D and nonempty")
        self.weekly_enabled = bool(weekly_enabled)
        if self.weekly_enabled and not self.temporal_enabled:
            raise ValueError("Weekly branch requires temporal backbone")
        self.weekly_loss_weight = float(weekly_loss_weight)
        self.weekly_loss_scale_mm = float(weekly_loss_scale_mm)
        self.weekly_csi5_loss_weight = float(weekly_csi5_loss_weight)
        self.weekly_fss_loss_weight = float(weekly_fss_loss_weight)
        self.weekly_tail_loss_weight = float(weekly_tail_loss_weight)
        if min(self.weekly_loss_weight, self.weekly_csi5_loss_weight,
               self.weekly_fss_loss_weight, self.weekly_tail_loss_weight) < 0:
            raise ValueError('Weekly loss weights must be nonnegative')
        if physical_event_objective not in ("tp", "soft_csi"):
            raise ValueError("Unknown physical event objective")
        self.physical_event_objective = physical_event_objective
        self.temporal_dilations = tuple(temporal_dilations)
        self.event_loss_weight = float(event_loss_weight) if self.temporal_enabled else 0.0
        if self.temporal_enabled and norm_type != "group":
            raise ValueError("Temporal model requires GroupNorm")
        backbone_class = TemporalUNetBackbone if self.temporal_enabled else SimpleUNetBackbone
        if self.weekly_allocation_enabled:
            backbone_class = WeeklyAllocationBackbone
        temporal_kwargs = {"temporal_dilations": self.temporal_dilations,
                           "weekly_enabled": self.weekly_enabled,
                           "split_mean": self.split_mean,
                           "dual_decoder": self.dual_decoder,
                           "n_tp_members": self.n_tp_members,
                           "n_auxiliary_channels": self.n_auxiliary_channels,
                           "circulation_residual_max": self.circulation_residual_max,
                           "confidence_gate_enabled": self.confidence_gate_enabled,
                           "confidence_gate_min": self.confidence_gate_min,
                           "occurrence_residual_gate_enabled": self.occurrence_residual_gate_enabled,
                           "occurrence_gate_power": self.occurrence_gate_power,
                           "member_set_attention_enabled": self.member_set_attention_enabled,
                           "member_attention_heads": self.member_attention_heads} if self.temporal_enabled else {}
        self.simple_unet = backbone_class(
            **({'conditioned': self.weekly_conditioning_enabled,
                'reweighting': self.allocation_reweighting_enabled,
                'support_preserving': self.allocation_support_preserving_enabled,
                'event_conditioned_allocation': self.event_conditioned_allocation_enabled,
                'occurrence_log_weight_scale': self.occurrence_log_weight_scale,
                'heavy_log_weight_scale': self.heavy_log_weight_scale,
                'event_birth_score_max_mm': self.event_birth_score_max_mm,
                'hurdle_tail_allocation': self.hurdle_tail_allocation_enabled,
                'support_shrink_max_mm': self.support_shrink_max_mm,
                'tail_concentration_scale': self.tail_concentration_scale}
               | ({'lead_correction_gating': self.lead_correction_gating_enabled,
                   'lead_correction_days': self.lead_correction_days,
                   'lead_correction_strengths': self.lead_correction_strengths})
               | ({'weekly_bias_anchor': self.weekly_bias_anchor_enabled,
                   'regional_mean_change_limit_mm': self.regional_mean_change_limit_mm,
                   'lead_adaptive': self.lead_adaptive_enabled,
                   'member_correction': (self.member_correction_enabled
                                         or self.direct_event_enabled),
                   'direct_event_amount_features': self.direct_event_enabled,
                   'separate_location_intensity': self.separate_location_intensity,
                   'risk_backbone_gradient_scale': self.risk_backbone_gradient_scale,
                    'risk_rank_preserving_calibration':
                        self.risk_rank_preserving_calibration,
                   'risk_window_specific_calibration':
                        self.risk_window_specific_calibration,
                   'risk_rank_residual_enabled':
                        self.risk_rank_residual_enabled,
                   'risk_rank_residual_max': self.risk_rank_residual_max,
                   'risk_calibration_window_shrinkage_weight':
                        self.risk_calibration_window_shrinkage_weight,
                   'statistical_probability_calibration':
                        self.statistical_probability_calibration_enabled,
                   'risk_minimum_gate': self.risk_minimum_gate,
                   'risk_spatial_residual_max': self.risk_spatial_residual_max,
                   'risk_minimum_spread_ratio':
                        self.risk_minimum_spread_ratio,
                   'risk_kernel_dressing': self.risk_kernel_dressing,
                   'risk_kernel_bandwidth_fraction':
                        self.risk_kernel_bandwidth_fraction,
                   'risk_kernel_min_bandwidth_mm':
                        self.risk_kernel_min_bandwidth_mm,
                   'ordinal_distribution': self.ordinal_distribution_enabled,
                   'dynamical_distribution': self.dynamical_distribution_enabled,
                   'conditional_amount_max_adjustment_mm':
                        self.conditional_amount_max_adjustment_mm})
               if self.weekly_allocation_enabled else {}),
            **temporal_kwargs,
            n_channels=backbone_input_channels,
            n_classes=n_residual_channels,
            base_dim=simple_unet_dim,
            use_pimd=use_pimd,
            pimd_num_branches=pimd_num_branches,
            pimd_temperature=pimd_temperature,
        )
        self.dim_mults = self.simple_unet.dim_mults
        if self.freeze_mean_head:
            self.simple_unet.mean_head.requires_grad_(False)
        if norm_type not in ("batch", "group"):
            raise ValueError(f"Unsupported norm_type: {norm_type}")
        self.norm_type = norm_type
        self.norm_groups = int(norm_groups)
        if norm_type == "group":
            replace_batchnorm_with_groupnorm(self.simple_unet, self.norm_groups)
        if self.weekly_allocation_enabled:
            for name in ('pimd', 'outc', 'mean_head', 'circulation_residual_head',
                         'circulation_to_mean', 'confidence_head'):
                module = getattr(self.simple_unet, name, None)
                if module is not None:
                    module.requires_grad_(False)
        print(f"[Normalization] type={norm_type}, max_groups={self.norm_groups}")
        self.n_ensemble_channels = n_ensemble_channels
        if self.member_correction_enabled:
            from modules.member_correction import MemberCorrection
            self.member_correction = MemberCorrection(self.n_auxiliary_channels)
        if self.direct_event_enabled:
            from modules.weekly_event_head import WeeklyEventHead
            self.weekly_event_head = WeeklyEventHead(
                self.n_auxiliary_channels, 4*self.simple_unet.base_dim)
            if self.direct_event_amount_adapter_enabled:
                from modules.weekly_rain_adapter import WeeklyRainAdapter
                self.weekly_rain_adapter = WeeklyRainAdapter(
                    self.n_auxiliary_channels, 4*self.simple_unet.base_dim,
                    max_adjustment_mm=self.direct_event_amount_adapter_max_mm)
        self.rain_redistributor = None
        if rain_redistribution_enabled:
            from modules.rain_redistribution import RainRedistributor
            with torch.random.fork_rng(devices=[]):
                self.rain_redistributor = RainRedistributor()
        self.n_residual_channels = n_residual_channels
        self._last_loss_dict = {}

    def architecture_metadata(self):
        return {"weekly_allocation_enabled": self.weekly_allocation_enabled,
                "member_correction_enabled": self.member_correction_enabled,
                "direct_event_enabled": self.direct_event_enabled,
                "separate_location_intensity": self.separate_location_intensity,
                "daily_heavy_event_loss_weight": self.daily_heavy_event_loss_weight,
                "rain_redistribution_enabled": self.rain_redistributor is not None,
                "direct_event_amount_adapter_enabled":
                    self.direct_event_amount_adapter_enabled,
                "direct_event_amount_adapter_max_mm":
                    self.direct_event_amount_adapter_max_mm,
                "subseasonal_strong_csi_loss_weight":
                    self.subseasonal_strong_csi_loss_weight,
                "member_crps_loss_weight": self.member_crps_loss_weight,
                "member_probability_bandwidth_mm": self.member_probability_bandwidth_mm,
                "member_probability_spread_fraction": self.member_probability_spread_fraction,
                "subseasonal_strong_amount_loss_weight":
                    self.subseasonal_strong_amount_loss_weight,
                "lead_adaptive_enabled": self.lead_adaptive_enabled,
                "risk_threshold_shape": list(self.risk_thresholds.shape),
                "daily_auxiliary_loss_weight": self.daily_auxiliary_loss_weight,
                "subseasonal_amount_loss_weight": self.subseasonal_amount_loss_weight,
                "subseasonal_bias_loss_weight": self.subseasonal_bias_loss_weight,
                "subseasonal_bias_loss_scale_mm": self.subseasonal_bias_loss_scale_mm,
                "subseasonal_local_regret_weight": self.subseasonal_local_regret_weight,
                "subseasonal_local_regret_margin_mm_day": self.subseasonal_local_regret_margin_mm_day,
                "subseasonal_wet_fraction_loss_weight":
                    self.subseasonal_wet_fraction_loss_weight,
                "subseasonal_wet_amount_loss_weight":
                    self.subseasonal_wet_amount_loss_weight,
                "subseasonal_occurrence_loss_weight":
                    self.subseasonal_occurrence_loss_weight,
                "subseasonal_fss_loss_weight": self.subseasonal_fss_loss_weight,
                "subseasonal_tp_loss_weight": self.subseasonal_tp_loss_weight,
                "subseasonal_probability_loss_weight":
                    self.subseasonal_probability_loss_weight,
                "subseasonal_intensity_loss_weight":
                    self.subseasonal_intensity_loss_weight,
                "risk_log_loss_weight": self.risk_log_loss_weight,
                "risk_bss_loss_weight": self.risk_bss_loss_weight,
                "risk_bss_loss_definition": "P80_per_window_climatology_0.20_clipped_at_minus_1",
                "risk_bss_window_weights": list(RISK_WINDOW_WEIGHTS),
                "risk_rank_loss_weight": self.risk_rank_loss_weight,
                "risk_backbone_gradient_scale": self.risk_backbone_gradient_scale,
                "risk_rank_preserving_calibration":
                    self.risk_rank_preserving_calibration,
                "risk_window_specific_calibration":
                    self.risk_window_specific_calibration,
                "risk_rank_residual_enabled": self.risk_rank_residual_enabled,
                "risk_rank_residual_max": self.risk_rank_residual_max,
                "risk_calibration_window_shrinkage_weight":
                    self.risk_calibration_window_shrinkage_weight,
                "statistical_probability_calibration_enabled":
                    self.statistical_probability_calibration_enabled,
                "risk_minimum_gate": self.risk_minimum_gate,
                "risk_spatial_residual_max": self.risk_spatial_residual_max,
                "risk_spread_loss_weight": self.risk_spread_loss_weight,
                "risk_minimum_spread_ratio": self.risk_minimum_spread_ratio,
                "risk_spread_skill_temperature":
                    self.risk_spread_skill_temperature,
                "risk_kernel_dressing": self.risk_kernel_dressing,
                "risk_kernel_bandwidth_fraction":
                    self.risk_kernel_bandwidth_fraction,
                "risk_kernel_min_bandwidth_mm":
                    self.risk_kernel_min_bandwidth_mm,
                "ordinal_distribution_enabled": self.ordinal_distribution_enabled,
                "dynamical_distribution_enabled":
                    self.dynamical_distribution_enabled,
                "risk_use_ensemble_fallback": bool(
                    getattr(self.simple_unet, 'risk_use_ensemble_fallback',
                            torch.tensor(False)).item()),
                "risk_multiclass_log_loss_weight":
                    self.risk_multiclass_log_loss_weight,
                "conditional_amount_observation_weight":
                    self.conditional_amount_observation_weight,
                "conditional_amount_max_adjustment_mm":
                    self.conditional_amount_max_adjustment_mm,
                "amount_bias_calibration_enabled":
                    self.amount_bias_calibration_enabled,
                "amount_bias_calibration_max_abs_mm":
                    self.amount_bias_calibration_max_abs_mm,
                "amount_bias_calibration_fitted": bool(
                    self.amount_bias_calibration_fitted.item()),
                "amount_bias_correction_mm":
                    self.amount_bias_correction_mm.detach().cpu().tolist(),
                "weekly_conditioning_enabled": self.weekly_conditioning_enabled,
                "allocation_reweighting_enabled": self.allocation_reweighting_enabled,
                "allocation_support_preserving_enabled": self.allocation_support_preserving_enabled,
                "event_conditioned_allocation_enabled": self.event_conditioned_allocation_enabled,
                "occurrence_log_weight_scale": self.occurrence_log_weight_scale,
                "heavy_log_weight_scale": self.heavy_log_weight_scale,
                "event_birth_score_max_mm": self.event_birth_score_max_mm,
                "hurdle_tail_allocation_enabled": self.hurdle_tail_allocation_enabled,
                "support_shrink_max_mm": self.support_shrink_max_mm,
                "tail_concentration_scale": self.tail_concentration_scale,
                "lead_correction_gating_enabled": self.lead_correction_gating_enabled,
                "lead_correction_days": list(self.lead_correction_days),
                "lead_correction_strengths": list(self.lead_correction_strengths),
                "support_fraction_loss_weight": self.support_fraction_loss_weight,
                "daily_tail_mass_loss_weight": self.daily_tail_mass_loss_weight,
                "weekly_bias_anchor_enabled": self.weekly_bias_anchor_enabled,
                "regional_mean_change_limit_mm": self.regional_mean_change_limit_mm,
                "allocation_stability_loss_weight": self.allocation_stability_loss_weight,
                "weekly_objective_enabled": self.weekly_objective_enabled,
                "temporal_enabled": self.temporal_enabled,
                "temporal_dilations": list(self.temporal_dilations),
                "event_loss_weight": self.event_loss_weight,
                "weekly_enabled": self.weekly_enabled,
                "weekly_loss_weight": self.weekly_loss_weight,
                "weekly_loss_scale_mm": self.weekly_loss_scale_mm,
                "weekly_csi5_loss_weight": self.weekly_csi5_loss_weight,
                "weekly_fss_loss_weight": self.weekly_fss_loss_weight,
                "weekly_tail_loss_weight": self.weekly_tail_loss_weight,
                "physical_event_objective": self.physical_event_objective,
                "split_mean": self.split_mean, "mean_land_mask": self.mean_land_mask,
                "freeze_mean_head": self.freeze_mean_head,
                "dual_decoder": self.dual_decoder,
                "n_tp_members": self.n_tp_members,
                "n_auxiliary_channels": self.n_auxiliary_channels,
                "circulation_residual_max": self.circulation_residual_max,
                "decomposition_loss_weight": self.decomposition_loss_weight,
                "confidence_gate_enabled": self.confidence_gate_enabled,
                "confidence_gate_min": self.confidence_gate_min,
                "confidence_loss_weight": self.confidence_loss_weight,
                "confidence_oracle_temperature": self.confidence_oracle_temperature,
                "confidence_oracle_margin": self.confidence_oracle_margin,
                "occurrence_residual_gate_enabled": self.occurrence_residual_gate_enabled,
                "occurrence_gate_power": self.occurrence_gate_power,
                "occurrence_loss_weight": self.occurrence_loss_weight,
                "dry_amount_loss_weight": self.dry_amount_loss_weight,
                "wet_intensity_loss_weight": self.wet_intensity_loss_weight,
                "heavy_wet_multiplier": self.heavy_wet_multiplier,
                "false_alarm_weight": self.false_alarm_weight,
                "member_set_attention_enabled": self.member_set_attention_enabled,
                "member_attention_heads": self.member_attention_heads,
                "baseline_regret_loss_weight": self.baseline_regret_loss_weight,
                "baseline_regret_margin": self.baseline_regret_margin,
                "baseline_regret_temperature": self.baseline_regret_temperature}

    @torch.no_grad()
    def set_amount_bias_correction(self, correction_mm):
        correction = torch.as_tensor(
            correction_mm, device=self.amount_bias_correction_mm.device,
            dtype=self.amount_bias_correction_mm.dtype)
        if correction.shape != self.amount_bias_correction_mm.shape:
            raise ValueError(
                'Amount bias correction must have shape '
                f'{tuple(self.amount_bias_correction_mm.shape)}')
        if not torch.isfinite(correction).all():
            raise ValueError('Amount bias correction must be finite')
        correction = correction.clamp(
            -self.amount_bias_calibration_max_abs_mm,
            self.amount_bias_calibration_max_abs_mm)
        self.amount_bias_correction_mm.copy_(correction)
        self.amount_bias_calibration_fitted.fill_(True)

    @torch.no_grad()
    def clear_amount_bias_correction(self):
        self.amount_bias_correction_mm.zero_()
        self.amount_bias_calibration_fitted.fill_(False)

    def _apply_amount_bias_correction(self, amounts, forecast_context,
                                      land_mask):
        """Apply a training-only seasonal regional-mean projection."""
        if (not self.amount_bias_calibration_enabled
                or not bool(self.amount_bias_calibration_fitted.item())):
            return amounts
        if forecast_context is None or land_mask is None:
            raise ValueError('Fitted amount calibration requires context and land mask')
        mask = land_mask.to(device=amounts.device, dtype=amounts.dtype)
        if mask.ndim == 2:
            mask = mask[None, None]
        if mask.shape[0] == 1 and amounts.shape[1] > 1:
            mask = mask.expand(amounts.shape[1], -1, -1, -1)
        land_mass = mask.sum((-2, -1), keepdim=True).clamp_min(1)
        phase_bins = phase_bins_from_context(forecast_context, bin_count=12)
        corrected = amounts.clone()
        for window_index, (start, stop) in enumerate(RISK_WINDOWS):
            window = corrected[start:stop]
            total = window.sum(0)
            regional_mean = (total * mask).sum(
                (-2, -1), keepdim=True) / land_mass
            adjustment = self.amount_bias_correction_mm[
                phase_bins[:, window_index], window_index].view(-1, 1, 1, 1)
            target_mean = (regional_mean + adjustment).clamp_min(0)
            scale = target_mean / regional_mean.clamp_min(1e-6)
            scaled = window * scale.unsqueeze(0)
            corrected[start:stop] = torch.where(
                mask.unsqueeze(0) > .5, scaled, window)
        return corrected

    def _sequence_outputs(self, frames, original_hw=None, baseline_norm=None,
                          forecast_context=None, raw_ensemble_mm=None, apply_redistribution=False):
        if frames.ndim != 5 or frames.shape[2] != self.n_ensemble_channels:
            raise ValueError("Expected (lead, batch, input_channels, height, width)")
        if frames.shape[0] > self.max_lead_time:
            raise ValueError("Too many forecast leads")
        encoded = torch.stack([self._append_lead_time(frames[i], i) for i in range(len(frames))])
        mask = None
        if self.split_mean:
            h, w = original_hw or frames.shape[-2:]
            mask = torch.as_tensor(self.mean_land_mask, device=frames.device, dtype=torch.float32)[None, None]
            mask = F.interpolate(mask, size=(h, w), mode="nearest")
            dh, dw = frames.shape[-2]-h, frames.shape[-1]-w
            mask = F.pad(mask, (dw//2, dw-dw//2, dh//2, dh-dh//2))
        if self.weekly_allocation_enabled:
            if baseline_norm is None:
                raise ValueError('Weekly allocation needs the forecast ensemble baseline, never truth')
            base_mm = self._denormalize_forecast(baseline_norm.float()).clamp_min(0)
            ensemble_mm = None
            selected_risk_thresholds = None
            if self.lead_adaptive_enabled:
                if raw_ensemble_mm is None:
                    raise ValueError(
                        'Lead-adaptive risk requires physical raw_ensemble; '
                        'normalized inputs may contain precipitation anomalies')
                ensemble_mm = torch.nan_to_num(
                    raw_ensemble_mm.float(), nan=0.0, posinf=0.0, neginf=0.0
                ).clamp_min(0)
                if ensemble_mm.shape != (
                        frames.shape[0], frames.shape[1], self.n_tp_members,
                        frames.shape[-2], frames.shape[-1]):
                    raise ValueError('Physical ensemble must align with model leads/batch/grid')
                selected_risk_thresholds = select_thresholds(
                    self.risk_thresholds, forecast_context)
                if selected_risk_thresholds.shape[-2:] != frames.shape[-2:]:
                    selected_risk_thresholds = _pad_thresholds_to_grid(
                        selected_risk_thresholds, frames.shape[-2:])
            amounts, logits = self.simple_unet.forward_physical(
                encoded, base_mm, context=forecast_context, land_mask=mask,
                ensemble_mm=ensemble_mm, risk_thresholds=selected_risk_thresholds,
                capture_allocation_features=(self.rain_redistributor is not None
                                             and self.rain_redistributor.needs_allocation_features))
            amounts = self._apply_amount_bias_correction(
                amounts, forecast_context, mask)
            if self.direct_event_enabled:
                event_auxiliary = encoded[:, :,
                    self.n_tp_members:self.n_tp_members+self.n_auxiliary_channels]
                probabilities, raw_probabilities = self.weekly_event_head(
                    ensemble_mm, event_auxiliary,
                    selected_risk_thresholds,
                    shared_features=self.simple_unet.weekly_event_features_live,
                    bandwidth_mm=self.member_probability_bandwidth_mm,
                    spread_fraction=self.member_probability_spread_fraction)
                if self.direct_event_amount_adapter_enabled:
                    amounts = self.weekly_rain_adapter(
                        amounts, ensemble_mm, event_auxiliary,
                        selected_risk_thresholds, probabilities,
                        shared_features=self.simple_unet.weekly_event_features_live,
                        land_mask=mask)
                self.simple_unet.window_risk_logits_live = torch.logit(
                    probabilities.clamp(1e-6, 1-1e-6))
                self.simple_unet.window_pre_projection_probabilities_live = probabilities
                self.simple_unet.window_ensemble_probabilities_live = raw_probabilities
                self.simple_unet.window_ensemble_gates_live = torch.ones_like(probabilities)
                self.simple_unet.window_spread_projection_weight_live = probabilities.new_zeros(())
            elif self.member_correction_enabled:
                from modules.member_correction import window_probabilities
                self.corrected_members_live = self.member_correction(
                    ensemble_mm, amounts, encoded[:, :,
                        self.n_tp_members:self.n_tp_members+self.n_auxiliary_channels])
                mean_error = (self.corrected_members_live.mean(2, keepdim=True)
                              - amounts).abs().amax()
                mean_tolerance = 1e-3 + 1e-5*amounts.detach().abs().amax()
                if not torch.isfinite(mean_error) or mean_error > mean_tolerance:
                    raise ValueError('Corrected member mean differs from deterministic amount')
                probabilities, _ = window_probabilities(
                    self.corrected_members_live, selected_risk_thresholds,
                    bandwidth_mm=self.member_probability_bandwidth_mm,
                    spread_fraction=self.member_probability_spread_fraction)
                raw_probabilities, _ = window_probabilities(
                    ensemble_mm, selected_risk_thresholds,
                    bandwidth_mm=self.member_probability_bandwidth_mm,
                    spread_fraction=self.member_probability_spread_fraction)
                self.simple_unet.window_risk_logits_live = torch.logit(probabilities)
                self.simple_unet.window_pre_projection_probabilities_live = probabilities
                self.simple_unet.window_ensemble_probabilities_live = raw_probabilities
                self.simple_unet.window_ensemble_gates_live = torch.ones_like(probabilities)
                self.simple_unet.window_spread_projection_weight_live = probabilities.new_zeros(())
            if self.rain_redistributor is not None:
                features = self.simple_unet.allocation_features_live
                self.simple_unet.allocation_features_live = None
                redistributed = self.rain_redistributor(
                    amounts, ensemble_mm, mask, original_hw or frames.shape[-2:],
                    decoder_features=features)
                if apply_redistribution:
                    amounts = redistributed
                else:
                    self.redistributed_amounts_live = redistributed
            scale = (self.forecast_max - self.forecast_min) * .5 * self.positive_residual_clip_value
            return (amounts - base_mm) / scale.clamp_min(1e-8), None, logits
        return self.simple_unet.forward_sequence(encoded, land_mask=mask)

    def _append_lead_time(self, inputs, lead_index):
        """Append a spatially constant lead-time channel scaled to [-1, 1]."""
        if not self.use_lead_time_encoding:
            return inputs
        denominator = max(self.max_lead_time - 1, 1)
        lead_value = 2.0 * min(max(int(lead_index), 0), denominator) / denominator - 1.0
        lead_channel = torch.full(
            (inputs.shape[0], 1, inputs.shape[-2], inputs.shape[-1]),
            lead_value, device=inputs.device, dtype=inputs.dtype,
        )
        return torch.cat((inputs, lead_channel), dim=1)

    def decode_residual_prediction(self, residual):
        """Decode the network target space back to normalized anomaly residuals."""
        if self.weekly_allocation_enabled:
            return residual * self.positive_residual_clip_value
        positive = residual.clamp(min=0.0) * self.positive_residual_clip_value
        negative = residual.clamp(max=0.0) * self.negative_residual_clip_value
        return (positive + negative).clamp(
            min=-self.max_abs_residual_norm,
            max=self.max_abs_residual_norm,
        )

    # ==================================================================
    # 可微TP损失：soft阈值 + 多阈值TP加权
    # ==================================================================
    def _denormalize_forecast(self, x_norm):
        """归一化空间→物理空间(mm)"""
        f_min = self.forecast_min
        f_max = self.forecast_max
        return (x_norm + 1.0) * 0.5 * (f_max - f_min) + f_min

    def _compute_soft_tp_loss(self, corrected_mm, truth_mm, land_mask=None,
                              lats=None):
        """Apply the same daily TP definition to a single lead."""
        return lead_weighted_tp_loss(
            corrected_mm.unsqueeze(0), truth_mm.unsqueeze(0), land_mask,
            temperature=config.tp_loss_temperature)

    # ==================================================================
    # 训练损失计算：MSE + PIMD 熵正则 + TP Loss
    # ==================================================================
    def _compute_loss(
        self,
        x_start,              # residual_target (B, 1, H, W)
        context=None,
        land_mask=None,
        weight_target=None,
        baseline_target=None,
        correction_target=None,
        ensemble_spread=None,
        ensemble_input=None,  # (B,10,H,W)
        raw_forecast_mm=None,  # (B,1,H,W) 物理空间预报
        raw_truth_mm=None,     # (B,1,H,W) 物理空间真值
        baseline_norm=None,    # (B,1,H,W) tp归一化基准
        clim_truth_mm=None,    # (B,1,H,W) 目标有效日期真值气候态
        lats=None,             # (H,) 纬度数组
        precomputed_output=None,
        event_logits=None,
    ):
        B, C, H, W = x_start.shape
        if self.weekly_allocation_enabled:
            if raw_truth_mm is None or baseline_norm is None or clim_truth_mm is not None:
                raise ValueError('Weekly allocation requires direct physical targets/baseline')
            scale = (self.forecast_max - self.forecast_min) * .5 * self.positive_residual_clip_value
            x_start = (raw_truth_mm.float() - self._denormalize_forecast(baseline_norm.float())) / scale
        if ensemble_input is None:
            raise ValueError("SimpleUNet requires ensemble_input (B,10,H,W)")

        if ensemble_input.shape[-2:] != (H, W):
            ensemble_input = F.interpolate(ensemble_input, size=(H, W), mode='bilinear', align_corners=False)

        # SimpleUNet + PIMD前向
        output = self.simple_unet(ensemble_input) if precomputed_output is None else precomputed_output
        # PIMD返回 (residual, gate_weights)，非PIMD返回 (residual, None)
        if isinstance(output, tuple):
            x_recon, gate_weights = output
        else:
            x_recon, gate_weights = output, None

        if x_recon.shape != x_start.shape:
            x_recon = F.interpolate(x_recon, size=x_start.shape[-2:], mode='bilinear', align_corners=False)

        # 主损失：MSE
        if self.loss_type == "l2" or self.loss_type == "mse":
            main_loss = F.mse_loss(x_recon, x_start, reduction='none')
        elif self.loss_type == "l1":
            main_loss = F.l1_loss(x_recon, x_start, reduction='none')
        elif self.loss_type == "huber":
            main_loss = F.huber_loss(x_recon, x_start, reduction='none', delta=self.huber_delta)
        else:
            main_loss = F.mse_loss(x_recon, x_start, reduction='none')

        # land_mask加权
        if land_mask is not None:
            lm = land_mask
            if lm.dim() == 2:
                lm = lm.unsqueeze(0).unsqueeze(0)
            elif lm.dim() == 3:
                lm = lm.unsqueeze(1)
            if lm.shape[-2:] != main_loss.shape[-2:]:
                lm = F.interpolate(lm.float(), size=main_loss.shape[-2:], mode='nearest')
            lm = lm.to(main_loss.device)
            lm = lm.expand_as(main_loss)
            main_loss = (main_loss * lm).sum() / (lm.sum() + 1e-8)
        else:
            main_loss = main_loss.mean()

        # PIMD熵正则损失：防止门控塌缩到单分支
        entropy_loss = torch.tensor(0.0, device=x_start.device)
        if gate_weights is not None and self.pimd_entropy_loss_weight > 0:
            # gate_weights: (B, num_branches, H, W)
            # 计算每个像素的熵，然后取负号（最大化熵 = 鼓励多分支使用）
            eps = 1e-8
            entropy = -(gate_weights * torch.log(gate_weights + eps)).sum(dim=1)
            # 均匀分布的熵 = log(num_branches)
            max_entropy = torch.log(torch.tensor(self.pimd_num_branches, device=x_start.device, dtype=torch.float32))
            # 归一化熵：1.0 = 完全均匀，0.0 = 完全塌缩
            normalized_entropy = entropy.mean() / max_entropy
            # 损失 = (1 - normalized_entropy)，塌缩时损失大
            entropy_loss = (1.0 - normalized_entropy) * self.pimd_entropy_loss_weight

        # ===== TP Loss (可配置) =====
        tp_loss_val = torch.tensor(0.0, device=x_start.device)
        tp_all_val = torch.tensor(0.0, device=x_start.device)
        use_tp = getattr(config, 'use_tp_loss', False)
        bias_weight = getattr(config, 'bias_loss_weight', 0.0)
        bias_loss_val = torch.tensor(0.0, device=x_start.device)
        regional_bias_mm = torch.tensor(0.0, device=x_start.device)

        occurrence_loss = x_recon.new_zeros(())
        dry_amount_loss = x_recon.new_zeros(())
        wet_intensity_loss = x_recon.new_zeros(())
        support_fraction_loss = x_recon.new_zeros(())
        daily_tail_mass_loss = x_recon.new_zeros(())
        physical_auxiliary = (self.occurrence_loss_weight > 0 or self.dry_amount_loss_weight > 0
                              or self.wet_intensity_loss_weight > 0
                              or self.support_fraction_loss_weight > 0
                              or self.daily_tail_mass_loss_weight > 0)
        if use_tp or bias_weight > 0 or physical_auxiliary:
            if raw_truth_mm is None or baseline_norm is None:
                raise ValueError('Physical losses require raw_truth_mm and baseline_norm')
            # corrected_norm = baseline_norm + x_recon (模型残差预测)
            corrected_norm = baseline_norm + self.decode_residual_prediction(x_recon)
            corrected_mm = self._denormalize_forecast(corrected_norm.float())
            if clim_truth_mm is not None:
                corrected_mm = corrected_mm + clim_truth_mm
            if use_tp:
                if self.physical_event_objective == "soft_csi":
                    tp_loss_val, tp_all_val = soft_csi_loss(corrected_mm, raw_truth_mm, land_mask)
                else:
                    tp_loss_val, tp_all_val = self._compute_soft_tp_loss(
                        corrected_mm, raw_truth_mm, land_mask=land_mask, lats=lats)
            if bias_weight > 0:
                bias_loss_val, regional_bias_mm = regional_bias_loss(
                    corrected_mm.clamp_min(0), raw_truth_mm, land_mask,
                    getattr(config, 'bias_loss_scale_mm', 5.0))

            # Hurdle-style supervision: first determine occurrence, then fit
            # intensity only where rain was observed.  The asymmetric Tversky
            # term penalizes false drizzle more than misses.
            physical_prediction = corrected_mm.clamp_min(0)
            physical_truth = raw_truth_mm.float().clamp_min(0)
            event_land = torch.ones_like(physical_truth)
            if land_mask is not None:
                event_land = land_mask.to(physical_truth.device, torch.float32)
                if event_land.ndim == 2:
                    event_land = event_land[None, None]
                elif event_land.ndim == 3:
                    event_land = event_land[:, None]
                event_land = F.interpolate(event_land, size=physical_truth.shape[-2:], mode="nearest")
                event_land = event_land.expand_as(physical_truth)
            wet_label = (physical_truth >= 0.1).float()
            wet_probability = torch.sigmoid(8.0 * (physical_prediction - 0.1))
            true_positive = (wet_probability * wet_label * event_land).sum()
            false_positive = (wet_probability * (1.0 - wet_label) * event_land).sum()
            false_negative = ((1.0 - wet_probability) * wet_label * event_land).sum()
            alpha = self.false_alarm_weight
            occurrence_loss = 1.0 - (true_positive + 1.0) / (
                true_positive + alpha * false_positive + (1.0 - alpha) * false_negative + 1.0)
            # The threshold sigmoid above saturates for confident false rain.
            # This amount loss keeps a usable gradient throughout the dry regime.
            dry_weight = (1.0 - wet_label) * event_land
            dry_amount_loss = (physical_prediction * dry_weight).sum() / dry_weight.sum().clamp_min(1)
            wet_weight = wet_label * event_land * (
                1.0 + self.heavy_wet_multiplier * (physical_truth >= 5.0).float())
            intensity_error = F.smooth_l1_loss(
                physical_prediction / 5.0, physical_truth / 5.0, reduction="none")
            wet_intensity_loss = (intensity_error * wet_weight).sum() / wet_weight.sum().clamp_min(1)
            # Match the observed wet-area budget per sample. A sharp smooth
            # threshold directly targets the 0.1-mm support used in evaluation.
            support_probability = torch.sigmoid((physical_prediction - 0.1) / 0.03)
            support_mass = event_land.sum((1, 2, 3)).clamp_min(1)
            predicted_support = (support_probability * event_land).sum((1, 2, 3)) / support_mass
            observed_support = (wet_label * event_land).sum((1, 2, 3)) / support_mass
            support_fraction_loss = F.smooth_l1_loss(
                predicted_support, observed_support, reduction="mean", beta=0.05)
            # Preserve daily heavy-tail mass. Softplus supplies gradients even
            # when a smoothed prediction has fallen below 5 mm/day.
            predicted_excess = 0.5 * F.softplus((physical_prediction - 5.0) / 0.5)
            observed_excess = (physical_truth - 5.0).clamp_min(0)
            predicted_tail_mass = (predicted_excess * event_land).sum((1, 2, 3)) / support_mass
            observed_tail_mass = (observed_excess * event_land).sum((1, 2, 3)) / support_mass
            daily_tail_mass_loss = F.smooth_l1_loss(
                predicted_tail_mass / 2.0, observed_tail_mass / 2.0)

        # 组合loss
        if use_tp and getattr(config, 'tp_loss_blend_with_mse', True):
            tp_weight = getattr(config, 'tp_loss_weight', 0.5)
            total_loss = main_loss + entropy_loss + tp_weight * tp_loss_val
        elif use_tp:
            tp_weight = getattr(config, 'tp_loss_weight', 0.5)
            total_loss = tp_weight * tp_loss_val + entropy_loss
        else:
            total_loss = main_loss + entropy_loss

        total_loss = total_loss + bias_weight * bias_loss_val
        total_loss = (total_loss + self.occurrence_loss_weight * occurrence_loss
                      + self.dry_amount_loss_weight * dry_amount_loss
                      + self.wet_intensity_loss_weight * wet_intensity_loss
                      + self.support_fraction_loss_weight * support_fraction_loss
                      + self.daily_tail_mass_loss_weight * daily_tail_mass_loss)
        if getattr(self, "_diagnose_this_day", False) and torch.is_grad_enabled():
            # Local output-space gradients, not whole-network parameter gradients.
            terms = {"mse": main_loss,
                     "event": getattr(config, 'tp_loss_weight', .01) * tp_loss_val,
                     "bias": bias_weight * bias_loss_val}
            gradients = {}
            for name, term in terms.items():
                grad = (torch.autograd.grad(term, x_recon, retain_graph=True, allow_unused=True)[0]
                        if term.requires_grad else None)
                if grad is not None:
                    gradients[name] = grad.detach().float().flatten()
            report = {name+"_norm": float(g.norm()) for name, g in gradients.items()}
            for left, right in (("mse", "event"), ("mse", "bias"), ("event", "bias")):
                if left in gradients and right in gradients:
                    a, b = gradients[left], gradients[right]
                    report[left+"_"+right+"_cosine"] = float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-12))
            print("[Output-gradient diagnostic, last lead] " + str(report), flush=True)
        event_loss = x_recon.new_zeros(())
        if event_logits is not None:
            if raw_truth_mm is None:
                raise ValueError("Event supervision requires physical observed precipitation")
            thresholds = event_logits.new_tensor([0.1, 1.0, 5.0]).view(1, 3, 1, 1)
            labels = (raw_truth_mm >= thresholds).float()
            event_mask = torch.ones_like(labels)
            if land_mask is not None:
                event_mask = land_mask.float()
                if event_mask.ndim == 2:
                    event_mask = event_mask[None, None]
                elif event_mask.ndim == 3:
                    event_mask = event_mask[:, None]
                event_mask = F.interpolate(event_mask, size=labels.shape[-2:], mode="nearest").expand_as(labels)
            # Per-threshold square-root class balancing prevents the abundant dry
            # pixels from making "no event anywhere" the easiest solution.
            positives = (labels * event_mask).sum((0, 2, 3), keepdim=True)
            negatives = ((1.0 - labels) * event_mask).sum((0, 2, 3), keepdim=True)
            positive_weight = torch.sqrt(negatives / positives.clamp_min(1)).clamp(1.0, 8.0)
            # The 0.1-mm probability is used as a residual gate and therefore
            # must be calibrated.  Class weighting is retained only for the
            # rarer 1- and 5-mm diagnostic heads.
            positive_weight[:, :1] = 1.0
            logits_float = event_logits.float()
            bce = -(positive_weight * labels * F.logsigmoid(logits_float)
                    + (1.0 - labels) * F.logsigmoid(-logits_float))
            event_loss = (bce * event_mask).sum() / event_mask.sum().clamp_min(1)
            event_probability = logits_float.sigmoid()
            event_soft_pod = ((event_probability * labels * event_mask).sum()
                              / (labels * event_mask).sum().clamp_min(1))
            total_loss = total_loss + self.event_loss_weight * event_loss

        # 诊断信息
        diag_info = {
            "total_loss": float(total_loss.detach().item()),
            "main_mse_loss": float(main_loss.detach().item()),
            "event_bce_loss": float(event_loss.detach().item()),
            "weighted_event_loss": float((self.event_loss_weight * event_loss).detach().item()),
            "event_soft_pod": float(event_soft_pod.detach().item()) if event_logits is not None else 0.0,
            "regional_bias_loss": float(bias_loss_val.detach().item()),
            "weighted_bias_loss": float((bias_weight*bias_loss_val).detach().item()),
            "regional_bias_mm": float(regional_bias_mm.detach().item()),
            "occurrence_tversky_loss": float(occurrence_loss.detach().item()),
            "weighted_occurrence_loss": float((self.occurrence_loss_weight * occurrence_loss).detach().item()),
            "dry_amount_loss": float(dry_amount_loss.detach().item()),
            "weighted_dry_amount_loss": float((self.dry_amount_loss_weight * dry_amount_loss).detach().item()),
            "wet_intensity_loss": float(wet_intensity_loss.detach().item()),
            "weighted_wet_intensity_loss": float((self.wet_intensity_loss_weight * wet_intensity_loss).detach().item()),
            "support_fraction_loss": float(support_fraction_loss.detach().item()),
            "weighted_support_fraction_loss": float(
                (self.support_fraction_loss_weight * support_fraction_loss).detach().item()),
            "daily_tail_mass_loss": float(daily_tail_mass_loss.detach().item()),
            "weighted_daily_tail_mass_loss": float(
                (self.daily_tail_mass_loss_weight * daily_tail_mass_loss).detach().item()),
            "spatial_consistency_loss": 0.0,
            "negative_residual_weighted_factor": 1.0,
            "SimpleUNet_output_min": float(x_recon.detach().min().item()),
            "SimpleUNet_output_max": float(x_recon.detach().max().item()),
            "target_residual_min": float(x_start.detach().min().item()),
            "target_residual_max": float(x_start.detach().max().item()),
            "output_saturation_ratio": float((x_recon.detach().abs() >= 0.99).float().mean().item()),
            "target_saturation_ratio": float((x_start.detach().abs() >= 0.99).float().mean().item()),
            "pimd_entropy_loss": float(entropy_loss.detach().item()),
            "use_tp_loss": float(use_tp),
            "tp_loss_value": float(tp_loss_val.detach().item()),
            "physical_event_loss": float(tp_loss_val.detach().item()),
            "weighted_physical_event_loss": float(
                (getattr(config, 'tp_loss_weight', 0.01) * tp_loss_val).detach().item()),
            "tp_all_metric": float(tp_all_val.item()),
        }
        # PIMD门控诊断
        if gate_weights is not None:
            # 每个分支的平均权重
            for i in range(self.pimd_num_branches):
                diag_info[f"pimd_branch_{i}_avg_weight"] = float(
                    gate_weights[:, i, :, :].mean().detach().item()
                )

        if self.physical_event_objective == "soft_csi":
            diag_info["soft_csi_score"] = diag_info.pop("tp_all_metric")
            diag_info.pop("tp_loss_value", None)
        self._last_loss_dict = diag_info
        return total_loss

    # ==================================================================
    # 训练forward入口（逐lead time day独立前向，参数共享）
    # ==================================================================
    def forward(
        self,
        video,                 # residual_target (T, B, 1, H, W)
        cond_video=None,       # 归一化forecast (T, B, 10, H, W)
        land_mask=None,
        weight_video=None,
        baseline_video=None,   # (T, B, 1, H, W) tp归一化基准
        target_video=None,     # (T, B, 1, H, W) truth归一化
        raw_forecast_mm=None,  # (T, B, 1, H, W) 物理空间预报mm
        raw_truth_mm=None,     # (T, B, 1, H, W) 物理空间真值mm
        clim_truth_mm=None,    # (T, B, 1, H, W) 逐目标日真值气候态
        lats=None,             # (H,) 纬度数组
        forecast_context=None,
        raw_ensemble_mm=None,  # (T, B, 10, H, W) 原始物理集合成员
    ):
        device = video.device
        if self.weekly_allocation_enabled and clim_truth_mm is not None:
            # Direct-mm datasets retain a zero climatology field for API compatibility.
            if torch.count_nonzero(clim_truth_mm).item():
                raise ValueError('Weekly allocation requires a direct-mm target (zero added climatology)')
            clim_truth_mm = None

        # 维度统一：保持与trainer.py传参接口兼容
        if video.ndim == 4:
            video = video.unsqueeze(2)            # (T, B, 1, H, W)
        if cond_video is None:
            cond_video = video
        elif cond_video.ndim == 4:
            cond_video = cond_video.unsqueeze(2)  # (T, B, 1, H, W)

        if baseline_video is not None and baseline_video.ndim == 4:
            baseline_video = baseline_video.unsqueeze(2)
        if target_video is not None and target_video.ndim == 4:
            target_video = target_video.unsqueeze(2)
        if weight_video is not None and weight_video.ndim == 4:
            weight_video = weight_video.unsqueeze(2)
        if raw_forecast_mm is not None and raw_forecast_mm.ndim == 4:
            raw_forecast_mm = raw_forecast_mm.unsqueeze(2)
        if raw_truth_mm is not None and raw_truth_mm.ndim == 4:
            raw_truth_mm = raw_truth_mm.unsqueeze(2)
        if clim_truth_mm is not None and clim_truth_mm.ndim == 4:
            clim_truth_mm = clim_truth_mm.unsqueeze(2)
        if raw_ensemble_mm is not None and raw_ensemble_mm.ndim == 4:
            raw_ensemble_mm = raw_ensemble_mm.unsqueeze(2)

        T, B, C, H, W = video.shape
        if cond_video.shape[:2] != (T, B):
            raise ValueError("Forecast and target lead/batch dimensions must match")

        # 纬度数组预处理：确保长度与当前数据高度一致（padding前），避免 dataset 原始纬度 != 数据纬度
        if lats is not None:
            lats_t = torch.as_tensor(lats, device=device, dtype=torch.float32)
            if lats_t.shape[0] != H:
                lats_interp = F.interpolate(
                    lats_t.view(1, 1, -1, 1), size=(H, 1), mode='bilinear', align_corners=False
                ).view(H)
                lats = lats_interp.detach().cpu().numpy()

        # Padding：对齐UNet 4层下采样（2^4=16的倍数）
        H_pad, W_pad = _compute_pad_size(self.dim_mults, H, W)
        if H != H_pad or W != W_pad:
            video = _pad_tensor(video.reshape(-1, C, H, W), H_pad, W_pad)[0].reshape(T, B, C, H_pad, W_pad)
            C_cond = cond_video.shape[2]
            cond_video = _pad_tensor(cond_video.reshape(-1, C_cond, H, W), H_pad, W_pad)[0].reshape(T, B, C_cond, H_pad, W_pad)
            if baseline_video is not None:
                C_bl = baseline_video.shape[2]
                baseline_video = _pad_tensor(baseline_video.reshape(-1, C_bl, H, W), H_pad, W_pad)[0].reshape(T, B, C_bl, H_pad, W_pad)
            if target_video is not None:
                C_tg = target_video.shape[2]
                target_video = _pad_tensor(target_video.reshape(-1, C_tg, H, W), H_pad, W_pad)[0].reshape(T, B, C_tg, H_pad, W_pad)
            if raw_forecast_mm is not None:
                C_rf = raw_forecast_mm.shape[2]
                raw_forecast_mm = _pad_tensor(raw_forecast_mm.reshape(-1, C_rf, H, W), H_pad, W_pad)[0].reshape(T, B, C_rf, H_pad, W_pad)
            if raw_truth_mm is not None:
                C_rt = raw_truth_mm.shape[2]
                raw_truth_mm = _pad_tensor(raw_truth_mm.reshape(-1, C_rt, H, W), H_pad, W_pad)[0].reshape(T, B, C_rt, H_pad, W_pad)
            if clim_truth_mm is not None:
                C_ct = clim_truth_mm.shape[2]
                clim_truth_mm = _pad_tensor(clim_truth_mm.reshape(-1, C_ct, H, W), H_pad, W_pad)[0].reshape(T, B, C_ct, H_pad, W_pad)
            if raw_ensemble_mm is not None:
                C_re = raw_ensemble_mm.shape[2]
                raw_ensemble_mm = _pad_tensor(
                    raw_ensemble_mm.reshape(-1, C_re, H, W), H_pad, W_pad
                )[0].reshape(T, B, C_re, H_pad, W_pad)
            if land_mask is not None:
                if land_mask.ndim == 2:
                    lm4 = land_mask.unsqueeze(0).unsqueeze(0)
                elif land_mask.ndim == 3:
                    lm4 = land_mask.unsqueeze(1)
                else:
                    lm4 = land_mask
                if lm4.shape[-2:] != (H, W):
                    lm4 = F.interpolate(lm4.float(), size=(H, W), mode='nearest')
                # Artificial reflected borders provide input context, not extra observations.
                dh, dw = H_pad-H, W_pad-W
                lm4_pad = F.pad(lm4, (dw//2, dw-dw//2, dh//2, dh-dh//2), value=0)
                if land_mask.ndim == 2:
                    land_mask = lm4_pad.squeeze()
                elif land_mask.ndim == 3:
                    land_mask = lm4_pad.reshape(land_mask.shape[0], H_pad, W_pad)
                else:
                    land_mask = lm4_pad

            # Padding adds context rows; keep every real latitude unchanged.
            if lats is not None and (H_pad != H):
                lats_t = torch.as_tensor(lats, device=device, dtype=torch.float32)
                if lats_t.numel() != H:
                    raise ValueError('Forecast latitudes do not match the unpadded grid')
                top = (H_pad-H)//2
                bottom = H_pad-H-top
                lats = F.pad(lats_t.view(1, 1, H), (top, bottom),
                             mode='replicate').view(H_pad)

        forecast_context = self._prepare_context(forecast_context, T, B, H, W,
                                                 H_pad, W_pad, device)
        sequence_outputs = self._sequence_outputs(cond_video, (H, W), baseline_video,
                                                  forecast_context,
                                                  raw_ensemble_mm) if self.temporal_enabled else None
        diagnostics = []
        # Loss is averaged over leads; temporal features were computed jointly.
        total_loss = 0.0
        daily_steps = min(SUBSEASONAL_START, T) if self.lead_adaptive_enabled else T
        for i in range(daily_steps):
            self._diagnose_this_day = getattr(self, "gradient_diagnostics", False) and i == daily_steps-1
            res_target_t = video[i]              # (B, 1, H_pad, W_pad)
            ensemble_input_t = cond_video[i]     # (B, 10, H_pad, W_pad)
            land_mask_i = land_mask

            # TP Loss需要的物理空间数据
            raw_fc_mm_t = raw_forecast_mm[i] if raw_forecast_mm is not None else None
            raw_tr_mm_t = raw_truth_mm[i] if raw_truth_mm is not None else None
            baseline_norm_t = baseline_video[i] if baseline_video is not None else None
            clim_truth_mm_t = clim_truth_mm[i] if clim_truth_mm is not None else None

            # 输入通道数对齐（期望10通道）
            exp_ch = self.n_ensemble_channels
            C_in = ensemble_input_t.shape[1]
            if C_in != exp_ch:
                raise ValueError(f"Input channels {C_in} != model channels {exp_ch}")
            ensemble_input_t = self._append_lead_time(ensemble_input_t, i)

            L = self._compute_loss(
                res_target_t,
                land_mask=land_mask_i,
                ensemble_input=ensemble_input_t,
                raw_forecast_mm=raw_fc_mm_t,
                raw_truth_mm=raw_tr_mm_t,
                baseline_norm=baseline_norm_t,
                clim_truth_mm=clim_truth_mm_t,
                lats=lats,
                precomputed_output=(sequence_outputs[0][i],
                                    sequence_outputs[1][i] if sequence_outputs[1] is not None else None)
                                   if sequence_outputs is not None else None,
                event_logits=sequence_outputs[2][i] if sequence_outputs is not None else None,
            )
            diagnostics.append(dict(self._last_loss_dict))
            total_loss = total_loss + L

        if diagnostics:
            self._last_loss_dict = {k: sum(d[k] for d in diagnostics) / daily_steps
                                    for k in diagnostics[0]}
            # Output-gradient diagnostics are intentionally computed only on
            # the final lead to limit overhead; retain them after daily loss
            # aggregation so the trainer can write them to the .out log.
            self._last_loss_dict.update({
                k: value for k, value in diagnostics[-1].items()
                if k.startswith('subseasonal_output_grad_')})
        total_loss = total_loss / daily_steps
        if self.lead_adaptive_enabled:
            total_loss = self.daily_auxiliary_loss_weight * total_loss
        if self.lead_adaptive_enabled:
            if raw_truth_mm is None or baseline_video is None or forecast_context is None:
                raise ValueError('Lead-adaptive training needs truth, baseline and calendar context')
            raw_amounts = self._denormalize_forecast(
                baseline_video + self.decode_residual_prediction(sequence_outputs[0]))
            amounts = raw_amounts.clamp_min(0)
            if clim_truth_mm is not None:
                amounts = amounts + clim_truth_mm
                raw_amounts = raw_amounts + clim_truth_mm
            predicted_windows = window_accumulations(amounts)
            # Forward values exactly match the nonnegative physical product,
            # while the straight-through derivative lets the support loss
            # recover a location whose pre-clamp proposal became negative.
            support_amounts = amounts.detach() + raw_amounts-raw_amounts.detach()
            predicted_support_windows = window_accumulations(support_amounts)
            observed_windows = window_accumulations(raw_truth_mm)
            if self.member_correction_enabled:
                from modules.member_correction import empirical_crps
                member_windows = torch.stack([
                    self.corrected_members_live[start:stop].sum(0)
                    for start, stop in RISK_WINDOWS])
                member_crps = empirical_crps(member_windows, observed_windows)
                member_crps_by_window = torch.stack([
                    masked_mean(member_crps[index], land_mask) / (stop-start)
                    for index, (start, stop) in enumerate(RISK_WINDOWS)])
                crps_weights = member_crps_by_window.new_tensor(RISK_WINDOW_WEIGHTS)
                member_crps_loss = (
                    member_crps_by_window*crps_weights).sum()/crps_weights.sum()
            else:
                member_crps_loss = observed_windows.sum()*0
            window_losses, window_bias_losses, window_biases = [], [], []
            window_local_regret_losses = []
            baseline_windows = (window_accumulations(
                raw_forecast_mm.clamp_min(0)) if raw_forecast_mm is not None else None)
            for window_index, (start, stop) in enumerate(RISK_WINDOWS):
                days = float(stop-start)
                error = F.smooth_l1_loss(
                    predicted_windows[window_index] / days,
                    observed_windows[window_index] / days,
                    reduction='none', beta=0.2)
                window_losses.append(masked_mean(error, land_mask))
                bias_loss, bias_mm = regional_bias_loss(
                    predicted_windows[window_index],
                    observed_windows[window_index], land_mask,
                    self.subseasonal_bias_loss_scale_mm)
                window_bias_losses.append(bias_loss)
                window_biases.append(bias_mm)
                if baseline_windows is not None:
                    baseline_error = (
                        baseline_windows[window_index]
                        - observed_windows[window_index]).abs().detach() / days
                    model_error = (
                        predicted_windows[window_index]
                        - observed_windows[window_index]).abs() / days
                    regret = F.relu(
                        model_error - baseline_error
                        - self.subseasonal_local_regret_margin_mm_day)
                    window_local_regret_losses.append(masked_mean(regret, land_mask))
            amount_weights = predicted_windows.new_tensor(RISK_WINDOW_WEIGHTS)
            amount_normalizer = amount_weights.sum()
            subseasonal_amount_loss = (
                torch.stack(window_losses)*amount_weights).sum()/amount_normalizer
            subseasonal_bias_loss = (
                torch.stack(window_bias_losses)*amount_weights).sum()/amount_normalizer
            subseasonal_local_regret_loss = (
                (torch.stack(window_local_regret_losses)*amount_weights).sum()
                / amount_normalizer if window_local_regret_losses
                else predicted_windows.sum()*0)
            subseasonal_bias_mm = (
                torch.stack(window_biases)*amount_weights).sum()/amount_normalizer

            # The cumulative 0.1-mm event is the exact support metric used by
            # validation.  Applying this objective to D15--46 prevents the
            # amount loss from improving MAE by deleting many weak-rain hits.
            support_mask = spatial_mask(
                predicted_windows[0], land_mask).unsqueeze(0).expand_as(
                    predicted_windows)
            support_probability = torch.sigmoid(
                (predicted_support_windows.float()-0.1)/0.05)
            support_observed = (observed_windows >= 0.1).float()
            support_dims = (2, 3, 4)
            support_hit = (support_mask*support_probability
                           * support_observed).sum(support_dims)
            support_miss = (support_mask*(1-support_probability)
                            * support_observed).sum(support_dims)
            support_false_alarm = (support_mask*support_probability
                                   * (1-support_observed)).sum(support_dims)
            support_csi = ((support_hit+1e-6)
                           / (support_hit+support_miss
                              + support_false_alarm+1e-6))
            support_losses = 1-support_csi.mean(1)
            subseasonal_occurrence_loss = (
                support_losses*amount_weights).sum()/amount_normalizer
            window_support_probability = torch.sigmoid(
                (predicted_support_windows.float()-0.1)/0.05)
            observed_window_support = (observed_windows >= 0.1).float()
            support_area = support_mask.sum(support_dims).clamp_min(1)
            predicted_window_wet_fraction = (
                (window_support_probability*support_mask).sum(support_dims)
                / support_area)
            observed_window_wet_fraction = (
                (observed_window_support*support_mask).sum(support_dims)
                / support_area)
            window_wet_fraction_terms = F.smooth_l1_loss(
                predicted_window_wet_fraction,
                observed_window_wet_fraction,
                reduction='none', beta=0.02)
            subseasonal_wet_fraction_loss = (
                (window_wet_fraction_terms.mean(1)*amount_weights).sum()
                / amount_normalizer)
            # Fit conditional rainfall amount only on locations where the
            # observed accumulation is wet.  Normalize inside each sample so
            # large wet-area cases do not dominate the batch.  The straight-
            # through support field has the same clipped physical forward
            # value as inference while keeping gradients below zero.
            wet_amount_terms = []
            for window_index, (start, stop) in enumerate(RISK_WINDOWS):
                days = float(stop-start)
                wet_valid = (support_mask[window_index]
                             * observed_window_support[window_index])
                wet_count = wet_valid.sum((1, 2, 3))
                amount_error = F.smooth_l1_loss(
                    predicted_support_windows[window_index].float()/days,
                    observed_windows[window_index].float()/days,
                    reduction='none', beta=0.2)
                per_sample_wet_amount = (
                    (amount_error*wet_valid).sum((1, 2, 3))
                    / wet_count.clamp_min(1))
                sample_has_wet = (wet_count > 0).float()
                wet_amount_terms.append(
                    (per_sample_wet_amount*sample_has_wet).sum()
                    / sample_has_wet.sum().clamp_min(1))
            subseasonal_wet_amount_loss = (
                (torch.stack(wet_amount_terms)*amount_weights).sum()
                / amount_normalizer)
            thresholds = select_thresholds(self.risk_thresholds, forecast_context)
            if thresholds.shape[-2:] != observed_windows.shape[-2:]:
                thresholds = _pad_thresholds_to_grid(
                    thresholds, observed_windows.shape[-2:])
            if self.member_correction_enabled or self.direct_event_enabled:
                strong_amount_loss = strong_accumulation_amount_loss(
                    predicted_support_windows, observed_windows,
                    thresholds[:, :, 3:5], land_mask, RISK_WINDOW_WEIGHTS,
                    [stop-start for start, stop in RISK_WINDOWS])
            else:
                strong_amount_loss = predicted_windows.sum()*0
            if self.direct_event_enabled:
                (subseasonal_strong_csi_loss, subseasonal_fss_loss,
                 subseasonal_fss_3, subseasonal_fss_9) = (
                    multiquantile_strong_event_losses(
                        predicted_support_windows, observed_windows,
                        thresholds[:, :, (0, 1, 3, 4)], land_mask))
            else:
                subseasonal_strong_csi_loss = predicted_windows.sum()*0
                subseasonal_fss_loss, subseasonal_fss_3, subseasonal_fss_9 = (
                    accumulation_fss_loss(
                        predicted_support_windows, observed_windows, land_mask,
                        strong_thresholds=(thresholds[:, :,
                                            RISK_QUANTILES.index(.90):RISK_QUANTILES.index(.90)+1]
                                           if self.member_correction_enabled else None)))
            if self.subseasonal_tp_loss_weight > 0:
                # Formula index j denotes lead day. The project forecasts D1--46,
                # so evaluate its available D15--46 portion at 1 mm/day.
                tp_lead_weights = [weight/(stop-start)
                                   for (start, stop), weight in zip(
                                       RISK_WINDOWS, RISK_WINDOW_WEIGHTS)
                                   for _ in range(start, min(stop, T))]
                subseasonal_tp_loss, subseasonal_tp_score = lead_weighted_tp_loss(
                    support_amounts[SUBSEASONAL_START:],
                    raw_truth_mm[SUBSEASONAL_START:], land_mask,
                    lead_weights=tp_lead_weights)
            else:
                subseasonal_tp_loss = predicted_windows.sum()*0
                subseasonal_tp_score = subseasonal_tp_loss.detach()
            labels = (observed_windows.expand(
                -1, -1, len(RISK_QUANTILES), -1, -1) >= thresholds).float()
            risk_logits = self.simple_unet.window_risk_logits_live
            risk_error = (risk_logits.float().sigmoid() - labels).square()
            risk_log_error = F.binary_cross_entropy_with_logits(
                risk_logits.float(), labels, reduction='none')
            risk_valid = (thresholds > 0.1).float()
            if land_mask is not None:
                lm = land_mask.float()
                if lm.ndim == 2: lm = lm[None, None, None]
                elif lm.ndim == 3: lm = lm[None, :, None]
                elif lm.ndim == 4: lm = lm[None]
                risk_valid = risk_valid * lm.expand_as(risk_valid)
            multiclass_log_loss = risk_logits.sum()*0
            conditional_amount_observation = risk_logits.sum()*0
            if self.ordinal_distribution_enabled:
                category_probability = self.simple_unet.window_category_probabilities_live.float()
                category_target = category_labels(observed_windows[:, :, 0], thresholds)
                category_valid = risk_valid[:, :, 0]
                selected_probability = category_probability.gather(
                    2, category_target.unsqueeze(2)).squeeze(2).clamp_min(1e-6)
                multiclass_log_loss = masked_mean(
                    -selected_probability.log(), category_valid)
                # Keep the singleton precipitation-channel axis.  masked_mean
                # expects accumulated-amount losses as (batch,channel,H,W),
                # matching the existing amount objective and (batch,H,W) mask.
                distribution_expectation = (
                    self.simple_unet.window_distribution_expectation_live.float())
                observation_terms = []
                for window_index, (start, stop) in enumerate(RISK_WINDOWS):
                    days = float(stop-start)
                    observation_terms.append(masked_mean(
                        F.smooth_l1_loss(
                            distribution_expectation[window_index]/days,
                            observed_windows[window_index]/days,
                            reduction='none', beta=.2), land_mask))
                conditional_amount_observation = (
                    torch.stack(observation_terms)*amount_weights).sum()/amount_normalizer
            probability_losses, rps_losses, log_losses, rank_losses = [], [], [], []
            quantile_weights = risk_logits.new_tensor(
                config.risk_quantile_loss_weights)
            if quantile_weights.numel() != len(RISK_QUANTILES):
                raise ValueError('Risk quantile loss weights must match thresholds')
            quantile_weights = quantile_weights / quantile_weights.sum()
            for window_index in range(len(RISK_WINDOWS)):
                per_quantile_mass = risk_valid[window_index].sum((0, 2, 3)).clamp_min(1)
                per_quantile_brier = ((risk_error[window_index]
                                       * risk_valid[window_index]).sum((0, 2, 3))
                                      / per_quantile_mass)
                per_quantile_log = ((risk_log_error[window_index]
                                     * risk_valid[window_index]).sum((0, 2, 3))
                                    / per_quantile_mass)
                rps_losses.append(per_quantile_brier.mean())
                probability_losses.append((per_quantile_brier*quantile_weights).sum())
                log_losses.append((per_quantile_log*quantile_weights).sum())
                # Rank like thresholds against thresholds.  Flattening the
                # Quantile axis must remain aligned with the configured risk thresholds.
                rank_losses.append(sum(
                    quantile_weights[q_index] * masked_pairwise_rank_loss(
                        risk_logits[window_index, :, q_index],
                        labels[window_index, :, q_index],
                        risk_valid[window_index, :, q_index])
                    for q_index, weight in enumerate(config.risk_quantile_loss_weights)
                    if weight > 0))
            probability_weights = risk_logits.new_tensor(RISK_WINDOW_WEIGHTS)
            normalize = probability_weights.sum()
            subseasonal_rps = (torch.stack(rps_losses)
                               * probability_weights).sum()/normalize
            subseasonal_focused_brier = (torch.stack(probability_losses)
                               * probability_weights).sum()/normalize
            subseasonal_log = (torch.stack(log_losses)
                               * probability_weights).sum()/normalize
            subseasonal_rank = (torch.stack(rank_losses)
                                * probability_weights).sum()/normalize
            calibrated_probability = risk_logits.float().sigmoid()
            ensemble_probability = (
                self.simple_unet.window_ensemble_probabilities_live.float())
            # Match validation exactly: pool windows, initializations and land
            # grid cells, retaining one spread value per threshold.
            spread_dims = (0, 1, 3, 4)
            spread_mass = risk_valid.sum(spread_dims).clamp_min(1)
            calibrated_mean = ((calibrated_probability*risk_valid)
                               .sum(spread_dims)/spread_mass)
            ensemble_mean = ((ensemble_probability*risk_valid)
                             .sum(spread_dims)/spread_mass)
            calibrated_std = torch.sqrt(
                (((calibrated_probability-calibrated_mean[None, None, :, None, None])
                  .square()*risk_valid).sum(spread_dims)/spread_mass).clamp_min(1e-8))
            ensemble_std = torch.sqrt(
                (((ensemble_probability-ensemble_mean[None, None, :, None, None])
                  .square()*risk_valid).sum(spread_dims)/spread_mass).clamp_min(1e-8))
            spread_shortfall = F.relu(
                self.risk_minimum_spread_ratio*ensemble_std-calibrated_std)
            usable_spread = (ensemble_std > 1e-4).float()
            climate_probability = calibrated_probability.new_tensor(
                CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES).view(1, 1, -1, 1, 1)
            calibrated_brier = ((risk_error*risk_valid).sum(spread_dims)
                                / spread_mass)
            climate_brier = ((((climate_probability-labels).square())
                              * risk_valid).sum(spread_dims)/spread_mass)
            # Compute P80 BSS separately for each lead window, pooling only
            # initializations and valid land cells within that window.
            risk_bss_loss = risk_logits.new_zeros(())
            p80_diagnostics = {}
            if self.risk_bss_loss_weight > 0:
                p80_index = RISK_QUANTILES.index(.80)
                p80_valid = risk_valid[:, :, p80_index]
                p80_labels = labels[:, :, p80_index]
                p80_mass = p80_valid.sum((1, 2, 3))
                p80_forecast = ((risk_error[:, :, p80_index]*p80_valid).sum((1, 2, 3))
                                / p80_mass.clamp_min(1))
                climate_p80 = CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES[p80_index]
                reference = (((climate_p80-p80_labels).square()*p80_valid).sum((1, 2, 3))
                             / p80_mass.clamp_min(1)).detach()
                usable = (p80_mass > 0) & (reference > 0)
                bss = torch.where(usable, 1 - p80_forecast/reference.clamp_min(1e-8), 0.)
                penalties = F.relu(-bss.clamp_min(-1))
                weights = probability_weights * usable.float()
                risk_bss_loss = (penalties*weights).sum() / weights.sum().clamp_min(1)
                for index, (start, stop) in enumerate(RISK_WINDOWS):
                    suffix = f'{start+1}_{stop}'
                    p80_diagnostics[f'risk_bss_p80_{suffix}'] = float(bss[index].detach())
                    p80_diagnostics[f'risk_bss_p80_penalty_{suffix}'] = float(penalties[index].detach())
                    p80_diagnostics[f'risk_bss_p80_valid_{suffix}'] = bool(usable[index].detach())
            # Do not buy sharpness with negative BSS. The detached gate is
            # exactly zero unless calibration beats climatology.
            spread_skill_gate = torch.tanh(
                F.relu(climate_brier-calibrated_brier)
                / self.risk_spread_skill_temperature).detach()
            spread_weight = usable_spread*spread_skill_gate
            risk_spread_loss = (
                (spread_shortfall/ensemble_std.clamp_min(1e-4)).square()
                * spread_weight).sum()/spread_weight.sum().clamp_min(1)
            risk_calibration_window_shrinkage = risk_logits.sum()*0
            if (self.risk_window_specific_calibration
                    and self.risk_calibration_window_shrinkage_weight > 0):
                deltas = (
                    self.simple_unet.risk_calibration_gate_window_delta.square().mean()
                    + self.simple_unet.risk_calibration_shift_window_delta.square().mean()
                    + self.simple_unet.risk_calibration_gap_window_delta.square().mean()) / 3
                risk_calibration_window_shrinkage = deltas
            subseasonal_probability_loss = (
                subseasonal_focused_brier
                + self.risk_log_loss_weight*subseasonal_log
                + self.risk_bss_loss_weight*risk_bss_loss
                + self.risk_rank_loss_weight*subseasonal_rank
                + self.risk_spread_loss_weight*risk_spread_loss
                + self.risk_calibration_window_shrinkage_weight
                * risk_calibration_window_shrinkage
                + self.risk_multiclass_log_loss_weight*multiclass_log_loss
                + self.conditional_amount_observation_weight
                * conditional_amount_observation)
            adaptive_loss = (
                self.subseasonal_amount_loss_weight * subseasonal_amount_loss
                + self.member_crps_loss_weight * member_crps_loss
                + self.subseasonal_bias_loss_weight * subseasonal_bias_loss
                + self.subseasonal_local_regret_weight
                * subseasonal_local_regret_loss
                + self.subseasonal_occurrence_loss_weight
                * subseasonal_occurrence_loss
                + self.subseasonal_wet_fraction_loss_weight
                * subseasonal_wet_fraction_loss
                + self.subseasonal_wet_amount_loss_weight
                * subseasonal_wet_amount_loss
                + self.subseasonal_strong_amount_loss_weight
                * strong_amount_loss
                + self.subseasonal_fss_loss_weight*subseasonal_fss_loss
                + self.subseasonal_strong_csi_loss_weight
                * subseasonal_strong_csi_loss
                + self.subseasonal_tp_loss_weight*subseasonal_tp_loss
                + self.subseasonal_probability_loss_weight
                * subseasonal_probability_loss)
            if (getattr(self, "_diagnose_this_day", False)
                    and torch.is_grad_enabled()):
                diagnostic_terms = {
                    'amount': self.subseasonal_amount_loss_weight
                              * subseasonal_amount_loss,
                    'wet_amount': self.subseasonal_wet_amount_loss_weight
                                 * subseasonal_wet_amount_loss,
                    'strong_amount': self.subseasonal_strong_amount_loss_weight
                                     * strong_amount_loss,
                    'occurrence': self.subseasonal_occurrence_loss_weight
                                  * subseasonal_occurrence_loss,
                    'wet_fraction': self.subseasonal_wet_fraction_loss_weight
                                    * subseasonal_wet_fraction_loss,
                    'fss': self.subseasonal_fss_loss_weight
                           * subseasonal_fss_loss,
                    'strong_csi': self.subseasonal_strong_csi_loss_weight
                                  * subseasonal_strong_csi_loss,
                    'tp': self.subseasonal_tp_loss_weight*subseasonal_tp_loss,
                    'probability': self.subseasonal_probability_loss_weight
                                   * subseasonal_probability_loss,
                    'member_crps': self.member_crps_loss_weight*member_crps_loss,
                }
                gradient_norms = {}
                gradient_vectors = {}
                for name, term in diagnostic_terms.items():
                    if term.requires_grad:
                        gradient = torch.autograd.grad(
                            term, raw_amounts,
                            retain_graph=True, allow_unused=True)[0]
                        if gradient is not None:
                            gradient = gradient.detach().float()
                            gradient_vectors[name] = gradient
                            gradient_norms[name] = float(gradient.norm())
                for left, right in (("amount", "occurrence"),
                                    ("amount", "fss"),
                                    ("occurrence", "fss"),
                                    ("tp", "probability"),
                                    ("tp", "amount")):
                    if left in gradient_vectors and right in gradient_vectors:
                        a, b = gradient_vectors[left], gradient_vectors[right]
                        cosine = (a*b).sum() / (
                            a.norm()*b.norm()).clamp_min(1e-12)
                        gradient_norms[f'{left}_{right}_cosine'] = float(cosine)
                self._last_loss_dict.update({
                    f'subseasonal_output_grad_{name}': value
                    for name, value in gradient_norms.items()})
            # The existing ordered daily head now has a clear secondary role:
            # distinguish wet/light/moderate-heavy events within D15--46.  It
            # supplements, but cannot replace, the accumulated-window target.
            intensity_logits = sequence_outputs[2][SUBSEASONAL_START:].float()
            intensity_thresholds = intensity_logits.new_tensor(
                (0.1, 1.0, 5.0)).view(1, 1, 3, 1, 1)
            intensity_labels = (
                raw_truth_mm[SUBSEASONAL_START:] >= intensity_thresholds).float()
            intensity_mask = torch.ones_like(intensity_labels)
            if land_mask is not None:
                lm = land_mask.float()
                if lm.ndim == 2: lm = lm[None, None, None]
                elif lm.ndim == 3: lm = lm[None, :, None]
                elif lm.ndim == 4: lm = lm[None]
                intensity_mask = lm.expand_as(intensity_labels)
            positives = (intensity_labels*intensity_mask).sum(
                (0, 1, 3, 4), keepdim=True)
            negatives = ((1-intensity_labels)*intensity_mask).sum(
                (0, 1, 3, 4), keepdim=True)
            positive_weight = torch.sqrt(
                negatives/positives.clamp_min(1)).clamp(1.0, 8.0)
            intensity_bce = -(
                positive_weight*intensity_labels*F.logsigmoid(intensity_logits)
                + (1-intensity_labels)*F.logsigmoid(-intensity_logits))
            subseasonal_intensity_loss = (
                intensity_bce*intensity_mask).sum()/intensity_mask.sum().clamp_min(1)
            adaptive_loss = (adaptive_loss
                             + self.subseasonal_intensity_loss_weight
                             * subseasonal_intensity_loss)
            if self.daily_heavy_event_loss_weight > 0:
                late_amounts = support_amounts[SUBSEASONAL_START:]
                daily_heavy = daily_heavy_event_loss(
                    late_amounts, raw_truth_mm[SUBSEASONAL_START:],
                    spatial_mask(late_amounts[0], land_mask).unsqueeze(0))
                weighted_daily_heavy = self.daily_heavy_event_loss_weight * daily_heavy
                adaptive_loss = adaptive_loss + weighted_daily_heavy
                self._last_loss_dict['weighted_daily_heavy_event_loss'] = float(
                    weighted_daily_heavy.detach())
            if self.rain_redistributor is not None:
                routed = self.redistributed_amounts_live
                self.redistributed_amounts_live = None
                region = spatial_mask(routed[0], land_mask)
                event_loss = daily_heavy_event_loss(
                    routed[SUBSEASONAL_START:], raw_truth_mm[SUBSEASONAL_START:],
                    region.unsqueeze(0))
                # Guard the legacy amount scores at individual cells as well
                # as conserving the total across each tile and window.
                weekly_regret = torch.stack([
                    masked_mean(((routed[start:stop]-raw_truth_mm[start:stop]).mean(0).abs()
                                 - (amounts.detach()[start:stop]-raw_truth_mm[start:stop]).mean(0).abs())
                                .clamp_min(0), land_mask)
                    for start, stop in RISK_WINDOWS]).mean()
                adaptive_loss = adaptive_loss + .10*event_loss + .03*weekly_regret
                self._last_loss_dict.update(redistribution_event_loss=float(event_loss.detach()),
                                            redistribution_weekly_regret=float(weekly_regret.detach()))
            total_loss = total_loss + adaptive_loss
            self._last_loss_dict.update({
                'member_crps_loss': float(member_crps_loss.detach()),
                'daily_auxiliary_weight': self.daily_auxiliary_loss_weight,
                'subseasonal_amount_loss': float(subseasonal_amount_loss.detach()),
                'subseasonal_bias_loss': float(subseasonal_bias_loss.detach()),
                'subseasonal_bias_mm': float(subseasonal_bias_mm.detach()),
                'subseasonal_local_regret_loss': float(
                    subseasonal_local_regret_loss.detach()),
                'weighted_subseasonal_local_regret_loss': float(
                    (self.subseasonal_local_regret_weight
                     * subseasonal_local_regret_loss).detach()),
                'subseasonal_occurrence_loss': float(
                    subseasonal_occurrence_loss.detach()),
                'subseasonal_wet_fraction_loss': float(
                    subseasonal_wet_fraction_loss.detach()),
                'weighted_subseasonal_wet_fraction_loss': float(
                    (self.subseasonal_wet_fraction_loss_weight
                     * subseasonal_wet_fraction_loss).detach()),
                'subseasonal_wet_amount_loss': float(
                    subseasonal_wet_amount_loss.detach()),
                'weighted_subseasonal_wet_amount_loss': float(
                    (self.subseasonal_wet_amount_loss_weight
                     * subseasonal_wet_amount_loss).detach()),
                'subseasonal_strong_amount_loss': float(strong_amount_loss.detach()),
                'weighted_subseasonal_strong_amount_loss': float(
                    (self.subseasonal_strong_amount_loss_weight
                     * strong_amount_loss).detach()),
                'subseasonal_fss_loss': float(subseasonal_fss_loss.detach()),
                'subseasonal_strong_csi_loss': float(
                    subseasonal_strong_csi_loss.detach()),
                'weighted_subseasonal_strong_csi_loss': float(
                    (self.subseasonal_strong_csi_loss_weight
                     * subseasonal_strong_csi_loss).detach()),
                'subseasonal_tp_loss': float(subseasonal_tp_loss.detach()),
                'weighted_subseasonal_tp_loss': float(
                    (self.subseasonal_tp_loss_weight*subseasonal_tp_loss).detach()),
                'subseasonal_tp_score': float(subseasonal_tp_score),
                'weighted_subseasonal_fss_loss': float(
                    (self.subseasonal_fss_loss_weight
                     * subseasonal_fss_loss).detach()),
                'subseasonal_fss_3': float(subseasonal_fss_3.detach()),
                'subseasonal_fss_9': float(subseasonal_fss_9.detach()),
                'weighted_subseasonal_occurrence_loss': float(
                    (self.subseasonal_occurrence_loss_weight
                     * subseasonal_occurrence_loss).detach()),
                'subseasonal_soft_csi_0.1': float(
                    (1-subseasonal_occurrence_loss).detach()),
                'subseasonal_rps': float(subseasonal_rps.detach()),
                'subseasonal_focused_brier': float(
                    subseasonal_focused_brier.detach()),
                'subseasonal_log_loss': float(subseasonal_log.detach()),
                **p80_diagnostics,
                'risk_bss_loss': float(risk_bss_loss.detach()),
                'risk_bss_loss_weight': self.risk_bss_loss_weight,
                'subseasonal_rank_loss': float(subseasonal_rank.detach()),
                'risk_multiclass_log_loss': float(multiclass_log_loss.detach()),
                'conditional_amount_observation_loss': float(
                    conditional_amount_observation.detach()),
                'risk_spread_loss': float(risk_spread_loss.detach()),
                'risk_spread_skill_gate_mean': float(
                    spread_skill_gate.mean().detach()),
                'risk_calibration_window_shrinkage_loss': float(
                    risk_calibration_window_shrinkage.detach()),
                'risk_rank_residual_abs_mean': float(
                    (self.simple_unet.window_probability_rank_residual_live
                     .abs().mean().detach())
                    if self.simple_unet.window_probability_rank_residual_live
                    is not None else 0.0),
                'risk_rank_residual_abs_max': float(
                    (self.simple_unet.window_probability_rank_residual_live
                     .abs().max().detach())
                    if self.simple_unet.window_probability_rank_residual_live
                    is not None else 0.0),
                'risk_spread_ratio_mean': float(
                    (((calibrated_std/ensemble_std.clamp_min(1e-4))
                      .clamp_max(10)*usable_spread).sum()
                     / usable_spread.sum().clamp_min(1)).detach()),
                'subseasonal_probability_objective': float(
                    subseasonal_probability_loss.detach()),
                'subseasonal_intensity_loss': float(
                    subseasonal_intensity_loss.detach()),
                'weighted_subseasonal_loss': float(adaptive_loss.detach()),
                'risk_probability_p67_mean': float(risk_logits[:, :, 0].detach().sigmoid().mean()),
                'risk_probability_p80_mean': float(risk_logits[:, :, 1].detach().sigmoid().mean()),
                'risk_probability_p85_mean': float(risk_logits[:, :, 2].detach().sigmoid().mean()),
                'risk_probability_p90_mean': float(risk_logits[:, :, 3].detach().sigmoid().mean()),
                'risk_probability_p95_mean': float(risk_logits[:, :, 4].detach().sigmoid().mean()),
                'risk_ensemble_gate_mean': float(
                    self.simple_unet.window_ensemble_gates_live.detach().mean()),
                'risk_spread_projection_weight_mean': float(
                    self.simple_unet.window_spread_projection_weight_live
                    .detach().mean()),
                'risk_probability_spatial_std': float(
                    risk_logits.detach().sigmoid().std((-2, -1)).mean()),
                'total_loss': float(total_loss.detach()),
            })
            for index, (start, stop) in enumerate(RISK_WINDOWS):
                name = f'd{start+1}_{stop}'
                self._last_loss_dict[f'subseasonal_wet_fraction_pred_{name}'] = float(
                    predicted_window_wet_fraction[index].detach().mean())
                self._last_loss_dict[f'subseasonal_wet_fraction_obs_{name}'] = float(
                    observed_window_wet_fraction[index].detach().mean())
            if self.simple_unet.window_spatial_residual_scales_live is not None:
                self._last_loss_dict['risk_spatial_residual_scale_mean'] = float(
                    self.simple_unet.window_spatial_residual_scales_live
                    .detach().mean())
            if self.statistical_probability_calibration_enabled:
                self._last_loss_dict.update({
                    'risk_statistical_raw_blend': float(
                        self.simple_unet.risk_statistical_raw_blend.detach()),
                    'risk_statistical_calibration_fitted': bool(
                        self.simple_unet.risk_statistical_calibration_fitted.item()),
                })
            if (self.risk_rank_preserving_calibration
                    or self.dynamical_distribution_enabled):
                if self.dynamical_distribution_enabled and hasattr(
                        self.simple_unet, 'risk_calibration_slope_logit'):
                    learned_calibration_gate = torch.sigmoid(
                        self.simple_unet.risk_calibration_slope_logit.detach())
                    calibration_gate = (
                        self.risk_minimum_gate
                        + (self.simple_unet.risk_calibration_max_slope
                           - self.risk_minimum_gate)*learned_calibration_gate)
                else:
                    calibration_gate_logit = (
                        self.simple_unet.risk_calibration_gate_logit.detach())
                    calibration_shift_value = (
                        self.simple_unet.risk_calibration_shift.detach())
                    if self.risk_window_specific_calibration:
                        calibration_gate_logit = (
                            calibration_gate_logit
                            + self.simple_unet.risk_calibration_gate_window_delta.detach())
                        calibration_shift_value = (
                            calibration_shift_value
                            + self.simple_unet.risk_calibration_shift_window_delta.detach())
                    learned_calibration_gate = torch.sigmoid(
                        calibration_gate_logit)
                    calibration_gate = (self.risk_minimum_gate
                                        + (1-self.risk_minimum_gate)
                                        * learned_calibration_gate)
                calibration_shift = 1.5 * torch.tanh(
                    self.simple_unet.risk_calibration_shift.detach())
                if self.risk_window_specific_calibration:
                    calibration_shift = 1.5 * torch.tanh(
                        calibration_shift_value)
                self._last_loss_dict.update({
                    'risk_calibration_gate': float(calibration_gate.mean()),
                    'risk_calibration_learned_fraction': float(
                        learned_calibration_gate.mean()),
                    'risk_calibration_shift': float(calibration_shift.mean()),
                })
                if self.risk_window_specific_calibration:
                    window_names = tuple(f'd{start+1}_{stop}'
                                         for start, stop in RISK_WINDOWS)
                    for index, window_name in enumerate(window_names):
                        self._last_loss_dict[
                            f'risk_calibration_gate_{window_name}'] = float(
                                calibration_gate[index])
                        self._last_loss_dict[
                            f'risk_calibration_shift_{window_name}'] = float(
                                calibration_shift[index])
                if calibration_gate.numel() > 1:
                    self._last_loss_dict.update({
                        'risk_calibration_gate_min': float(
                            calibration_gate.min()),
                        'risk_calibration_gate_max': float(
                            calibration_gate.max()),
                        'risk_calibration_shift_abs_mean': float(
                            calibration_shift.abs().mean()),
                    })
                if hasattr(self.simple_unet, 'risk_calibration_gap_logits'):
                    gap_logits = self.simple_unet.risk_calibration_gap_logits.detach()
                    if self.risk_window_specific_calibration:
                        gap_logits = (gap_logits
                                      + self.simple_unet.risk_calibration_gap_window_delta.detach())
                    calibration_gaps = 0.75 * torch.sigmoid(gap_logits)
                    self._last_loss_dict['risk_calibration_gap_mean'] = float(
                        calibration_gaps.mean())
        if self.dual_decoder and self.decomposition_loss_weight > 0:
            local_component, circulation_component, _ = self.simple_unet.decoder_components_live
            target_sequence = video.permute(1, 2, 0, 3, 4)
            low_target = F.avg_pool3d(
                F.pad(target_sequence, (3, 3, 3, 3, 3, 3), mode="replicate"),
                kernel_size=(7, 7, 7), stride=1)
            low_target = low_target.permute(2, 0, 1, 3, 4)
            if land_mask is None:
                component_mask = torch.ones_like(video)
            else:
                component_mask = land_mask.float()
                if component_mask.ndim == 2:
                    component_mask = component_mask[None, None, None]
                elif component_mask.ndim == 3:
                    component_mask = component_mask[None, :, None]
                elif component_mask.ndim == 4:
                    component_mask = component_mask[None]
                component_mask = component_mask.expand_as(video)
            mass = component_mask.sum((-2, -1), keepdim=True).clamp_min(1)
            target_mean = (video * component_mask).sum((-2, -1), keepdim=True) / mass
            low_mean = (low_target * component_mask).sum((-2, -1), keepdim=True) / mass
            low_target = low_target - low_mean
            high_target = video - target_mean - low_target
            denom = component_mask.sum().clamp_min(1)
            local_loss = ((local_component - high_target).square() * component_mask).sum() / denom
            circulation_loss = ((circulation_component - low_target).square() * component_mask).sum() / denom
            decomposition_loss = local_loss + circulation_loss
            total_loss = total_loss + self.decomposition_loss_weight * decomposition_loss
            self._last_loss_dict["local_component_loss"] = float(local_loss.detach())
            self._last_loss_dict["circulation_component_loss"] = float(circulation_loss.detach())
            self._last_loss_dict["weighted_decomposition_loss"] = float(
                (self.decomposition_loss_weight * decomposition_loss).detach())
            self._last_loss_dict["total_loss"] = float(total_loss.detach())
        if self.dual_decoder and self.confidence_gate_enabled and self.confidence_loss_weight > 0:
            proposed = self.simple_unet.confidence_proposal_live
            confidence_logits = self.simple_unet.confidence_logits_live
            baseline_error = video.square().mean(dim=2, keepdim=True)
            proposal_error = (proposed.detach() - video).square().mean(dim=2, keepdim=True)
            # A smooth oracle target avoids collapse when the zero-initialized
            # proposal initially ties the ensemble baseline.
            confidence_target = torch.sigmoid(
                (baseline_error - proposal_error - self.confidence_oracle_margin)
                / self.confidence_oracle_temperature)
            confidence_map = F.binary_cross_entropy_with_logits(
                confidence_logits.float(), confidence_target.float(), reduction="none")
            if land_mask is None:
                confidence_mask = torch.ones_like(confidence_map)
            else:
                confidence_mask = land_mask.float()
                if confidence_mask.ndim == 2:
                    confidence_mask = confidence_mask[None, None, None]
                elif confidence_mask.ndim == 3:
                    confidence_mask = confidence_mask[None, :, None]
                elif confidence_mask.ndim == 4:
                    confidence_mask = confidence_mask[None]
                confidence_mask = confidence_mask.expand_as(confidence_map)
            confidence_loss = (confidence_map * confidence_mask).sum() / confidence_mask.sum().clamp_min(1)
            total_loss = total_loss + self.confidence_loss_weight * confidence_loss
            self._last_loss_dict["confidence_loss"] = float(confidence_loss.detach())
            self._last_loss_dict["weighted_confidence_loss"] = float(
                (self.confidence_loss_weight * confidence_loss).detach())
            self._last_loss_dict["confidence_mean"] = float(
                self.simple_unet.confidence_gate_live.detach().mean())
            self._last_loss_dict["confidence_oracle_mean"] = float(confidence_target.detach().mean())
            self._last_loss_dict["occurrence_gate_mean"] = float(
                self.simple_unet.occurrence_gate_live.detach().mean())
            self._last_loss_dict["total_loss"] = float(total_loss.detach())
        if (self.temporal_enabled and self.baseline_regret_loss_weight > 0
                and sequence_outputs is not None):
            final_error = (sequence_outputs[0] - video).square().mean(dim=2, keepdim=True)
            baseline_error = video.square().mean(dim=2, keepdim=True)
            excess_error = final_error - baseline_error + self.baseline_regret_margin
            regret_map = F.softplus(
                excess_error / self.baseline_regret_temperature) * self.baseline_regret_temperature
            if land_mask is None:
                regret_mask = torch.ones_like(regret_map)
            else:
                regret_mask = land_mask.float()
                if regret_mask.ndim == 2:
                    regret_mask = regret_mask[None, None, None]
                elif regret_mask.ndim == 3:
                    regret_mask = regret_mask[None, :, None]
                elif regret_mask.ndim == 4:
                    regret_mask = regret_mask[None]
                regret_mask = regret_mask.expand_as(regret_map)
            regret_loss = (regret_map * regret_mask).sum() / regret_mask.sum().clamp_min(1)
            violation = (((excess_error.detach() > 0).float() * regret_mask).sum()
                         / regret_mask.sum().clamp_min(1))
            total_loss = total_loss + self.baseline_regret_loss_weight * regret_loss
            self._last_loss_dict["baseline_regret_loss"] = float(regret_loss.detach())
            self._last_loss_dict["weighted_baseline_regret_loss"] = float(
                (self.baseline_regret_loss_weight * regret_loss).detach())
            self._last_loss_dict["baseline_regret_violation_fraction"] = float(violation)
            self._last_loss_dict["total_loss"] = float(total_loss.detach())
        if self.weekly_enabled or self.weekly_objective_enabled:
            if baseline_video is None or raw_truth_mm is None:
                raise ValueError("Weekly loss requires physical truth and ensemble baseline")
            amounts = self._denormalize_forecast(
                (baseline_video + self.decode_residual_prediction(sequence_outputs[0])).float())
            if clim_truth_mm is not None:
                amounts = amounts + clim_truth_mm
            weekly_loss = weekly_mean_loss(amounts.clamp_min(0), raw_truth_mm, land_mask,
                                           self.weekly_loss_scale_mm)
            total_loss = total_loss + self.weekly_loss_weight * weekly_loss
            self._last_loss_dict["weekly_mean_loss"] = float(weekly_loss.detach())
            self._last_loss_dict["weighted_weekly_loss"] = float((self.weekly_loss_weight * weekly_loss).detach())
            if max(self.weekly_csi5_loss_weight, self.weekly_fss_loss_weight,
                   self.weekly_tail_loss_weight) > 0:
                csi5_loss, fss_loss, tail_loss, weekly_csi5, weekly_fss = weekly_structure_losses(
                    amounts.clamp_min(0), raw_truth_mm, land_mask)
                structure_loss = (self.weekly_csi5_loss_weight*csi5_loss
                                  + self.weekly_fss_loss_weight*fss_loss
                                  + self.weekly_tail_loss_weight*tail_loss)
                total_loss = total_loss + structure_loss
                self._last_loss_dict.update({
                    'weekly_csi5_loss': float(csi5_loss.detach()),
                    'weekly_fss_loss': float(fss_loss.detach()),
                    'weekly_tail_loss': float(tail_loss.detach()),
                    'weekly_soft_csi5': float(weekly_csi5.detach()),
                    'weekly_soft_fss': float(weekly_fss.detach()),
                    'weighted_weekly_structure_loss': float(structure_loss.detach()),
                })
            self._last_loss_dict["total_loss"] = float(total_loss.detach())
        if self.weekly_allocation_enabled and self.allocation_stability_loss_weight > 0:
            log_weight = self.simple_unet.daily_log_weight_live
            # Penalize large temporal redistribution, not the useful weekly
            # amount correction. This directly targets the observed smoothing.
            stability_loss = log_weight.float().square().mean()
            total_loss = total_loss + self.allocation_stability_loss_weight * stability_loss
            self._last_loss_dict['allocation_stability_loss'] = float(stability_loss.detach())
            self._last_loss_dict['weighted_allocation_stability_loss'] = float(
                (self.allocation_stability_loss_weight * stability_loss).detach())
            self._last_loss_dict['total_loss'] = float(total_loss.detach())
        if self.weekly_allocation_enabled:
            for key in ('event_log_weight_abs', 'event_log_weight_saturation_fraction',
                        'event_birth_score_mean_mm', 'event_birth_active_fraction',
                        'event_occurrence_probability_mean', 'event_heavy_probability_mean',
                        'lead_correction_strength_mean', 'lead_correction_strength_d1',
                        'lead_correction_strength_d46'):
                value = self.simple_unet.last_decoder_components.get(key)
                if value is not None:
                    self._last_loss_dict[key] = float(value.detach())
        return total_loss

    # ==================================================================
    # 推理入口
    # ==================================================================
    def _prepare_context(self, context, t, b, h, w, hp, wp, device):
        if not self.weekly_conditioning_enabled:
            return None
        if context is None or context.shape != (t, b, 13, h, w):
            raise ValueError('Missing or misaligned forecast_context (lead,batch,13,lat,lon)')
        context = context.to(device=device, dtype=torch.float32)
        if not torch.isfinite(context).all():
            raise ValueError('Nonfinite forecast conditions')
        if (h, w) != (hp, wp):
            context = _pad_tensor(context.reshape(t*b, 13, h, w), hp, wp)[0].reshape(t, b, 13, hp, wp)
        return context

    @torch.no_grad()
    def sample(self, forecast_frames, num_of_frames=3, baseline_norm=None,
               forecast_context=None, raw_ensemble_mm=None):
        """
        Args:
            forecast_frames: (T, B, 10, H_orig, W_orig)  归一化forecast
            num_of_frames: 需要推理的lead time天数
        Returns:
            residuals: (num_of_frames, B, 1, H_orig, W_orig)  归一化空间的残差预测
        """
        device = next(self.simple_unet.parameters()).device

        if forecast_frames.ndim == 4:
            forecast_frames = forecast_frames.unsqueeze(2)

        T, B, C, H_orig, W_orig = forecast_frames.shape

        H_pad, W_pad = _compute_pad_size(self.dim_mults, H_orig, W_orig)
        need_pad = (H_orig != H_pad) or (W_orig != W_pad)
        forecast_context = self._prepare_context(forecast_context, T, B, H_orig, W_orig,
                                                 H_pad, W_pad, device)
        if baseline_norm is not None:
            baseline_norm = baseline_norm.to(device)
            if baseline_norm.shape != (T, B, 1, H_orig, W_orig):
                raise ValueError('Inference baseline shape mismatch')
            if need_pad:
                baseline_norm = _pad_tensor(baseline_norm.reshape(-1, 1, H_orig, W_orig),
                                            H_pad, W_pad)[0].reshape(T, B, 1, H_pad, W_pad)
        if raw_ensemble_mm is not None:
            raw_ensemble_mm = raw_ensemble_mm.to(device)
            if raw_ensemble_mm.shape != (T, B, self.n_tp_members, H_orig, W_orig):
                raise ValueError('Inference physical ensemble shape mismatch')
            if need_pad:
                raw_ensemble_mm = _pad_tensor(
                    raw_ensemble_mm.reshape(-1, self.n_tp_members, H_orig, W_orig),
                    H_pad, W_pad)[0].reshape(
                        T, B, self.n_tp_members, H_pad, W_pad)
        if need_pad:
            forecast_frames = _pad_tensor(
                forecast_frames.reshape(-1, C, H_orig, W_orig), H_pad, W_pad
            )[0].reshape(T, B, C, H_pad, W_pad)

        if self.temporal_enabled:
            if not 1 <= num_of_frames <= T:
                raise ValueError("Requested leads must exist in the supplied sequence")
            # Always use all supplied forecast leads, including for a prefix output.
            outputs = self._sequence_outputs(forecast_frames, (H_orig, W_orig), baseline_norm,
                                             forecast_context, raw_ensemble_mm, apply_redistribution=True)
            residuals = outputs[0][:num_of_frames]
            if self.lead_adaptive_enabled:
                risk = self.simple_unet.window_risk_logits_live.sigmoid()
                pre_projection = self.simple_unet.window_pre_projection_probabilities_live
                ensemble_probability = self.simple_unet.window_ensemble_probabilities_live
                thresholds = select_thresholds(self.risk_thresholds, forecast_context)
                if need_pad:
                    top, left = (H_pad-H_orig)//2, (W_pad-W_orig)//2
                    risk = _crop_tensor(risk, top, left, H_orig, W_orig)
                    pre_projection = _crop_tensor(
                        pre_projection, top, left, H_orig, W_orig)
                    ensemble_probability = _crop_tensor(
                        ensemble_probability, top, left, H_orig, W_orig)
                self.diagnostic_window_probabilities = risk.cpu().numpy()
                self.diagnostic_window_pre_projection_probabilities = (
                    pre_projection.cpu().numpy())
                self.diagnostic_window_ensemble_probabilities = (
                    ensemble_probability.cpu().numpy())
                self.diagnostic_window_thresholds = thresholds.cpu().numpy()
                if self.member_correction_enabled:
                    members = self.corrected_members_live
                    if need_pad:
                        members = _crop_tensor(members, top, left, H_orig, W_orig)
                    self.diagnostic_corrected_members = members.cpu().numpy()
                categories = self.simple_unet.window_category_probabilities_live
                ensemble_categories = (
                    self.simple_unet.window_ensemble_category_probabilities_live)
                conditional = self.simple_unet.window_conditional_amounts_live
                expectation = self.simple_unet.window_distribution_expectation_live
                if need_pad:
                    # These v5 diagnostics live on the same internally padded
                    # grid as the risk logits.  Public diagnostics and NetCDF
                    # output must all use the original source grid.
                    categories = (_crop_tensor(
                        categories, top, left, H_orig, W_orig)
                        if categories is not None else None)
                    ensemble_categories = (_crop_tensor(
                        ensemble_categories, top, left, H_orig, W_orig)
                        if ensemble_categories is not None else None)
                    conditional = (_crop_tensor(
                        conditional, top, left, H_orig, W_orig)
                        if conditional is not None else None)
                    expectation = (_crop_tensor(
                        expectation, top, left, H_orig, W_orig)
                        if expectation is not None else None)
                self.diagnostic_window_category_probabilities = (
                    categories.cpu().numpy() if categories is not None else None)
                self.diagnostic_window_ensemble_category_probabilities = (
                    ensemble_categories.cpu().numpy()
                    if ensemble_categories is not None else None)
                self.diagnostic_window_conditional_amounts = (
                    conditional.cpu().numpy() if conditional is not None else None)
                self.diagnostic_window_distribution_expectation = (
                    expectation.cpu().numpy() if expectation is not None else None)
            if getattr(self, 'collect_event_diagnostics', False):
                logits = outputs[2][:num_of_frames]
                if need_pad:
                    logits = _crop_tensor(logits, (H_pad-H_orig)//2, (W_pad-W_orig)//2, H_orig, W_orig)
                self.diagnostic_event_probabilities = logits.sigmoid().cpu().numpy()
            if need_pad:
                residuals = _crop_tensor(residuals, (H_pad-H_orig)//2, (W_pad-W_orig)//2, H_orig, W_orig)
            return residuals
        residuals = []
        for i in range(num_of_frames):
            current = forecast_frames[i] if i < T else forecast_frames[-1]
            exp_ch = self.n_ensemble_channels
            C_in = current.shape[1]
            if C_in != exp_ch:
                raise ValueError(f"Input channels {C_in} != model channels {exp_ch}")
            current = self._append_lead_time(current, i)

            # PIMD返回 (residual, gate_weights)
            output = self.simple_unet(current)
            if isinstance(output, tuple):
                res = output[0]  # 只取残差预测
            else:
                res = output

            if need_pad:
                res = _crop_tensor(res,
                                   (H_pad - H_orig) // 2,
                                   (W_pad - W_orig) // 2,
                                   H_orig, W_orig)
            if res.shape[-2:] != (H_orig, W_orig):
                res = F.interpolate(res, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
            residuals.append(res)

        return torch.stack(residuals, dim=0)
