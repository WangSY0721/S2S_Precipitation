"""Regression checks for the unified D15--46 distributional model."""
import numpy as np
import torch

from modules.deterministic_correction import (
    DeterministicCorrection, _crop_tensor, _pad_thresholds_to_grid)
from modules.lead_adaptive import (
    RISK_QUANTILES, RISK_CATEGORY_COUNT, RISK_WINDOWS, RISK_SEASON_BINS,
    category_probabilities_to_exceedance, masked_mean,
    spatially_pooled_quantiles)


def main():
    torch.manual_seed(7); torch.set_num_threads(2)
    samples = np.arange(4*3*3, dtype=np.float32).reshape(4, 3, 3)
    land = np.ones((3, 3), dtype=bool); land[0, 0] = False
    pooled = spatially_pooled_quantiles(samples, (.5, .95), land)
    np.testing.assert_allclose(pooled[:, 1, 1],
                               np.quantile(samples[:, land], (.5, .95)))
    np.testing.assert_allclose(pooled[:, 0, 1],
                               np.quantile(samples[:, :2, :][:, land[:2, :]],
                                           (.5, .95)))
    np.testing.assert_allclose(pooled[:, 0, 0],
                               np.quantile(samples[:, 0, 0], (.5, .95)))
    np.testing.assert_allclose(spatially_pooled_quantiles(
        samples, (.5, .95), land, radius=0),
        np.quantile(samples, (.5, .95), axis=0))
    h, w, t = 17, 19, 46
    # Both accumulated-amount (4D) and window-probability (5D) objectives use
    # the same 2D land mask.  This guards the exact server failure mode.
    mask_probe = torch.ones(h, w)
    assert masked_mean(torch.ones(2, 1, h, w), mask_probe).item() == 1.0
    assert masked_mean(torch.ones(3, 2, 3, h, w), mask_probe).item() == 1.0
    assert masked_mean(torch.ones(2, 1, h, w),
                       torch.ones(2, h, w)).item() == 1.0
    spatial = torch.arange(h*w, dtype=torch.float32).reshape(h, w) / (h*w)
    n_quantiles = len(RISK_QUANTILES)
    thresholds = 10.0 + spatial.view(1, 1, 1, h, w).expand(
        RISK_SEASON_BINS, len(RISK_WINDOWS), n_quantiles, h, w).clone()
    for q in range(n_quantiles):
        thresholds[:, :, q] += q * 10.0
    padded_thresholds = _pad_thresholds_to_grid(thresholds, (32, 32))
    assert torch.equal(_crop_tensor(padded_thresholds, 7, 6, h, w), thresholds)
    model = DeterministicCorrection(
        simple_unet_dim=16, n_ensemble_channels=39, norm_type='group',
        temporal_enabled=True, dual_decoder=True, split_mean=True,
        freeze_mean_head=True, mean_land_mask=torch.ones(h, w).tolist(),
        member_set_attention_enabled=True, confidence_gate_enabled=False,
        occurrence_residual_gate_enabled=False, decomposition_loss_weight=0.,
        confidence_loss_weight=0., baseline_regret_loss_weight=0.,
        weekly_allocation_enabled=True, weekly_conditioning_enabled=True,
        allocation_reweighting_enabled=True, allocation_support_preserving_enabled=True,
        event_conditioned_allocation_enabled=False, weekly_bias_anchor_enabled=False,
        weekly_objective_enabled=False, weekly_loss_weight=0., event_loss_weight=.01,
        occurrence_loss_weight=.005, dry_amount_loss_weight=.002,
        wet_intensity_loss_weight=.01, support_fraction_loss_weight=.01,
        daily_tail_mass_loss_weight=.01, forecast_min=0., forecast_max=40.,
        positive_residual_clip_value=2., negative_residual_clip_value=2.,
        lead_adaptive_enabled=True, risk_thresholds=thresholds,
        risk_rank_preserving_calibration=False,
        statistical_probability_calibration_enabled=True,
        ordinal_distribution_enabled=False,
        dynamical_distribution_enabled=False,
        risk_multiclass_log_loss_weight=0.,
        conditional_amount_observation_weight=0.,
        daily_auxiliary_loss_weight=.05,
        subseasonal_amount_loss_weight=.2, subseasonal_probability_loss_weight=0.,
        subseasonal_bias_loss_weight=.05, subseasonal_bias_loss_scale_mm=5.,
        subseasonal_occurrence_loss_weight=.02,
        subseasonal_intensity_loss_weight=.05,
        risk_backbone_gradient_scale=0., risk_rank_loss_weight=0.,
        risk_minimum_gate=.45, risk_spread_loss_weight=0.,
        risk_spatial_residual_max=.2,
        risk_minimum_spread_ratio=.35,
        amount_bias_calibration_enabled=False,
        amount_bias_calibration_max_abs_mm=4.)
    forecast = torch.randn(t, 1, 39, h, w)
    physical_base = torch.rand(t, 1, 1, h, w) * 6
    baseline = physical_base / 20 - 1
    truth = torch.rand_like(physical_base) * 8
    target = (truth-physical_base) / 40
    context = torch.zeros(t, 1, 13, h, w); context[:, :, 1] = 1
    # Match the real collate path: training supplies (batch,H,W), not a bare
    # two-dimensional mask.
    mask = torch.ones(1, h, w)

    model.eval()
    physical_members = torch.rand(t, 1, 10, h, w) * 8
    residual = model.sample(
        forecast, t, baseline_norm=baseline, forecast_context=context,
        raw_ensemble_mm=physical_members)
    assert residual.shape == (t, 1, 1, h, w)
    assert model.diagnostic_window_probabilities.shape == (len(RISK_WINDOWS), 1, n_quantiles, h, w)
    assert model.diagnostic_window_thresholds.shape == (len(RISK_WINDOWS), 1, n_quantiles, h, w)
    assert model.diagnostic_window_category_probabilities.shape == (
        len(RISK_WINDOWS), 1, RISK_CATEGORY_COUNT, h, w), (
            'Calibrated category count must equal threshold count + 1')
    assert model.diagnostic_window_ensemble_category_probabilities.shape == (
        len(RISK_WINDOWS), 1, RISK_CATEGORY_COUNT, h, w), (
            'Ensemble category count must equal threshold count + 1')
    assert model.diagnostic_window_conditional_amounts is None
    assert model.diagnostic_window_distribution_expectation is None
    categories = torch.from_numpy(model.diagnostic_window_category_probabilities)
    assert torch.allclose(categories.sum(2), torch.ones_like(categories[:, :, 0]), atol=1e-6)
    assert torch.allclose(category_probabilities_to_exceedance(categories),
                          torch.from_numpy(model.diagnostic_window_probabilities), atol=1e-6)
    assert torch.equal(torch.from_numpy(model.diagnostic_window_thresholds),
                       thresholds[0].unsqueeze(1)), \
        'Numerical threshold padding/cropping must preserve every source-grid value'
    # Risk-head live tensors remain on the internally padded U-Net grid.  Only
    # public diagnostics and returned rainfall are cropped to the source grid.
    gates = model.simple_unet.window_ensemble_gates_live
    assert gates.shape[:3] == (len(RISK_WINDOWS), 1, n_quantiles)
    assert gates.shape[-2] >= h and gates.shape[-1] >= w
    assert gates.shape[-2] % 16 == 0 and gates.shape[-1] % 16 == 0
    torch.testing.assert_close(gates, torch.ones_like(gates), atol=1e-6, rtol=0)
    assert model.simple_unet.risk_statistical_slope.shape == (len(RISK_WINDOWS), n_quantiles)
    assert model.simple_unet.risk_statistical_intercept.shape == (len(RISK_WINDOWS), n_quantiles)
    assert model.simple_unet.window_distribution_head is None
    assert model.simple_unet.window_risk_head is None
    assert model.simple_unet.window_spatial_residual_scales_live is None
    assert model.diagnostic_window_probabilities.std() > 0, \
        'Risk forecast must retain ensemble discrimination instead of constant climatology'
    probabilities = model.simple_unet.window_risk_logits_live.sigmoid()
    ensemble_probabilities = model.simple_unet.window_ensemble_probabilities_live
    torch.testing.assert_close(probabilities, ensemble_probabilities,
                               atol=1e-6, rtol=0)
    assert model.simple_unet.window_spread_projection_weight_live.numel() == 1, \
        'One global spread projection is required to preserve pooled ROC ordering'
    assert torch.all(probabilities[:, :, 1:] <= probabilities[:, :, :-1] + 1e-7)
    probability_source_grid = _crop_tensor(probabilities, 7, 6, h, w)
    empirical_source_grid = _crop_tensor(ensemble_probabilities, 7, 6, h, w)
    valid = model.diagnostic_window_thresholds > .1
    for quantile in range(n_quantiles):
        uses = torch.from_numpy(valid[:, 0, quantile]).flatten()
        calibrated_std = probability_source_grid[:, 0, quantile].flatten()[uses].std(
            unbiased=False)
        empirical_std = empirical_source_grid[:, 0, quantile].flatten()[uses].std(
            unbiased=False)
        if empirical_std > 1e-5:
            assert calibrated_std >= .35*empirical_std-2e-4, \
                'Pooled train/validation spread definition must enforce the floor'

    with torch.no_grad():
        model.simple_unet.risk_statistical_slope.fill_(.65)
        model.simple_unet.risk_statistical_intercept.copy_(
            torch.linspace(.15, -.15, len(RISK_WINDOWS) * n_quantiles).reshape(len(RISK_WINDOWS), n_quantiles))
        model.simple_unet.risk_statistical_raw_blend.fill_(.25)
        model.simple_unet.risk_statistical_calibration_fitted.fill_(True)
    model.sample(forecast, t, baseline_norm=baseline, forecast_context=context,
                 raw_ensemble_mm=physical_members)
    calibrated = model.simple_unet.window_risk_logits_live.sigmoid()
    assert not torch.allclose(calibrated, ensemble_probabilities)
    assert torch.all(calibrated[:, :, 1:] <= calibrated[:, :, :-1] + 1e-7)

    model.simple_unet.risk_use_ensemble_fallback.fill_(True)
    model.sample(forecast, t, baseline_norm=baseline, forecast_context=context,
                 raw_ensemble_mm=physical_members)
    assert torch.allclose(
        model.simple_unet.window_risk_logits_live.sigmoid(),
        model.simple_unet.window_ensemble_probabilities_live, atol=1e-6), \
        'Rejected learned probabilities must fall back exactly to the ensemble prior'
    model.simple_unet.risk_use_ensemble_fallback.fill_(False)

    model.train(); model.zero_grad(set_to_none=True)
    loss = model(target, cond_video=forecast, baseline_video=baseline,
                 raw_truth_mm=truth, land_mask=mask, forecast_context=context,
                 clim_truth_mm=torch.zeros_like(truth),
                 raw_ensemble_mm=physical_members)
    assert torch.isfinite(loss); loss.backward()
    amount_gradient = sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                          if ('week_amount' in n or 'day_allocation' in n) and p.grad is not None)
    assert amount_gradient > 0
    assert not any('window_distribution_head' in name or 'risk_calibration_' in name
                   for name, _ in model.named_parameters()), \
        'Frozen statistical calibration must not introduce trainable risk parameters'
    assert {'subseasonal_amount_loss', 'subseasonal_rps',
            'subseasonal_bias_loss', 'subseasonal_bias_mm',
            'subseasonal_occurrence_loss', 'subseasonal_soft_csi_0.1',
            'subseasonal_log_loss', 'subseasonal_probability_objective',
            'risk_multiclass_log_loss', 'conditional_amount_observation_loss',
            'subseasonal_intensity_loss',
            'risk_spread_loss', 'risk_spread_skill_gate_mean',
            'risk_spread_projection_weight_mean', 'risk_spread_ratio_mean',
            'risk_ensemble_gate_mean',
            'risk_probability_spatial_std'} <= model._last_loss_dict.keys()
    # Exercise the production rank-residual route, including its physical
    # feature concatenation and probability-only backward path.  The earlier
    # 17-channel declaration did not match the 23 actual input channels.
    rank_model = DeterministicCorrection(
        simple_unet_dim=16, n_ensemble_channels=39, norm_type='group',
        temporal_enabled=True, dual_decoder=True, split_mean=True,
        freeze_mean_head=True, mean_land_mask=torch.ones(h, w).tolist(),
        member_set_attention_enabled=True, confidence_gate_enabled=False,
        occurrence_residual_gate_enabled=False, decomposition_loss_weight=0.,
        confidence_loss_weight=0., baseline_regret_loss_weight=0.,
        weekly_allocation_enabled=True,
        weekly_conditioning_enabled=True, allocation_reweighting_enabled=True,
        allocation_support_preserving_enabled=True, weekly_objective_enabled=False,
        event_conditioned_allocation_enabled=False,
        lead_adaptive_enabled=True, risk_thresholds=thresholds,
        risk_rank_preserving_calibration=True,
        risk_window_specific_calibration=True,
        risk_rank_residual_enabled=True, risk_rank_residual_max=1.5,
        risk_rank_loss_weight=.08, risk_backbone_gradient_scale=0.,
        subseasonal_probability_loss_weight=.30, risk_log_loss_weight=.10,
        risk_minimum_spread_ratio=.30, forecast_min=0., forecast_max=40.,
        positive_residual_clip_value=2., negative_residual_clip_value=2.)
    rank_model.eval()
    rank_model.sample(forecast, t, baseline_norm=baseline,
                      forecast_context=context, raw_ensemble_mm=physical_members)
    rank_probability = rank_model.simple_unet.window_risk_logits_live.sigmoid()
    assert torch.isfinite(rank_probability).all()
    assert torch.all(rank_probability[:, :, 1:] <= rank_probability[:, :, :-1] + 1e-7)
    assert rank_model.simple_unet.window_probability_rank_residual_live.shape == (
        len(RISK_WINDOWS), 1, n_quantiles, 32, 32)
    rank_model.train(); rank_model.zero_grad(set_to_none=True)
    rank_loss = rank_model(target, cond_video=forecast, baseline_video=baseline,
                           raw_truth_mm=truth, land_mask=mask,
                           forecast_context=context,
                           clim_truth_mm=torch.zeros_like(truth),
                           raw_ensemble_mm=physical_members)
    assert torch.isfinite(rank_loss)
    rank_loss.backward()
    assert rank_model.simple_unet.window_probability_rank_head[-1].weight.grad is not None
    assert rank_model.simple_unet.window_probability_rank_head[-1].weight.grad.abs().sum() > 0
    print('SUBSEASONAL CHECK PASSED: amount learning plus frozen training-only '
          'statistical calibration and trainable P90/P95 rank residual')


if __name__ == '__main__': main()
