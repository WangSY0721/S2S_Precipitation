"""Run independent model, inference, and plotting stages for one experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from data_split_policy import HOLDOUT_SPLIT, split_metadata

ROOT = Path(__file__).resolve().parent
PIPELINE_STAGES = ("all", "model", "train", "infer", "plot")
LOCATION_ABLATIONS = ("legacy_off", "legacy_on", "separate_off", "separate_on")


def allocate_run(results):
    results.mkdir(parents=True, exist_ok=True)
    number = max((int(p.name) for p in results.iterdir() if p.is_dir() and p.name.isdigit()), default=0) + 1
    while True:
        run = results / str(number)
        try:
            run.mkdir()
            return run
        except FileExistsError:
            number += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=PIPELINE_STAGES, default="all",
        help=("all: train+infer+plot; model: train+infer without plotting; "
              "train/infer/plot: run one explicit stage"))
    parser.add_argument("--run", type=int, help="Existing run number for infer/plot")
    parser.add_argument("--devices", type=int, default=2)
    parser.add_argument("--location-ablation", choices=LOCATION_ABLATIONS,
                        help="Train one location/intensity ablation and infer with its last trained weights")
    parser.add_argument("--postprocess-25mm", action="store_true",
                        help="Run validation inference with the 25 mm repair and compare to the existing NC")
    parser.add_argument("--daily-event-30mm", action="store_true",
                        help="Fit the daily 30 mm head and verify it on/off with the frozen base")
    parser.add_argument("--probability-swap-30mm", action="store_true",
                        help="Compare the frozen base with D15–42 probability-gated swaps after the 25 mm repair")
    parser.add_argument("--holdout-2022-2023", action="store_true",
                        help="Evaluate the previously fitted D15–42 swap configuration on 2022–2023")
    parser.add_argument("--temporal-allocation", action="store_true",
                        help="Fit and compare same-day and adjacent-day allocation on an existing base")
    parser.add_argument("--gridcell-shares", action="store_true",
                        help="Fit D15–42 daily shares on an existing same-day allocation experiment")
    parser.add_argument("--temporal-experiment", type=int, default=1,
                        help="Existing temporal allocation experiment for share experiments")
    parser.add_argument("--adaptive-concentration", action="store_true",
                        help="Fit D15–42 adaptive concentration on a frozen grid-cell share experiment")
    parser.add_argument("--joint-daily-rain", action="store_true",
                        help="Fit and verify paired D15–42 daily rain decoders on the frozen same-day forecast")
    parser.add_argument("--shares-experiment", type=int, default=1,
                        help="Existing grid-cell share experiment for concentration or joint daily rain comparisons")
    args = parser.parse_args()
    if args.devices < 1:
        parser.error("--devices must be positive")
    if args.postprocess_25mm and args.stage != "infer":
        parser.error("--postprocess-25mm requires --stage infer")
    if args.daily_event_30mm and (
            args.stage not in ("model", "infer") or args.postprocess_25mm or args.location_ablation):
        parser.error("--daily-event-30mm requires --stage model or infer without other experiments")
    if args.probability_swap_30mm and not args.daily_event_30mm:
        parser.error("--probability-swap-30mm requires --daily-event-30mm")
    if args.holdout_2022_2023 and (
            args.stage != 'infer' or args.daily_event_30mm or args.postprocess_25mm or args.location_ablation):
        parser.error("--holdout-2022-2023 requires --stage infer and its own fixed evaluation configuration")
    if args.temporal_allocation and (args.stage != 'infer' or args.daily_event_30mm
                                     or args.holdout_2022_2023 or args.postprocess_25mm or args.location_ablation):
        parser.error("--temporal-allocation requires --stage infer and its own paired evaluation")
    if args.gridcell_shares and (args.stage != 'infer' or args.temporal_experiment < 1
                                or args.daily_event_30mm or args.holdout_2022_2023
                                or args.postprocess_25mm or args.location_ablation or args.temporal_allocation):
        parser.error("--gridcell-shares requires --stage infer and a positive temporal experiment number")
    if args.adaptive_concentration and (args.stage != 'infer'
            or min(args.temporal_experiment, args.shares_experiment) < 1 or args.gridcell_shares
            or args.daily_event_30mm or args.holdout_2022_2023 or args.postprocess_25mm
            or args.location_ablation or args.temporal_allocation):
        parser.error("--adaptive-concentration requires --stage infer and completed parent experiments")
    if args.joint_daily_rain and (args.stage != 'infer' or args.run is None or args.run < 1
            or min(args.temporal_experiment, args.shares_experiment) < 1
            or args.adaptive_concentration or args.gridcell_shares or args.daily_event_30mm
            or args.holdout_2022_2023 or args.postprocess_25mm or args.location_ablation or args.temporal_allocation):
        parser.error("--joint-daily-rain requires --stage infer and completed base, temporal and share runs")
    if args.location_ablation:
        if args.stage not in ("all", "model", "train"):
            parser.error("--location-ablation is for fresh training")
        architecture, loss = args.location_ablation.split('_')
        os.environ.update(S2S_SEPARATE_LOCATION_INTENSITY=str(int(architecture == 'separate')),
                          S2S_RAIN_REDISTRIBUTION='0',
                          S2S_DIRECT_EVENT_AMOUNT_ADAPTER=str(int(architecture == 'legacy')),
                          S2S_DAILY_HEAVY_EVENT_WEIGHT='0.10' if loss == 'on' else '0',
                          S2S_RISK_BSS_WEIGHT='0', S2S_MODEL_INPUT_CHANNELS='45',
                          S2S_USE_AUXILIARY_INPUTS='1', S2S_DUAL_DECODER='1',
                          S2S_WEEKLY_ALLOCATION='1', S2S_LEAD_ADAPTIVE='1',
                          S2S_PROBABILITY_SCHEMA='subseasonal_direct_event_v1')
    if args.stage in ("all", "model", "train"):
        if args.run is not None:
            parser.error("Training always creates a new run; omit --run")
        import config_server as effective_config
        if args.daily_event_30mm and not effective_config.rain_redistribution_enabled:
            parser.error("--daily-event-30mm requires constrained rainfall redistribution")
        run = allocate_run(ROOT / "results")
        input_channels = effective_config.model_input_channels
        auxiliary = input_channels in (39, 40, 42, 43, 44, 45)
        metadata = {"run": int(run.name), "input_channels": input_channels,
                    "auxiliary": auxiliary,
                    "data_split": split_metadata(),
                    "tp_input_channels": effective_config.tp_input_channels,
                    "tp_variable_names": (["tp"] if effective_config.tp_input_channels == 11 else []) +
                                         [f"tp_{i}" for i in range(2, 12)],
                    "verification_region": "China Natural Earth admin-0 grid-center mask",
                    "verification_months": [5, 6, 7, 8, 9],
                    "season_sample_policy": "all D15-D46 target dates in May-September",
                    "risk_windows": [[14, 21], [21, 28], [28, 35], [35, 42], [42, 46]],
                    "risk_phase_bins": 53,
                    "risk_phase_neighbors": 1,
                    "risk_threshold_spatial_radius": effective_config.risk_threshold_spatial_radius,
                    "enso_period": "previous December through current February",
                    "iod_period": "previous September-November",
                    "iobm_period": "current March-April",
                    "climate_indices": effective_config.climate_indices_enabled,
                    "temporal": True,
                    "event_loss_weight": float(os.environ.get("S2S_EVENT_LOSS_WEIGHT", ".03")),
                    "weekly_enabled": os.environ.get("S2S_WEEKLY_ENABLED", "0") == "1",
                    "split_mean": True,
                    "dual_decoder": os.environ.get("S2S_DUAL_DECODER", "1" if auxiliary else "0") == "1",
                    "probability_schema": effective_config.probability_schema,
                    "validation_samples": effective_config.validation_samples,
                    "freeze_mean_head": os.environ.get("S2S_FREEZE_MEAN_HEAD", "1") == "1",
                    "member_set_attention_enabled": os.environ.get(
                        "S2S_MEMBER_SET_ATTENTION", "1") == "1",
                    "member_attention_heads": int(os.environ.get(
                        "S2S_MEMBER_ATTENTION_HEADS", "4")),
                    "circulation_residual_max": float(os.environ.get("S2S_CIRCULATION_RESIDUAL_MAX", ".1")),
                    "decomposition_loss_weight": float(os.environ.get("S2S_DECOMPOSITION_WEIGHT", ".1")),
                    "confidence_gate_enabled": os.environ.get("S2S_CONFIDENCE_GATE", "1") == "1",
                    "confidence_gate_min": float(os.environ.get("S2S_CONFIDENCE_GATE_MIN", ".05")),
                    "confidence_loss_weight": float(os.environ.get("S2S_CONFIDENCE_LOSS_WEIGHT", ".01")),
                    "confidence_oracle_temperature": float(os.environ.get(
                        "S2S_CONFIDENCE_ORACLE_TEMPERATURE", ".002")),
                    "confidence_oracle_margin": float(os.environ.get(
                        "S2S_CONFIDENCE_ORACLE_MARGIN", ".0005")),
                    "occurrence_loss_weight": float(os.environ.get("S2S_OCCURRENCE_LOSS_WEIGHT", ".02")),
                    "dry_amount_loss_weight": float(os.environ.get(
                        "S2S_DRY_AMOUNT_LOSS_WEIGHT", ".03")),
                    "wet_intensity_loss_weight": float(os.environ.get("S2S_WET_INTENSITY_LOSS_WEIGHT", ".03")),
                    "false_alarm_weight": float(os.environ.get("S2S_FALSE_ALARM_WEIGHT", ".70")),
                    "baseline_regret_loss_weight": float(os.environ.get(
                        "S2S_BASELINE_REGRET_WEIGHT", ".03")),
                    "baseline_regret_margin": float(os.environ.get(
                        "S2S_BASELINE_REGRET_MARGIN", ".0005")),
                    "baseline_regret_temperature": float(os.environ.get(
                        "S2S_BASELINE_REGRET_TEMPERATURE", ".002")),
                    "weekly_loss_weight": float(os.environ.get("S2S_WEEKLY_LOSS_WEIGHT", ".01")),
                    "weekly_csi5_loss_weight": float(os.environ.get(
                        "S2S_WEEKLY_CSI5_LOSS_WEIGHT", "0")),
                    "weekly_fss_loss_weight": float(os.environ.get(
                        "S2S_WEEKLY_FSS_LOSS_WEIGHT", "0")),
                    "weekly_tail_loss_weight": float(os.environ.get(
                        "S2S_WEEKLY_TAIL_LOSS_WEIGHT", "0")),
                    "physical_event_objective": "soft_csi"}
        # Persist the resolved config, not a second set of stale launcher defaults.
        for key in tuple(metadata):
            if hasattr(effective_config, key):
                metadata[key] = getattr(effective_config, key)
        metadata['effective_environment'] = {
            'S2S_PROBABILITY_SCHEMA': str(effective_config.probability_schema),
            'S2S_WEEKLY_ALLOCATION': str(int(effective_config.weekly_allocation_enabled)),
            'S2S_WEEKLY_OBJECTIVE': str(int(effective_config.weekly_objective_enabled)),
            'S2S_USE_TP_LOSS': str(int(effective_config.use_tp_loss)),
            'S2S_OCCURRENCE_RESIDUAL_GATE': str(int(effective_config.occurrence_residual_gate_enabled)),
            'S2S_MEMBER_SET_ATTENTION': str(int(effective_config.member_set_attention_enabled)),
            'S2S_MEMBER_ATTENTION_HEADS': str(effective_config.member_attention_heads),
            'S2S_CONFIDENCE_ORACLE_TEMPERATURE': str(effective_config.confidence_oracle_temperature),
            'S2S_CONFIDENCE_ORACLE_MARGIN': str(effective_config.confidence_oracle_margin),
            'S2S_OCCURRENCE_GATE_POWER': str(effective_config.occurrence_gate_power),
            'S2S_OCCURRENCE_LOSS_WEIGHT': str(effective_config.occurrence_loss_weight),
            'S2S_DRY_AMOUNT_LOSS_WEIGHT': str(effective_config.dry_amount_loss_weight),
            'S2S_FALSE_ALARM_WEIGHT': str(effective_config.false_alarm_weight),
            'S2S_BASELINE_REGRET_WEIGHT': str(effective_config.baseline_regret_loss_weight),
            'S2S_BASELINE_REGRET_MARGIN': str(effective_config.baseline_regret_margin),
            'S2S_BASELINE_REGRET_TEMPERATURE': str(effective_config.baseline_regret_temperature),
            'S2S_HEAVY_WET_MULTIPLIER': str(effective_config.heavy_wet_multiplier),
            'S2S_WEEKLY_CSI5_LOSS_WEIGHT': str(effective_config.weekly_csi5_loss_weight),
            'S2S_WEEKLY_FSS_LOSS_WEIGHT': str(effective_config.weekly_fss_loss_weight),
            'S2S_WEEKLY_TAIL_LOSS_WEIGHT': str(effective_config.weekly_tail_loss_weight),
            'S2S_EVENT_CONDITIONED_ALLOCATION': str(int(
                effective_config.event_conditioned_allocation_enabled)),
            'S2S_OCCURRENCE_LOG_WEIGHT_SCALE': str(effective_config.occurrence_log_weight_scale),
            'S2S_HEAVY_LOG_WEIGHT_SCALE': str(effective_config.heavy_log_weight_scale),
            'S2S_EVENT_BIRTH_SCORE_MAX_MM': str(effective_config.event_birth_score_max_mm),
            'S2S_HURDLE_TAIL_ALLOCATION': str(int(
                effective_config.hurdle_tail_allocation_enabled)),
            'S2S_SUPPORT_SHRINK_MAX_MM': str(effective_config.support_shrink_max_mm),
            'S2S_TAIL_CONCENTRATION_SCALE': str(effective_config.tail_concentration_scale),
            'S2S_LEAD_CORRECTION_GATING': str(int(
                effective_config.lead_correction_gating_enabled)),
            'S2S_SUPPORT_FRACTION_LOSS_WEIGHT': str(
                effective_config.support_fraction_loss_weight),
            'S2S_DAILY_TAIL_MASS_LOSS_WEIGHT': str(
                effective_config.daily_tail_mass_loss_weight),
            'S2S_LEAD_ADAPTIVE': str(int(effective_config.lead_adaptive_enabled)),
            'S2S_RISK_THRESHOLD_SAMPLES': str(effective_config.risk_threshold_training_samples),
            'S2S_RISK_THRESHOLD_SPATIAL_RADIUS': str(
                effective_config.risk_threshold_spatial_radius),
            'S2S_DAILY_AUXILIARY_WEIGHT': str(effective_config.daily_auxiliary_loss_weight),
            'S2S_SUBSEASONAL_AMOUNT_WEIGHT': str(effective_config.subseasonal_amount_loss_weight),
            'S2S_SEPARATE_LOCATION_INTENSITY': str(int(effective_config.separate_location_intensity)),
            'S2S_RAIN_REDISTRIBUTION': str(int(effective_config.rain_redistribution_enabled)),
            'S2S_DIRECT_EVENT_AMOUNT_ADAPTER': str(int(
                effective_config.direct_event_amount_adapter_enabled)),
            'S2S_DAILY_HEAVY_EVENT_WEIGHT': str(effective_config.daily_heavy_event_loss_weight),
            'S2S_SUBSEASONAL_BIAS_WEIGHT': str(
                effective_config.subseasonal_bias_loss_weight),
            'S2S_SUBSEASONAL_BIAS_SCALE_MM': str(
                effective_config.subseasonal_bias_loss_scale_mm),
            'S2S_SUBSEASONAL_LOCAL_REGRET_WEIGHT': str(
                effective_config.subseasonal_local_regret_weight),
            'S2S_SUBSEASONAL_LOCAL_REGRET_MARGIN_MM_DAY': str(
                effective_config.subseasonal_local_regret_margin_mm_day),
            'S2S_SUBSEASONAL_WET_FRACTION_WEIGHT': str(
                effective_config.subseasonal_wet_fraction_loss_weight),
            'S2S_SUBSEASONAL_WET_AMOUNT_WEIGHT': str(
                effective_config.subseasonal_wet_amount_loss_weight),
            'S2S_SUBSEASONAL_OCCURRENCE_WEIGHT': str(
                effective_config.subseasonal_occurrence_loss_weight),
            'S2S_SUBSEASONAL_FSS_WEIGHT': str(
                effective_config.subseasonal_fss_loss_weight),
            'S2S_SUBSEASONAL_PROBABILITY_WEIGHT': str(
                effective_config.subseasonal_probability_loss_weight),
            'S2S_MEMBER_CRPS_WEIGHT': str(
                effective_config.member_crps_loss_weight),
            'S2S_MEMBER_PROBABILITY_BANDWIDTH_MM': str(
                effective_config.member_probability_bandwidth_mm),
            'S2S_MEMBER_PROBABILITY_SPREAD_FRACTION': str(
                effective_config.member_probability_spread_fraction),
            'S2S_SUBSEASONAL_STRONG_AMOUNT_WEIGHT': str(
                effective_config.subseasonal_strong_amount_loss_weight),
            'S2S_SUBSEASONAL_INTENSITY_WEIGHT': str(
                effective_config.subseasonal_intensity_loss_weight),
            'S2S_RISK_LOG_LOSS_WEIGHT': str(effective_config.risk_log_loss_weight),
            'S2S_RISK_BSS_WEIGHT': str(effective_config.risk_bss_loss_weight),
            'S2S_RISK_RANK_LOSS_WEIGHT': str(effective_config.risk_rank_loss_weight),
            'S2S_RISK_RANK_PRESERVING_CALIBRATION': str(int(
                effective_config.risk_rank_preserving_calibration)),
            'S2S_RISK_WINDOW_SPECIFIC_CALIBRATION': str(int(
                effective_config.risk_window_specific_calibration)),
            'S2S_RISK_RANK_RESIDUAL_MAX': str(
                effective_config.risk_rank_residual_max),
            'S2S_RISK_CALIBRATION_WINDOW_SHRINKAGE_WEIGHT': str(
                effective_config.risk_calibration_window_shrinkage_weight),
            'S2S_STATISTICAL_PROBABILITY_CALIBRATION': str(int(
                effective_config.statistical_probability_calibration_enabled)),
            'S2S_RISK_STATISTICAL_CALIBRATION_SAMPLES': str(
                effective_config.risk_statistical_calibration_samples),
            'S2S_RISK_STATISTICAL_MINIMUM_SPREAD_RATIO': str(
                effective_config.risk_statistical_minimum_spread_ratio),
            'S2S_RISK_BACKBONE_GRADIENT_SCALE': str(
                effective_config.risk_backbone_gradient_scale),
            'S2S_RISK_MINIMUM_GATE': str(effective_config.risk_minimum_gate),
            'S2S_RISK_SPATIAL_RESIDUAL_MAX': str(
                effective_config.risk_spatial_residual_max),
            'S2S_RISK_SPREAD_WEIGHT': str(effective_config.risk_spread_loss_weight),
            'S2S_RISK_MINIMUM_SPREAD_RATIO': str(
                effective_config.risk_minimum_spread_ratio),
            'S2S_RISK_SPREAD_SKILL_TEMPERATURE': str(
                effective_config.risk_spread_skill_temperature),
            'S2S_RISK_KERNEL_DRESSING': str(int(
                effective_config.risk_kernel_dressing)),
            'S2S_RISK_KERNEL_BANDWIDTH_FRACTION': str(
                effective_config.risk_kernel_bandwidth_fraction),
            'S2S_RISK_KERNEL_MIN_BANDWIDTH_MM': str(
                effective_config.risk_kernel_min_bandwidth_mm),
            'S2S_ORDINAL_DISTRIBUTION': str(int(
                effective_config.ordinal_distribution_enabled)),
            'S2S_RISK_MULTICLASS_LOG_WEIGHT': str(
                effective_config.risk_multiclass_log_loss_weight),
            'S2S_CONDITIONAL_AMOUNT_OBSERVATION_WEIGHT': str(
                effective_config.conditional_amount_observation_weight),
            'S2S_CONDITIONAL_AMOUNT_MAX_ADJUSTMENT_MM': str(
                effective_config.conditional_amount_max_adjustment_mm),
            'S2S_AMOUNT_BIAS_CALIBRATION': str(int(
                effective_config.amount_bias_calibration_enabled)),
            'S2S_AMOUNT_BIAS_CALIBRATION_SAMPLES': str(
                effective_config.amount_bias_calibration_samples),
            'S2S_AMOUNT_BIAS_CALIBRATION_MAX_ABS_MM': str(
                effective_config.amount_bias_calibration_max_abs_mm),
            'S2S_WEEKLY_BIAS_ANCHOR': str(int(
                effective_config.weekly_bias_anchor_enabled)),
            'S2S_REGIONAL_MEAN_CHANGE_LIMIT_MM': str(
                effective_config.regional_mean_change_limit_mm),
        }
        metadata['weekly_allocation_enabled'] = effective_config.weekly_allocation_enabled
        metadata['lead_adaptive_enabled'] = effective_config.lead_adaptive_enabled
        metadata['risk_threshold_training_samples'] = effective_config.risk_threshold_training_samples
        metadata['risk_threshold_spatial_radius'] = effective_config.risk_threshold_spatial_radius
        metadata['daily_auxiliary_loss_weight'] = effective_config.daily_auxiliary_loss_weight
        metadata['subseasonal_amount_loss_weight'] = effective_config.subseasonal_amount_loss_weight
        metadata['subseasonal_bias_loss_weight'] = effective_config.subseasonal_bias_loss_weight
        metadata['subseasonal_bias_loss_scale_mm'] = effective_config.subseasonal_bias_loss_scale_mm
        metadata['subseasonal_local_regret_weight'] = effective_config.subseasonal_local_regret_weight
        metadata['subseasonal_local_regret_margin_mm_day'] = effective_config.subseasonal_local_regret_margin_mm_day
        metadata['subseasonal_wet_fraction_loss_weight'] = (
            effective_config.subseasonal_wet_fraction_loss_weight)
        metadata['subseasonal_wet_amount_loss_weight'] = (
            effective_config.subseasonal_wet_amount_loss_weight)
        metadata['subseasonal_occurrence_loss_weight'] = (
            effective_config.subseasonal_occurrence_loss_weight)
        metadata['subseasonal_fss_loss_weight'] = (
            effective_config.subseasonal_fss_loss_weight)
        metadata['subseasonal_strong_csi_loss_weight'] = (
            effective_config.subseasonal_strong_csi_loss_weight)
        metadata['direct_event_amount_adapter_enabled'] = (
            effective_config.direct_event_amount_adapter_enabled)
        metadata['separate_location_intensity'] = effective_config.separate_location_intensity
        metadata['rain_redistribution_enabled'] = effective_config.rain_redistribution_enabled
        if effective_config.rain_redistribution_enabled:
            metadata['training_steps'] = effective_config.n_step
            metadata['inference_checkpoint'] = 'last_trained.pt'
        if args.daily_event_30mm:
            metadata['daily_event_30mm'] = {
                'threshold_mm_day': 30,
                'checkpoint': 'models/daily_event_30mm.pt',
                'off': 'predictions/daily_event_30mm/off/global_corrected.nc',
                'on': 'predictions/daily_event_30mm/on/global_corrected.nc',
                'verification': 'daily_event_30mm_verification',
            }
            if args.probability_swap_30mm:
                metadata['daily_event_30mm'].update(
                    swap='predictions/daily_event_30mm/swap/global_corrected.nc',
                    swap_verification='daily_event_30mm_swap_verification',
                    swap_leads_inclusive=[15, 42])
        metadata['daily_heavy_event_loss_weight'] = effective_config.daily_heavy_event_loss_weight
        metadata['direct_event_amount_adapter_max_mm'] = (
            effective_config.direct_event_amount_adapter_max_mm)
        metadata['subseasonal_probability_loss_weight'] = (
            effective_config.subseasonal_probability_loss_weight)
        metadata['member_crps_loss_weight'] = effective_config.member_crps_loss_weight
        metadata['member_probability_bandwidth_mm'] = (
            effective_config.member_probability_bandwidth_mm)
        metadata['member_probability_spread_fraction'] = (
            effective_config.member_probability_spread_fraction)
        metadata['subseasonal_strong_amount_loss_weight'] = (
            effective_config.subseasonal_strong_amount_loss_weight)
        metadata['primary_event_quantiles'] = (
            ['P90', 'P95'] if (effective_config.member_correction_enabled
                             or effective_config.direct_event_enabled) else [])
        metadata['subseasonal_intensity_loss_weight'] = (
            effective_config.subseasonal_intensity_loss_weight)
        metadata['risk_log_loss_weight'] = effective_config.risk_log_loss_weight
        metadata['risk_bss_loss_weight'] = effective_config.risk_bss_loss_weight
        metadata['risk_bss_loss_definition'] = (
            'P80_per_window_climatology_0.20_clipped_at_minus_1')
        metadata['risk_bss_window_weights'] = [1.0, 1.0, 1.0, 1.0, 0.25]
        metadata['risk_rank_loss_weight'] = effective_config.risk_rank_loss_weight
        metadata['risk_quantile_loss_weights'] = list(
            effective_config.risk_quantile_loss_weights)
        metadata['risk_rank_preserving_calibration'] = (
            effective_config.risk_rank_preserving_calibration)
        metadata['risk_window_specific_calibration'] = (
            effective_config.risk_window_specific_calibration)
        metadata['risk_rank_residual_enabled'] = (
            effective_config.risk_rank_residual_enabled)
        metadata['risk_rank_residual_max'] = (
            effective_config.risk_rank_residual_max)
        metadata['risk_calibration_window_shrinkage_weight'] = (
            effective_config.risk_calibration_window_shrinkage_weight)
        metadata['statistical_probability_calibration_enabled'] = (
            effective_config.statistical_probability_calibration_enabled)
        metadata['risk_statistical_calibration_samples'] = (
            effective_config.risk_statistical_calibration_samples)
        metadata['risk_statistical_minimum_spread_ratio'] = (
            effective_config.risk_statistical_minimum_spread_ratio)
        metadata['risk_backbone_gradient_scale'] = effective_config.risk_backbone_gradient_scale
        metadata['risk_minimum_gate'] = effective_config.risk_minimum_gate
        metadata['risk_spatial_residual_max'] = (
            effective_config.risk_spatial_residual_max)
        metadata['risk_spread_loss_weight'] = effective_config.risk_spread_loss_weight
        metadata['risk_minimum_spread_ratio'] = effective_config.risk_minimum_spread_ratio
        metadata['risk_spread_skill_temperature'] = (
            effective_config.risk_spread_skill_temperature)
        metadata['risk_kernel_dressing'] = effective_config.risk_kernel_dressing
        metadata['risk_kernel_bandwidth_fraction'] = (
            effective_config.risk_kernel_bandwidth_fraction)
        metadata['risk_kernel_min_bandwidth_mm'] = (
            effective_config.risk_kernel_min_bandwidth_mm)
        metadata['ordinal_distribution_enabled'] = (
            effective_config.ordinal_distribution_enabled)
        metadata['dynamical_distribution_enabled'] = (
            effective_config.dynamical_distribution_enabled)
        metadata['risk_multiclass_log_loss_weight'] = (
            effective_config.risk_multiclass_log_loss_weight)
        metadata['conditional_amount_observation_weight'] = (
            effective_config.conditional_amount_observation_weight)
        metadata['conditional_amount_max_adjustment_mm'] = (
            effective_config.conditional_amount_max_adjustment_mm)
        metadata['amount_bias_calibration_enabled'] = (
            effective_config.amount_bias_calibration_enabled)
        metadata['amount_bias_calibration_samples'] = (
            effective_config.amount_bias_calibration_samples)
        metadata['amount_bias_calibration_max_abs_mm'] = (
            effective_config.amount_bias_calibration_max_abs_mm)
        metadata['weekly_conditioning_enabled'] = effective_config.weekly_conditioning_enabled
        metadata['allocation_reweighting_enabled'] = effective_config.allocation_reweighting_enabled
        metadata['allocation_support_preserving_enabled'] = (
            effective_config.allocation_support_preserving_enabled)
        metadata['event_conditioned_allocation_enabled'] = (
            effective_config.event_conditioned_allocation_enabled)
        metadata['occurrence_log_weight_scale'] = effective_config.occurrence_log_weight_scale
        metadata['heavy_log_weight_scale'] = effective_config.heavy_log_weight_scale
        metadata['event_birth_score_max_mm'] = effective_config.event_birth_score_max_mm
        metadata['hurdle_tail_allocation_enabled'] = effective_config.hurdle_tail_allocation_enabled
        metadata['support_shrink_max_mm'] = effective_config.support_shrink_max_mm
        metadata['tail_concentration_scale'] = effective_config.tail_concentration_scale
        metadata['lead_correction_gating_enabled'] = effective_config.lead_correction_gating_enabled
        metadata['lead_correction_days'] = effective_config.lead_correction_days
        metadata['lead_correction_strengths'] = effective_config.lead_correction_strengths
        metadata['target_schema'] = effective_config.target_schema
        metadata['probability_schema'] = effective_config.probability_schema
        metadata['statistical_baseline_enabled'] = effective_config.statistical_baseline_enabled
        metadata['support_fraction_loss_weight'] = effective_config.support_fraction_loss_weight
        metadata['daily_tail_mass_loss_weight'] = effective_config.daily_tail_mass_loss_weight
        metadata['weekly_bias_anchor_enabled'] = effective_config.weekly_bias_anchor_enabled
        metadata['regional_mean_change_limit_mm'] = effective_config.regional_mean_change_limit_mm
        metadata['allocation_stability_loss_weight'] = effective_config.allocation_stability_loss_weight
        metadata['weekly_objective_enabled'] = effective_config.weekly_objective_enabled
        if args.location_ablation:
            metadata.update(location_ablation=args.location_ablation,
                            location_ablation_batch=os.environ.get(
                                'S2S_LOCATION_ABLATION_BATCH', os.environ.get('SLURM_ARRAY_JOB_ID', 'manual')),
                            training_steps=effective_config.n_step,
                            seed=42)
        (run / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    else:
        if args.run is None or args.run < 1:
            parser.error("infer/plot requires --run NUMBER")
        run = ROOT / "results" / str(args.run)
        metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    env = dict(os.environ)
    env.update(S2S_PROJECT_ROOT=str(ROOT), S2S_RUN_NUMBER=run.name,
               S2S_MODEL_INPUT_CHANNELS=str(metadata["input_channels"]),
               S2S_USE_AUXILIARY_INPUTS=str(int(metadata["auxiliary"])),
               S2S_TEMPORAL_ENABLED="1", S2S_FORECAST_LEAD_TIME="46",
               S2S_UNIFORM_LEAD_TIME_WEIGHT="1", S2S_USE_TP_LOSS="1",
               S2S_EVENT_LOSS_WEIGHT=str(metadata["event_loss_weight"]))
    env["S2S_WEEKLY_ENABLED"] = str(int(metadata.get("weekly_enabled", False)))
    env["S2S_LEAD_ADAPTIVE"] = str(int(metadata.get("lead_adaptive_enabled", False)))
    env["S2S_RISK_RANK_PRESERVING_CALIBRATION"] = str(int(
        metadata.get("risk_rank_preserving_calibration", False)))
    env["S2S_DYNAMICAL_DISTRIBUTION"] = str(int(
        metadata.get("dynamical_distribution_enabled", False)))
    env["S2S_PROBABILITY_SCHEMA"] = str(
        metadata.get("probability_schema", "subseasonal_rank_preserving_v4"))
    env["S2S_RISK_WINDOW_SPECIFIC_CALIBRATION"] = str(int(
        metadata.get("risk_window_specific_calibration", False)))
    env["S2S_RISK_RANK_RESIDUAL_MAX"] = str(
        metadata.get("risk_rank_residual_max", 0.0))
    env["S2S_RISK_CALIBRATION_WINDOW_SHRINKAGE_WEIGHT"] = str(
        metadata.get("risk_calibration_window_shrinkage_weight", .05))
    env["S2S_STATISTICAL_PROBABILITY_CALIBRATION"] = str(int(
        metadata.get("statistical_probability_calibration_enabled", False)))
    env["S2S_RISK_STATISTICAL_CALIBRATION_SAMPLES"] = str(
        metadata.get("risk_statistical_calibration_samples", 0))
    env["S2S_RISK_STATISTICAL_MINIMUM_SPREAD_RATIO"] = str(
        metadata.get("risk_statistical_minimum_spread_ratio", .70))
    env["S2S_DUAL_DECODER"] = str(int(metadata.get("dual_decoder", False)))
    env["S2S_FREEZE_MEAN_HEAD"] = str(int(metadata.get("freeze_mean_head", False)))
    env["S2S_CIRCULATION_RESIDUAL_MAX"] = str(metadata.get("circulation_residual_max", .1))
    env["S2S_DECOMPOSITION_WEIGHT"] = str(metadata.get("decomposition_loss_weight", .1))
    env["S2S_CONFIDENCE_GATE"] = str(int(metadata.get("confidence_gate_enabled", True)))
    env["S2S_CONFIDENCE_GATE_MIN"] = str(metadata.get("confidence_gate_min", .05))
    env["S2S_CONFIDENCE_LOSS_WEIGHT"] = str(metadata.get("confidence_loss_weight", .01))
    env["S2S_OCCURRENCE_LOSS_WEIGHT"] = str(metadata.get("occurrence_loss_weight", .02))
    env["S2S_DRY_AMOUNT_LOSS_WEIGHT"] = str(metadata.get("dry_amount_loss_weight", .03))
    env["S2S_WET_INTENSITY_LOSS_WEIGHT"] = str(metadata.get("wet_intensity_loss_weight", .02))
    env["S2S_FALSE_ALARM_WEIGHT"] = str(metadata.get("false_alarm_weight", .70))
    env["S2S_WEEKLY_LOSS_WEIGHT"] = str(metadata.get("weekly_loss_weight", .01))
    env["S2S_WEEKLY_CSI5_LOSS_WEIGHT"] = str(metadata.get("weekly_csi5_loss_weight", 0.0))
    env["S2S_WEEKLY_FSS_LOSS_WEIGHT"] = str(metadata.get("weekly_fss_loss_weight", 0.0))
    env["S2S_WEEKLY_TAIL_LOSS_WEIGHT"] = str(metadata.get("weekly_tail_loss_weight", 0.0))
    env["S2S_EVENT_CONDITIONED_ALLOCATION"] = str(int(
        metadata.get("event_conditioned_allocation_enabled", False)))
    env["S2S_OCCURRENCE_LOG_WEIGHT_SCALE"] = str(
        metadata.get("occurrence_log_weight_scale", 2.0))
    env["S2S_HEAVY_LOG_WEIGHT_SCALE"] = str(metadata.get("heavy_log_weight_scale", .75))
    env["S2S_EVENT_BIRTH_SCORE_MAX_MM"] = str(metadata.get("event_birth_score_max_mm", .15))
    env["S2S_HURDLE_TAIL_ALLOCATION"] = str(int(
        metadata.get("hurdle_tail_allocation_enabled", False)))
    env["S2S_SUPPORT_SHRINK_MAX_MM"] = str(metadata.get("support_shrink_max_mm", .5))
    env["S2S_TAIL_CONCENTRATION_SCALE"] = str(metadata.get("tail_concentration_scale", 1.0))
    env["S2S_LEAD_CORRECTION_GATING"] = str(int(
        metadata.get("lead_correction_gating_enabled", False)))
    env["S2S_SUPPORT_FRACTION_LOSS_WEIGHT"] = str(
        metadata.get("support_fraction_loss_weight", 0.0))
    env["S2S_DAILY_TAIL_MASS_LOSS_WEIGHT"] = str(
        metadata.get("daily_tail_mass_loss_weight", 0.0))
    env["S2S_DAILY_AUXILIARY_WEIGHT"] = str(
        metadata.get("daily_auxiliary_loss_weight", .05))
    env["S2S_SUBSEASONAL_AMOUNT_WEIGHT"] = str(
        metadata.get("subseasonal_amount_loss_weight", .2))
    env["S2S_SUBSEASONAL_BIAS_WEIGHT"] = str(
        metadata.get("subseasonal_bias_loss_weight", 0.0))
    env["S2S_SUBSEASONAL_BIAS_SCALE_MM"] = str(
        metadata.get("subseasonal_bias_loss_scale_mm", 5.0))
    env["S2S_SUBSEASONAL_LOCAL_REGRET_WEIGHT"] = str(
        metadata.get("subseasonal_local_regret_weight", 0.0))
    env["S2S_SUBSEASONAL_LOCAL_REGRET_MARGIN_MM_DAY"] = str(
        metadata.get("subseasonal_local_regret_margin_mm_day", .25))
    env["S2S_SUBSEASONAL_WET_FRACTION_WEIGHT"] = str(
        metadata.get("subseasonal_wet_fraction_loss_weight", 0.0))
    env["S2S_SUBSEASONAL_WET_AMOUNT_WEIGHT"] = str(
        metadata.get("subseasonal_wet_amount_loss_weight", 0.0))
    env["S2S_SUBSEASONAL_OCCURRENCE_WEIGHT"] = str(
        metadata.get("subseasonal_occurrence_loss_weight", 0.0))
    env["S2S_SUBSEASONAL_FSS_WEIGHT"] = str(
        metadata.get("subseasonal_fss_loss_weight", 0.0))
    env["S2S_SUBSEASONAL_PROBABILITY_WEIGHT"] = str(
        metadata.get("subseasonal_probability_loss_weight", .2))
    env["S2S_MEMBER_CRPS_WEIGHT"] = str(
        metadata.get("member_crps_loss_weight", .05))
    env["S2S_MEMBER_PROBABILITY_BANDWIDTH_MM"] = str(
        metadata.get("member_probability_bandwidth_mm", 1.0))
    env["S2S_MEMBER_PROBABILITY_SPREAD_FRACTION"] = str(
        metadata.get("member_probability_spread_fraction", .15))
    env["S2S_SUBSEASONAL_STRONG_AMOUNT_WEIGHT"] = str(
        metadata.get("subseasonal_strong_amount_loss_weight", 0.0))
    env["S2S_SUBSEASONAL_INTENSITY_WEIGHT"] = str(
        metadata.get("subseasonal_intensity_loss_weight", .05))
    env["S2S_RISK_LOG_LOSS_WEIGHT"] = str(
        metadata.get("risk_log_loss_weight", .05))
    env["S2S_RISK_BSS_WEIGHT"] = str(
        metadata.get("risk_bss_loss_weight", 0.0))
    env["S2S_RISK_RANK_LOSS_WEIGHT"] = str(
        metadata.get("risk_rank_loss_weight", .05))
    env["S2S_RISK_BACKBONE_GRADIENT_SCALE"] = str(
        metadata.get("risk_backbone_gradient_scale", .05))
    env["S2S_RISK_MINIMUM_GATE"] = str(metadata.get("risk_minimum_gate", .35))
    env["S2S_RISK_SPATIAL_RESIDUAL_MAX"] = str(
        metadata.get("risk_spatial_residual_max", .20))
    env["S2S_RISK_SPREAD_WEIGHT"] = str(
        metadata.get("risk_spread_loss_weight", 0.0))
    env["S2S_RISK_MINIMUM_SPREAD_RATIO"] = str(
        metadata.get("risk_minimum_spread_ratio", .30))
    env["S2S_RISK_SPREAD_SKILL_TEMPERATURE"] = str(
        metadata.get("risk_spread_skill_temperature", .005))
    env["S2S_RISK_KERNEL_DRESSING"] = str(int(
        metadata.get("risk_kernel_dressing", False)))
    env["S2S_RISK_KERNEL_BANDWIDTH_FRACTION"] = str(
        metadata.get("risk_kernel_bandwidth_fraction", .15))
    env["S2S_RISK_KERNEL_MIN_BANDWIDTH_MM"] = str(
        metadata.get("risk_kernel_min_bandwidth_mm", .5))
    env["S2S_ORDINAL_DISTRIBUTION"] = str(int(
        metadata.get("ordinal_distribution_enabled", False)))
    env["S2S_RISK_MULTICLASS_LOG_WEIGHT"] = str(
        metadata.get("risk_multiclass_log_loss_weight", .25))
    env["S2S_CONDITIONAL_AMOUNT_OBSERVATION_WEIGHT"] = str(
        metadata.get("conditional_amount_observation_weight", .05))
    env["S2S_CONDITIONAL_AMOUNT_MAX_ADJUSTMENT_MM"] = str(
        metadata.get("conditional_amount_max_adjustment_mm", 8.0))
    env["S2S_AMOUNT_BIAS_CALIBRATION"] = str(int(
        metadata.get("amount_bias_calibration_enabled", False)))
    env["S2S_AMOUNT_BIAS_CALIBRATION_SAMPLES"] = str(
        metadata.get("amount_bias_calibration_samples", 72))
    env["S2S_AMOUNT_BIAS_CALIBRATION_MAX_ABS_MM"] = str(
        metadata.get("amount_bias_calibration_max_abs_mm", 4.0))
    env["S2S_WEEKLY_BIAS_ANCHOR"] = str(int(
        metadata.get("weekly_bias_anchor_enabled", False)))
    env["S2S_REGIONAL_MEAN_CHANGE_LIMIT_MM"] = str(
        metadata.get("regional_mean_change_limit_mm", .10))
    env.update(metadata.get('effective_environment', {}))
    ablation = metadata.get('location_ablation')
    checkpoint = run / "models" / metadata.get(
        'inference_checkpoint', 'last_trained.pt' if ablation else 'best_candidate.pt')
    baseline_nc = run / "predictions" / "global_corrected.nc"
    nc_file = baseline_nc
    if args.postprocess_25mm:
        if not metadata.get('rain_redistribution_enabled'):
            parser.error("--postprocess-25mm requires a constrained rainfall redistribution run")
        if not baseline_nc.is_file():
            raise FileNotFoundError(f'Original prediction required for comparison: {baseline_nc}')
        nc_file = baseline_nc.parent / "postprocessed_25mm" / baseline_nc.name
    daily_event = metadata.get('daily_event_30mm') if args.daily_event_30mm or args.holdout_2022_2023 else None
    if (args.daily_event_30mm or args.holdout_2022_2023) and not daily_event:
        parser.error("The selected run was not created with --daily-event-30mm")
    if args.holdout_2022_2023 and daily_event.get('swap_leads_inclusive') != [15, 42]:
        parser.error("Select the existing run configured for D15–42 probability swaps")
    env.update(S2S_MODEL_CHECKPOINT=str(checkpoint), S2S_NC_OUTPUT_DIR=str(nc_file.parent),
               S2S_INFERENCE_POSTPROCESS_25MM=str(int(args.postprocess_25mm)))
    for key in ('S2S_DAILY_EVENT_30MM_CHECKPOINT', 'S2S_DAILY_EVENT_30MM_ENABLED',
                'S2S_PROBABILITY_SWAP_30MM', 'S2S_TEMPORAL_ALLOCATION_CHECKPOINT',
                'S2S_TEMPORAL_ALLOCATION_ARM', 'S2S_GRIDCELL_SHARES_CHECKPOINT',
                'S2S_ADAPTIVE_CONCENTRATION_CHECKPOINT', 'S2S_JOINT_DAILY_RAIN_CHECKPOINT'):
        env.pop(key, None)
    if env.get('S2S_INFERENCE_SPLIT') == HOLDOUT_SPLIT:
        env.pop('S2S_INFERENCE_SPLIT')
    if ablation or metadata.get('rain_redistribution_enabled'):
        env.update(S2S_INFERENCE_SPLIT='test', S2S_LOCATION_DIAGNOSTICS='1')

    def execute(*command, **overrides):
        print("[Run]", sys.executable, *command, flush=True)
        subprocess.run([sys.executable, *command], cwd=ROOT, env={**env, **overrides}, check=True)

    def infer_to(destination, **overrides):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.infer-', dir=destination.parent) as pending:
            execute("infer_multivar.py", S2S_NC_OUTPUT_DIR=pending, **overrides)
            (Path(pending) / destination.name).replace(destination)

    print(f"[Pipeline] run={run}; channels={metadata['input_channels']}; stage={args.stage}", flush=True)
    if args.stage in ("all", "model", "train"):
        execute("check_data_split.py")
        execute("check_pipeline.py")
        execute("check_aux_reader.py")
        execute("check_climate_indices.py")
        execute("check_validation_policy.py")
        execute("check_risk_summary.py")
        execute("check_validation_metrics.py")
        execute("check_groupnorm.py")
        execute("check_temporal_unet.py")
        execute("check_weekly_allocation.py")
        execute("check_lead_adaptive.py")
        execute("check_member_correction.py")
        execute("check_direct_event_head.py")
        execute("check_weekly_rain_adapter.py")
        execute("check_truth_regrid.py")
        execute("check_multiscale.py")
        execute("train_multivar.py", "--ndevice", str(args.devices))
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    if args.stage in ("all", "model", "infer"):
        if not checkpoint.is_file() or not (checkpoint.parent / "normalization_params.npz").is_file():
            raise FileNotFoundError("Training checkpoint/normalization missing")
        if args.joint_daily_rain:
            if not metadata.get('rain_redistribution_enabled'):
                parser.error('--joint-daily-rain requires a constrained rainfall redistribution run')
            temporal = run / 'temporal_allocation' / str(args.temporal_experiment)
            shares = run / 'gridcell_shares' / str(args.shares_experiment)
            same_day_weights = temporal / 'models' / 'temporal_allocation.pt'
            same_day_nc = temporal / 'predictions' / 'same_day' / baseline_nc.name
            shares_nc = shares / 'predictions' / baseline_nc.name
            for required in (same_day_weights, same_day_nc, shares_nc):
                if not required.is_file():
                    raise FileNotFoundError(f'Joint daily rain requires the completed reference experiment: {required}')
            experiment = allocate_run(run / 'joint_daily_rain')
            print(f'[Joint daily rain] same-day={temporal}; shares={shares}; output={experiment}', flush=True)
            weights = experiment / 'models' / 'joint_daily_rain.pt'
            weights.parent.mkdir()
            with TemporaryDirectory(prefix='.fit-', dir=weights.parent) as pending:
                temporary_weights = Path(pending) / weights.name
                execute('train_joint_daily_rain.py', '--same-day', str(same_day_weights),
                        '--output', str(temporary_weights))
                temporary_weights.with_suffix('.json').replace(weights.with_suffix('.json'))
                temporary_weights.replace(weights)
            prediction = experiment / 'predictions' / baseline_nc.name
            infer_to(prediction, S2S_INFERENCE_SPLIT='test', S2S_INFERENCE_POSTPROCESS_25MM='1',
                     S2S_TEMPORAL_ALLOCATION_CHECKPOINT=str(same_day_weights), S2S_TEMPORAL_ALLOCATION_ARM='same_day',
                     S2S_JOINT_DAILY_RAIN_CHECKPOINT=str(weights))
            verification = experiment / 'verification'
            with TemporaryDirectory(prefix='.verify-', dir=experiment) as pending:
                report_path = Path(pending) / 'verification'
                execute('verify_joint_daily_rain.py', str(same_day_nc), str(shares_nc), str(prediction),
                        '--training', str(weights.with_suffix('.json')), '--output-dir', str(report_path))
                report_path.replace(verification)
            print(f'[Complete] joint daily rain: {verification}', flush=True)
        elif args.adaptive_concentration:
            if not metadata.get('rain_redistribution_enabled'):
                parser.error('--adaptive-concentration requires a constrained rainfall redistribution run')
            source = run / 'gridcell_shares' / str(args.shares_experiment)
            temporal = run / 'temporal_allocation' / str(args.temporal_experiment)
            same_day_weights = temporal / 'models' / 'temporal_allocation.pt'
            shares_weights = source / 'models' / 'gridcell_shares.pt'
            original_nc = source / 'predictions' / baseline_nc.name
            for required in (same_day_weights, shares_weights, original_nc):
                if not required.is_file():
                    raise FileNotFoundError(f'Adaptive concentration requires the completed parent experiment: {required}')
            experiment = allocate_run(run / 'adaptive_concentration')
            print(f'[Adaptive concentration] source={source}; output={experiment}', flush=True)
            weights = experiment / 'models' / 'adaptive_concentration.pt'
            weights.parent.mkdir()
            with TemporaryDirectory(prefix='.fit-', dir=weights.parent) as pending:
                temporary_weights = Path(pending) / weights.name
                execute('train_adaptive_concentration.py', '--same-day', str(same_day_weights),
                        '--shares', str(shares_weights), '--output', str(temporary_weights))
                temporary_weights.with_suffix('.json').replace(weights.with_suffix('.json'))
                temporary_weights.replace(weights)
            adaptive_nc = experiment / 'predictions' / baseline_nc.name
            infer_to(adaptive_nc, S2S_INFERENCE_SPLIT='test', S2S_INFERENCE_POSTPROCESS_25MM='1',
                     S2S_TEMPORAL_ALLOCATION_CHECKPOINT=str(same_day_weights), S2S_TEMPORAL_ALLOCATION_ARM='same_day',
                     S2S_GRIDCELL_SHARES_CHECKPOINT=str(shares_weights), S2S_ADAPTIVE_CONCENTRATION_CHECKPOINT=str(weights))
            verification = experiment / 'verification'
            with TemporaryDirectory(prefix='.verify-', dir=experiment) as pending:
                report_path = Path(pending) / 'verification'
                execute('verify_adaptive_concentration.py', str(original_nc), str(adaptive_nc),
                        '--training', str(weights.with_suffix('.json')), '--output-dir', str(report_path))
                report_path.replace(verification)
            print(f'[Complete] adaptive concentration: {verification}', flush=True)
        elif args.gridcell_shares:
            if not metadata.get('rain_redistribution_enabled'):
                parser.error('--gridcell-shares requires a constrained rainfall redistribution run')
            source = run / 'temporal_allocation' / str(args.temporal_experiment)
            same_day_weights = source / 'models' / 'temporal_allocation.pt'
            off_nc = source / 'predictions' / 'off' / baseline_nc.name
            same_day_nc = source / 'predictions' / 'same_day' / baseline_nc.name
            for required in (same_day_weights, off_nc, same_day_nc):
                if not required.is_file():
                    raise FileNotFoundError(f'Grid-cell shares require the completed temporal experiment: {required}')
            experiment = allocate_run(run / 'gridcell_shares')
            print(f'[Grid-cell shares] source={source}; output={experiment}', flush=True)
            weights = experiment / 'models' / 'gridcell_shares.pt'
            weights.parent.mkdir()
            with TemporaryDirectory(prefix='.fit-', dir=weights.parent) as pending:
                temporary_weights = Path(pending) / weights.name
                execute('train_gridcell_shares.py', '--same-day', str(same_day_weights), '--output', str(temporary_weights))
                temporary_weights.with_suffix('.json').replace(weights.with_suffix('.json'))
                temporary_weights.replace(weights)
            shares_nc = experiment / 'predictions' / baseline_nc.name
            infer_to(shares_nc, S2S_INFERENCE_SPLIT='test', S2S_INFERENCE_POSTPROCESS_25MM='1',
                     S2S_TEMPORAL_ALLOCATION_CHECKPOINT=str(same_day_weights),
                     S2S_TEMPORAL_ALLOCATION_ARM='same_day', S2S_GRIDCELL_SHARES_CHECKPOINT=str(weights))
            verification = experiment / 'verification'
            with TemporaryDirectory(prefix='.verify-', dir=experiment) as pending:
                report_path = Path(pending) / 'verification'
                execute('verify_gridcell_shares.py', str(off_nc), str(same_day_nc), str(shares_nc),
                        '--training', str(weights.with_suffix('.json')), '--output-dir', str(report_path))
                report_path.replace(verification)
            print(f'[Complete] grid-cell shares: {verification}', flush=True)
        elif args.temporal_allocation:
            if not metadata.get('rain_redistribution_enabled'):
                parser.error('--temporal-allocation requires an existing constrained rainfall redistribution run')
            experiment = allocate_run(run / 'temporal_allocation')
            print(f'[Temporal allocation] base={checkpoint}; output={experiment}', flush=True)
            weights = experiment / 'models' / 'temporal_allocation.pt'
            weights.parent.mkdir()
            with TemporaryDirectory(prefix='.fit-', dir=weights.parent) as pending:
                temporary_weights = Path(pending) / weights.name
                execute('train_temporal_allocation.py', '--output', str(temporary_weights))
                temporary_weights.with_suffix('.json').replace(weights.with_suffix('.json'))
                temporary_weights.replace(weights)
            arms = ('off', 'same_day', 'adjacent_day')
            predictions = [experiment / 'predictions' / arm / baseline_nc.name for arm in arms]
            for arm, path in zip(arms, predictions):
                infer_to(path, S2S_INFERENCE_SPLIT='test', S2S_INFERENCE_POSTPROCESS_25MM='1',
                         S2S_TEMPORAL_ALLOCATION_CHECKPOINT=str(weights), S2S_TEMPORAL_ALLOCATION_ARM=arm)
            verification = experiment / 'verification'
            with TemporaryDirectory(prefix='.verify-', dir=experiment) as pending:
                report_path = Path(pending) / 'verification'
                execute('verify_temporal_allocation.py', *(str(path) for path in predictions),
                        '--training', str(weights.with_suffix('.json')), '--output-dir', str(report_path))
                report_path.replace(verification)
            print(f'[Complete] temporal allocation: {verification}', flush=True)
        elif args.holdout_2022_2023:
            event_checkpoint = run / daily_event['checkpoint']
            if not event_checkpoint.is_file():
                raise FileNotFoundError(f'Independent evaluation requires existing weights: {event_checkpoint}')
            independent = allocate_run(run / HOLDOUT_SPLIT)
            print(f'[Independent evaluation] output={independent}', flush=True)
            inference_options = dict(S2S_INFERENCE_SPLIT=HOLDOUT_SPLIT,
                                     S2S_INFERENCE_POSTPROCESS_25MM='1',
                                     S2S_DAILY_EVENT_30MM_CHECKPOINT=str(event_checkpoint))
            off_nc = independent / 'off' / baseline_nc.name
            swap_nc = independent / 'swap' / baseline_nc.name
            infer_to(off_nc, S2S_DAILY_EVENT_30MM_ENABLED='0', **inference_options)
            infer_to(swap_nc, S2S_DAILY_EVENT_30MM_ENABLED='1',
                     S2S_PROBABILITY_SWAP_30MM='1', **inference_options)
            verification = independent / 'verification'
            with TemporaryDirectory(prefix='.verify-', dir=independent) as pending:
                report_path = Path(pending) / 'verification'
                execute("verify_holdout_30mm.py", str(off_nc), str(swap_nc),
                        "--output-dir", str(report_path))
                report_path.replace(verification)
            print(f'[Complete] independent 2022-2023: {verification}', flush=True)
        elif daily_event:
            event_checkpoint = run / daily_event['checkpoint']
            if not event_checkpoint.is_file():
                with TemporaryDirectory(prefix='.daily-event-', dir=checkpoint.parent) as pending:
                    pending_checkpoint = Path(pending) / event_checkpoint.name
                    execute("train_daily_event_30mm.py", "--output", str(pending_checkpoint))
                    pending_checkpoint.with_suffix('.json').replace(event_checkpoint.with_suffix('.json'))
                    pending_checkpoint.replace(event_checkpoint)
            if not baseline_nc.is_file():
                infer_to(baseline_nc)
            off_nc = run / daily_event['off']
            enabled_nc = run / daily_event['on']
            verification = run / daily_event['verification']
            if args.probability_swap_30mm:
                enabled_nc = run / daily_event.get('swap', 'predictions/daily_event_30mm/swap/global_corrected.nc')
                verification = run / daily_event.get('swap_verification', 'daily_event_30mm_swap_verification')
            inference_options = dict(S2S_INFERENCE_POSTPROCESS_25MM='1',
                                     S2S_DAILY_EVENT_30MM_CHECKPOINT=str(event_checkpoint))
            infer_to(off_nc, S2S_DAILY_EVENT_30MM_ENABLED='0', **inference_options)
            infer_to(enabled_nc, S2S_DAILY_EVENT_30MM_ENABLED='1',
                     S2S_PROBABILITY_SWAP_30MM=str(int(args.probability_swap_30mm)), **inference_options)
            execute("verify_daily_event_30mm.py", str(baseline_nc), str(off_nc), str(enabled_nc),
                    "--output-dir", str(verification))
        else:
            infer_to(nc_file)
        if args.postprocess_25mm:
            execute("verify_25mm_inference.py", str(baseline_nc), str(nc_file),
                    "--output-dir", str(run / "postprocess_25mm_verification"))
    if args.stage in ("all", "plot"):
        if not nc_file.is_file():
            raise FileNotFoundError(nc_file)
        execute("check_plot_csv.py")
        competition_args = ["competition_metrics.py", str(nc_file),
                            "--output-dir", str(run / "plots")]
        reference_npz = env.get("S2S_COMPETITION_REFERENCE_NPZ")
        if reference_npz:
            competition_args.extend(("--reference-npz", reference_npz))
        execute(*competition_args)
        if metadata.get("lead_adaptive_enabled", False):
            execute("plot_lead_adaptive_metrics.py", str(nc_file),
                    "--output-dir", str(run / "plots"))
        else:
            execute("plot_metrics_by_lead_time.py", str(nc_file),
                    "--output_dir", str(run / "plots"), "--max_days", "46")
    print(f"[Complete] {args.stage}: {run}", flush=True)


if __name__ == "__main__":
    main()
