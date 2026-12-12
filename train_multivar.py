"""训练 Day 1-46 次季节降水订正模型。"""
import argparse
from datetime import timedelta
import os
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

import config_server as config
from data.load_dataset_multivar import load_multivar_dataset
from data.climate_indices import CLIMATE_INDEX_NAMES, LEGACY_CLIMATE_INDEX_NAMES
from data.transposed_collate import precipitation_collate_fn
from modules.deterministic_correction import DeterministicCorrection
from modules.trainer import Trainer
from modules.lead_adaptive import fit_training_risk_thresholds

N_INPUT_CHANNELS = config.model_input_channels
MODEL_SUFFIX = f"-input{N_INPUT_CHANNELS}-lead{config.forecast_lead_time}"

parser = argparse.ArgumentParser()
parser.add_argument("--ndevice", type=int, required=True)
args = parser.parse_args()


def schedule_func(step):
    return 0.5 * (1 + np.cos(np.pi * step / config.n_step))


def main(rank, world_size):
    if config.run_number < 1:
        raise ValueError("Use run_pipeline.py or submit_model.sh to allocate an explicit run")
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(hours=6))

    train_ds, val_ds = load_multivar_dataset(config.data_config, evaluation_split="validation")
    risk_thresholds = None
    if config.lead_adaptive_enabled:
        if rank == 0:
            risk_thresholds = fit_training_risk_thresholds(
                train_ds, max_samples=config.risk_threshold_training_samples,
                spatial_radius=config.risk_threshold_spatial_radius)
        payload = [risk_thresholds]
        if world_size > 1:
            dist.broadcast_object_list(payload, src=0)
        risk_thresholds = payload[0]
        print(f"[Subseasonal target] shared D15-46 accumulated amount and ordered "
              f"probabilities; D1-14 auxiliary only; thresholds={risk_thresholds.shape}")
    if config.dual_decoder:
        schema = train_ds.input_metadata()
        if (schema.get("channels") != N_INPUT_CHANNELS
                or schema.get("tp_members") != config.tp_input_channels):
            raise ValueError("Dataset input schema does not match configured model channels")
        if len(schema["aux_normalization"]["names"]) != 29:
            raise ValueError("Atmospheric auxiliary schema must contain exactly 29 named fields")
        if config.climate_indices_enabled:
            climate_schema = schema.get("climate_indices", {})
            expected_names = (CLIMATE_INDEX_NAMES if N_INPUT_CHANNELS in (44, 45)
                              else LEGACY_CLIMATE_INDEX_NAMES)
            if (not climate_schema.get("enabled")
                    or tuple(climate_schema.get("names", ())) != expected_names):
                raise ValueError(
                    f"{N_INPUT_CHANNELS}-channel climate indices must be {expected_names}")
    print(f"[Architecture] temporal={config.temporal_enabled}; dilations={config.temporal_dilations}; "
          f"event_BCE_weight={config.event_loss_weight}; input_channels={N_INPUT_CHANNELS}")
    print(f"[Multiscale] weekly={config.weekly_enabled}; weekly_weight={config.weekly_loss_weight}; "
          f"weekly_csi5={config.weekly_csi5_loss_weight}; "
          f"weekly_fss={config.weekly_fss_loss_weight}; weekly_tail={config.weekly_tail_loss_weight}; "
          f"physical_event_objective={config.physical_event_objective}")
    print(f"[Mean/spatial] split_mean={config.split_mean}; candidate_guard={config.candidate_guard_enabled}")
    print(f"[Mean ablation] freeze_mean_head={config.freeze_mean_head}; seed=42; "
          "selection=balanced daily+subseasonal Pareto score")
    print(f"[Paper model] dual_decoder={config.dual_decoder}; "
          "precipitation decoder=local intensity; circulation decoder=background + events; "
          f"input={config.tp_input_channels} TP + 29 circulation + "
          f"{N_INPUT_CHANNELS - config.tp_input_channels - 29 if config.climate_indices_enabled else 0} "
          "initialization-time climate indices")
    print(f"[Ensemble set encoder] enabled={config.member_set_attention_enabled}; "
          f"heads={config.member_attention_heads}; conditioning=lead+grid coordinates; "
          "pooling=permutation invariant")
    print(f"[Weekly allocation] enabled={config.weekly_allocation_enabled}; "
          f"weekly_objective={config.weekly_objective_enabled}; "
          f"conditioned={config.weekly_conditioning_enabled}; "
          f"reweighting={config.allocation_reweighting_enabled}; "
          f"support_preserving={config.allocation_support_preserving_enabled}; "
          f"event_conditioned={config.event_conditioned_allocation_enabled}; "
          f"occurrence_scale={config.occurrence_log_weight_scale}; "
          f"heavy_scale={config.heavy_log_weight_scale}; "
          f"birth_max={config.event_birth_score_max_mm}mm; "
          f"hurdle_tail={config.hurdle_tail_allocation_enabled}; "
          f"support_shrink_max={config.support_shrink_max_mm}mm; "
          f"tail_concentration={config.tail_concentration_scale}; "
          f"deterministic_statistical_anchor={config.statistical_baseline_enabled}; "
          f"lead_gate={config.lead_correction_gating_enabled}; "
          f"lead_strengths={config.lead_correction_strengths}; "
          f"bias_anchor={config.weekly_bias_anchor_enabled}; "
          f"regional_limit={config.regional_mean_change_limit_mm}mm; "
          f"stability_weight={config.allocation_stability_loss_weight}; physical consistency=True")
    print(f"[Risk calibration] schema={config.probability_schema}; "
          f"rank_preserving={config.risk_rank_preserving_calibration}; "
          f"window_specific={config.risk_window_specific_calibration}; "
          f"rank_residual={config.risk_rank_residual_enabled}/"
          f"{config.risk_rank_residual_max}; "
          f"window_shrinkage_weight={config.risk_calibration_window_shrinkage_weight}; "
          f"statistical_probability={config.statistical_probability_calibration_enabled}; "
          f"ordinal_distribution={config.ordinal_distribution_enabled}; "
          f"dynamical_distribution={config.dynamical_distribution_enabled}; "
          f"multiclass_log_weight={config.risk_multiclass_log_loss_weight}; "
          f"conditional_amount_observation_weight={config.conditional_amount_observation_weight}; "
          f"rank_loss_weight={config.risk_rank_loss_weight}; "
          f"bss_loss_weight={config.risk_bss_loss_weight}; "
          "bss_definition=P80_per_window_climatology_0.20_clipped_at_minus_1; "
          f"backbone_gradient_scale={config.risk_backbone_gradient_scale}; "
          f"minimum_gate={config.risk_minimum_gate}; "
          f"spatial_residual_max={config.risk_spatial_residual_max}; "
          f"spread_floor={config.risk_minimum_spread_ratio}; "
          f"spread_weight={config.risk_spread_loss_weight}; "
          f"spread_skill_temperature={config.risk_spread_skill_temperature}; "
          f"kernel_dressing={config.risk_kernel_dressing}; "
          f"kernel_bandwidth={config.risk_kernel_bandwidth_fraction}/"
          f"{config.risk_kernel_min_bandwidth_mm}mm; "
          f"amount_bias_calibration={config.amount_bias_calibration_enabled}/"
          f"{config.amount_bias_calibration_samples}; "
          "window/threshold numerical calibration + bounded dynamical residual=D15-46")
    print(f"[Subseasonal safeguards] amount_weight={config.subseasonal_amount_loss_weight}; "
          f"bias_weight={config.subseasonal_bias_loss_weight}; "
          f"bias_scale={config.subseasonal_bias_loss_scale_mm}mm; "
          f"local_regret_weight={config.subseasonal_local_regret_weight}; "
          f"local_regret_margin={config.subseasonal_local_regret_margin_mm_day}mm/day; "
          f"wet_fraction_weight={config.subseasonal_wet_fraction_loss_weight}; "
          f"wet_amount_weight={config.subseasonal_wet_amount_loss_weight}; "
          f"occurrence_weight={config.subseasonal_occurrence_loss_weight}; "
          f"cumulative_fss_weight={config.subseasonal_fss_loss_weight}")
    print(f"[Scale decomposition] kernel=7 leads x 7x7 grid; "
          f"weight={config.decomposition_loss_weight}; "
          f"circulation_residual_max={config.circulation_residual_max}; "
          f"balanced_event_weight={config.event_loss_weight}")
    print(f"[Occurrence-intensity gate] enabled={config.confidence_gate_enabled}; "
          f"gate_min={config.confidence_gate_min}; confidence_weight={config.confidence_loss_weight}; "
          f"oracle_temperature={config.confidence_oracle_temperature}; "
          f"oracle_margin={config.confidence_oracle_margin}; "
          f"positive_residual_gate={config.occurrence_residual_gate_enabled}; "
          f"gate_power={config.occurrence_gate_power}; "
          f"occurrence_weight={config.occurrence_loss_weight}; "
          f"dry_amount_weight={config.dry_amount_loss_weight}; "
          f"intensity_weight={config.wet_intensity_loss_weight}; "
          f"support_fraction_weight={config.support_fraction_loss_weight}; "
          f"daily_tail_mass_weight={config.daily_tail_mass_loss_weight}; "
          f"heavy_multiplier={config.heavy_wet_multiplier}; "
          f"false_alarm_weight={config.false_alarm_weight}; "
          f"baseline_regret_weight={config.baseline_regret_loss_weight}; "
          f"regret_margin={config.baseline_regret_margin}; "
          f"regret_temperature={config.baseline_regret_temperature}")
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_ds) if world_size > 1 else None
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_ds, shuffle=False) if world_size > 1 else None
    train_dl = DataLoader(train_ds, batch_size=config.batch_size, shuffle=train_sampler is None,
                          sampler=train_sampler, collate_fn=precipitation_collate_fn, num_workers=0, pin_memory=False)
    val_dl = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, sampler=val_sampler,
                        collate_fn=precipitation_collate_fn, num_workers=0, pin_memory=False)

    model = DeterministicCorrection(
        simple_unet_dim=config.embed_dim, n_ensemble_channels=N_INPUT_CHANNELS,
        n_residual_channels=config.data_config["output_channel"], loss_type=config.loss_type,
        huber_delta=config.huber_delta, use_ensemble_spread=config.use_ensemble_spread,
        pred_mode=config.pred_mode, clip_noise=config.clip_noise, aux_loss=config.aux_loss,
        residual_blend_weight=config.residual_blend_weight, max_abs_residual_norm=config.max_abs_residual_norm,
        positive_residual_clip_value=config.positive_residual_clip_value,
        negative_residual_clip_value=config.negative_residual_clip_value,
        forecast_min=train_ds.forecast_min, forecast_max=train_ds.forecast_max,
        truth_min=train_ds.truth_min, truth_max=train_ds.truth_max,
        use_pimd=config.use_pimd, pimd_num_branches=config.pimd_num_branches,
        pimd_temperature=config.pimd_temperature, pimd_entropy_loss_weight=config.pimd_entropy_loss_weight,
        use_lead_time_encoding=config.use_lead_time_encoding,
        max_lead_time=config.forecast_lead_time,
        norm_type=config.norm_type, norm_groups=config.norm_groups,
        temporal_enabled=config.temporal_enabled,
        temporal_dilations=config.temporal_dilations,
        event_loss_weight=config.event_loss_weight,
        weekly_enabled=config.weekly_enabled,
        weekly_loss_weight=config.weekly_loss_weight,
        weekly_loss_scale_mm=config.weekly_loss_scale_mm,
        weekly_csi5_loss_weight=config.weekly_csi5_loss_weight,
        weekly_fss_loss_weight=config.weekly_fss_loss_weight,
        weekly_tail_loss_weight=config.weekly_tail_loss_weight,
        physical_event_objective=config.physical_event_objective,
        split_mean=config.split_mean,
        freeze_mean_head=config.freeze_mean_head,
        mean_land_mask=(torch.nn.functional.interpolate(
            torch.as_tensor(train_ds.land_mask, dtype=torch.float32)[None, None],
            size=(len(train_ds.forecast_lats_region), len(train_ds.forecast_lons_region)),
            mode="nearest")[0, 0].tolist() if config.split_mean else None),
        dual_decoder=config.dual_decoder,
        n_tp_members=config.tp_input_channels,
        n_auxiliary_channels=config.auxiliary_input_channels,
        circulation_residual_max=config.circulation_residual_max,
        decomposition_loss_weight=config.decomposition_loss_weight,
        confidence_gate_enabled=config.confidence_gate_enabled,
        confidence_gate_min=config.confidence_gate_min,
        confidence_loss_weight=config.confidence_loss_weight,
        confidence_oracle_temperature=config.confidence_oracle_temperature,
        confidence_oracle_margin=config.confidence_oracle_margin,
        occurrence_residual_gate_enabled=config.occurrence_residual_gate_enabled,
        occurrence_gate_power=config.occurrence_gate_power,
        occurrence_loss_weight=config.occurrence_loss_weight,
        dry_amount_loss_weight=config.dry_amount_loss_weight,
        wet_intensity_loss_weight=config.wet_intensity_loss_weight,
        heavy_wet_multiplier=config.heavy_wet_multiplier,
        false_alarm_weight=config.false_alarm_weight,
        weekly_allocation_enabled=config.weekly_allocation_enabled,
        weekly_conditioning_enabled=config.weekly_conditioning_enabled,
        allocation_reweighting_enabled=config.allocation_reweighting_enabled,
        allocation_support_preserving_enabled=config.allocation_support_preserving_enabled,
        event_conditioned_allocation_enabled=config.event_conditioned_allocation_enabled,
        occurrence_log_weight_scale=config.occurrence_log_weight_scale,
        heavy_log_weight_scale=config.heavy_log_weight_scale,
        event_birth_score_max_mm=config.event_birth_score_max_mm,
        hurdle_tail_allocation_enabled=config.hurdle_tail_allocation_enabled,
        support_shrink_max_mm=config.support_shrink_max_mm,
        tail_concentration_scale=config.tail_concentration_scale,
        lead_correction_gating_enabled=config.lead_correction_gating_enabled,
        lead_correction_days=config.lead_correction_days,
        lead_correction_strengths=config.lead_correction_strengths,
        support_fraction_loss_weight=config.support_fraction_loss_weight,
        daily_tail_mass_loss_weight=config.daily_tail_mass_loss_weight,
        weekly_bias_anchor_enabled=config.weekly_bias_anchor_enabled,
        regional_mean_change_limit_mm=config.regional_mean_change_limit_mm,
        allocation_stability_loss_weight=config.allocation_stability_loss_weight,
        weekly_objective_enabled=config.weekly_objective_enabled,
        member_set_attention_enabled=config.member_set_attention_enabled,
        member_attention_heads=config.member_attention_heads,
        baseline_regret_loss_weight=config.baseline_regret_loss_weight,
        baseline_regret_margin=config.baseline_regret_margin,
        baseline_regret_temperature=config.baseline_regret_temperature,
        lead_adaptive_enabled=config.lead_adaptive_enabled,
        risk_thresholds=risk_thresholds,
        daily_auxiliary_loss_weight=config.daily_auxiliary_loss_weight,
        subseasonal_amount_loss_weight=config.subseasonal_amount_loss_weight,
        subseasonal_bias_loss_weight=config.subseasonal_bias_loss_weight,
        subseasonal_bias_loss_scale_mm=config.subseasonal_bias_loss_scale_mm,
        subseasonal_local_regret_weight=config.subseasonal_local_regret_weight,
        subseasonal_local_regret_margin_mm_day=(
            config.subseasonal_local_regret_margin_mm_day),
        subseasonal_wet_fraction_loss_weight=(
            config.subseasonal_wet_fraction_loss_weight),
        subseasonal_wet_amount_loss_weight=(
            config.subseasonal_wet_amount_loss_weight),
        subseasonal_occurrence_loss_weight=config.subseasonal_occurrence_loss_weight,
        subseasonal_fss_loss_weight=config.subseasonal_fss_loss_weight,
        subseasonal_strong_csi_loss_weight=(
            config.subseasonal_strong_csi_loss_weight),
        subseasonal_tp_loss_weight=config.subseasonal_tp_loss_weight,
        subseasonal_probability_loss_weight=config.subseasonal_probability_loss_weight,
        subseasonal_intensity_loss_weight=config.subseasonal_intensity_loss_weight,
        risk_log_loss_weight=config.risk_log_loss_weight,
        risk_bss_loss_weight=config.risk_bss_loss_weight,
        risk_rank_loss_weight=config.risk_rank_loss_weight,
        risk_backbone_gradient_scale=config.risk_backbone_gradient_scale,
        risk_rank_preserving_calibration=config.risk_rank_preserving_calibration,
        risk_window_specific_calibration=config.risk_window_specific_calibration,
        risk_rank_residual_enabled=config.risk_rank_residual_enabled,
        risk_rank_residual_max=config.risk_rank_residual_max,
        member_correction_enabled=config.member_correction_enabled,
        direct_event_enabled=config.direct_event_enabled,
        direct_event_amount_adapter_enabled=(
            config.direct_event_amount_adapter_enabled),
        direct_event_amount_adapter_max_mm=(
            config.direct_event_amount_adapter_max_mm),
        separate_location_intensity=config.separate_location_intensity,
        daily_heavy_event_loss_weight=config.daily_heavy_event_loss_weight,
        rain_redistribution_enabled=config.rain_redistribution_enabled,
        member_crps_loss_weight=config.member_crps_loss_weight,
        member_probability_bandwidth_mm=config.member_probability_bandwidth_mm,
        member_probability_spread_fraction=config.member_probability_spread_fraction,
        subseasonal_strong_amount_loss_weight=(
            config.subseasonal_strong_amount_loss_weight),
        risk_calibration_window_shrinkage_weight=(
            config.risk_calibration_window_shrinkage_weight),
        statistical_probability_calibration_enabled=
            config.statistical_probability_calibration_enabled,
        risk_minimum_gate=config.risk_minimum_gate,
        risk_spatial_residual_max=config.risk_spatial_residual_max,
        risk_spread_loss_weight=config.risk_spread_loss_weight,
        risk_minimum_spread_ratio=config.risk_minimum_spread_ratio,
        risk_spread_skill_temperature=config.risk_spread_skill_temperature,
        risk_kernel_dressing=config.risk_kernel_dressing,
        risk_kernel_bandwidth_fraction=config.risk_kernel_bandwidth_fraction,
        risk_kernel_min_bandwidth_mm=config.risk_kernel_min_bandwidth_mm,
        ordinal_distribution_enabled=config.ordinal_distribution_enabled,
        dynamical_distribution_enabled=config.dynamical_distribution_enabled,
        risk_multiclass_log_loss_weight=config.risk_multiclass_log_loss_weight,
        conditional_amount_observation_weight=
            config.conditional_amount_observation_weight,
        conditional_amount_max_adjustment_mm=
            config.conditional_amount_max_adjustment_mm,
        amount_bias_calibration_enabled=config.amount_bias_calibration_enabled,
        amount_bias_calibration_max_abs_mm=
            config.amount_bias_calibration_max_abs_mm,
    ).to(rank)
    # Direct residual starts at its physical anchor before learning corrections.
    if config.target_schema in ("ensemble_direct_v1", "deterministic_calibrated_direct_v1",
                                 "deterministic_lead_adaptive_v2",
                                 "deterministic_lead_adaptive_v3",
                                 "subseasonal_distribution_v1",
                                 "subseasonal_distribution_v2",
                                 "subseasonal_distribution_v3",
                                 "subseasonal_distribution_v4",
                                 "subseasonal_ordinal_distribution_v5",
                                 "subseasonal_dynamical_distribution_v6",
                                 "subseasonal_calibrated_distribution_v7",
                                 "subseasonal_hybrid_statistical_v8"):
        # Distributional schemas retain the zero-residual physical anchor;
        # their categorical probability path starts from the ensemble prior.
        heads = ([branch.branch[-1] for branch in model.simple_unet.pimd.branches]
                 if model.simple_unet.pimd is not None else [model.simple_unet.outc.conv])
        for head in heads:
            torch.nn.init.zeros_(head.weight)
            if head.bias is not None:
                torch.nn.init.zeros_(head.bias)
        print(f"[Target] {config.target_schema}: physical anchor + direct mm residual; zero-initialized heads")
    model = DDP(model, device_ids=[rank],
                find_unused_parameters=(config.member_correction_enabled
                                        or config.direct_event_enabled))
    model_name = f"{config.model_name}{MODEL_SUFFIX}"
    results_folder = os.path.join(config.current_run_dir, "models")
    trainer = Trainer(
        rank=rank, diffusion_model=model, train_dl=train_dl, val_dl=val_dl,
        sample_num_of_frame=config.init_num_of_frame + 1, init_num_of_frame=config.init_num_of_frame,
        scheduler_function=schedule_func, scheduler_checkpoint_step=config.scheduler_checkpoint_step,
        ema_decay=config.ema_decay, train_lr=config.lr, train_num_steps=config.n_step,
        step_start_ema=config.ema_start_step, update_ema_every=config.ema_step,
        save_and_sample_every=config.log_checkpoint_step, results_folder=results_folder,
        tensorboard_dir=os.path.join(config.tensorboard_run_dir, model_name), model_name=model_name,
        val_num_of_batch=config.val_num_of_batch, optimizer=config.optimizer,
        dataset=train_ds, val_dataset=val_ds,
    )
    trainer.train()
    if rank == 0:
        print(f"[训练] 输入通道={N_INPUT_CHANNELS}: {config.tp_input_channels} TP + {config.auxiliary_input_channels} auxiliary fields")


if __name__ == "__main__":
    # All local workers must inherit the same rendezvous endpoint. A fixed
    # port collides when another job lands on the same compute node.
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    job_id = os.environ.get("SLURM_JOB_ID", str(config.run_number))
    os.environ.setdefault("MASTER_PORT", str(20000 + int(job_id) % 40000))
    port = int(os.environ["MASTER_PORT"])
    if not 1 <= port <= 65535:
        raise ValueError(f"MASTER_PORT must be in 1..65535, got {port}")
    print(f"[Distributed] rendezvous={os.environ['MASTER_ADDR']}:{port}; "
          f"job_id={job_id}", flush=True)
    if args.ndevice == 1:
        main(0, 1)
    else:
        mp.spawn(main, args=(args.ndevice,), nprocs=args.ndevice, join=True)
