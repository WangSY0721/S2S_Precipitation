"""Day 1-46 次季节降水模型推理，输入配置和辅助统计量来自检查点。"""
import os

import numpy as np
import torch

import config_server as config
import infer_global_correction as inference_engine
from data.load_dataset_multivar import load_holdout_dataset, load_multivar_dataset
from data.climate_indices import CLIMATE_INDEX_NAMES, LEGACY_CLIMATE_INDEX_NAMES
from modules.deterministic_correction import DeterministicCorrection
from data_split_policy import HOLDOUT_SPLIT, TRAIN_END, VALIDATION_END

def _checkpoint_path():
    path = os.environ.get("S2S_MODEL_CHECKPOINT", "")
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("Set S2S_MODEL_CHECKPOINT to the trained .pt checkpoint")
    return path


def load_multivar_model():
    checkpoint_path = _checkpoint_path()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    schema = checkpoint.get("input_schema", {"channels": 10})
    config.model_input_channels = int(schema["channels"])
    config.tp_input_channels = int(schema.get("tp_members", 10))
    config.auxiliary_input_channels = config.model_input_channels - config.tp_input_channels
    config.data_config["img_channel"] = config.model_input_channels
    config.aux_normalization = schema.get("aux_normalization")
    climate_schema = schema.get("climate_indices", {})
    config.climate_indices_enabled = bool(climate_schema.get("enabled", False))
    config.climate_index_normalization = (
        {"names": climate_schema.get("names", ()),
         "mean": climate_schema.get("mean", ()),
         "std": climate_schema.get("std", ())}
        if config.climate_indices_enabled else None)
    config.deterministic_calibration = schema.get("deterministic_calibration")
    architecture = checkpoint.get("architecture", {"temporal_enabled": False})
    config.temporal_enabled = architecture.get("temporal_enabled", False)
    config.weekly_enabled = architecture.get("weekly_enabled", False)
    if config.model_input_channels in (39, 40, 42, 43, 44, 45) and config.aux_normalization is None:
        raise ValueError("Multivariable checkpoint lacks training auxiliary normalization")
    if config.model_input_channels in (42, 43, 44, 45) and not config.climate_indices_enabled:
        raise ValueError("Climate-index checkpoint lacks climate-index schema")
    if config.model_input_channels in (39, 40) and config.climate_indices_enabled:
        raise ValueError("39-channel checkpoint unexpectedly declares climate indices")
    if config.climate_indices_enabled:
        expected_names = (CLIMATE_INDEX_NAMES if config.model_input_channels in (44, 45)
                          else LEGACY_CLIMATE_INDEX_NAMES)
        if tuple(climate_schema.get("names", ())) != expected_names:
            raise ValueError(
                f"Checkpoint climate-index order must be {expected_names}")
    config.target_schema = checkpoint.get("target_schema", "legacy_anomaly")
    config.probability_schema = checkpoint.get(
        "probability_schema", "legacy_checkpoint_architecture")
    config.dynamical_distribution_enabled = (
        config.probability_schema == "subseasonal_dynamical_distribution_v6"
        or config.target_schema in (
            "subseasonal_dynamical_distribution_v6",
            "subseasonal_calibrated_distribution_v7"))
    split = checkpoint.get("data_split", {})
    if (split.get("train_end"), split.get("validation_end")) != (TRAIN_END, VALIDATION_END):
        raise ValueError("Checkpoint split must be train 2004-2019 / validation 2020-2021")
    config.checkpoint_selection = checkpoint.get("selection", {})
    config.checkpoint_step = int(checkpoint.get("step", -1))
    if config.target_schema not in (
            "legacy_anomaly", "ensemble_direct_v1", "deterministic_calibrated_direct_v1",
            "deterministic_lead_adaptive_v2", "deterministic_lead_adaptive_v3",
            "subseasonal_distribution_v1", "subseasonal_distribution_v2",
            "subseasonal_distribution_v3", "subseasonal_distribution_v4",
            "subseasonal_ordinal_distribution_v5",
            "subseasonal_dynamical_distribution_v6",
            "subseasonal_calibrated_distribution_v7",
            "subseasonal_hybrid_statistical_v8"):
        raise ValueError(f"Unknown target schema: {config.target_schema}")
    config.statistical_baseline_enabled = (
        config.target_schema == "deterministic_calibrated_direct_v1")
    if config.statistical_baseline_enabled and config.deterministic_calibration is None:
        raise ValueError("Deterministic calibrated checkpoint lacks training-only calibration")
    # Old checkpoints have BN running buffers but no architecture metadata.
    metadata = checkpoint.get("normalization")
    if metadata is None:
        old_state = checkpoint.get("ema", checkpoint.get("model", {}))
        if not any(k.endswith("running_mean") for k in old_state):
            raise ValueError("Checkpoint lacks normalization metadata and BN buffers")
        metadata = {"type": "batch", "groups": 8}
    model = DeterministicCorrection(
        simple_unet_dim=config.embed_dim, n_ensemble_channels=config.model_input_channels,
        n_residual_channels=config.data_config["output_channel"], loss_type=config.loss_type,
        huber_delta=config.huber_delta, use_ensemble_spread=config.use_ensemble_spread,
        pred_mode=config.pred_mode, clip_noise=config.clip_noise, aux_loss=config.aux_loss,
        residual_blend_weight=config.residual_blend_weight, max_abs_residual_norm=config.max_abs_residual_norm,
        positive_residual_clip_value=config.positive_residual_clip_value,
        negative_residual_clip_value=config.negative_residual_clip_value,
        use_pimd=config.use_pimd, pimd_num_branches=config.pimd_num_branches,
        pimd_temperature=config.pimd_temperature, pimd_entropy_loss_weight=config.pimd_entropy_loss_weight,
        use_lead_time_encoding=config.use_lead_time_encoding,
        max_lead_time=config.forecast_lead_time,
        norm_type=metadata["type"], norm_groups=metadata["groups"],
        **architecture,
    ).to(inference_engine.DEVICE)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in checkpoint["model"].items()}
    # Replay v6 checkpoints with the v7 calibrator representation.  Repeating
    # the old shared slope/intercept over all windows and thresholds is
    # algebraically identical to the old transform, while new v7 checkpoints
    # already contain the expanded parameters and bypass this conversion.
    old_gate_key = "simple_unet.risk_calibration_gate_logit"
    new_slope_key = "simple_unet.risk_calibration_slope_logit"
    shift_key = "simple_unet.risk_calibration_shift"
    if old_gate_key in state and new_slope_key in model.state_dict():
        old_fraction = state.pop(old_gate_key).float().sigmoid()
        minimum = float(model.risk_minimum_gate)
        old_slope = minimum + (1.0-minimum)*old_fraction
        new_fraction = ((old_slope-minimum)
                        / (model.simple_unet.risk_calibration_max_slope-minimum))
        new_logit = torch.logit(new_fraction.clamp(1e-6, 1-1e-6))
        state[new_slope_key] = new_logit.expand_as(
            model.state_dict()[new_slope_key]).clone()
        if shift_key in state and state[shift_key].numel() == 1:
            state[shift_key] = state[shift_key].expand_as(
                model.state_dict()[shift_key]).clone()
    # v4 introduced persistent post-processing buffers.  Older checkpoints
    # remain inference-compatible by receiving the neutral (disabled) state.
    neutral_state = model.state_dict()
    for key in ('amount_bias_correction_mm', 'amount_bias_calibration_fitted'):
        if key not in state:
            state[key] = neutral_state[key]
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"[模型] checkpoint loaded; input channels={config.model_input_channels}: {checkpoint_path}")
    print(f"[Evaluation] weights=model; target_schema={config.target_schema}")
    if "selection" in checkpoint:
        print(f"[Selection] {checkpoint['selection']}")
    return model


def load_multivar_data(data_config, evaluation_split="validation"):
    checkpoint_statistics = dict(
        aux_normalization=getattr(config, "aux_normalization", None),
        deterministic_calibration=getattr(config, "deterministic_calibration", None),
        climate_index_normalization=getattr(
            config, "climate_index_normalization", None),
    )
    if evaluation_split == HOLDOUT_SPLIT:
        return load_holdout_dataset(data_config, **checkpoint_statistics)
    return load_multivar_dataset(data_config, evaluation_split=evaluation_split, **checkpoint_statistics)


if __name__ == "__main__":
    # 主推理脚本负责残差解码、NC 写入及指标所需字段；这里只替换模型与数据集工厂。
    inference_engine.load_model = load_multivar_model
    inference_engine.load_dataset = load_multivar_data
    inference_engine.main()
