"""
infer_global_correction.py - 使用主工程模型对全球数据做推理

该脚本加载主工程训练好的DeterministicCorrection模型，对全球范围的ECMWF预报数据做订正推理，
将结果保存为NC文件，供plot_metrics_by_lead_time.py使用。

运行方法：python infer_global_correction.py
"""
import os
import sys
import numpy as np
import torch
import netCDF4 as nc
from torch.utils.data import DataLoader

# 添加主工程根目录到path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config_server as config
from modules.lead_adaptive import RISK_QUANTILES, RISK_WINDOWS, RISK_CATEGORY_COUNT
from modules.deterministic_correction import DeterministicCorrection
from modules.adaptive_concentration import (
    BEFORE_FIELD as ADAPTIVE_BEFORE_FIELD, EXPONENT_FIELD as ADAPTIVE_EXPONENT_FIELD,
    VERSION as ADAPTIVE_VERSION, AdaptiveConcentrationHead,
)
from modules.gridcell_shares import BASELINE_FIELD as SHARES_BASELINE_FIELD
from modules.gridcell_shares import LEADS as SHARE_LEADS, WINDOWS as SHARE_WINDOWS
from modules.gridcell_shares import captured_windows, load_frozen_share_head
from modules.joint_daily_rain import (
    BASELINE_FIELD as JOINT_BASELINE_FIELD, CONTROL_FIELD as JOINT_CONTROL_FIELD,
    EXCESS_FIELD as JOINT_EXCESS_FIELD, PROBABILITY_FIELD as JOINT_PROBABILITY_FIELD,
    LEAD_DIM as JOINT_LEAD_DIM, THRESHOLD_DIM as JOINT_THRESHOLD_DIM,
    THRESHOLDS as JOINT_THRESHOLDS, load_frozen_decoders,
)
from modules.rain_redistribution import (
    ALLOCATION_ARMS, ALLOCATION_CHECKPOINT_VERSION, DAILY_EVENT_CHECKPOINT_VERSION,
    DailyRainEventHead, TemporalAllocationHead, checkpoint_sha256,
)
from data.china_mask import china_mask
from data.rainfall_postprocess import POSTPROCESS_VERSION, apply_25mm_postprocessing
from data.rainfall_swap_30mm import (
    PAIR_DIGEST_FIELD, PROBABILITY_FIELD, SWAP_VERSION, apply_probability_swaps, swap_digest,
)
from data.transposed_collate import precipitation_collate_fn
from data.load_dataset_multivar import load_multivar_dataset as load_dataset
from data_split_policy import HOLDOUT_SPLIT
from data.temperature_verification import (
    DEFAULT_TEMPERATURE_TRUTH_DIR, kelvin_to_celsius,
    forecast_temperature_valid_dates, temperature_truth_index, truth_temperature)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 使用config中的region配置（中国区域），不再强制设置global
# config.data_config["region"] = "global"
# config.data_config["lat_range"] = (-90, 90)
# config.data_config["lon_range"] = (0, 360)

def load_model():
    raise RuntimeError("Use infer_multivar.py through run_pipeline.py; explicit checkpoint metadata is required")



def decode_residual(residual_prediction):
    """解码残差：将归一化空间的残差转换为mm空间的残差
    
    对称解码逻辑(与训练decode一致):
      positive = clamp(x, 0, 1) * pos_clip
      negative = clamp(x, -1, 0) * neg_clip
      最后 clamp(-max_abs, max_abs)
    
    返回归一化空间的残差，后续通过 denormalize_residual 转换为mm
    """
    pos_clip = float(getattr(config, "positive_residual_clip_value", 0.85))
    neg_clip = float(getattr(config, "negative_residual_clip_value", 1.2))
    max_abs = float(getattr(config, "max_abs_residual_norm", 1.0))
    
    positive = residual_prediction.clamp(min=0.0) * pos_clip
    negative = residual_prediction.clamp(max=0.0) * neg_clip
    residual_decoded = positive + negative
    residual_decoded = residual_decoded.clamp(min=-max_abs, max=max_abs)
    
    residual_blend = float(getattr(config, "residual_blend_weight", 1.0))
    result = residual_blend * residual_decoded.detach().cpu().numpy()
    
    # 诊断输出
    residual_np = residual_prediction.detach().cpu().numpy()
    pos_ratio = np.mean(residual_np > 0)
    neg_ratio = np.mean(residual_np < 0)
    pos_mean = np.mean(residual_np[residual_np > 0]) if pos_ratio > 0 else 0
    neg_mean = np.mean(residual_np[residual_np < 0]) if neg_ratio > 0 else 0
    print(f"[DIAG-RESIDUAL] 正残差比例={pos_ratio:.2%}, 均值={pos_mean:.4f}; 负残差比例={neg_ratio:.2%}, 均值={neg_mean:.4f}")
    print(f"[DIAG-RESIDUAL] 解码后(归一化空间): pos_clip={pos_clip}, neg_clip={neg_clip}, max_abs={max_abs}, result范围=[{result.min():.4f}, {result.max():.4f}]")
    
    return result


def main():
    print("=" * 80)
    print("全球数据订正推理脚本 - infer_global_correction.py")
    print("=" * 80)

    # 读取预报时效配置
    n_days = getattr(config, "forecast_lead_time", 10)
    print(f"[配置] 预报时效 n_days = {n_days} 天")

    # 加载模型
    model = load_model()

    # 加载数据集（全球）
    print("\n[数据] 加载全球数据集...")
    inference_split = os.environ.get("S2S_INFERENCE_SPLIT", "test").strip().lower()
    if inference_split not in {"train", "test", HOLDOUT_SPLIT}:
        raise ValueError(f"Invalid inference split: {inference_split}")
    holdout = inference_split == HOLDOUT_SPLIT
    postprocess = os.environ.get('S2S_INFERENCE_POSTPROCESS_25MM') == '1'
    redistributor = getattr(model, 'rain_redistributor', None)
    event_path = os.environ.get('S2S_DAILY_EVENT_30MM_CHECKPOINT')
    event_enabled = os.environ.get('S2S_DAILY_EVENT_30MM_ENABLED') == '1'
    probability_swap = os.environ.get('S2S_PROBABILITY_SWAP_30MM') == '1'
    allocation_path = os.environ.get('S2S_TEMPORAL_ALLOCATION_CHECKPOINT')
    allocation_arm = os.environ.get('S2S_TEMPORAL_ALLOCATION_ARM')
    shares_path = os.environ.get('S2S_GRIDCELL_SHARES_CHECKPOINT')
    adaptive_path = os.environ.get('S2S_ADAPTIVE_CONCENTRATION_CHECKPOINT')
    joint_path = os.environ.get('S2S_JOINT_DAILY_RAIN_CHECKPOINT')
    share_head = None
    adaptive_head = None
    daily_decoders = None
    location_decoder = redistributor or getattr(model.simple_unet, 'location_intensity', None)
    capture_location = ((postprocess or os.environ.get('S2S_LOCATION_DIAGNOSTICS') == '1')
                        and location_decoder is not None)
    if postprocess and (redistributor is None or inference_split == 'train'
                        or n_days != RISK_WINDOWS[-1][1]):
        raise ValueError('25 mm postprocessing requires D1–46 redistribution on an evaluation split')
    if event_enabled and not event_path:
        raise ValueError('Daily event inference requires a trained head checkpoint')
    if probability_swap and not (postprocess and event_enabled):
        raise ValueError('30 mm swaps require the 25 mm repair and the trained probability head')
    if holdout and not (postprocess and event_path and event_enabled == probability_swap):
        raise ValueError('Independent inference expects either the frozen 25 mm baseline or the frozen swap product')
    if allocation_path or allocation_arm:
        if (not allocation_path or allocation_arm not in ('off', *ALLOCATION_ARMS)
                or redistributor is None or not postprocess or inference_split != 'test'
                or event_path or event_enabled or probability_swap):
            raise ValueError('Temporal allocation requires its frozen development evaluation configuration')
        allocation_checkpoint = torch.load(allocation_path, map_location='cpu')
        trained = allocation_checkpoint['training']
        model_path = os.environ['S2S_MODEL_CHECKPOINT']
        allocation_base_digest = checkpoint_sha256(model_path)
        allocation_norm_digest = checkpoint_sha256(os.path.join(os.path.dirname(model_path), 'normalization_params.npz'))
        width = model.simple_unet.base_dim
        if (allocation_checkpoint['format_version'] != ALLOCATION_CHECKPOINT_VERSION
                or trained['base_checkpoint_sha256'] != allocation_base_digest
                or trained['training_normalization_sha256'] != allocation_norm_digest
                or trained['decoder_base_dim'] != width):
            raise ValueError('Temporal allocation weights do not match the frozen model and normalization')
        allocation_digest = checkpoint_sha256(allocation_path)
        if allocation_arm != 'off':
            head = TemporalAllocationHead(width, allocation_arm)
            head.load_state_dict(allocation_checkpoint['heads'][allocation_arm], strict=True)
            redistributor.temporal_allocation_head = head.to(DEVICE).eval()
    if shares_path or joint_path:
        if not (allocation_path and allocation_arm == 'same_day'):
            raise ValueError('Grid-cell daily decoders require the repaired same-day rainfall product')
        share_identity = dict(base_checkpoint_sha256=allocation_base_digest,
                              training_normalization_sha256=allocation_norm_digest,
                              temporal_allocation_checkpoint_sha256=allocation_digest,
                              base_checkpoint_step=int(config.checkpoint_step), decoder_base_dim=width)
    if joint_path:
        if shares_path or adaptive_path:
            raise ValueError('Joint daily rain inference expects the same-day baseline directly')
        daily_decoders = load_frozen_decoders(joint_path, share_identity, DEVICE)
        joint_digest = checkpoint_sha256(joint_path)
        joint_baselines, joint_controls, joint_probabilities, joint_excesses = [], [], [], []
    if shares_path:
        share_head = load_frozen_share_head(shares_path, share_identity, DEVICE)
        shares_digest = checkpoint_sha256(shares_path)
        shares_baselines = []
    if adaptive_path:
        if share_head is None:
            raise ValueError('Adaptive concentration requires a frozen grid-cell share checkpoint')
        adaptive = torch.load(adaptive_path, map_location='cpu')
        training = adaptive['training']
        if (adaptive['format_version'] != ADAPTIVE_VERSION
                or training['training_leads_inclusive'] != list(SHARE_LEADS)
                or training['gridcell_shares_checkpoint_sha256'] != shares_digest
                or any(training.get(key) != value for key, value in share_identity.items())):
            raise ValueError('Adaptive concentration checkpoint does not match the frozen share model')
        adaptive_head = AdaptiveConcentrationHead()
        adaptive_head.load_state_dict(adaptive['head'], strict=True)
        adaptive_head = adaptive_head.to(DEVICE).eval()
        adaptive_digest = checkpoint_sha256(adaptive_path)
        adaptive_baselines, adaptive_exponents = [], []
    capture_allocation = share_head is not None or daily_decoders is not None
    if event_path:
        if not postprocess:
            raise ValueError('Daily event pairing uses the same 25 mm postprocessing in both arms')
        event_checkpoint = torch.load(event_path, map_location='cpu')
        event_base_digest = checkpoint_sha256(os.environ['S2S_MODEL_CHECKPOINT'])
        if (event_checkpoint['format_version'] != DAILY_EVENT_CHECKPOINT_VERSION
                or event_checkpoint['training']['base_checkpoint_sha256'] != event_base_digest):
            raise ValueError('Daily event checkpoint does not match the frozen base')
        event_digest = checkpoint_sha256(event_path)
        if event_enabled:
            head = DailyRainEventHead()
            head.load_state_dict(event_checkpoint['head'], strict=True)
            redistributor.daily_event_head = head.to(DEVICE).eval()
            redistributor.daily_event_probability_only = probability_swap
    if holdout:
        train_dataset, evaluation_dataset = load_dataset(config.data_config, evaluation_split=HOLDOUT_SPLIT)
    else:
        train_dataset, evaluation_dataset = load_dataset(config.data_config)
    inference_dataset = train_dataset if inference_split == "train" else evaluation_dataset
    print(f"  训练集: {len(train_dataset)} 个样本")
    print(f"  评估集: {len(evaluation_dataset)} 个样本")
    lats = inference_dataset.forecast_lats_region if hasattr(inference_dataset, 'forecast_lats_region') else inference_dataset.forecast_lats
    lons = inference_dataset.forecast_lons_region if hasattr(inference_dataset, 'forecast_lons_region') else inference_dataset.forecast_lons
    land_mask = inference_dataset.land_mask
    if land_mask is not None:
        land_mask = land_mask.astype(np.float32)
        if land_mask.shape != (len(lats), len(lons)):
            from scipy.ndimage import zoom
            land_mask = (zoom(land_mask, (len(lats)/land_mask.shape[0],
                                        len(lons)/land_mask.shape[1]), order=0) > .5).astype(np.float32)
    if postprocess:
        if land_mask is None:
            raise ValueError('25 mm postprocessing requires the original land mask')
        postprocess_land = (land_mask > .5) & china_mask(lats, lons)
        before_postprocessing = []
    if probability_swap:
        swap_digests = []
    if capture_location:
        if inference_split == 'train':
            raise ValueError('Location diagnostics require an evaluation split')
        location_cells = np.flatnonzero(china_mask(inference_dataset.forecast_lats_region,
                                                 inference_dataset.forecast_lons_region))
        location_fields = {}
    temperature_truth_sources = None
    temperature_dates_by_init = {}
    missing_temperature_truth_dates = []
    export_temperature = not holdout and hasattr(inference_dataset, '_read_field')
    if export_temperature:
        temperature_dir = os.environ.get(
            'S2S_TEMPERATURE_TRUTH_DIR', DEFAULT_TEMPERATURE_TRUTH_DIR)
        if not os.path.isdir(temperature_dir):
            raise FileNotFoundError(f'Temperature truth directory missing: {temperature_dir}')
        temperature_truth_sources = temperature_truth_index(temperature_dir)
        for sample in inference_dataset.valid_samples:
            temperature_dates_by_init[sample['init_date']] = forecast_temperature_valid_dates(
                inference_dataset._find_aux_file(sample['init_date'], '2t'),
                getattr(config, 'forecast_lead_time', 46))
        required_dates = {date for dates in temperature_dates_by_init.values()
                          for date in dates}
        missing_temperature_truth_dates = sorted(
            required_dates - temperature_truth_sources.keys())
        if len(missing_temperature_truth_dates) == len(required_dates):
            raise FileNotFoundError(
                f'Temperature truth directory {temperature_dir} contains none of the '
                f'{len(required_dates)} forecast valid dates')
        if missing_temperature_truth_dates:
            print('[Temperature verification] WARNING: '
                  f'{len(missing_temperature_truth_dates)}/{len(required_dates)} '
                  'distinct forecast valid dates have no CRA 2t truth; '
                  f'first missing: {missing_temperature_truth_dates[:5]}. '
                  'Their temperature truth will be NaN and excluded from scores.',
                  flush=True)
        first_sample = inference_dataset.valid_samples[0]
        first_date = temperature_dates_by_init[first_sample['init_date']][0]
        first_available_date = min(required_dates & temperature_truth_sources.keys())
        truth_temperature(temperature_truth_sources[first_available_date],
            inference_dataset.forecast_lats_region,
            inference_dataset.forecast_lons_region)
        forecast_file = inference_dataset._find_aux_file(first_sample['init_date'], '2t')
        with nc.Dataset(forecast_file) as source:
            forecast_name = next((name for name in ('2t', 't2m')
                                  if name in source.variables), None)
            if forecast_name is None:
                raise KeyError(f'{forecast_file}: no deterministic 2t variable')
            forecast_units = getattr(source[forecast_name], 'units', '')
        forecast_probe = kelvin_to_celsius(
            inference_dataset._read_field(first_sample['init_date'], '2t')[0],
            forecast_units, forecast_file)
        if not np.isfinite(forecast_probe).any():
            raise ValueError(f'{forecast_file}: 2t forecast has no finite values')
        print(f'[Temperature verification] indexed {len(temperature_truth_sources)} '
              f'dates from {temperature_dir}; first ECMWF valid date {first_date}; '
              f'CRA date {first_available_date} readable '
              f'(precipitation first target {first_sample["target_dates"][0]})', flush=True)
    # The deterministic product does not need duplicated raw/corrected member
    # grids. Keep legacy behavior overridable, but make the new schema compact.
    default_save_members = (
        "0" if getattr(config, "target_schema", "") in
        ("deterministic_calibrated_direct_v1", "deterministic_lead_adaptive_v2",
         "deterministic_lead_adaptive_v3", "subseasonal_distribution_v1",
         "subseasonal_distribution_v2", "subseasonal_distribution_v3",
         "subseasonal_distribution_v4", "subseasonal_ordinal_distribution_v5",
         "subseasonal_dynamical_distribution_v6",
         "subseasonal_calibrated_distribution_v7",
         "subseasonal_hybrid_statistical_v8") else "1")
    save_members = os.environ.get(
        "S2S_SAVE_ENSEMBLE_MEMBERS", default_save_members) != "0"
    if getattr(config, 'probability_schema', '') in (
            'subseasonal_member_correction_v1', 'subseasonal_direct_event_v1'):
        save_members = True
    print(f"  本次推理数据: {inference_split}, {len(inference_dataset)} 个样本")
    print(f"  保存集合成员: {save_members}")
    
    # ========== 关键修复：加载训练时保存的归一化参数文件 ==========
    # 从训练结果目录加载normalization_params.npz，确保使用完全一致的forecast_min/max
    run_dir = config.current_run_dir
    checkpoint_path = os.environ.get("S2S_MODEL_CHECKPOINT", "")
    checkpoint_norm = os.path.join(os.path.dirname(checkpoint_path), "normalization_params.npz")
    norm_params_path = checkpoint_norm if os.path.isfile(checkpoint_norm) else os.path.join(run_dir, "normalization_params.npz")
    if holdout and not os.path.isfile(checkpoint_norm):
        raise FileNotFoundError(f'Independent inference requires saved training normalization: {checkpoint_norm}')
    
    if os.path.exists(norm_params_path):
        print(f"[归一化] 从文件加载训练时的归一化参数: {norm_params_path}")
        norm_data = np.load(norm_params_path)
        fc_min = float(norm_data["forecast_min"])
        fc_max = float(norm_data["forecast_max"])
        print(f"[归一化] fc_min={fc_min:.4f}, fc_max={fc_max:.4f}")

    else:
        print(f"[警告] 未找到归一化参数文件: {norm_params_path}")
        print(f"[警告] 使用训练集对象的参数作为fallback...")
        fc_min = float(train_dataset.forecast_min)
        fc_max = float(train_dataset.forecast_max)
        print(f"[归一化] fc_min={fc_min:.4f}, fc_max={fc_max:.4f}")

    # 必须在 DataLoader 首次取样前覆盖，保证推理 baseline/输入与训练参数完全一致。
    if holdout:
        if not np.allclose([fc_min, fc_max], [model.forecast_min.item(), model.forecast_max.item()]):
            raise ValueError('Training normalization and frozen model buffers disagree')
        normalization_digest = checkpoint_sha256(checkpoint_norm)
    for dataset in (train_dataset, evaluation_dataset):
        dataset.forecast_min = fc_min
        dataset.forecast_max = fc_max
    
    use_anomaly = bool(getattr(config, "use_anomaly", False))
    print(f"[归一化] use_anomaly={use_anomaly}")
    
    # 构建残差→mm的scale：训练时normalize使用forecast_min/max
    residual_scale = (fc_max - fc_min) / 2.0
    print(f"[归一化] residual_scale=(fc_max-fc_min)/2 = {residual_scale:.4f} mm/unit")

    # DataLoader
    val_dataloader = DataLoader(
        inference_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=precipitation_collate_fn,
        num_workers=0,
        pin_memory=False,
    )

    # 输出目录可通过 S2S_NC_OUTPUT_DIR 指定。
    env_output_dir = os.environ.get("S2S_NC_OUTPUT_DIR")
    if env_output_dir:
        output_dir = env_output_dir
    else:
        output_dir = getattr(config, "global_output_dir", None)
        if output_dir is None or not os.path.isabs(output_dir):
            output_dir = os.path.join(ROOT_DIR, "global_correction_results")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[输出] 结果保存到: {output_dir}")

    all_forecast = []
    all_corrected = []
    all_truth = []
    all_statistical_baseline = []
    all_raw_members = []
    all_corrected_members = []
    member_mean_max_residual = 0.0
    all_risk_probability = []
    all_ensemble_risk_probability = []
    all_risk_thresholds = []
    all_risk_category_probability = []
    all_ensemble_risk_category_probability = []
    all_risk_conditional_amount = []
    all_risk_distribution_expectation = []
    all_risk_events = []
    all_risk_valid = []
    sample_dates = []
    total = len(inference_dataset)

    print(f"\n[推理] 开始处理 {total} 个验证样本...")
    sample_count = 0

    # ===== 推理辅助诊断：按Day累计关键指标（便于后续分析）=====
    n_days_diag = n_days  # 诊断数组大小与预报时效一致
    # 零值保护：每天累计"被拦截的正残差"像素数 / 总格点数
    zp_blocked_total = np.zeros(n_days_diag, dtype=np.float64)    # (raw<0.2 & res>0) 被清零的数量
    zp_candidate_total = np.zeros(n_days_diag, dtype=np.float64)  # (raw<0.2) 总格点数
    strict_blocked_total = np.zeros(n_days_diag, dtype=np.float64)
    strict_candidate_total = np.zeros(n_days_diag, dtype=np.float64)
    # 成员级拦截
    member_zp_blocked_total = np.zeros(n_days_diag, dtype=np.float64)
    member_zp_candidate_total = np.zeros(n_days_diag, dtype=np.float64)
    # CSI@0.1 中间量: TP, FP, FN（truth>=0.1 为正例）
    csi_thr = 0.1
    raw_tp = np.zeros(n_days_diag, dtype=np.float64)
    raw_fp = np.zeros(n_days_diag, dtype=np.float64)
    raw_fn = np.zeros(n_days_diag, dtype=np.float64)
    cor_tp = np.zeros(n_days_diag, dtype=np.float64)
    cor_fp = np.zeros(n_days_diag, dtype=np.float64)
    cor_fn = np.zeros(n_days_diag, dtype=np.float64)
    # 成员补偿bias统计（tp - ensemble_mean）
    tp_ens_bias_sum = np.zeros(n_days_diag, dtype=np.float64)
    tp_ens_bias_abs_sum = np.zeros(n_days_diag, dtype=np.float64)
    tp_ens_bias_count = np.zeros(n_days_diag, dtype=np.float64)
    tp_ens_bias_pos_ratio_sum = np.zeros(n_days_diag, dtype=np.float64)

    for batch in val_dataloader:
        if sample_count % 10 == 0:
            print(f"  进度: {sample_count}/{total}")

        if isinstance(batch, dict):
            forecast = batch["forecast"].to(DEVICE)
            raw_forecast = batch["raw_forecast"][:, 0, 0, :, :].cpu().numpy()  # (T, H, W) 红线基准
            truth = batch["truth"].cpu().numpy()
            raw_truth = batch["raw_truth"][:, 0, 0, :, :].cpu().numpy() if "raw_truth" in batch else None
            raw_ensemble = batch["raw_ensemble"][:, 0, :, :, :].cpu().numpy() if "raw_ensemble" in batch else None  # (T, 10, H, W)
            raw_statistical_baseline = (
                batch["raw_baseline"][:, 0, 0, :, :].cpu().numpy()
                if "raw_baseline" in batch else raw_forecast)
        else:
            forecast = batch.to(DEVICE)
            raw_forecast = forecast[:, 0, 0, :, :].cpu().numpy()
            truth = forecast.cpu().numpy()
            raw_truth = None
            raw_ensemble = None
            raw_statistical_baseline = raw_forecast

        if len(forecast.shape) == 4:
            forecast = forecast.unsqueeze(2)

        # 模型推理
        if capture_location:
            location_decoder.diagnostic_windows = []
        if capture_allocation:
            allocation_windows = []
            redistributor.allocation_fit_windows = allocation_windows
        with torch.no_grad():
            try:
                residuals = model.sample(forecast, n_days,
                                         baseline_norm=batch['baseline'].to(forecast.device),
                                         forecast_context=batch.get('forecast_context'),
                                         raw_ensemble_mm=batch.get('raw_ensemble'))
            except Exception as e:
                print(f"[ERROR] 样本 {sample_count} 推理失败: {e}")
                import traceback
                traceback.print_exc()
                raise RuntimeError('Inference failed; refusing to publish a silent ensemble fallback') from e
            finally:
                if capture_allocation:
                    redistributor.allocation_fit_windows = None
        if capture_location:
            windows = location_decoder.diagnostic_windows
            location_decoder.diagnostic_windows = None
            late_days = n_days - RISK_WINDOWS[0][0]
            height, width = raw_forecast.shape[-2:]
            if not windows or sum(len(window['location_score']) for window in windows) != late_days:
                raise ValueError('Location diagnostics do not cover all D15–46 leads')
            for name in windows[0]:
                field = torch.cat([window[name][:, 0, 0] for window in windows])
                top, left = (field.shape[-2] - height)//2, (field.shape[-1] - width)//2
                field = field[:, top:top+height, left:left+width].cpu().numpy()
                location_fields.setdefault(name, []).append(
                    field.reshape(late_days, -1)[:, location_cells])

        if getattr(model, 'lead_adaptive_enabled', False):
            risk_probability = model.diagnostic_window_probabilities[:, 0].astype(np.float32)
            risk_thresholds = model.diagnostic_window_thresholds[:, 0].astype(np.float32)
            if (getattr(model, 'member_correction_enabled', False)
                    or getattr(model, 'direct_event_enabled', False)):
                ensemble_probability = model.diagnostic_window_ensemble_probabilities[
                    :, 0].astype(np.float32)
            else:
                member_windows = np.stack([
                    raw_ensemble[start:stop].sum(axis=0) for start, stop in RISK_WINDOWS])
                ensemble_probability = np.stack([
                    (member_windows >= risk_thresholds[:, q:q+1]).mean(axis=1)
                    for q in range(len(RISK_QUANTILES))], axis=1).astype(np.float32)
            if raw_truth is not None:
                truth_windows = np.stack([
                    raw_truth[start:stop].sum(axis=0) for start, stop in RISK_WINDOWS])
                risk_events = (truth_windows[:, None] >= risk_thresholds).astype(np.int8)
            else:
                risk_events = np.full(risk_probability.shape, -1, dtype=np.int8)
            all_risk_probability.append(risk_probability)
            all_ensemble_risk_probability.append(ensemble_probability)
            all_risk_thresholds.append(risk_thresholds)
            category_probability = getattr(
                model, 'diagnostic_window_category_probabilities', None)
            ensemble_category_probability = getattr(
                model, 'diagnostic_window_ensemble_category_probabilities', None)
            conditional_amount = getattr(
                model, 'diagnostic_window_conditional_amounts', None)
            distribution_expectation = getattr(
                model, 'diagnostic_window_distribution_expectation', None)
            if category_probability is not None:
                all_risk_category_probability.append(
                    category_probability[:, 0].astype(np.float32))
            if conditional_amount is not None:
                all_risk_conditional_amount.append(
                    conditional_amount[:, 0].astype(np.float32))
            if distribution_expectation is not None:
                all_risk_distribution_expectation.append(
                    distribution_expectation[:, 0, 0].astype(np.float32))
            if ensemble_category_probability is not None:
                all_ensemble_risk_category_probability.append(
                    ensemble_category_probability[:, 0].astype(np.float32))
                ensemble_probability = np.stack([
                    ensemble_category_probability[:, 0, q + 1:].sum(1)
                    for q in range(len(RISK_QUANTILES))], axis=1).astype(np.float32)
                all_ensemble_risk_probability[-1] = ensemble_probability
            all_risk_events.append(risk_events)
            all_risk_valid.append((risk_thresholds > .1).astype(np.int8))

        residuals_raw = residuals.cpu().numpy()
        if residuals_raw.ndim == 5:
            prediction_squeezed = residuals_raw[:, 0, 0, :, :]
        elif residuals_raw.ndim == 4:
            prediction_squeezed = residuals_raw[:, 0, :, :]
        else:
            prediction_squeezed = residuals_raw

        # 阶段诊断
        if sample_count == 0:
            print(f"[DIAG] residuals shape: {residuals.shape}")
            print(f"[DIAG] residuals_raw range: [{residuals_raw.min():.4f}, {residuals_raw.max():.4f}], mean={residuals_raw.mean():.4f}")
            print(f"[DIAG] raw_forecast shape: {raw_forecast.shape}, range: [{raw_forecast.min():.4f}, {raw_forecast.max():.4f}]")
            if raw_ensemble is not None:
                print(f"[DIAG] raw_ensemble shape: {raw_ensemble.shape}")

        # 解码残差（归一化空间 → 保持训练对称）
        residual_tensor = torch.as_tensor(prediction_squeezed, dtype=torch.float32)
        residual_norm = (model.decode_residual_prediction(residual_tensor).numpy()
                         if getattr(model, 'weekly_allocation_enabled', False)
                         else decode_residual(residual_tensor))

        # ===== BUG修复 #3：infer_global推理流程 - 与training/final_save/test目录完全对齐 =====
        # 原流程：residual_mm = residual_norm * scale → corrected_mm = raw_forecast_mm + residual_mm
        #   → 问题：线性归一化下forecast_norm和truth_norm使用相同参数，
        #     差residual_norm放大scale后直接加到mm空间等价，但距平模式下不完全等价！
        #     更致命的是：若forecast_min/max和truth_min/max不同（虽然我们是线性归一化但配置不同就会出问题）
        # 新流程（与trainer.py final_save / _apply_residual_correction完全一致）：
        #   1. tp_norm = dataset.normalize(raw_forecast_mm, "forecast")   → 归一化空间（和训练用相同的dataset.normalize）
        #   2. corrected_norm = tp_norm + residual_norm                   → 归一化空间加残差
        #   3. corrected_mm = dataset.denormalize(corrected_norm, "truth") → 统一denormalize回物理空间
        #   4. (距平模式) corrected_mm += clim_truth                       → 保持与final_save一致
        if "baseline" not in batch:
            raise KeyError("推理批次缺少逐目标日 forecast_anomaly 基准 baseline")
        tp_norm = batch["baseline"][:, 0, 0, :, :].cpu().numpy()
        corrected_norm = tp_norm + residual_norm  # 归一化空间内加残差
        corrected_mm = inference_dataset.denormalize(corrected_norm, "truth")  # 统一反归一化回mm

        # 距平模式：加回真值气候态（与final_save保持一致）
        if use_anomaly and "clim_truth" in batch:
            clim_truth_np = batch["clim_truth"][:, 0, 0, :, :].cpu().numpy()
            corrected_mm = corrected_mm + clim_truth_np

        # 降水量不能为负
        corrected_mm = np.maximum(corrected_mm, 0.0)
        if postprocess:
            # Use the precision and compact anchor that the offline replay read from NC.
            late = slice(RISK_WINDOWS[0][0], n_days)
            before = corrected_mm[:n_days].astype(np.float32)
            before_postprocessing.append(before)
            anchor = np.full((len(before[late]), postprocess_land.size), np.nan, dtype=np.float32)
            anchor[:, location_cells] = location_fields['location_anchor'][-1]
            anchor = anchor.reshape(before[late].shape)
            ensemble = np.moveaxis(raw_ensemble[late].astype(np.float32), 1, -1)
            corrected_mm = before.copy()
            corrected_mm[late] = apply_25mm_postprocessing(
                anchor, before[late], ensemble, postprocess_land, redistributor.tile_size, RISK_WINDOWS)
            if share_head is not None:
                shares_baselines.append(corrected_mm.copy())
                if adaptive_head is not None:
                    adaptive_before, sample_powers = corrected_mm.copy(), []
                with torch.no_grad():
                    for window, (start, stop) in zip(captured_windows(allocation_windows), SHARE_WINDOWS):
                        valid = (postprocess_land & np.isfinite(raw_forecast[start:stop])
                                 & np.isfinite(raw_ensemble[start:stop]).all(axis=1))
                        baseline = torch.as_tensor(corrected_mm[start:stop, None, None], device=DEVICE)
                        valid = torch.as_tensor(valid[:, None, None], device=DEVICE)
                        amount = share_head(window, baseline, valid)
                        if adaptive_head is not None:
                            adaptive_before[start:stop] = amount[:, 0, 0].cpu().numpy()
                            wet = valid.all(dim=0) & (amount.sum(dim=0) > 0.)
                            amount, power = adaptive_head(amount, window.rain.ensemble, valid)
                            sample_powers.append(power.masked_fill(~wet, float('nan'))[0, 0].cpu().numpy())
                        corrected_mm[start:stop] = amount[:, 0, 0].cpu().numpy()
                if adaptive_head is not None:
                    adaptive_baselines.append(adaptive_before)
                    adaptive_exponents.append(np.stack(sample_powers))
                del window, allocation_windows
            if daily_decoders is not None:
                joint_baselines.append(corrected_mm.copy())
                control = corrected_mm.copy()
                probabilities, excesses = [], []
                with torch.no_grad():
                    for window, (start, stop) in zip(captured_windows(allocation_windows), SHARE_WINDOWS):
                        valid = (postprocess_land & np.isfinite(raw_forecast[start:stop])
                                 & np.isfinite(raw_ensemble[start:stop]).all(axis=1))
                        baseline = torch.as_tensor(corrected_mm[start:stop, None, None], device=DEVICE)
                        valid = torch.as_tensor(valid[:, None, None], device=DEVICE)
                        amount_only, _, _ = daily_decoders[0](window, baseline, valid)
                        amount, logits, excess = daily_decoders[1](window, baseline, valid)
                        complete = valid.all(dim=0, keepdim=True)
                        control[start:stop] = amount_only[:, 0, 0].cpu().numpy()
                        corrected_mm[start:stop] = amount[:, 0, 0].cpu().numpy()
                        probabilities.append(logits.sigmoid().masked_fill(~complete, float('nan'))[:, 0].cpu().numpy())
                        excesses.append(excess.masked_fill(~complete, float('nan'))[:, 0, 0].cpu().numpy())
                joint_controls.append(control)
                joint_probabilities.append(np.concatenate(probabilities))
                joint_excesses.append(np.concatenate(excesses))
                del window, allocation_windows
            if probability_swap:
                probability = np.full((len(before[late]), postprocess_land.size), np.nan, dtype=np.float32)
                probability[:, location_cells] = location_fields[PROBABILITY_FIELD][-1]
                valid = postprocess_land & np.isfinite(raw_forecast[late]) & np.isfinite(ensemble).all(axis=-1)
                corrected_mm[late], pairs = apply_probability_swaps(
                    corrected_mm[late], anchor, probability.reshape(anchor.shape), valid,
                    redistributor.tile_size, redistributor.donor_fraction, redistributor.max_gain_mm_day,
                    RISK_WINDOWS)
                swap_digests.append(swap_digest(pairs))
        # No heuristic rain gating. Preserve the actual learned deterministic field.
        corrected_members_mm = None
        if getattr(model, 'member_correction_enabled', False):
            corrected_members_mm = model.diagnostic_corrected_members[:, 0].astype(np.float32)
        elif save_members:
            direct_residual_mm = corrected_mm - (
                raw_ensemble.mean(axis=1) if raw_ensemble is not None else raw_forecast)
            corrected_members_mm = (
                np.maximum(raw_ensemble + direct_residual_mm[:, None], 0)
                if raw_ensemble is not None else corrected_mm[:, None])

        # 获取日期
        init_date_val = batch.get("init_date", f"{sample_count:04d}")
        if isinstance(init_date_val, (list, tuple)):
            init_date_str = str(init_date_val[0])
        elif hasattr(init_date_val, 'tolist'):
            init_date_str = str(init_date_val.tolist()[0] if isinstance(init_date_val.tolist(), list) else init_date_val.tolist())
        else:
            init_date_str = str(init_date_val)
        sample_dates.append(init_date_str)

        # 截取天数（使用配置的预报时效）
        raw_forecast = raw_forecast[:n_days]
        if raw_truth is not None:
            raw_truth = raw_truth[:n_days]
        if raw_ensemble is not None:
            raw_ensemble = raw_ensemble[:n_days]
        corrected_mm = corrected_mm[:n_days]
        raw_statistical_baseline = raw_statistical_baseline[:n_days]
        if corrected_members_mm is not None:
            corrected_members_mm = corrected_members_mm[:n_days]
            if getattr(model, 'member_correction_enabled', False):
                mean_error = float(np.max(np.abs(
                    corrected_members_mm.mean(axis=1)-corrected_mm)))
                mean_tolerance = 1e-3 + 1e-5*float(np.max(np.abs(corrected_mm)))
                if not np.isfinite(mean_error) or mean_error > mean_tolerance:
                    raise ValueError(
                        f'Corrected member mean mismatch: {mean_error:.6g} mm/day')
                member_mean_max_residual = max(member_mean_max_residual, mean_error)

        if sample_count == 0:
            q = np.quantile(prediction_squeezed, [0.01, 0.05, 0.5, 0.95, 0.99])
            saturation = np.mean(np.abs(prediction_squeezed) >= 0.99)
            print(f"[DIAG] 模型残差分位数 q01/q05/q50/q95/q99={q.tolist()}")
            print(f"[DIAG] 模型残差 |x|>=0.99 饱和比例={saturation:.4%}")

        # ===== 推理辅助诊断：按lead_time累加关键统计量（便于下载.out后分析）=====
        try:
            T = raw_forecast.shape[0]
            # ---- 主零值保护拦截率（raw<0.2 且 residual>0 被清零的比例）----
            for t in range(min(T, n_days_diag)):
                rf = raw_forecast[t]
                cm = corrected_mm[t]
                res_mm = cm - rf
                n_pix = rf.size
                cand = np.sum(rf < 0.2)
                blk = np.sum((rf < 0.2) & (res_mm > 0))
                zp_candidate_total[t] += cand
                zp_blocked_total[t] += blk
                cand_s = np.sum(rf < 0.05)
                blk_s = np.sum((rf < 0.05) & (cm > 0) & (cm < 0.1))
                strict_candidate_total[t] += cand_s
                strict_blocked_total[t] += blk_s
            # ---- 成员级拦截率 ----
            if raw_ensemble is not None:
                for t in range(min(T, n_days_diag)):
                    re = raw_ensemble[t]  # (10, H, W)
                    residual_4d_t = (corrected_mm[t] - raw_forecast[t])
                    res = residual_4d_t[np.newaxis, :, :]
                    ens_mean = np.mean(re, axis=0, keepdims=True)
                    tp_ens_bias = raw_forecast[t][np.newaxis, :, :] - ens_mean
                    adj_res = res + tp_ens_bias  # (1, H, W)
                    cand_m = np.sum(re < 0.2)
                    blk_m = np.sum((re < 0.2) & (adj_res > 0))
                    member_zp_candidate_total[t] += cand_m
                    member_zp_blocked_total[t] += blk_m
                    # tp-ensemble bias统计
                    bias_arr = raw_forecast[t] - np.mean(re, axis=0)
                    pix = bias_arr.size
                    tp_ens_bias_sum[t] += np.sum(bias_arr)
                    tp_ens_bias_abs_sum[t] += np.sum(np.abs(bias_arr))
                    tp_ens_bias_count[t] += pix
                    tp_ens_bias_pos_ratio_sum[t] += np.mean(bias_arr > 0) * pix
            # ---- CSI@0.1 中间量 ----
            if raw_truth is not None:
                for t in range(min(T, n_days_diag)):
                    tru = raw_truth[t] >= csi_thr
                    fc_pos = raw_forecast[t] >= csi_thr
                    co_pos = corrected_mm[t] >= csi_thr
                    raw_tp[t] += np.sum(tru & fc_pos)
                    raw_fp[t] += np.sum((~tru) & fc_pos)
                    raw_fn[t] += np.sum(tru & (~fc_pos))
                    cor_tp[t] += np.sum(tru & co_pos)
                    cor_fp[t] += np.sum((~tru) & co_pos)
                    cor_fn[t] += np.sum(tru & (~co_pos))
        except Exception:
            pass

        all_forecast.append(raw_forecast)
        all_corrected.append(corrected_mm)
        all_statistical_baseline.append(raw_statistical_baseline)
        if raw_truth is not None:
            all_truth.append(raw_truth)
        if save_members and raw_ensemble is not None:
            all_raw_members.append(raw_ensemble)
        if corrected_members_mm is not None:
            all_corrected_members.append(corrected_members_mm)

        sample_count += 1

    # 堆叠数组
    g_forecast = np.stack(all_forecast, axis=0).astype(np.float32)
    g_corrected = np.stack(all_corrected, axis=0).astype(np.float32)
    g_truth = np.stack(all_truth, axis=0).astype(np.float32) if all_truth else None
    g_statistical_baseline = np.stack(all_statistical_baseline, axis=0).astype(np.float32)
    g_raw_members = np.stack(all_raw_members, axis=0).astype(np.float32) if all_raw_members else None
    g_corrected_members = np.stack(all_corrected_members, axis=0).astype(np.float32) if all_corrected_members else None
    g_risk_probability = np.stack(all_risk_probability) if all_risk_probability else None
    g_ensemble_risk_probability = (np.stack(all_ensemble_risk_probability)
                                   if all_ensemble_risk_probability else None)
    g_risk_thresholds = np.stack(all_risk_thresholds) if all_risk_thresholds else None
    g_risk_category_probability = (np.stack(all_risk_category_probability)
                                   if all_risk_category_probability else None)
    g_ensemble_risk_category_probability = (
        np.stack(all_ensemble_risk_category_probability)
        if all_ensemble_risk_category_probability else None)
    g_risk_conditional_amount = (np.stack(all_risk_conditional_amount)
                                 if all_risk_conditional_amount else None)
    g_risk_distribution_expectation = (np.stack(all_risk_distribution_expectation)
                                       if all_risk_distribution_expectation else None)
    g_risk_events = np.stack(all_risk_events) if all_risk_events else None
    g_risk_valid = np.stack(all_risk_valid) if all_risk_valid else None

    # The precipitation network has no temperature target or decoder. Export
    # ECMWF 2t control member as a separate reference product, never as a
    # falsely labelled temperature correction.
    g_temperature_forecast = g_temperature_truth = None
    g_temperature_valid_dates = None
    if export_temperature:
        target_lats = inference_dataset.forecast_lats_region
        target_lons = inference_dataset.forecast_lons_region
        missing_temperature_field = np.full(
            (len(target_lats), len(target_lons)), np.nan, dtype=np.float32)
        temperature_forecasts, temperature_truths = [], []
        sample_by_date = {sample['init_date']: sample for sample in inference_dataset.valid_samples}
        for init_date in sample_dates:
            sample = sample_by_date[init_date]
            valid_dates = temperature_dates_by_init[init_date][:n_days]
            forecast_path = inference_dataset._find_aux_file(init_date, '2t')
            with nc.Dataset(forecast_path) as source:
                variable = next(source[name] for name in ('2t', 't2m')
                                if name in source.variables)
                units = getattr(variable, 'units', '')
            temperature_forecasts.append(kelvin_to_celsius(
                inference_dataset._read_field(init_date, '2t')[:n_days],
                units, forecast_path))
            temperature_truths.append(np.stack([
                truth_temperature(
                    temperature_truth_sources[date], target_lats, target_lons)
                if date in temperature_truth_sources else missing_temperature_field
                for date in valid_dates]))
        g_temperature_forecast = np.stack(temperature_forecasts).astype(np.float32)
        g_temperature_truth = np.stack(temperature_truths).astype(np.float32)
        g_temperature_valid_dates = np.asarray(
            [temperature_dates_by_init[date][:n_days] for date in sample_dates],
            dtype='S8')

    print(f"\n[保存] 数据统计:")
    print(f"  forecast: {g_forecast.shape}, min={g_forecast.min():.4f}, max={g_forecast.max():.4f}")
    print(f"  corrected: {g_corrected.shape}, min={g_corrected.min():.4f}, max={g_corrected.max():.4f}")
    print(f"  statistical_baseline: {g_statistical_baseline.shape}, "
          f"min={g_statistical_baseline.min():.4f}, max={g_statistical_baseline.max():.4f}")
    if g_truth is not None:
        print(f"  truth: {g_truth.shape}, min={g_truth.min():.4f}, max={g_truth.max():.4f}")
    if g_raw_members is not None:
        print(f"  raw_members: {g_raw_members.shape}")
    if g_corrected_members is not None:
        print(f"  corrected_members: {g_corrected_members.shape}")
    print(f"  forecast==corrected: {np.array_equal(np.round(g_forecast, 6), np.round(g_corrected, 6))}")

    # ========== 推理辅助诊断汇总：Day1-Day10 按 lead_time 打印关键统计 ==========
    # 从超算下载.out后，我可以直接读取这张表分析CSI@0.1恶化/零值保护过度/弱降水漏报的根本原因
    print("\n" + "=" * 95)
    print(f"[DIAG-LEADTIME] Day1-Day{n_days} 关键诊断汇总（下载.out后请提供这段给我分析）")
    print("=" * 95)
    print(f"{'Day':<4} {'零值拦截率<0.2':<15} {'严格拦截<0.05':<15} {'成员拦截率<0.2':<15} "
          f"{'tp-ens偏差(mm)':<15} {'tp>ens比例':<10} "
          f"{'RAW CSI@0.1':<12} {'COR CSI@0.1':<12} {'CSI变化':<8}")
    print("-" * 95)
    have_truth = (raw_truth is not None and raw_truth.size > 0) or np.sum(raw_tp + raw_fp + raw_fn) > 0
    have_bias = np.sum(tp_ens_bias_count) > 0
    for t in range(n_days_diag):
        zp_rate = zp_blocked_total[t] / zp_candidate_total[t] if zp_candidate_total[t] > 0 else 0
        st_rate = strict_blocked_total[t] / strict_candidate_total[t] if strict_candidate_total[t] > 0 else 0
        mz_rate = member_zp_blocked_total[t] / member_zp_candidate_total[t] if member_zp_candidate_total[t] > 0 else 0
        bias_m = tp_ens_bias_sum[t] / tp_ens_bias_count[t] if tp_ens_bias_count[t] > 0 else 0
        bias_pos_r = tp_ens_bias_pos_ratio_sum[t] / tp_ens_bias_count[t] if tp_ens_bias_count[t] > 0 else 0
        raw_csi = raw_tp[t] / (raw_tp[t] + raw_fp[t] + raw_fn[t]) if (raw_tp[t] + raw_fp[t] + raw_fn[t]) > 0 else 0
        cor_csi = cor_tp[t] / (cor_tp[t] + cor_fp[t] + cor_fn[t]) if (cor_tp[t] + cor_fp[t] + cor_fn[t]) > 0 else 0
        d_csi = cor_csi - raw_csi
        tag = "✅" if d_csi > 0.001 else ("⚠️" if d_csi > -0.001 else "❌")
        if have_truth:
            line = (f"D{t+1:<3} {zp_rate*100:>10.2f}%      {st_rate*100:>10.2f}%      "
                    f"{mz_rate*100:>10.2f}%      {bias_m:>+10.4f}mm    {bias_pos_r*100:>7.2f}%    "
                    f"{raw_csi:>10.4f}    {cor_csi:>10.4f}    {d_csi:>+7.4f} {tag}")
        else:
            line = (f"D{t+1:<3} {zp_rate*100:>10.2f}%      {st_rate*100:>10.2f}%      "
                    f"{mz_rate*100:>10.2f}%      {bias_m:>+10.4f}mm    {bias_pos_r*100:>7.2f}%    "
                    f"  (无真值)     (无真值)      -")
        print(line)
    # TP/FP/FN 细项（如果有真值）
    if have_truth:
        print("-" * 95)
        print("[CSI@0.1 分项] RAW / CORRECTED 的 TP - FP - FN：")
        for t in range(n_days_diag):
            print(f"  D{t+1}  RAW: TP={int(raw_tp[t]):>8} FP={int(raw_fp[t]):>8} FN={int(raw_fn[t]):>8}   "
                  f"COR: TP={int(cor_tp[t]):>8} FP={int(cor_fp[t]):>8} FN={int(cor_fn[t]):>8}   "
                  f"ΔTP={int(cor_tp[t]-raw_tp[t]):+d} ΔFP={int(cor_fp[t]-raw_fp[t]):+d} ΔFN={int(cor_fn[t]-raw_fn[t]):+d}")
    if have_bias:
        print("-" * 95)
        print("[tp-ens 偏差说明] 正值 = tp单成员比ensemble_mean系统性偏高（正残差补偿量）")
        print("                  比例 = tp>ensemble_mean的像素比例（若>60%说明整体偏高）")
        print("                  如果tp-ens偏差随Day增大而增大，是集合随预报时效发散的正常现象")
    print("=" * 95 + "\n")

    # ========== 关键诊断：残差方向与误差方向对比 ==========
    if g_truth is not None:
        print("\n" + "=" * 60)
        print("[诊断] 残差方向与误差方向对比分析:")
        # 原预报误差: error = forecast - truth (正=预报偏高, 负=预报偏低)
        raw_error = g_forecast - g_truth
        # 订正后误差
        corrected_error = g_corrected - g_truth
        # 改进量: positive = 改进, negative = 恶化
        improvement = np.abs(raw_error) - np.abs(corrected_error)
        
        print(f"  原预报误差: mean={raw_error.mean():.4f}, MAE={np.abs(raw_error).mean():.4f}")
        print(f"  订正后误差: mean={corrected_error.mean():.4f}, MAE={np.abs(corrected_error).mean():.4f}")
        print(f"  改进量: mean={improvement.mean():.4f}, 正改进比例={np.mean(improvement > 0):.2%}")
        
        # 按误差方向分析
        over_forecast = raw_error > 0  # 预报偏高
        under_forecast = raw_error < 0  # 预报偏低
        print(f"\n  预报偏高(over): {over_forecast.mean():.2%} 像素")
        print(f"    原MAE={np.abs(raw_error[over_forecast]).mean():.4f}")
        if corrected_error[over_forecast].size > 0:
            print(f"    订正后MAE={np.abs(corrected_error[over_forecast]).mean():.4f}")
            print(f"    改进={np.mean(np.abs(raw_error[over_forecast]) - np.abs(corrected_error[over_forecast])):.4f}")
        
        print(f"\n  预报偏低(under): {under_forecast.mean():.2%} 像素")
        print(f"    原MAE={np.abs(raw_error[under_forecast]).mean():.4f}")
        if corrected_error[under_forecast].size > 0:
            print(f"    订正后MAE={np.abs(corrected_error[under_forecast]).mean():.4f}")
            print(f"    改进={np.mean(np.abs(raw_error[under_forecast]) - np.abs(corrected_error[under_forecast])):.4f}")
        
        # 强降水区域(>1mm)分析
        heavy_rain = g_truth > 1.0
        if heavy_rain.sum() > 0:
            print(f"\n  强降水区域(truth>1mm): {heavy_rain.mean():.2%} 像素")
            print(f"    原MAE={np.abs(raw_error[heavy_rain]).mean():.4f}")
            print(f"    订正后MAE={np.abs(corrected_error[heavy_rain]).mean():.4f}")
            heavy_improvement = np.abs(raw_error[heavy_rain]) - np.abs(corrected_error[heavy_rain])
            print(f"    改进={heavy_improvement.mean():.4f}, 正改进比例={np.mean(heavy_improvement > 0):.2%}")
        print("=" * 60 + "\n")

    # 获取经纬度
    print(f"  lats: [{lats.min():.1f}, {lats.max():.1f}]")
    print(f"  lons: [{lons.min():.1f}, {lons.max():.1f}]")

    # 保存为NC文件
    output_nc = os.path.join(output_dir, "global_corrected.nc")
    print(f"\n[保存] 保存到: {output_nc}")

    with nc.Dataset(output_nc, 'w') as f:
        selection = getattr(config, 'checkpoint_selection', {})
        if selection.get('kind') in ('research_candidate', 'last_trained',
                                      'physical_anchor_fallback'):
            status = selection['kind']
        else:
            status = ('validation_passed' if selection.get('learned_improvement') else 'ensemble_fallback') if selection else 'unselected_checkpoint'
        f.setncattr('selection_status', status)
        f.setncattr('checkpoint_step', int(getattr(config, 'checkpoint_step', -1)))
        if postprocess:
            f.setncattr('rainfall_postprocessing', POSTPROCESS_VERSION)
        if probability_swap:
            f.setncattr('rainfall_swap_30mm', SWAP_VERSION)
        if event_path:
            f.setncattr('daily_event_30mm_enabled', int(event_enabled))
            f.setncattr('daily_event_30mm_checkpoint_sha256', event_digest)
            f.setncattr('daily_event_30mm_base_sha256', event_base_digest)
        if allocation_path:
            f.setncattr('temporal_allocation_arm', allocation_arm)
            f.setncattr('temporal_allocation_checkpoint_sha256', allocation_digest)
            f.setncattr('temporal_allocation_base_sha256', allocation_base_digest)
            f.setncattr('training_normalization_sha256', allocation_norm_digest)
        if shares_path:
            f.setncattr('gridcell_shares_checkpoint_sha256', shares_digest)
            f.setncattr('gridcell_shares_leads', np.asarray(SHARE_LEADS, dtype=np.int32))
        if adaptive_path:
            f.setncattr('adaptive_concentration_checkpoint_sha256', adaptive_digest)
        if joint_path:
            f.setncattr('joint_daily_rain_checkpoint_sha256', joint_digest)
        f.setncattr('strict_validation_passed', int(bool(selection.get('learned_improvement'))))
        f.setncattr('target_schema', getattr(config, 'target_schema', 'legacy_anomaly'))
        f.setncattr('statistical_baseline_enabled', int(bool(
            getattr(config, 'statistical_baseline_enabled', False))))
        f.setncattr('evaluation_split', HOLDOUT_SPLIT if holdout else 'validation')
        f.setncattr('evaluation_period', '2022-2023' if holdout else '2020-2021')
        f.setncattr('independent_test_2022_2023_sealed', int(not holdout))
        if holdout:
            f.setncattr('training_normalization_sha256', normalization_digest)
        f.setncattr('model_input_channels', int(getattr(config, 'model_input_channels', 10)))
        f.setncattr('temporal_enabled', int(getattr(config, 'temporal_enabled', False)))
        f.setncattr('weekly_enabled', int(getattr(config, 'weekly_enabled', False)))
        f.setncattr('split_mean', int(getattr(model, 'split_mean', False)))
        f.setncattr('freeze_mean_head', int(getattr(model, 'freeze_mean_head', False)))
        f.setncattr('dual_decoder', int(getattr(model, 'dual_decoder', False)))
        f.setncattr('weekly_allocation_enabled', int(getattr(model, 'weekly_allocation_enabled', False)))
        f.setncattr('weekly_conditioning_enabled', int(getattr(model, 'weekly_conditioning_enabled', False)))
        f.setncattr('allocation_reweighting_enabled', int(
            getattr(model, 'allocation_reweighting_enabled', False)))
        f.setncattr('allocation_support_preserving_enabled', int(
            getattr(model, 'allocation_support_preserving_enabled', False)))
        f.setncattr('event_conditioned_allocation_enabled', int(
            getattr(model, 'event_conditioned_allocation_enabled', False)))
        f.setncattr('occurrence_log_weight_scale', float(
            getattr(model, 'occurrence_log_weight_scale', 0.0)))
        f.setncattr('heavy_log_weight_scale', float(
            getattr(model, 'heavy_log_weight_scale', 0.0)))
        f.setncattr('event_birth_score_max_mm', float(
            getattr(model, 'event_birth_score_max_mm', 0.0)))
        f.setncattr('hurdle_tail_allocation_enabled', int(
            getattr(model, 'hurdle_tail_allocation_enabled', False)))
        f.setncattr('support_shrink_max_mm', float(
            getattr(model, 'support_shrink_max_mm', 0.0)))
        f.setncattr('tail_concentration_scale', float(
            getattr(model, 'tail_concentration_scale', 0.0)))
        f.setncattr('lead_correction_gating_enabled', int(bool(
            getattr(model, 'lead_correction_gating_enabled', False))))
        f.setncattr('lead_correction_days', ','.join(
            str(value) for value in getattr(model, 'lead_correction_days', ())))
        f.setncattr('lead_correction_strengths', ','.join(
            str(value) for value in getattr(model, 'lead_correction_strengths', ())))
        f.setncattr('support_fraction_loss_weight', float(
            getattr(model, 'support_fraction_loss_weight', 0.0)))
        f.setncattr('daily_tail_mass_loss_weight', float(
            getattr(model, 'daily_tail_mass_loss_weight', 0.0)))
        f.setncattr('weekly_bias_anchor_enabled', int(
            getattr(model, 'weekly_bias_anchor_enabled', False)))
        f.setncattr('regional_mean_change_limit_mm', float(
            getattr(model, 'regional_mean_change_limit_mm', 0.0)))
        f.setncattr('allocation_stability_loss_weight', float(
            getattr(model, 'allocation_stability_loss_weight', 0.0)))
        f.setncattr('weekly_csi5_loss_weight', float(
            getattr(model, 'weekly_csi5_loss_weight', 0.0)))
        f.setncattr('weekly_fss_loss_weight', float(
            getattr(model, 'weekly_fss_loss_weight', 0.0)))
        f.setncattr('weekly_tail_loss_weight', float(
            getattr(model, 'weekly_tail_loss_weight', 0.0)))
        f.setncattr('risk_minimum_spread_ratio', float(
            getattr(model, 'risk_minimum_spread_ratio', 0.0)))
        if getattr(model, 'member_correction_enabled', False):
            f.setncattr('risk_probability_estimator',
                        'smoothed_corrected_member_exceedance')
            f.setncattr('ensemble_risk_probability_estimator',
                        'smoothed_raw_member_exceedance_same_kernel')
        f.setncattr('risk_kernel_dressing', int(bool(
            getattr(model, 'risk_kernel_dressing', False))))
        f.setncattr('amount_bias_calibration_enabled', int(bool(
            getattr(model, 'amount_bias_calibration_enabled', False))))
        fitted = getattr(model, 'amount_bias_calibration_fitted', None)
        f.setncattr('amount_bias_calibration_fitted', int(bool(
            fitted.item() if fitted is not None else False)))
        correction = getattr(model, 'amount_bias_correction_mm', None)
        f.setncattr('amount_bias_correction_mm', ','.join(
            str(float(value)) for value in (
                correction.detach().cpu().reshape(-1).tolist()
                if correction is not None else ())))
        selection = getattr(config, 'checkpoint_selection', {})
        f.setncattr('candidate_eligible', int(selection.get('candidate_eligible', False)))
        if getattr(model, 'member_correction_enabled', False):
            f.setncattr('corrected_member_mean_max_residual_mm_day',
                        member_mean_max_residual)
        f.createDimension('time', len(sample_dates))
        f.createDimension('lead_time', n_days)
        f.createDimension('lat', len(lats))
        f.createDimension('lon', len(lons))
        if probability_swap:
            f.createVariable(PAIR_DIGEST_FIELD, 'S64', ('time',))[:] = np.asarray(swap_digests, dtype='S64')
        if capture_location:
            if redistributor is None:
                f.setncattr('location_correction_gate', float(
                    location_decoder.correction_gate.detach().tanh().cpu()))
            else:
                f.setncattr('redistribution_tile_grid_cells', redistributor.tile_size)
                f.setncattr('redistribution_max_gain_mm_day', redistributor.max_gain_mm_day)
                f.setncattr('redistribution_donor_fraction', redistributor.donor_fraction)
            f.createDimension('location_lead', n_days - RISK_WINDOWS[0][0])
            f.createDimension('location_cell', len(location_cells))
            f.createVariable('location_lead', 'i4', ('location_lead',))[:] = np.arange(
                RISK_WINDOWS[0][0]+1, n_days+1)
            flat_index = f.createVariable('location_flat_cell', 'i4', ('location_cell',))
            flat_index.long_name = 'Zero-based lat/lon flat index, longitude varying fastest'
            flat_index[:] = location_cells
            for name, samples in location_fields.items():
                variable = f.createVariable(name, 'f4', ('time', 'location_lead', 'location_cell'),
                                            zlib=True, complevel=2)
                physical = name in ('location_anchor', 'location_proposal') or (
                    redistributor is not None and name == 'location_score')
                variable.units = 'mm/day' if physical else '1'
                variable[:] = np.stack(samples)
        if g_risk_probability is not None:
            if (g_risk_category_probability is not None
                    or g_ensemble_risk_category_probability is not None
                    or g_risk_conditional_amount is not None):
                f.createDimension('risk_category', RISK_CATEGORY_COUNT)
            f.createDimension('risk_window', len(RISK_WINDOWS))
            f.createDimension('risk_quantile', len(RISK_QUANTILES))
        if g_raw_members is not None:
            f.createDimension('member', g_raw_members.shape[2])

        time_var = f.createVariable('time', 'S10', ('time',))
        lead_var = f.createVariable('lead_time', 'i4', ('lead_time',))
        lat_var = f.createVariable('lat', 'f8', ('lat',))
        lon_var = f.createVariable('lon', 'f8', ('lon',))

        forecast_var = f.createVariable('forecast', 'f4', ('time', 'lead_time', 'lat', 'lon'))
        corrected_var = f.createVariable('corrected', 'f4', ('time', 'lead_time', 'lat', 'lon'))
        if postprocess:
            previous_var = f.createVariable('corrected_before_25mm_postprocessing', 'f4',
                                            corrected_var.dimensions, zlib=True, complevel=2)
            previous_var.units = 'mm/day'
            previous_var[:] = np.stack(before_postprocessing)
        if shares_path:
            share_baseline_var = f.createVariable(SHARES_BASELINE_FIELD, 'f4',
                                                  corrected_var.dimensions, zlib=True, complevel=2)
            share_baseline_var.units = 'mm/day'
            share_baseline_var[:] = np.stack(shares_baselines)
        if adaptive_path:
            frozen_var = f.createVariable(ADAPTIVE_BEFORE_FIELD, 'f4', corrected_var.dimensions,
                                          zlib=True, complevel=2)
            frozen_var.units = 'mm/day'
            frozen_var[:] = np.stack(adaptive_baselines)
            f.createDimension('concentration_window', len(SHARE_WINDOWS))
            dim = ('time', 'concentration_window', 'lat', 'lon')
            f.createVariable(ADAPTIVE_EXPONENT_FIELD, 'f4', dim, zlib=True, complevel=2)[:] = np.stack(adaptive_exponents)
        if joint_path:
            for name, samples in ((JOINT_BASELINE_FIELD, joint_baselines), (JOINT_CONTROL_FIELD, joint_controls)):
                variable = f.createVariable(name, 'f4', corrected_var.dimensions, zlib=True, complevel=2)
                variable.units = 'mm/day'
                variable[:] = np.stack(samples)
            leads = np.arange(SHARE_LEADS[0], SHARE_LEADS[1] + 1)
            f.createDimension(JOINT_LEAD_DIM, len(leads))
            f.createDimension(JOINT_THRESHOLD_DIM, len(JOINT_THRESHOLDS))
            f.createVariable(JOINT_LEAD_DIM, 'i4', (JOINT_LEAD_DIM,))[:] = leads
            thresholds = f.createVariable(JOINT_THRESHOLD_DIM, 'i4', (JOINT_THRESHOLD_DIM,))
            thresholds.units = 'mm/day'
            thresholds[:] = JOINT_THRESHOLDS
            dim = ('time', JOINT_LEAD_DIM, JOINT_THRESHOLD_DIM, 'lat', 'lon')
            probability = f.createVariable(JOINT_PROBABILITY_FIELD, 'f4', dim, zlib=True, complevel=2)
            probability.units = '1'
            probability[:] = np.stack(joint_probabilities)
            dim = ('time', JOINT_LEAD_DIM, 'lat', 'lon')
            excess = f.createVariable(JOINT_EXCESS_FIELD, 'f4', dim, zlib=True, complevel=2)
            excess.units = 'mm/day'
            excess[:] = np.stack(joint_excesses)
        if g_temperature_forecast is not None:
            temperature_forecast_var = f.createVariable(
                'temperature_forecast', 'f4', ('time', 'lead_time', 'lat', 'lon'))
            temperature_forecast_var.units = 'degree_Celsius'
            temperature_forecast_var.long_name = 'raw ECMWF 2 m temperature control member (realization 0)'
        if g_temperature_truth is not None:
            temperature_truth_var = f.createVariable(
                'temperature_truth', 'f4', ('time', 'lead_time', 'lat', 'lon'))
            temperature_truth_var.units = 'degree_Celsius'
            temperature_truth_var.long_name = 'CRA40LAND observed daily 2 m temperature'
            f.setncattr('temperature_truth_directory', temperature_dir)
            f.setncattr('temperature_truth_missing_date_count',
                        len(missing_temperature_truth_dates))
            f.setncattr('temperature_truth_missing_dates',
                        ','.join(missing_temperature_truth_dates))
            f.setncattr('temperature_comparison_caveat',
                        'ECMWF 2t control member has one 00 UTC value per 24h; '
                        'CRA40LAND is a daily product. '
                        'Temperature scores are diagnostic, not official daily-mean scores.')
            temperature_date_var = f.createVariable(
                'temperature_valid_date', 'S8', ('time', 'lead_time'))
            temperature_date_var.long_name = 'ECMWF 2t valid date matched to CRA40LAND truth'
        statistical_baseline_var = f.createVariable(
            'statistical_baseline', 'f4', ('time', 'lead_time', 'lat', 'lon'))
        if g_truth is not None:
            truth_var = f.createVariable('truth', 'f4', ('time', 'lead_time', 'lat', 'lon'))
        if g_raw_members is not None:
            raw_members_var = f.createVariable('forecast_members', 'f4', ('time', 'lead_time', 'lat', 'lon', 'member'))
        if g_corrected_members is not None:
            corrected_members_var = f.createVariable('corrected_members', 'f4', ('time', 'lead_time', 'lat', 'lon', 'member'))
        if g_risk_probability is not None:
            risk_probability_var = f.createVariable(
                'risk_probability', 'f4', ('time', 'risk_window', 'risk_quantile', 'lat', 'lon'))
            ensemble_risk_probability_var = f.createVariable(
                'ensemble_risk_probability', 'f4',
                ('time', 'risk_window', 'risk_quantile', 'lat', 'lon'))
            risk_threshold_var = f.createVariable(
                'risk_threshold', 'f4', ('time', 'risk_window', 'risk_quantile', 'lat', 'lon'))
            if g_risk_category_probability is not None:
                risk_category_probability_var = f.createVariable(
                    'risk_category_probability', 'f4',
                    ('time', 'risk_window', 'risk_category', 'lat', 'lon'))
            if g_risk_conditional_amount is not None:
                risk_conditional_amount_var = f.createVariable(
                    'risk_conditional_amount', 'f4',
                    ('time', 'risk_window', 'risk_category', 'lat', 'lon'))
            if g_ensemble_risk_category_probability is not None:
                ensemble_risk_category_probability_var = f.createVariable(
                    'ensemble_risk_category_probability', 'f4',
                    ('time', 'risk_window', 'risk_category', 'lat', 'lon'))
            if g_risk_distribution_expectation is not None:
                risk_distribution_expectation_var = f.createVariable(
                    'risk_distribution_expectation', 'f4',
                    ('time', 'risk_window', 'lat', 'lon'))
            risk_event_var = f.createVariable(
                'risk_event', 'i1', ('time', 'risk_window', 'risk_quantile', 'lat', 'lon'))
            risk_valid_var = f.createVariable(
                'risk_valid', 'i1', ('time', 'risk_window', 'risk_quantile', 'lat', 'lon'))
            risk_window_start_var = f.createVariable('risk_window_start', 'i4', ('risk_window',))
            risk_window_end_var = f.createVariable('risk_window_end', 'i4', ('risk_window',))
            risk_quantile_var = f.createVariable('risk_quantile', 'f4', ('risk_quantile',))

        time_var[:] = np.array([d.encode('utf-8') for d in sample_dates])
        lead_var[:] = np.arange(1, n_days + 1)
        lead_var.units = "day"
        lead_var.long_name = "forecast lead day (Day 1 to Day 46)"
        lat_var[:] = lats
        lon_var[:] = lons

        forecast_var[:] = g_forecast
        corrected_var[:] = g_corrected
        if g_temperature_forecast is not None:
            temperature_forecast_var[:] = g_temperature_forecast
        if g_temperature_truth is not None:
            temperature_truth_var[:] = g_temperature_truth
            temperature_date_var[:] = g_temperature_valid_dates
        statistical_baseline_var[:] = g_statistical_baseline
        if g_truth is not None:
            truth_var[:] = g_truth
        if g_raw_members is not None:
            # (n_samples, T, 10, H, W) -> (time, lead_time, lat, lon, member)
            g_raw_members_t = np.transpose(g_raw_members, (0, 1, 3, 4, 2))
            raw_members_var[:] = g_raw_members_t
            raw_members_var.tp_variable_names = ','.join(
                (['tp'] if g_raw_members.shape[2] == 11 else []) +
                [f'tp_{i}' for i in range(2, 12)])
        if g_corrected_members is not None:
            g_corrected_members_t = np.transpose(g_corrected_members, (0, 1, 3, 4, 2))
            corrected_members_var[:] = g_corrected_members_t
        if g_risk_probability is not None:
            risk_probability_var[:] = g_risk_probability
            ensemble_risk_probability_var[:] = g_ensemble_risk_probability
            risk_threshold_var[:] = g_risk_thresholds
            if g_risk_category_probability is not None:
                risk_category_probability_var[:] = g_risk_category_probability
                risk_category_probability_var.long_name = (
                    f'{RISK_CATEGORY_COUNT} mutually exclusive ordinal precipitation-category probabilities')
            if g_risk_conditional_amount is not None:
                risk_conditional_amount_var[:] = g_risk_conditional_amount
                risk_conditional_amount_var.units = (
                    'mm accumulated precipitation per lead window')
            if g_ensemble_risk_category_probability is not None:
                ensemble_risk_category_probability_var[:] = (
                    g_ensemble_risk_category_probability)
            if g_risk_distribution_expectation is not None:
                risk_distribution_expectation_var[:] = g_risk_distribution_expectation
                risk_distribution_expectation_var.units = (
                    'mm accumulated precipitation per lead window')
            risk_event_var[:] = g_risk_events
            risk_valid_var[:] = g_risk_valid
            risk_window_start_var[:] = np.asarray([start + 1 for start, _ in RISK_WINDOWS])
            risk_window_end_var[:] = np.asarray([stop for _, stop in RISK_WINDOWS])
            risk_quantile_var[:] = np.asarray(RISK_QUANTILES, dtype=np.float32)
            risk_probability_var.long_name = 'D15-46 model exceedance probability'
            ensemble_risk_probability_var.long_name = f'raw {g_raw_members.shape[2]}-field exceedance probability'
            risk_threshold_var.units = 'mm accumulated precipitation per lead window'

        # 保存陆地掩码（注意分辨率对齐：land_mask可能是原始分辨率(720×1440)，而NC是预报分辨率(121×240)）
        if land_mask is not None:
            mask_var = f.createVariable('land_mask', 'f4', ('lat', 'lon'))
            mask_var[:] = land_mask

    print(f"✅ 完成！NC文件已保存到: {output_nc}")
    print(f"\n下一步: 在plot_metrics_by_lead_time.py中使用此NC文件计算global指标")

    # === 关键诊断：验证NC文件内容 ===
    print("\n" + "=" * 60)
    print("[验证] 重新读取NC文件，检查关键变量:")
    with nc.Dataset(output_nc, 'r') as f_check:
        var_list = list(f_check.variables.keys())
        print(f"  变量列表: {var_list}")

        if 'corrected_members' in var_list:
            cm = f_check.variables['corrected_members'][:]
            print(f"  ✅ corrected_members: shape={cm.shape}, min={cm.min():.4f}, max={cm.max():.4f}")
        else:
            print(f"  ❌ corrected_members 不存在！CRPS将退化为MAE")

        if 'forecast_members' in var_list:
            fm = f_check.variables['forecast_members'][:]
            print(f"  ✅ forecast_members: shape={fm.shape}, min={fm.min():.4f}, max={fm.max():.4f}")
        else:
            print(f"  ⚠️ forecast_members 不存在，raw CRPS也将退化")

        if 'corrected' in var_list:
            c = f_check.variables['corrected'][:]
            print(f"  ✅ corrected: shape={c.shape}, min={c.min():.4f}, max={c.max():.4f}")

        if 'forecast' in var_list:
            fc_var = f_check.variables['forecast'][:]
            print(f"  ✅ forecast: shape={fc_var.shape}, min={fc_var.min():.4f}, max={fc_var.max():.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
