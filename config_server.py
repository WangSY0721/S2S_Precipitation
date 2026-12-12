import os

# training config
n_step = 5000  # 训练步数
scheduler_checkpoint_step = 3000  # 学习率调度起点延迟到3000步，前3000步保持高lr
log_checkpoint_step = 5000  # 步数结束时保存结果
gradient_accumulate_every = 4  # 梯度累积

train_lr = 1e-4  # 学习率提高到1e-4，加速收敛
lr = train_lr  # 保持向后兼容
ema_decay = 0.995  # 保持EMA平滑度
optimizer = "adamw"  # 使用AdamW优化器
ema_step = 10  # 保持EMA更新频率
ema_start_step = 500  # 提前开始EMA

# load
load_model = False
load_step = False

# ===== Step 2: SimpleUNet + PIMD 配置 =====
# 架构：4层UNet编码器 + PIMD多分支解码器
# 输入：11场 EC 降水（tp、tp_2-tp_11）
# PIMD创新：3个专精分支（轻雨/中雨/强雨）+ 温度缩放软门控融合
# 注意：保持训练端纯MSE，熵正则损失在deterministic_correction.py中添加

# model config (SimpleUNet + PIMD)
loss_type = "l2"  # MSE纯损失
huber_delta = 1.0  # 保持（未使用）

init_num_of_frame = 1
pred_mode = "pred_true"
clip_noise = True
val_num_of_batch = 1
backbone = "simple_unet_pimd"  # 标识当前用SimpleUNet + PIMD
aux_loss = False

# ===== 默认输入：11场 EC + 29大气场 + 5指数 = 45通道 =====
use_auxiliary_inputs = os.environ.get("S2S_USE_AUXILIARY_INPUTS", "1") == "1"
model_input_channels = int(os.environ.get(
    "S2S_MODEL_INPUT_CHANNELS", "45" if use_auxiliary_inputs else "11"))
if model_input_channels not in (10, 11, 39, 40, 42, 43, 44, 45):
    raise ValueError("S2S_MODEL_INPUT_CHANNELS must be 10/11, 39/40, 42/43, or 44/45")
climate_indices_enabled = model_input_channels in (42, 43, 44, 45)
tp_input_channels = 11 if model_input_channels in (11, 40, 43, 45) else 10
auxiliary_input_channels = model_input_channels - tp_input_channels
use_ensemble_spread = False
use_lead_time_encoding = True  # 模型内部追加1个常数通道，值表示Day 1-46
temporal_enabled = os.environ.get("S2S_TEMPORAL_ENABLED", "1") == "1"
temporal_dilations = (1, 2, 4, 8, 16)  # 63-lead receptive field at bottleneck
weekly_enabled = os.environ.get("S2S_WEEKLY_ENABLED", "0") == "1"
dual_decoder = os.environ.get("S2S_DUAL_DECODER", "1" if use_auxiliary_inputs else "0") == "1"
if dual_decoder and model_input_channels not in (39, 40, 42, 43, 44, 45):
    raise ValueError("S2S_DUAL_DECODER=1 requires 39/40, 42/43, or 44/45 input channels")
split_mean = True
freeze_mean_head = os.environ.get("S2S_FREEZE_MEAN_HEAD", "1") == "1"
member_set_attention_enabled = os.environ.get("S2S_MEMBER_SET_ATTENTION", "1") == "1"
member_attention_heads = int(os.environ.get("S2S_MEMBER_ATTENTION_HEADS", "4"))
if member_attention_heads <= 0:
    raise ValueError("S2S_MEMBER_ATTENTION_HEADS must be positive")
candidate_guard_enabled = True
candidate_bias_tolerance_mm = 0.10
candidate_pod_tolerance = 0.03
candidate_csi_tolerance = 0.005
candidate_skill_tolerance = 0.002
candidate_error_relative_tolerance = 0.0025
weekly_loss_weight = float(os.environ.get("S2S_WEEKLY_LOSS_WEIGHT", "0.01"))
weekly_loss_scale_mm = 5.0
weekly_csi5_loss_weight = float(os.environ.get("S2S_WEEKLY_CSI5_LOSS_WEIGHT", "0.0"))
weekly_fss_loss_weight = float(os.environ.get("S2S_WEEKLY_FSS_LOSS_WEIGHT", "0.0"))
weekly_tail_loss_weight = float(os.environ.get("S2S_WEEKLY_TAIL_LOSS_WEIGHT", "0.0"))
if min(weekly_loss_weight, weekly_csi5_loss_weight,
       weekly_fss_loss_weight, weekly_tail_loss_weight) < 0:
    raise ValueError("Weekly loss weights must be nonnegative")
physical_event_objective = "soft_csi"  # Replace TP objective; metric TP is still reported
event_loss_weight = float(os.environ.get("S2S_EVENT_LOSS_WEIGHT", "0.03"))
if event_loss_weight < 0:
    raise ValueError("S2S_EVENT_LOSS_WEIGHT must be nonnegative")
circulation_residual_max = float(os.environ.get("S2S_CIRCULATION_RESIDUAL_MAX", "0.1"))
decomposition_loss_weight = float(os.environ.get("S2S_DECOMPOSITION_WEIGHT", "0.1"))
confidence_gate_enabled = os.environ.get("S2S_CONFIDENCE_GATE", "1") == "1"
confidence_gate_min = float(os.environ.get("S2S_CONFIDENCE_GATE_MIN", "0.0"))
confidence_loss_weight = float(os.environ.get("S2S_CONFIDENCE_LOSS_WEIGHT", "0.01"))
confidence_oracle_temperature = float(os.environ.get("S2S_CONFIDENCE_ORACLE_TEMPERATURE", "0.002"))
confidence_oracle_margin = float(os.environ.get("S2S_CONFIDENCE_ORACLE_MARGIN", "0.0005"))
occurrence_residual_gate_enabled = os.environ.get("S2S_OCCURRENCE_RESIDUAL_GATE", "1") == "1"
occurrence_gate_power = float(os.environ.get("S2S_OCCURRENCE_GATE_POWER", "2.0"))
occurrence_loss_weight = float(os.environ.get("S2S_OCCURRENCE_LOSS_WEIGHT", "0.02"))
dry_amount_loss_weight = float(os.environ.get("S2S_DRY_AMOUNT_LOSS_WEIGHT", "0.03"))
wet_intensity_loss_weight = float(os.environ.get("S2S_WET_INTENSITY_LOSS_WEIGHT", "0.03"))
heavy_wet_multiplier = float(os.environ.get("S2S_HEAVY_WET_MULTIPLIER", "5.0"))
false_alarm_weight = float(os.environ.get("S2S_FALSE_ALARM_WEIGHT", "0.70"))
baseline_regret_loss_weight = float(os.environ.get("S2S_BASELINE_REGRET_WEIGHT", "0.03"))
baseline_regret_margin = float(os.environ.get("S2S_BASELINE_REGRET_MARGIN", "0.0005"))
baseline_regret_temperature = float(os.environ.get("S2S_BASELINE_REGRET_TEMPERATURE", "0.002"))
if (circulation_residual_max <= 0 or decomposition_loss_weight < 0
        or min(confidence_loss_weight, occurrence_loss_weight, dry_amount_loss_weight,
               wet_intensity_loss_weight, confidence_oracle_margin,
               baseline_regret_loss_weight, baseline_regret_margin) < 0
        or min(confidence_oracle_temperature, baseline_regret_temperature) <= 0
        or occurrence_gate_power <= 0
        or heavy_wet_multiplier < 1 or not 0 <= confidence_gate_min < 1
        or not 0 < false_alarm_weight < 1):
    raise ValueError("Invalid dual-decoder decomposition configuration")
# 29 auxiliary channels retained in data/datasets/multivar_precipitation.py.
# Disabled in this experiment; do not uncomment/re-enable during TP10 comparison.
# Auxiliary implementation remains available behind S2S_USE_AUXILIARY_INPUTS=1.
norm_type = "group"  # BN/GN对照：仅改变归一化层，需从头训练
norm_groups = 8
target_schema = "subseasonal_hybrid_statistical_v8"
# Keep the direct-mm amount target from v8. Probability behavior is tracked
# separately so this experiment changes the probability head without changing
# amount labels or its target schema.
probability_schema = os.environ.get(
    "S2S_PROBABILITY_SCHEMA", "subseasonal_direct_event_v1")
if probability_schema not in (
        "subseasonal_direct_event_v1",
        "subseasonal_member_correction_v1",
        "subseasonal_rank_preserving_v4",
        "subseasonal_rank_preserving_window_v5",
        "subseasonal_rank_residual_window_v6",
        "subseasonal_dynamical_distribution_v6",
        "subseasonal_hybrid_statistical_v8"):
    raise ValueError(f"Unknown probability schema: {probability_schema}")
direct_event_enabled = probability_schema == "subseasonal_direct_event_v1"
separate_location_intensity = (direct_event_enabled and model_input_channels == 45
    and dual_decoder and os.environ.get("S2S_SEPARATE_LOCATION_INTENSITY", "0") == "1")
direct_event_amount_adapter_enabled = (direct_event_enabled and
    not separate_location_intensity and
    os.environ.get("S2S_DIRECT_EVENT_AMOUNT_ADAPTER", "1") == "1")
direct_event_amount_adapter_max_mm = float(os.environ.get(
    "S2S_DIRECT_EVENT_AMOUNT_ADAPTER_MAX_MM", "15.0"))
dynamical_distribution_enabled = (
    probability_schema == "subseasonal_dynamical_distribution_v6"
    or target_schema in ("subseasonal_dynamical_distribution_v6",
                         "subseasonal_calibrated_distribution_v7"))
statistical_probability_calibration_enabled = os.environ.get(
    "S2S_STATISTICAL_PROBABILITY_CALIBRATION",
    "1" if probability_schema == "subseasonal_hybrid_statistical_v8" else "0") == "1"
statistical_baseline_enabled = target_schema == "deterministic_calibrated_direct_v1"
statistical_wet_threshold_mm = 0.1
statistical_lead_smoothing_days = 7
evaluation_weights = "model"  # 普通权重作为训练内/独立评估主线
from data_split_policy import (
    TRAIN_START, TRAIN_END, VALIDATION_START, VALIDATION_END,
    HOLDOUT_START, HOLDOUT_END)
train_start_date, train_end_date = TRAIN_START, TRAIN_END
validation_start_date, validation_end_date = VALIDATION_START, VALIDATION_END
holdout_start_date, holdout_end_date = HOLDOUT_START, HOLDOUT_END
evaluation_split = "validation"
holdout_sealed = True
select_on_validation = True
validation_every = 500  # 训练循环；梯度累积4次后更新一次参数
validation_samples = 48  # 固定跨季节验证子集；扩大起报数稳定checkpoint筛选，不改日期划分
bias_loss_weight = 0.05  # 区域均值偏差约束；0可关闭做对照
bias_loss_scale_mm = 5.0  # 先除以固定mm尺度，再平方，避免与编码MSE量纲混用

# ===== PIMD配置：降水强度感知多分支解码 =====
use_pimd = True  # 启用PIMD模块
pimd_num_branches = 3  # 分支数：light(轻雨)/moderate(中雨)/heavy(强雨)
pimd_temperature = 1.0  # softmax温度系数（控制门控尖锐程度）
pimd_entropy_loss_weight = 0.01  # 熵正则损失权重（防止门控塌缩到单分支）

# ===== 残差/订正配置（SimpleUNet基线：全部关闭训练端clip/加权）=====
# 训练端完全自由学习；推理端门控在外部numpy层施加
# 两个[-1,1]归一化距平之差理论范围为[-2,2]。用2编码可避免把合法
# residual target 截断在±1；模型输出仍编码到约[-1,1]后再对称解码。
residual_clip_value = 2.0
positive_residual_clip_value = 2.0
negative_residual_clip_value = 2.0
max_abs_residual_norm = 2.0
residual_blend_weight = 1.0

# ===== 损失：纯MSE单损失（与test目录一致），关闭所有复杂分量 =====
correction_loss_weight = 0.0
correction_target_weight = 0.0
physical_space_loss_weight = 0.0
heavy_precip_weight = 1.0
negative_residual_loss_weight = 1.0  # Step1：平衡正负残差，不偏向负残差

# ===== TP Loss 配置：可切换的可微TP损失（直接优化评估指标）=====
# 设置为True启用TP损失，设置为False回退到纯MSE
# 可通过环境变量 S2S_USE_TP_LOSS=0/1 覆盖。
_use_tp_loss_env = os.environ.get("S2S_USE_TP_LOSS", "")
use_tp_loss = True  # 默认启用
if _use_tp_loss_env == "0":
    use_tp_loss = False
elif _use_tp_loss_env == "1":
    use_tp_loss = True
# 权重匹配: 归一化MSE量级≈0.001~0.01，(1-TP)量级≈0.2~0.5，所以tp_loss_weight≈0.01可使两项贡献相当
# tp_loss_weight=0.5（旧值）会让TP loss强度是MSE的10~50倍，训练失衡导致效果下降
tp_loss_weight = 0.01  # TP损失权重: total_loss = mse + tp_loss_weight * (1 - TP)
tp_loss_temperature = 10.0  # soft阈值的sigmoid温度参数（越大越接近硬阈值）
# TP uses the supplied 1 mm/day contingency definition. In the weekly mode,
# the D15--46 objective has its own weight below.
tp_loss_blend_with_mse = True  # True: mse + tp_loss, False: 纯tp_loss

# 关闭所有额外干预机制，保持推理最简
preserve_strong_forecast = False
remove_negative_residual_bias = False
prediction_norm_clip_min = -1.0
prediction_norm_clip_max = 1.0

# 距平(Anomaly)订正配置
# 输入用EC减气候态，真值也减气候态算loss，推理时加回真值气候态
# 红线(raw_forecast)保持原始tp不变，只有蓝线(corrected)受影响
use_anomaly = True  # 是否启用距平模式
anomaly_scale = "pentad"  # 气候态尺度: "month"(月尺度) 或 "pentad"(侯尺度,5天)
anomaly_max_samples_per_group = 8  # 侯尺度每侯最多读取样本数(5天×8年=40个样本足够估计，避免OOM)

# 预报数据裁剪配置
# 将forecast中超过该值的降水裁剪到此值，用于去除极端异常值
# 仅影响模型输入(蓝线)，红线(raw_forecast/raw_ensemble)保持原始值不变
forecast_clip_max = 0.0  # 基础验证不裁剪，确保零残差能严格还原原始确定性TP

# 基础验证直接评估网络残差，不使用基于阈值、雨强或时效的经验门控。
apply_heuristic_postprocessing = False

# 主工程固定面向 Day 1-46 次季节预报。
forecast_lead_time = int(os.environ.get("S2S_FORECAST_LEAD_TIME", "46"))

# 时效动态权重配置（用于解决长时效CSI交叉问题）
# Day 1-46 主实验默认不人为分段衰减残差。
# 随时效变化的残差缩放，以观察模型未经分段回退的真实输出。
uniform_lead_time_weight = os.environ.get("S2S_UNIFORM_LEAD_TIME_WEIGHT", "1") == "1"
# 模型在长时效推理时，校正可靠性下降，需要随时效衰减校正强度
# 格式：[(天数阈值, 权重), ...]，按天数从小到大排序
# 例如：[(10, 1.0), (20, 0.7), (40, 0.4)] 表示：
#   Day 1-10: 权重1.0（全力校正）
#   Day 11-20: 权重0.7（逐渐减弱）
#   Day 21-40: 权重0.4（保守校正）
lead_time_weights = [
    (10, 1.0),   # 前10天：全力校正（模型训练过的区间）
    (20, 0.7),   # 11-20天：逐渐减弱
    (40, 0.4),   # 21-40天：保守校正
    (100, 0.3),  # 41-100天：极弱校正（气候态区间）
]
if uniform_lead_time_weight:
    lead_time_weights = [(100, 1.0)]

# A coherent physical-output experiment; legacy architecture remains available.
weekly_allocation_enabled = os.environ.get("S2S_WEEKLY_ALLOCATION", "1" if dual_decoder else "0") == "1"
lead_adaptive_enabled = os.environ.get("S2S_LEAD_ADAPTIVE", "1" if weekly_allocation_enabled else "0") == "1"
rain_redistribution_enabled = (
    model_input_channels == 45 and lead_adaptive_enabled and direct_event_amount_adapter_enabled
    and os.environ.get("S2S_RAIN_REDISTRIBUTION", "1") == "1")
risk_threshold_training_samples = int(os.environ.get("S2S_RISK_THRESHOLD_SAMPLES", "0"))  # 0 = all training initializations
risk_threshold_spatial_radius = int(os.environ.get("S2S_RISK_THRESHOLD_SPATIAL_RADIUS", "1"))  # 1 = valid 3x3 neighbours
if risk_threshold_spatial_radius not in (0, 1):
    raise ValueError("S2S_RISK_THRESHOLD_SPATIAL_RADIUS must be 0 or 1")
daily_auxiliary_loss_weight = float(os.environ.get("S2S_DAILY_AUXILIARY_WEIGHT", "0.05"))
daily_heavy_event_loss_weight = float(os.environ.get(
    "S2S_DAILY_HEAVY_EVENT_WEIGHT", "0.10" if separate_location_intensity else "0.0"))
if daily_heavy_event_loss_weight < 0:
    raise ValueError("Daily heavy-event loss weight must be nonnegative")
subseasonal_amount_loss_weight = float(os.environ.get(
    "S2S_SUBSEASONAL_AMOUNT_WEIGHT",
    "0.15" if probability_schema in ("subseasonal_member_correction_v1",
                                     "subseasonal_direct_event_v1") else "0.20"))
subseasonal_bias_loss_weight = float(
    os.environ.get("S2S_SUBSEASONAL_BIAS_WEIGHT", "0.05"))
subseasonal_bias_loss_scale_mm = float(
    os.environ.get("S2S_SUBSEASONAL_BIAS_SCALE_MM", "5.0"))
subseasonal_local_regret_weight = float(os.environ.get(
    "S2S_SUBSEASONAL_LOCAL_REGRET_WEIGHT", "0.0"))
subseasonal_local_regret_margin_mm_day = float(os.environ.get(
    "S2S_SUBSEASONAL_LOCAL_REGRET_MARGIN_MM_DAY", "0.25"))
subseasonal_wet_fraction_loss_weight = float(os.environ.get(
    "S2S_SUBSEASONAL_WET_FRACTION_WEIGHT", "0.20"))
subseasonal_wet_amount_loss_weight = float(os.environ.get(
    "S2S_SUBSEASONAL_WET_AMOUNT_WEIGHT", "0.05"))
subseasonal_occurrence_loss_weight = float(
    os.environ.get("S2S_SUBSEASONAL_OCCURRENCE_WEIGHT", "0.02"))
subseasonal_fss_loss_weight = float(os.environ.get(
    "S2S_SUBSEASONAL_FSS_WEIGHT",
    "0.20" if direct_event_enabled else
    ("0.15" if probability_schema == "subseasonal_member_correction_v1" else "0.05")))
subseasonal_strong_csi_loss_weight = float(os.environ.get(
    "S2S_SUBSEASONAL_STRONG_CSI_WEIGHT",
    "0.20" if direct_event_enabled else "0.0"))
subseasonal_tp_loss_weight = float(os.environ.get(
    "S2S_SUBSEASONAL_TP_WEIGHT",
    "0.15" if probability_schema == "subseasonal_member_correction_v1" else "0.0"))
subseasonal_probability_loss_weight = float(os.environ.get(
    "S2S_SUBSEASONAL_PROBABILITY_WEIGHT",
    "0.0" if statistical_probability_calibration_enabled else
    ("0.50" if probability_schema in ("subseasonal_member_correction_v1",
                                      "subseasonal_direct_event_v1") else "0.30")))
# Proper scores retain natural event frequencies. The member experiment treats
# P90/P95 as primary; lower quantiles remain auxiliary distribution checks.
risk_quantile_loss_weights = (
    (0.0, 0.0, 0.0, 1.0, 1.0)
    if direct_event_enabled else
    (0.25, 0.25, 0.5, 3.0, 4.0)
    if probability_schema == "subseasonal_member_correction_v1"
    else (1.0, 1.0, 1.0, 2.0, 3.0))
subseasonal_intensity_loss_weight = float(
    os.environ.get("S2S_SUBSEASONAL_INTENSITY_WEIGHT", "0.05"))
risk_log_loss_weight = float(os.environ.get(
    "S2S_RISK_LOG_LOSS_WEIGHT",
    "0.0" if statistical_probability_calibration_enabled else "0.10"))
# P80 is carried straight from the raw ensemble in the direct event head.
risk_bss_loss_weight = (0.0 if separate_location_intensity else float(os.environ.get(
    "S2S_RISK_BSS_WEIGHT", "0.01" if direct_event_enabled and not rain_redistribution_enabled else "0.0")))
risk_rank_preserving_calibration = os.environ.get(
    "S2S_RISK_RANK_PRESERVING_CALIBRATION",
    "1" if probability_schema in (
        "subseasonal_rank_preserving_v4",
        "subseasonal_rank_preserving_window_v5",
        "subseasonal_rank_residual_window_v6") else "0") == "1"
risk_window_specific_calibration = os.environ.get(
    "S2S_RISK_WINDOW_SPECIFIC_CALIBRATION",
    "1" if probability_schema in (
        "subseasonal_rank_preserving_window_v5",
        "subseasonal_rank_residual_window_v6") else "0") == "1"
risk_rank_residual_enabled = probability_schema == (
    "subseasonal_rank_residual_window_v6")
member_correction_enabled = probability_schema == "subseasonal_member_correction_v1"
member_crps_loss_weight = float(os.environ.get("S2S_MEMBER_CRPS_WEIGHT", "0.10"))
member_probability_bandwidth_mm = float(os.environ.get(
    "S2S_MEMBER_PROBABILITY_BANDWIDTH_MM", "5.0"))
member_probability_spread_fraction = float(os.environ.get(
    "S2S_MEMBER_PROBABILITY_SPREAD_FRACTION", "0.25"))
subseasonal_strong_amount_loss_weight = float(os.environ.get(
    "S2S_SUBSEASONAL_STRONG_AMOUNT_WEIGHT",
    "0.12" if direct_event_enabled else
    ("0.08" if member_correction_enabled else "0.0")))
risk_rank_residual_max = float(os.environ.get(
    "S2S_RISK_RANK_RESIDUAL_MAX",
    "1.50" if risk_rank_residual_enabled else "0.0"))
risk_calibration_window_shrinkage_weight = float(os.environ.get(
    "S2S_RISK_CALIBRATION_WINDOW_SHRINKAGE_WEIGHT", "0.05"))
ordinal_distribution_enabled = os.environ.get(
    "S2S_ORDINAL_DISTRIBUTION",
    "1" if (probability_schema in (
        "subseasonal_dynamical_distribution_v6",
        "subseasonal_ordinal_distribution_v5",
        "subseasonal_calibrated_distribution_v7") or target_schema in (
        "subseasonal_ordinal_distribution_v5",
        "subseasonal_dynamical_distribution_v6",
        "subseasonal_calibrated_distribution_v7")) else "0") == "1"
risk_multiclass_log_loss_weight = float(os.environ.get(
    "S2S_RISK_MULTICLASS_LOG_WEIGHT",
    "0.0" if (statistical_probability_calibration_enabled
              or member_correction_enabled) else "0.25"))
conditional_amount_observation_weight = float(os.environ.get(
    "S2S_CONDITIONAL_AMOUNT_OBSERVATION_WEIGHT",
    "0.0" if (statistical_probability_calibration_enabled
              or member_correction_enabled) else "0.05"))
conditional_amount_max_adjustment_mm = float(os.environ.get(
    "S2S_CONDITIONAL_AMOUNT_MAX_ADJUSTMENT_MM", "8.0"))
risk_minimum_gate = float(os.environ.get("S2S_RISK_MINIMUM_GATE", "0.30"))
risk_spatial_residual_max = float(os.environ.get(
    "S2S_RISK_SPATIAL_RESIDUAL_MAX", "0.20"))
risk_spread_loss_weight = float(os.environ.get(
    "S2S_RISK_SPREAD_WEIGHT",
    "0.0" if (statistical_probability_calibration_enabled
              or member_correction_enabled) else "0.01"))
risk_minimum_spread_ratio = float(os.environ.get(
    "S2S_RISK_MINIMUM_SPREAD_RATIO",
    "0.30" if probability_schema in (
        "subseasonal_rank_preserving_v4",
        "subseasonal_rank_preserving_window_v5",
        "subseasonal_rank_residual_window_v6") else "0.70"))
# Sharpness is secondary and is rewarded only after calibration is competitive.
risk_spread_skill_temperature = float(os.environ.get(
    "S2S_RISK_SPREAD_SKILL_TEMPERATURE", "0.005"))
risk_kernel_dressing = os.environ.get("S2S_RISK_KERNEL_DRESSING", "0") == "1"
risk_kernel_bandwidth_fraction = float(os.environ.get(
    "S2S_RISK_KERNEL_BANDWIDTH_FRACTION", "0.15"))
risk_kernel_min_bandwidth_mm = float(os.environ.get(
    "S2S_RISK_KERNEL_MIN_BANDWIDTH_MM", "0.5"))
amount_bias_calibration_enabled = os.environ.get(
    "S2S_AMOUNT_BIAS_CALIBRATION", "0") == "1"
amount_bias_calibration_samples = int(os.environ.get(
    "S2S_AMOUNT_BIAS_CALIBRATION_SAMPLES", "72"))
amount_bias_calibration_max_abs_mm = float(os.environ.get(
    "S2S_AMOUNT_BIAS_CALIBRATION_MAX_ABS_MM", "4.0"))
# A global positive-slope calibration cannot change ROC ordering.  The small
# spatial rank adapter has its own weak pairwise objective, while Brier/log
# scores continue to constrain probability calibration.
risk_rank_loss_weight = float(os.environ.get(
    "S2S_RISK_RANK_LOSS_WEIGHT",
    "0.02" if member_correction_enabled else
    ("0.08" if risk_rank_residual_enabled else
    ("0.0" if (risk_rank_preserving_calibration
                or statistical_probability_calibration_enabled) else "0.10"))))
# The rank-preserving baseline calibrates raw ensemble probabilities and does
# not need to distort the shared amount backbone.
risk_backbone_gradient_scale = float(os.environ.get(
    "S2S_RISK_BACKBONE_GRADIENT_SCALE",
    "0.0" if (risk_rank_preserving_calibration
               or statistical_probability_calibration_enabled
               or member_correction_enabled or direct_event_enabled) else "0.05"))
risk_statistical_calibration_samples = int(os.environ.get(
    "S2S_RISK_STATISTICAL_CALIBRATION_SAMPLES", "240"))
risk_statistical_minimum_spread_ratio = float(os.environ.get(
    "S2S_RISK_STATISTICAL_MINIMUM_SPREAD_RATIO", "0.70"))
if min(subseasonal_bias_loss_weight, subseasonal_local_regret_weight,
       subseasonal_wet_fraction_loss_weight,
       subseasonal_wet_amount_loss_weight,
       subseasonal_local_regret_margin_mm_day, subseasonal_occurrence_loss_weight,
       subseasonal_fss_loss_weight,
       subseasonal_strong_csi_loss_weight,
       subseasonal_tp_loss_weight,
       risk_log_loss_weight, risk_bss_loss_weight,
       risk_rank_loss_weight, risk_spread_loss_weight,
       risk_multiclass_log_loss_weight,
       conditional_amount_observation_weight) < 0:
    raise ValueError("Risk auxiliary loss weights must be nonnegative")
if direct_event_amount_adapter_max_mm <= 0:
    raise ValueError("Direct-event weekly amount bound must be positive")
if risk_window_specific_calibration and not risk_rank_preserving_calibration:
    raise ValueError(
        "Window-specific calibration requires rank-preserving calibration")
if risk_calibration_window_shrinkage_weight < 0:
    raise ValueError("Window calibration shrinkage weight must be nonnegative")
if risk_rank_residual_max < 0:
    raise ValueError("Risk rank-residual bound must be nonnegative")
if subseasonal_bias_loss_scale_mm <= 0:
    raise ValueError("Subseasonal bias loss scale must be positive")
if not 0 <= risk_backbone_gradient_scale <= 1:
    raise ValueError("Risk-backbone gradient scale must be in [0,1]")
if not 0 <= risk_minimum_gate < 1:
    raise ValueError("Risk minimum gate must be in [0,1)")
if not 0 < risk_minimum_spread_ratio <= 1:
    raise ValueError("Risk minimum spread ratio must be in (0,1]")
if not 0 < risk_statistical_minimum_spread_ratio <= 1:
    raise ValueError("Statistical risk spread ratio must be in (0,1]")
if risk_statistical_calibration_samples < 0:
    raise ValueError("Statistical calibration sample count must be nonnegative")
if risk_spread_skill_temperature <= 0:
    raise ValueError("Risk spread skill temperature must be positive")
if min(risk_kernel_bandwidth_fraction, risk_kernel_min_bandwidth_mm,
       risk_spatial_residual_max,
       amount_bias_calibration_max_abs_mm,
       conditional_amount_max_adjustment_mm) <= 0:
    raise ValueError("Post-processing scales must be positive")
if amount_bias_calibration_samples < 12:
    raise ValueError("Amount bias calibration needs at least 12 training samples")
weekly_conditioning_enabled = weekly_allocation_enabled
allocation_reweighting_enabled = weekly_allocation_enabled
allocation_support_preserving_enabled = weekly_allocation_enabled
event_conditioned_allocation_enabled = (
    os.environ.get("S2S_EVENT_CONDITIONED_ALLOCATION", "1" if weekly_allocation_enabled else "0") == "1")
occurrence_log_weight_scale = float(os.environ.get("S2S_OCCURRENCE_LOG_WEIGHT_SCALE", "2.0"))
heavy_log_weight_scale = float(os.environ.get("S2S_HEAVY_LOG_WEIGHT_SCALE", "0.75"))
event_birth_score_max_mm = float(os.environ.get("S2S_EVENT_BIRTH_SCORE_MAX_MM", "0.15"))
hurdle_tail_allocation_enabled = (
    os.environ.get("S2S_HURDLE_TAIL_ALLOCATION", "1" if weekly_allocation_enabled else "0") == "1")
support_shrink_max_mm = float(os.environ.get("S2S_SUPPORT_SHRINK_MAX_MM", "0.5"))
tail_concentration_scale = float(os.environ.get("S2S_TAIL_CONCENTRATION_SCALE", "1.0"))
lead_correction_gating_enabled = (
    os.environ.get("S2S_LEAD_CORRECTION_GATING", "0" if lead_adaptive_enabled else
                   ("1" if weekly_allocation_enabled else "0")) == "1")
lead_correction_days = (1, 10, 20, 30, 46)
lead_correction_strengths = (0.35, 0.40, 0.65, 0.85, 1.0)
support_fraction_loss_weight = float(os.environ.get("S2S_SUPPORT_FRACTION_LOSS_WEIGHT", "0.02"))
daily_tail_mass_loss_weight = float(os.environ.get("S2S_DAILY_TAIL_MASS_LOSS_WEIGHT", "0.02"))
if min(occurrence_log_weight_scale, heavy_log_weight_scale, event_birth_score_max_mm,
       support_shrink_max_mm, tail_concentration_scale, support_fraction_loss_weight,
       daily_tail_mass_loss_weight) < 0:
    raise ValueError("Event-conditioned allocation scales must be nonnegative")
if hurdle_tail_allocation_enabled and not event_conditioned_allocation_enabled:
    raise ValueError("Hurdle-tail allocation requires event-conditioned allocation")
weekly_bias_anchor_enabled = (
    os.environ.get("S2S_WEEKLY_BIAS_ANCHOR",
                   "1" if weekly_allocation_enabled else "0") == "1")
# Permit spatial redistribution while blocking the multi-millimetre regional
# dry drift observed in the v2 D15--42 accumulations.
regional_mean_change_limit_mm = float(os.environ.get(
    "S2S_REGIONAL_MEAN_CHANGE_LIMIT_MM",
    "0.10" if member_correction_enabled else "0.03"))
weekly_objective_enabled = os.environ.get(
    "S2S_WEEKLY_OBJECTIVE", "0" if lead_adaptive_enabled else "1") == "1"
allocation_stability_loss_weight = 0.0
if weekly_allocation_enabled:
    confidence_gate_enabled = False
    occurrence_residual_gate_enabled = False
    decomposition_loss_weight = 0.0
    confidence_loss_weight = 0.0
    baseline_regret_loss_weight = 0.0
    # Direct final-output constraints are deliberately light: protect event
    # structure and the heavy-rain tail without reviving the old residual gate.
    # The previous run reduced false alarms by deleting too many weak-rain
    # hits. Give misses slightly more weight and reduce the dry-only pressure.
    occurrence_loss_weight = float(os.environ.get(
        "S2S_OCCURRENCE_LOSS_WEIGHT", "0.01"))
    dry_amount_loss_weight = float(os.environ.get(
        "S2S_DRY_AMOUNT_LOSS_WEIGHT", "0.001"))
    false_alarm_weight = float(os.environ.get("S2S_FALSE_ALARM_WEIGHT", "0.45"))
    wet_intensity_loss_weight = 0.015
    use_tp_loss = False
    event_loss_weight = float(os.environ.get("S2S_EVENT_LOSS_WEIGHT", "0.01"))
    weekly_loss_weight = float(os.environ.get("S2S_WEEKLY_LOSS_WEIGHT", "0.05"))
    weekly_csi5_loss_weight = float(os.environ.get("S2S_WEEKLY_CSI5_LOSS_WEIGHT", "0.01"))
    weekly_fss_loss_weight = float(os.environ.get("S2S_WEEKLY_FSS_LOSS_WEIGHT", "0.005"))
    weekly_tail_loss_weight = float(os.environ.get("S2S_WEEKLY_TAIL_LOSS_WEIGHT", "0.01"))
    bias_loss_weight = 0.5
    allocation_stability_loss_weight = 0.002
    validation_every = 100
if min(weekly_loss_weight, weekly_csi5_loss_weight,
       weekly_fss_loss_weight, weekly_tail_loss_weight) < 0:
    raise ValueError("Weekly loss weights must be nonnegative")

# 真值数据缩放因子（用于单位转换）
# 真值数据已乘以86400秒/天，转换为日累积降水量
# 所以这里设置为1.0，不再额外乘以86400
truth_scale_factor = 1.0  # 真值已经处理过，不需要再乘86400

# data config
data_config = {
    "dataset_name": "precipitation",
    "data_path": os.environ.get(
        "S2S_DATA_ROOT", "/home/bingxing2/home/scx7exf/prep_data"),
    "sequence_length": 1,  # 恢复序列长度，确保维度匹配
    "img_size": 32,  # 保持图像尺寸
    "img_channel": model_input_channels,
    "output_channel": 1,  # 残差输出通道数（对应真值，只有1个）
    "add_noise": True,  # 添加噪声增强
    "img_hz_flip": True,  # 水平翻转增强
    "region": "china",  # 数据区域：global 或 china
    "lat_range": (15, 55),  # 中国区域纬度范围
    "lon_range": (70, 140),  # 中国区域经度范围
    "use_land_mask": True,  # 是否使用陆地掩码（处理海洋NaN值）
}

# ===== Step 1: SimpleUNet Baseline 的 embed_dim 和 dim_mults（硬编码）=====
# SimpleUNet 4层UNet深度=4（与test目录一致：64→128→256→512→512）
# 下采样倍数 = 2^4 = 16，保证中国区32×32/全球121×240等奇数尺寸也能被padding后正确对齐
embed_dim = 64            # SimpleUNet base_dim = 64
dim_mults = (1, 2, 4, 8)  # 4层，每层通道倍增（与simple_unet_backbone.py完全对齐）
batch_size = 1

# Human-readable labels must remain safe as a single Linux path component.
# Full resolved configuration is persisted in run.json/checkpoint metadata.
model_name = (f"{backbone}-{optimizer}-d{embed_dim}-in{model_input_channels}"
              f"-weekalloc{int(weekly_allocation_enabled)}"
              f"-adaptive{int(lead_adaptive_enabled)}"
              f"-eventalloc{int(event_conditioned_allocation_enabled)}"
              f"-hurdletail{int(hurdle_tail_allocation_enabled)}")

# ===== 结果目录统一管理：所有输出（模型/NC/可视化/TensorBoard）都放在results下 =====
# 原问题：tensorboard_logs单独在项目根、global_correction_results单独在根，造成"可视化结果不在results文件夹"
# 新结构：
#   result_root/<run_number>/
#       ├── <model_name>/              模型checkpoint + training_loss.png + nc_results/（trainer保存）
#       ├── tensorboard_logs/          TensorBoard日志（统一收敛到results下）
#       └── global_correction_results/ infer_global推理NC + 后续plot_metrics图（对齐test目录结构）
# 从当前代码文件位置计算工程根目录。这样工程改名、移动或复制后，结果仍会
# 写入这份工程自身的 results/，而不会在旧的硬编码路径另建同名工程目录。
project_root = os.path.abspath(os.environ.get("S2S_PROJECT_ROOT", os.path.dirname(__file__)))
result_root = os.path.join(project_root, "results")

# Run allocation belongs to run_pipeline.py, never to config imports.
run_number = int(os.environ.get("S2S_RUN_NUMBER", "0"))
current_run_dir = os.path.join(result_root, str(run_number))
tensorboard_run_dir = os.path.join(current_run_dir, "tensorboard")
global_output_dir = os.path.join(current_run_dir, "predictions")
