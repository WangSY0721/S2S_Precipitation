from data_split_policy import split_metadata
import copy
import json
import torch
import os
import shutil
import torch.distributed as dist
from pathlib import Path
from torch.optim import Adam, AdamW
from torch.utils.tensorboard import SummaryWriter
import netCDF4 as nc
import numpy as np
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .utils import cycle, exists
from torch.optim.lr_scheduler import LambdaLR
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config_server as config


class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        with torch.no_grad():
            for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
                old_weight, up_weight = ma_params.data, current_params.data
                ma_params.data.copy_(self.update_average(old_weight, up_weight))

            # BatchNorm running_mean/running_var/num_batches_tracked are buffers,
            # not parameters. The old EMA implementation left them frozen, so
            # ema_model.train() and ema_model.eval() produced radically different
            # predictions. Copy all buffers from the trained model on every EMA
            # update; registered normalization buffers are copied consistently too.
            self.copy_model_buffers(ma_model, current_model)

    @staticmethod
    def copy_model_buffers(ma_model, current_model):
        with torch.no_grad():
            current_buffers = dict(current_model.named_buffers())
            for name, ma_buffer in ma_model.named_buffers():
                current_buffer = current_buffers.get(name)
                if current_buffer is not None:
                    ma_buffer.copy_(current_buffer)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


# trainer class
class Trainer(object):
    def __init__(
        self,
        rank,
        diffusion_model,
        train_dl,
        val_dl,
        sample_num_of_frame,
        init_num_of_frame,
        scheduler_function,
        ema_decay=0.995,
        train_lr=1e-4,
        train_num_steps=1000000,
        scheduler_checkpoint_step=100000,
        step_start_ema=2000,
        update_ema_every=10,
        save_and_sample_every=1000,
        results_folder="./results",
        tensorboard_dir="./tensorboard_logs/diffusion-video/",
        model_name="model",
        val_num_of_batch=2,
        optimizer="adam",
        dataset=None,
        val_dataset=None,  # 新增：保存验证数据集引用
    ):
        super().__init__()
        self.model = diffusion_model
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)
        self.update_ema_every = update_ema_every
        self.sample_num_of_frame = sample_num_of_frame
        self.val_num_of_batch = val_num_of_batch

        self.step_start_ema = step_start_ema
        self.save_and_sample_every = save_and_sample_every

        self.train_num_steps = train_num_steps

        self.train_dl_class = train_dl
        self.val_dl_class = val_dl
        self.train_dl = cycle(train_dl)
        self.val_dl = cycle(val_dl)
        
        # 保存数据集对象，用于反归一化
        self.dataset = dataset
        self.val_dataset = val_dataset  # 保存验证数据集引用
        
        # 保存固定的验证数据，确保每次验证使用相同的batch
        self.fixed_val_batches = []
        for i, batch in enumerate(val_dl):
            if i >= val_num_of_batch:
                break
            self.fixed_val_batches.append(batch)
        if optimizer == "adam":
            self.opt = Adam(diffusion_model.parameters(), lr=train_lr)
        elif optimizer == "adamw":
            self.opt = AdamW(diffusion_model.parameters(), lr=train_lr)
        self.scheduler = LambdaLR(self.opt, lr_lambda=scheduler_function)

        self.step = 0
        self.device = rank
        self.init_num_of_frame = init_num_of_frame
        self.scheduler_checkpoint_step = scheduler_checkpoint_step

        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name

        if os.path.isdir(tensorboard_dir):
            shutil.rmtree(tensorboard_dir, ignore_errors=True)
        self.writer = SummaryWriter(tensorboard_dir)

        self.train_losses = []
        self.train_steps = []

        self.reset_parameters()

    def reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def _plot_loss_curve(self):
        if len(self.train_losses) < 2:
            return
        
        # 顶刊风格：Times New Roman 字体 + 白底 + 去掉上右边框
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
        plt.rcParams['mathtext.fontset'] = 'stix'
        plt.rcParams['axes.spines.top'] = False
        plt.rcParams['axes.spines.right'] = False
        
        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
        
        steps = np.array(self.train_steps)
        losses = np.array(self.train_losses, dtype=np.float64)
        
        # ---- 顶刊专业配色方案 ----
        # Raw Loss：极淡蓝灰，只保留细线无marker，不抢眼
        ax.plot(steps, losses, linestyle='-', linewidth=0.4,
                color='#9ecae1', alpha=0.25, label='Raw Loss')
        
        # 主平滑曲线：EMA β=0.995 (~200步)，皇家蓝 + 深线宽，突出趋势
        ema_slow = self._compute_ema(losses, beta=0.995)
        ax.plot(steps, ema_slow, linestyle='-', linewidth=2.2,
                color='#2166ac', alpha=1.0, zorder=5,
                label='EMA (β=0.995, ≈200 steps)')
        
        # 辅助平滑：100步滑动平均，暗橙虚线，与主蓝线互补验证
        if len(losses) >= 100:
            ma_100 = self._compute_moving_avg(losses, window=100)
            ax.plot(steps, ma_100, linestyle=(0, (5, 3)), linewidth=1.6,
                    color='#d94801', alpha=0.95,
                    label='Moving Avg (w=100)')
        
        # 收敛参考线：收敛水平虚线 + 最终值标注
        if len(self.train_losses) >= 100:
            avg_100 = np.mean(self.train_losses[-100:])
            ax.axhline(y=avg_100, color='#555555', linestyle=(0, (3, 3)),
                       linewidth=1.1, alpha=0.85)
            # 在参考线右侧标注数值
            ax.text(steps[-1] * 1.01, avg_100, f'  Final: {avg_100:.4f}',
                    va='center', fontsize=9, color='#333333', fontweight='bold')
        
        # ---- 轴样式 ----
        ax.set_xlabel('Training Step', fontsize=12, fontweight='bold')
        ax.set_ylabel('Loss Value', fontsize=12, fontweight='bold')
        ax.tick_params(axis='both', labelsize=10, direction='out', length=4)
        ax.spines['left'].set_linewidth(1.1)
        ax.spines['bottom'].set_linewidth(1.1)
        
        # 网格：极淡，只画横线
        ax.yaxis.grid(True, linestyle='--', linewidth=0.4, alpha=0.55, color='#cccccc')
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
        
        # Y轴自动收紧：从 0 到 loss 最大值的 1.05 倍
        y_min = 0.0
        y_max = min(np.max(losses) * 1.05, np.percentile(losses, 99) * 1.15)
        ax.set_ylim([y_min, y_max])
        ax.set_xlim([steps[0], steps[-1]])
        
        # 图例：右上角无边框，白底
        legend = ax.legend(fontsize=9, loc='upper right', frameon=True,
                           fancybox=False, edgecolor='#dddddd',
                           borderpad=0.5, labelspacing=0.4)
        legend.get_frame().set_alpha(0.95)
        
        plt.tight_layout(pad=0.8)
        loss_plot_path = str(self.results_folder / "training_loss.png")
        plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight',
                    facecolor='white')
        plt.close()
        
        # 恢复默认
        plt.rcParams.update(plt.rcParamsDefault)
        
        print(f"[Step {self.step}] Loss curve saved to: {loss_plot_path}")
    
    @staticmethod
    def _compute_ema(data, beta=0.99):
        """计算带偏差修正的指数移动平均 (Bias-Corrected EMA)"""
        n = len(data)
        ema = np.zeros(n, dtype=np.float64)
        ema_uncorrected = 0.0
        for i in range(n):
            ema_uncorrected = beta * ema_uncorrected + (1 - beta) * data[i]
            # 偏差修正：除以 (1 - beta^(i+1))，消除前期偏移
            bias_correction = 1.0 - beta ** (i + 1)
            ema[i] = ema_uncorrected / bias_correction if bias_correction > 1e-8 else ema_uncorrected
        return ema
    
    @staticmethod
    def _compute_moving_avg(data, window=100):
        """计算简单滑动平均（顶刊常用100窗口，更稳定）"""
        n = len(data)
        result = np.zeros(n, dtype=np.float64)
        for i in range(n):
            start = max(0, i - window + 1)
            result[i] = np.mean(data[start:i+1])
        return result

    def step_ema(self):
        if self.step < self.step_start_ema:
            self.reset_parameters()
        else:
            self.ema.update_model_average(self.ema_model, self.model)

    def save(self):
        if self.device == 0:
            data = {
                "step": self.step,
                "model": self.model.module.state_dict(),
                "ema": self.ema_model.module.state_dict(),
                "normalization": {
                    "type": getattr(self.model.module, "norm_type", "batch"),
                    "groups": getattr(self.model.module, "norm_groups", 8),
                },
                "target_schema": getattr(self.dataset, "target_schema", "legacy_anomaly"),
                "evaluation_weights": "model",
                "architecture": self.model.module.architecture_metadata(),
                "data_split": split_metadata(),
            }
            if hasattr(self.dataset, "input_metadata"):
                data["input_schema"] = self.dataset.input_metadata()
            else:
                data["input_schema"] = {"channels": 10, "tp_members": 10}
            idx = (self.step // self.save_and_sample_every) % 3
            # Keep the filesystem name independent of the descriptive experiment
            # label. Linux limits one path component to 255 bytes; the former
            # config-rich model_name could exceed that limit after suffixes.
            torch.save(data, str(self.results_folder / f"training_state_{idx}.pt"))

    def load(self, idx=0, load_step=True):
        checkpoint_path = self.results_folder / f"training_state_{idx}.pt"
        if not checkpoint_path.exists():
            # Backward compatibility for runs saved before short stable names.
            checkpoint_path = self.results_folder / f"{self.model_name}_{idx}.pt"
        data = torch.load(
            str(checkpoint_path),
            map_location=lambda storage, loc: storage,
        )

        if load_step:
            self.step = data["step"]
        
        model_state_dict = data["model"]
        ema_state_dict = data["ema"]
        
        # 处理time_pos_emb的尺寸不匹配（从46天改为10天时）
        for state_dict in [model_state_dict, ema_state_dict]:
            for key in list(state_dict.keys()):
                if 'time_pos_emb' in key:
                    old_emb = state_dict[key]
                    if old_emb.shape[0] > 10:
                        state_dict[key] = old_emb[:10]
                        print(f"[Checkpoint加载] 截断 {key}: {old_emb.shape} -> {state_dict[key].shape}")
        
        self.model.module.load_state_dict(model_state_dict)
        self.ema_model.module.load_state_dict(ema_state_dict)

    def _get_output_lat_lon(self, height, width):
        if (
            hasattr(self, "dataset")
            and self.dataset is not None
        ):
            if (
                getattr(self.dataset, "forecast_lats_region", None) is not None
                and getattr(self.dataset, "forecast_lons_region", None) is not None
            ):
                lats = np.asarray(self.dataset.forecast_lats_region, dtype=np.float32)
                lons = np.asarray(self.dataset.forecast_lons_region, dtype=np.float32)
                if len(lats) == height and len(lons) == width:
                    return lats, lons

        lats = np.linspace(-90, 90, height, dtype=np.float32)
        lons = np.linspace(-180, 180, width, dtype=np.float32)
        return lats, lons

    def _set_lat_lon_attrs(self, lat_var, lon_var):
        lat_var.units = "degrees_north"
        lat_var.standard_name = "latitude"
        lat_var.long_name = "latitude"
        lat_var.axis = "Y"
        lon_var.units = "degrees_east"
        lon_var.standard_name = "longitude"
        lon_var.long_name = "longitude"
        lon_var.axis = "X"

    def _forecast_to_truth_space(self, forecast):
        """线性归一化下forecast和truth已在同一空间，直接返回"""
        return forecast

    def _residual_clip_value(self):
        return float(getattr(config, "residual_clip_value", 0.8))

    def _correction_gain(self):
        return float(getattr(config, "correction_gain", 1.0))

    def _positive_residual_clip_value(self):
        return float(getattr(config, "positive_residual_clip_value", self._residual_clip_value()))

    def _negative_residual_clip_value(self):
        return float(getattr(config, "negative_residual_clip_value", self._residual_clip_value()))

    def _positive_correction_gain(self):
        return float(getattr(config, "positive_correction_gain", 1.0))

    def _negative_correction_gain(self):
        return float(getattr(config, "negative_correction_gain", 1.0))

    def _residual_vis_scale(self):
        return max(
            self._positive_residual_clip_value(),
            self._negative_residual_clip_value(),
            1e-8,
        )

    def _encode_residual_target(self, residual):
        pos_clip = self._positive_residual_clip_value()
        neg_clip = self._negative_residual_clip_value()
        positive = residual.clamp(min=0.0, max=pos_clip) / pos_clip
        negative = residual.clamp(min=-neg_clip, max=0.0) / neg_clip
        return (positive + negative).clamp(-1.0, 1.0)

    def _decode_residual_prediction(self, residual):
        if getattr(self.model.module, 'weekly_allocation_enabled', False):
            return self.model.module.decode_residual_prediction(residual)
        positive = residual.clamp(min=0.0) * self._positive_residual_clip_value()
        negative = residual.clamp(max=0.0) * self._negative_residual_clip_value()
        decoded = positive + negative
        max_abs = float(getattr(config, "max_abs_residual_norm", 1.0))
        return decoded.clamp(-max_abs, max_abs)

    def _stabilize_residual_correction(self, forecast_truth_space, residual_decoded):
        residual_decoded = np.asarray(residual_decoded, dtype=np.float32)

        if bool(getattr(config, "remove_negative_residual_bias", True)):
            axes = tuple(range(1, residual_decoded.ndim))
            residual_mean = np.mean(residual_decoded, axis=axes, keepdims=True)
            negative_mean = np.minimum(residual_mean, 0.0)
            strength = float(getattr(config, "negative_bias_remove_strength", 0.75))
            residual_decoded = residual_decoded - strength * negative_mean

        if bool(getattr(config, "preserve_strong_forecast", False)):
            protect_threshold = float(getattr(config, "protect_forecast_threshold", 0.35))
            negative_limit = float(getattr(config, "protected_negative_residual_limit", 0.03))
            strong_forecast_mask = forecast_truth_space >= protect_threshold
            residual_decoded = np.where(
                strong_forecast_mask,
                np.maximum(residual_decoded, -negative_limit),
                residual_decoded,
            )
        max_abs_residual = float(getattr(config, "max_abs_residual_norm", 1.0))
        residual_decoded = np.clip(residual_decoded, -max_abs_residual, max_abs_residual)
        return residual_decoded

    def _clip_corrected_norm(self, corrected_norm):
        clip_min = float(getattr(config, "prediction_norm_clip_min", -1.0))
        clip_max = float(getattr(config, "prediction_norm_clip_max", 1.0))
        return np.clip(corrected_norm, clip_min, clip_max)

    def _protect_forecast_intensity(self, forecast_truth_space, corrected_norm):
        if not bool(getattr(config, "preserve_strong_forecast", False)):
            return corrected_norm

        protect_threshold = float(getattr(config, "protect_forecast_threshold", 0.35))
        allowed_drop = float(getattr(config, "strong_forecast_allowed_norm_drop", 0.05))
        retain_ratio = float(getattr(config, "strong_forecast_retain_ratio", 0.9))
        strong_forecast_mask = forecast_truth_space >= protect_threshold
        floor_by_drop = forecast_truth_space - allowed_drop
        floor_by_ratio = forecast_truth_space * retain_ratio
        protected_floor = np.maximum(floor_by_drop, floor_by_ratio)
        return np.where(strong_forecast_mask, np.maximum(corrected_norm, protected_floor), corrected_norm)

    def _get_residual_blend_weight(self, step):
        return float(getattr(config, "residual_blend_weight", 1.0))

    def _apply_residual_correction(self, forecast_truth_space, residual_prediction, step=None):
        """Simplified residual correction: corrected = forecast + blend_weight * decoded_residual
        与test目录完全一致，去掉所有stabilize/protect/clip中间步骤。
        """
        # Step 1: Decode model output to residual (this is needed - it converts the model's
        # sigmoid-like output to actual residual values)
        raw_residual_decoded = self._decode_residual_prediction(residual_prediction).detach().cpu().numpy()
        residual_decoded = raw_residual_decoded.copy()
        
        # Step 1.5: Apply residual blend weight (与infer_global保持一致，防止配置生效不一致)
        blend_w = self._get_residual_blend_weight(step)
        if blend_w != 1.0:
            residual_decoded = residual_decoded * blend_w
        
        # Step 2: Simple addition - no stabilization, no protection, no clipping
        # 与test目录一致: corrected = forecast + residual
        if forecast_truth_space.ndim == 4:
            if forecast_truth_space.shape[1] > 1:
                corrected_norm = forecast_truth_space + residual_decoded
            else:
                corrected_norm = forecast_truth_space + residual_decoded[:, np.newaxis, :, :]
        else:
            if residual_decoded.ndim == 4 and residual_decoded.shape[1] == 1:
                residual_decoded = residual_decoded[:, 0, :, :]
            corrected_norm = forecast_truth_space + residual_decoded
        
        return corrected_norm, residual_decoded, raw_residual_decoded

    def _zero_protect_correction(self, forecast_denorm, corrected_denorm, raw_ensemble=None):
        """可选的旧经验后处理；基础验证默认直接返回模型订正。 

        原理：RMSE好但MAE差的典型原因是大量无雨格点(raw<0.1mm)被模型叠加正残差，
             生成0.1~1mm虚假小降水。这些小虚假值对平方误差(RMSE)贡献小但被线性累加到MAE；
             同步影响集合分布（CRPS）和降水区域空间结构（FSS）。

             CRPS/MAE根因：模型学习的残差基于tp确定性预报（训练基线），
             但对集合成员直接加同一残差。若tp与ensemble_mean有系统性偏差，
             则 corrected_members_mean = ensemble_mean + residual ≠ truth，
             导致CRPS和MAE系统性恶化。

             修复：对集合成员应用残差时加上(tp - ensemble_mean)补偿，保证
             mean(corrected_members) = ensemble_mean + residual + tp - ensemble_mean
             = tp + residual ≈ truth

        Args:
            forecast_denorm: (T, H, W) 原始预报 mm（raw_forecast即tp单成员）
            corrected_denorm: (T, H, W) 订正后预报 mm
            raw_ensemble: (T, 10, H, W) 原始集合成员 mm（可选）

        Returns:
            (corrected_denorm, corrected_members_denorm)
        """
        if not getattr(config, "apply_heuristic_postprocessing", False):
            residual = corrected_denorm - forecast_denorm
            if raw_ensemble is not None:
                if getattr(self.dataset, "target_schema", "legacy_anomaly") in (
                        "ensemble_direct_v1", "deterministic_calibrated_direct_v1",
                        "deterministic_lead_adaptive_v2", "deterministic_lead_adaptive_v3",
                        "subseasonal_distribution_v1", "subseasonal_distribution_v2",
                    "subseasonal_distribution_v3", "subseasonal_distribution_v4",
                    "subseasonal_ordinal_distribution_v5",
                    "subseasonal_dynamical_distribution_v6",
                    "subseasonal_calibrated_distribution_v7",
                    "subseasonal_hybrid_statistical_v8"):
                    residual = corrected_denorm - raw_ensemble.mean(axis=1)
                corrected_members = np.maximum(
                    raw_ensemble + residual[:, np.newaxis, :, :], 0.0
                )
            else:
                corrected_members = corrected_denorm[:, np.newaxis, :, :]
            return corrected_denorm, corrected_members
        residual_mm = corrected_denorm - forecast_denorm  # (T, H, W)
        T_days = residual_mm.shape[0]

        # ========== 残差门控 v5（与infer_global完全一致）==========
        # ===== 预计算"弱降水通行区"mask（v4机制保留）=====
        if raw_ensemble is not None:
            ensemble_mean_2d = np.mean(raw_ensemble, axis=1)  # (T, H, W)
            weak_rain_candidate = (ensemble_mean_2d > 0.1) | (forecast_denorm > 0.1)
        else:
            ensemble_mean_2d = None
            weak_rain_candidate = forecast_denorm > 0.1

        # ===== 门控1：三档阈值零值保护 + 通行豁免（v4不变）=====
        zero_T1 = forecast_denorm < 0.2
        block_strict = zero_T1 & (~weak_rain_candidate) & (residual_mm > 0)
        residual_mm = np.where(block_strict, 0.0, residual_mm)
        limit_weak = zero_T1 & weak_rain_candidate & (residual_mm > 0.3)
        residual_mm = np.where(limit_weak, 0.3, residual_mm)

        zero_T2 = (forecast_denorm >= 0.2) & (forecast_denorm < 0.35)
        limit_T2_normal = zero_T2 & (~weak_rain_candidate) & (residual_mm > 0.5)
        residual_mm = np.where(limit_T2_normal, 0.5, residual_mm)
        limit_T2_weak = zero_T2 & weak_rain_candidate & (residual_mm > 0.8)
        residual_mm = np.where(limit_T2_weak, 0.8, residual_mm)

        strict_mask = forecast_denorm < 0.05
        tmp_corrected = forecast_denorm + residual_mm
        residual_mm = np.where(strict_mask & (tmp_corrected < 0.1), -forecast_denorm, residual_mm)

        # ===== 门控2 v5：预报偏高/偏低区域残差抑制（阈值0.2mm，系数×0.42/×0.55）=====
        if ensemble_mean_2d is not None:
            over_mask = forecast_denorm > (ensemble_mean_2d + 0.2)  # 0.3→0.2
            damp_over_coef = np.where(weak_rain_candidate & over_mask, 0.55,  # 0.65→0.55
                             np.where(over_mask, 0.42, 1.0))  # 0.5→0.42
            residual_mm = np.where(over_mask & (residual_mm > 0),
                                   residual_mm * damp_over_coef, residual_mm)

            under_mask = forecast_denorm < (ensemble_mean_2d - 0.3)
            residual_mm = np.where(under_mask & (residual_mm < 0),
                                   residual_mm * 0.7, residual_mm)

        # ===== 门控3 v5：中低雨强正残差阻尼（微收紧）=====
        damp_05_2 = (forecast_denorm >= 0.5) & (forecast_denorm < 2.0) & (residual_mm > 0)
        damp_coef_05_2 = np.where(weak_rain_candidate & damp_05_2, 0.72, 0.60)  # 0.8/0.65→0.72/0.60
        residual_mm = np.where(damp_05_2, residual_mm * damp_coef_05_2, residual_mm)

        damp_2_5 = (forecast_denorm >= 2.0) & (forecast_denorm < 5.0) & (residual_mm > 0)
        damp_coef_2_5 = np.where(weak_rain_candidate & damp_2_5, 0.90, 0.82)  # 0.95/0.85→0.90/0.82
        residual_mm = np.where(damp_2_5, residual_mm * damp_coef_2_5, residual_mm)

        # ===== 门控4：长时效正残差衰减 =====
        # Day 1-46 基础实验关闭该经验衰减，所有时效权重统一为 1.0。
        lt_decay = np.ones((T_days, 1, 1), dtype=np.float64)
        if not getattr(config, "uniform_lead_time_weight", False):
            for t in range(T_days):
                if t >= 7:
                    lt_decay[t, 0, 0] = 0.92
                elif t >= 5:
                    lt_decay[t, 0, 0] = 0.96
        pos_res_mask = residual_mm > 0
        residual_mm = np.where(pos_res_mask, residual_mm * lt_decay, residual_mm)

        # 应用残差并非负
        corrected_denorm = forecast_denorm + residual_mm
        corrected_denorm = np.maximum(corrected_denorm, 0.0)

        # ===== 门控5（新增）：空间孤立弱降水碎点过滤 =====
        cand_isolated = (corrected_denorm >= 0.05) & (corrected_denorm <= 1.5)
        if np.any(cand_isolated):
            try:
                from scipy.ndimage import uniform_filter
                has_rain_arr = (corrected_denorm > 0.1).astype(np.float32)
                nc = uniform_filter(has_rain_arr, size=(1, 3, 3), mode='constant') * 9.0
                real_neighbors = nc - has_rain_arr
                isolated_mask = cand_isolated & (real_neighbors <= 1.0)
                corrected_denorm = np.where(isolated_mask, 0.0, corrected_denorm)
            except Exception:
                pass

        corrected_members_denorm = None
        if raw_ensemble is not None:
            # ---- 集合成员同步五重门控 v5 ----
            residual_mm_final = corrected_denorm - forecast_denorm
            residual_4d = residual_mm_final[:, np.newaxis, :, :]
            T_members = raw_ensemble.shape[0]
            N_members = raw_ensemble.shape[1]

            # ===== CRPS/MAE修复：tp vs ensemble_mean补偿 =====
            ensemble_mean = np.mean(raw_ensemble, axis=1, keepdims=True)
            tp_ensemble_bias = forecast_denorm[:, np.newaxis, :, :] - ensemble_mean
            adjusted_residual_4d = residual_4d + tp_ensemble_bias

            corrected_members_denorm = raw_ensemble + adjusted_residual_4d
            corrected_members_denorm = np.maximum(corrected_members_denorm, 0.0)

            member_ens_mean_5d = np.broadcast_to(ensemble_mean, raw_ensemble.shape)
            mem_weak_cand = (member_ens_mean_5d > 0.1) | (raw_ensemble > 0.1)

            # 门控1：成员三档零值保护 + 通行豁免（不变）
            member_T1 = raw_ensemble < 0.2
            mem_T1_res = corrected_members_denorm - raw_ensemble
            mem_T1_strict = member_T1 & (~mem_weak_cand) & (mem_T1_res > 0)
            corrected_members_denorm = np.where(mem_T1_strict, raw_ensemble, corrected_members_denorm)
            mem_T1_weak = member_T1 & mem_weak_cand & (mem_T1_res > 0.3)
            corrected_members_denorm = np.where(mem_T1_weak, raw_ensemble + 0.3, corrected_members_denorm)

            member_T2 = (raw_ensemble >= 0.2) & (raw_ensemble < 0.35)
            mem_T2_res = corrected_members_denorm - raw_ensemble
            mem_T2_norm = member_T2 & (~mem_weak_cand) & (mem_T2_res > 0.5)
            corrected_members_denorm = np.where(mem_T2_norm, raw_ensemble + 0.5, corrected_members_denorm)
            mem_T2_weak = member_T2 & mem_weak_cand & (mem_T2_res > 0.8)
            corrected_members_denorm = np.where(mem_T2_weak, raw_ensemble + 0.8, corrected_members_denorm)

            strict_member = raw_ensemble < 0.05
            corrected_members_denorm = np.where(
                strict_member & (corrected_members_denorm < 0.1), 0.0, corrected_members_denorm
            )

            # 门控2 v5：成员级偏高抑制（阈值0.2mm，×0.42/×0.55）
            mem_res_post = corrected_members_denorm - raw_ensemble
            mem_over = raw_ensemble > (member_ens_mean_5d + 0.2)
            damp_over_mem = np.where(mem_weak_cand & mem_over, 0.55,
                            np.where(mem_over, 0.42, 1.0))
            mem_damp_over = mem_over & (mem_res_post > 0)
            corrected_members_denorm = np.where(mem_damp_over,
                                                raw_ensemble + mem_res_post * damp_over_mem,
                                                corrected_members_denorm)
            mem_under = raw_ensemble < (member_ens_mean_5d - 0.3)
            mem_res_post2 = corrected_members_denorm - raw_ensemble
            mem_damp_under = mem_under & (mem_res_post2 < 0)
            corrected_members_denorm = np.where(mem_damp_under,
                                                raw_ensemble + mem_res_post2 * 0.7,
                                                corrected_members_denorm)
            # 门控3 v5：成员级中低雨强阻尼（微收紧）
            mem_res_post3 = corrected_members_denorm - raw_ensemble
            damp_mem_05_2 = (raw_ensemble >= 0.5) & (raw_ensemble < 2.0) & (mem_res_post3 > 0)
            damp_mem_c1 = np.where(mem_weak_cand & damp_mem_05_2, 0.72, 0.60)
            corrected_members_denorm = np.where(damp_mem_05_2,
                                                raw_ensemble + mem_res_post3 * damp_mem_c1,
                                                corrected_members_denorm)
            mem_res_post4 = corrected_members_denorm - raw_ensemble
            damp_mem_2_5 = (raw_ensemble >= 2.0) & (raw_ensemble < 5.0) & (mem_res_post4 > 0)
            damp_mem_c2 = np.where(mem_weak_cand & damp_mem_2_5, 0.90, 0.82)
            corrected_members_denorm = np.where(damp_mem_2_5,
                                                raw_ensemble + mem_res_post4 * damp_mem_c2,
                                                corrected_members_denorm)
            # 门控4：成员级长时效正残差衰减
            lt_decay_4d = np.ones((T_members, 1, 1, 1), dtype=np.float64)
            if not getattr(config, "uniform_lead_time_weight", False):
                for t in range(T_members):
                    if t >= 7:
                        lt_decay_4d[t, 0, 0, 0] = 0.92
                    elif t >= 5:
                        lt_decay_4d[t, 0, 0, 0] = 0.96
            mem_res_lt = corrected_members_denorm - raw_ensemble
            pos_mem_mask = mem_res_lt > 0
            corrected_members_denorm = np.where(pos_mem_mask,
                                                raw_ensemble + mem_res_lt * lt_decay_4d,
                                                corrected_members_denorm)
            corrected_members_denorm = np.maximum(corrected_members_denorm, 0.0)

            # 门控5：成员级空间孤立碎点过滤（逐成员）
            try:
                from scipy.ndimage import uniform_filter
                for m in range(N_members):
                    mem_slice = corrected_members_denorm[:, m, :, :]
                    cand_mem = (mem_slice >= 0.05) & (mem_slice <= 1.5)
                    if np.any(cand_mem):
                        has_rain_m = (mem_slice > 0.1).astype(np.float32)
                        nc_m = uniform_filter(has_rain_m, size=(1, 3, 3), mode='constant') * 9.0
                        real_n_m = nc_m - has_rain_m
                        isolated_m = cand_mem & (real_n_m <= 1.0)
                        mem_slice = np.where(isolated_m, 0.0, mem_slice)
                        corrected_members_denorm[:, m, :, :] = mem_slice
            except Exception:
                pass
            corrected_members_denorm = np.maximum(corrected_members_denorm, 0.0)

        return corrected_denorm, corrected_members_denorm

    def train(self):
        selector = None
        if getattr(config, "select_on_validation", False):
            if getattr(self.dataset, "target_schema", "") not in (
                    "ensemble_direct_v1", "deterministic_calibrated_direct_v1",
                    "deterministic_lead_adaptive_v2", "deterministic_lead_adaptive_v3",
                    "subseasonal_distribution_v1", "subseasonal_distribution_v2",
                    "subseasonal_distribution_v3", "subseasonal_distribution_v4",
                    "subseasonal_ordinal_distribution_v5",
                    "subseasonal_dynamical_distribution_v6",
                    "subseasonal_calibrated_distribution_v7",
                    "subseasonal_hybrid_statistical_v8"):
                raise ValueError("Validation selector requires direct physical-anchor residual training")
            if self.device == 0:
                from .validation_selection import ValidationSelector
                selector = ValidationSelector(self)
            dist.barrier()

        while self.step < self.train_num_steps:
            if (self.step >= self.scheduler_checkpoint_step) and (self.step != 0):
                self.scheduler.step()
            
            # 获取数据
            data = next(self.train_dl)
            # Meteorological correction: learn the residual in normalized truth space,
            # conditioned on the original forecast sequence.
            land_mask = None
            cond_data = None
            if isinstance(data, dict):
                cond_data = data["forecast"].to(self.device)
                truth_data = data["truth"].to(self.device)
                if "land_mask" in data:
                    land_mask = data["land_mask"].to(self.device)
            else:
                truth_data = data.to(self.device)

            if len(truth_data.shape) == 4:
                truth_data = truth_data.unsqueeze(2)
            # cond_data: (T, B, n_members, H, W) - 保持5D，不额外处理
            # DeterministicCorrection.forward 直接接收5D cond_video
            train_data = truth_data
            baseline_data = None
            if cond_data is not None:
                forecast_in_truth_space = self._forecast_to_truth_space(cond_data)

                # 数据集显式给出确定性 TP 距平基准，确保训练目标严格为：
                # truth_anomaly_norm - forecast_anomaly_norm。
                tp_baseline = data.get("baseline")
                if tp_baseline is not None:
                    baseline_data = tp_baseline.to(self.device, dtype=truth_data.dtype)
                    residual_target = truth_data - baseline_data
                else:
                    # Fallback：取不到tp单成员时保持10成员均值逻辑（兼容无raw_forecast的情况）
                    baseline_data = forecast_in_truth_space.mean(dim=2, keepdim=True)
                    residual_target = truth_data - baseline_data
                    if self.step < 3:
                        print(f"[WARN] 无法获取tp归一化基准，fallback到10成员均值（可能导致基准不一致）")

                train_data = self._encode_residual_target(residual_target)

            # 保存最近一次的baseline，用于每100步诊断弱降水残差分布
            self._last_baseline = baseline_data.detach() if baseline_data is not None else None

            with torch.cuda.amp.autocast():
                # 准备 TP Loss 所需的物理空间数据
                raw_fc_mm_tensor = None
                raw_tr_mm_tensor = None
                raw_ensemble_mm_tensor = None
                clim_truth_mm_tensor = None
                lats_tensor = None
                use_tp = getattr(config, 'use_tp_loss', False)
                if use_tp or getattr(config, 'bias_loss_weight', 0.0) > 0 or getattr(config, 'temporal_enabled', False):
                    # raw_forecast: (T, B, 1, H, W) mm单位
                    raw_forecast_batch = data.get("raw_forecast")
                    if raw_forecast_batch is not None:
                        raw_fc_mm_tensor = raw_forecast_batch.to(self.device)
                        if raw_fc_mm_tensor.ndim == 4:
                            raw_fc_mm_tensor = raw_fc_mm_tensor.unsqueeze(2)

                    # raw_truth: (T, B, 1, H, W) mm单位
                    raw_truth_batch = data.get("raw_truth")
                    if raw_truth_batch is not None:
                        raw_tr_mm_tensor = raw_truth_batch.to(self.device)
                        if raw_tr_mm_tensor.ndim == 4:
                            raw_tr_mm_tensor = raw_tr_mm_tensor.unsqueeze(2)
                    if "clim_truth" in data:
                        clim_truth_mm_tensor = data["clim_truth"].to(self.device)
                    if "raw_ensemble" in data:
                        raw_ensemble_mm_tensor = data["raw_ensemble"].to(self.device)

                    # 获取纬度数组
                    if hasattr(self, 'dataset') and self.dataset is not None:
                        ds = self.dataset
                        if hasattr(ds, 'forecast_lats_region') and ds.forecast_lats_region is not None:
                            lats_tensor = torch.as_tensor(
                                ds.forecast_lats_region, dtype=torch.float32
                            )

                self.model.module.gradient_diagnostics = self.device == 0 and self.step % 500 == 0
                loss = self.model(
                    train_data,
                    cond_video=cond_data,
                    land_mask=land_mask,
                    weight_video=truth_data,
                    baseline_video=baseline_data,
                    forecast_context=data.get('forecast_context') if isinstance(data, dict) else None,
                    target_video=truth_data,
                    raw_forecast_mm=raw_fc_mm_tensor,
                    raw_truth_mm=raw_tr_mm_tensor,
                    clim_truth_mm=clim_truth_mm_tensor,
                    raw_ensemble_mm=raw_ensemble_mm_tensor,
                    lats=lats_tensor,
                )

            loss = loss / config.gradient_accumulate_every
            loss.backward()
            
            if (self.step + 1) % config.gradient_accumulate_every == 0:
                # 添加梯度裁剪，防止梯度爆炸，max_norm=0.5让训练更稳定
                router = getattr(self.model.module, 'rain_redistributor', None)
                routing_parameters = list(router.parameters()) if router is not None else []
                routing_ids = {id(p) for p in routing_parameters}
                torch.nn.utils.clip_grad_norm_(
                    (p for p in self.model.parameters() if id(p) not in routing_ids), max_norm=0.5)
                if routing_parameters:
                    torch.nn.utils.clip_grad_norm_(routing_parameters, max_norm=0.5)
                self.opt.step()
                self.opt.zero_grad()
            
            if self.device == 0:
                current_loss = loss.item() * config.gradient_accumulate_every
                self.writer.add_scalar("sequence_length", train_data.shape[0], self.step)
                self.writer.add_scalar("loss", current_loss, self.step)
                
                self.train_losses.append(current_loss)
                self.train_steps.append(self.step)
                
                if self.step % 100 == 0:
                    print(f"[Step {self.step}] Loss: {current_loss:.6f}")
                    
                    # ===== 辅助诊断：读取并打印_loss分项（帮助判断correction_loss是否生效、残差范围是否合理）=====
                    try:
                        core_model = self.model.module if hasattr(self.model, "module") else self.model
                        ld = getattr(core_model, "_last_loss_dict", None)
                        if ld is not None and isinstance(ld, dict):
                            print(f"[Step {self.step}] ===== Loss分项诊断 =====")
                            order = [
                                ("编码空间主损失(未加权)", True),
                                ("物理空间correction_loss(×w前)", True),
                                ("解码后残差损失(×w前)", True),
                                ("FSS损失(×w前)", True),
                                ("物理空间mm损失(×w前)", True),
                                ("spatial_consistency_loss", True),
                                ("negative_residual_weighted_factor", False),
                                ("基线baseline_norm_mean", False),
                                ("目标correction_norm_mean", False),
                                ("tp_loss_value", True),
                                ("main_mse_loss", True),
                                ("event_bce_loss", True),
                                ("weighted_event_loss", True),
                                ("event_soft_pod", False),
                                ("occurrence_tversky_loss", True),
                                ("weighted_occurrence_loss", True),
                                ("dry_amount_loss", True),
                                ("weighted_dry_amount_loss", True),
                                ("wet_intensity_loss", True),
                                ("weighted_wet_intensity_loss", True),
                                ("confidence_loss", True),
                                ("weighted_confidence_loss", True),
                                ("confidence_mean", False),
                                ("confidence_oracle_mean", False),
                                ("occurrence_gate_mean", False),
                                ("baseline_regret_loss", True),
                                ("weighted_baseline_regret_loss", True),
                                ("baseline_regret_violation_fraction", False),
                                ("local_component_loss", True),
                                ("circulation_component_loss", True),
                                ("weighted_decomposition_loss", True),
                                ("weekly_mean_loss", True),
                                ("weighted_weekly_loss", True),
                                ("weekly_csi5_loss", True),
                                ("weekly_fss_loss", True),
                                ("weekly_tail_loss", True),
                                ("weighted_weekly_structure_loss", True),
                                ("daily_auxiliary_weight", False),
                                ("subseasonal_amount_loss", True),
                                ("subseasonal_local_regret_loss", True),
                                ("weighted_subseasonal_local_regret_loss", True),
                                ("subseasonal_wet_fraction_loss", True),
                                ("weighted_subseasonal_wet_fraction_loss", True),
                                ("subseasonal_wet_amount_loss", True),
                                ("weighted_subseasonal_wet_amount_loss", True),
                                ("member_crps_loss", True),
                                ("subseasonal_strong_amount_loss", True),
                                ("weighted_subseasonal_strong_amount_loss", True),
                                ("subseasonal_fss_loss", True),
                                ("weighted_subseasonal_fss_loss", True),
                                ("subseasonal_tp_loss", True),
                                ("weighted_subseasonal_tp_loss", True),
                                ("weighted_daily_heavy_event_loss", True),
                                ("subseasonal_tp_score", False),
                                ("subseasonal_fss_3", False),
                                ("subseasonal_fss_9", False),
                                ("weighted_subseasonal_occurrence_loss", True),
                                ("subseasonal_output_grad_amount", False),
                                ("subseasonal_output_grad_wet_amount", False),
                                ("subseasonal_output_grad_occurrence", False),
                                ("subseasonal_output_grad_wet_fraction", False),
                                ("subseasonal_output_grad_fss", False),
                                ("subseasonal_output_grad_tp", False),
                                ("subseasonal_output_grad_probability", False),
                                ("subseasonal_output_grad_member_crps", False),
                                ("subseasonal_output_grad_tp_probability_cosine", False),
                                ("subseasonal_output_grad_tp_amount_cosine", False),
                                ("subseasonal_output_grad_amount_occurrence_cosine", False),
                                ("subseasonal_output_grad_amount_fss_cosine", False),
                                ("subseasonal_output_grad_occurrence_fss_cosine", False),
                                ("subseasonal_wet_fraction_pred_d15_21", False),
                                ("subseasonal_wet_fraction_obs_d15_21", False),
                                ("subseasonal_wet_fraction_pred_d22_28", False),
                                ("subseasonal_wet_fraction_obs_d22_28", False),
                                ("subseasonal_wet_fraction_pred_d29_35", False),
                                ("subseasonal_wet_fraction_obs_d29_35", False),
                                ("subseasonal_wet_fraction_pred_d36_42", False),
                                ("subseasonal_wet_fraction_obs_d36_42", False),
                                ("subseasonal_wet_fraction_pred_d43_46", False),
                                ("subseasonal_wet_fraction_obs_d43_46", False),
                                ("subseasonal_rps", True),
                                ("subseasonal_focused_brier", True),
                                ("subseasonal_log_loss", True),
                                ("subseasonal_rank_loss", True),
                                ("risk_rank_residual_abs_mean", False),
                                ("risk_rank_residual_abs_max", False),
                                ("risk_multiclass_log_loss", True),
                                ("conditional_amount_observation_loss", True),
                                ("risk_spread_loss", True),
                                ("risk_bss_loss", True),
                                ("risk_bss_loss_weight", False),
                                ("risk_bss_p80_15_21", False),
                                ("risk_bss_p80_22_28", False),
                                ("risk_bss_p80_29_35", False),
                                ("risk_bss_p80_36_42", False),
                                ("risk_bss_p80_43_46", False),
                                ("risk_bss_p80_penalty_15_21", True),
                                ("risk_bss_p80_penalty_22_28", True),
                                ("risk_bss_p80_penalty_29_35", True),
                                ("risk_bss_p80_penalty_36_42", True),
                                ("risk_bss_p80_penalty_43_46", True),
                                ("risk_spread_skill_gate_mean", False),
                                ("risk_spread_projection_weight_mean", False),
                                ("risk_spatial_residual_scale_mean", False),
                                ("risk_spread_ratio_mean", False),
                                ("subseasonal_probability_objective", True),
                                ("subseasonal_intensity_loss", True),
                                ("weighted_subseasonal_loss", True),
                                ("risk_probability_p67_mean", False),
                                ("risk_probability_p80_mean", False),
                                ("risk_probability_p85_mean", False),
                                ("risk_probability_p90_mean", False),
                                ("risk_probability_p95_mean", False),
                                ("risk_ensemble_gate_mean", False),
                                ("risk_probability_spatial_std", False),
                                ("risk_calibration_gate", False),
                                ("risk_calibration_gate_min", False),
                                ("risk_calibration_gate_max", False),
                                ("risk_calibration_gate_d15_21", False),
                                ("risk_calibration_gate_d22_28", False),
                                ("risk_calibration_gate_d29_35", False),
                                ("risk_calibration_gate_d36_42", False),
                                ("risk_calibration_gate_d43_46", False),
                                ("risk_calibration_shift_d15_21", False),
                                ("risk_calibration_shift_d22_28", False),
                                ("risk_calibration_shift_d29_35", False),
                                ("risk_calibration_shift_d36_42", False),
                                ("risk_calibration_shift_d43_46", False),
                                ("risk_calibration_shift", False),
                                ("risk_calibration_shift_abs_mean", False),
                                ("risk_calibration_gap_mean", False),
                                ("risk_calibration_window_shrinkage_loss", True),
                                ("weekly_soft_csi5", False),
                                ("weekly_soft_fss", False),
                                ("allocation_stability_loss", True),
                                ("weighted_allocation_stability_loss", True),
                                ("event_log_weight_abs", False),
                                ("event_log_weight_saturation_fraction", False),
                                ("event_birth_score_mean_mm", False),
                                ("event_birth_active_fraction", False),
                                ("event_occurrence_probability_mean", False),
                                ("event_heavy_probability_mean", False),
                                ("lead_correction_strength_mean", False),
                                ("lead_correction_strength_d1", False),
                                ("lead_correction_strength_d46", False),
                                ("physical_event_loss", True),
                                ("soft_csi_score", False),
                                ("weighted_physical_event_loss", True),
                                ("regional_bias_loss", True),
                                ("weighted_bias_loss", True),
                                ("regional_bias_mm", False),
                                ("tp_all_metric", False),
                            ]
                            for name, is_loss in order:
                                if name in ld:
                                    v = ld[name]
                                    tag = "损失" if is_loss else "指标"
                                    print(f"    {tag}-{name}: {v:.6f}")
                            contribution_keys = (
                                "weighted_subseasonal_loss",
                                "weighted_subseasonal_local_regret_loss",
                                "weighted_decomposition_loss",
                                "weighted_confidence_loss",
                                "weighted_occurrence_loss",
                                "weighted_dry_amount_loss",
                                "weighted_wet_intensity_loss",
                                "risk_spatial_residual_scale_mean",
                                "risk_calibration_gate",
                                "risk_spread_ratio_mean",
                            )
                            contribution = {key: float(ld[key]) for key in contribution_keys
                                            if key in ld and isinstance(ld[key], (int, float))}
                            if contribution:
                                print("    [Module contribution snapshot] "
                                      + json.dumps(contribution, sort_keys=True), flush=True)
                            for prefix in ("target", "output"):
                                q_keys = [f"{prefix}_{q}" for q in ("q01", "q05", "q50", "q95", "q99")]
                                if all(key in ld for key in q_keys):
                                    values = ", ".join(f"{ld[key]:+.4f}" for key in q_keys)
                                    print(f"    {prefix} q01/q05/q50/q95/q99: {values}")
                                sat_key = f"{prefix}_saturation_ratio"
                                if sat_key in ld:
                                    print(f"    {prefix} |x|>=0.99: {ld[sat_key]:.4%}")
                            # 范围检查
                            if "模型输出x_recon范围_min" in ld and "目标x_start范围_min" in ld:
                                print(f"    范围-模型输出x_recon: [{ld['模型输出x_recon范围_min']:.3f}, {ld['模型输出x_recon范围_max']:.3f}]")
                                print(f"    范围-目标x_start:      [{ld['目标x_start范围_min']:.3f}, {ld['目标x_start范围_max']:.3f}]")
                                # 如果超出±1说明Tanh饱和或clip异常，给警告
                                if abs(ld["模型输出x_recon范围_min"]) > 1.05 or ld["模型输出x_recon范围_max"] > 1.05:
                                    print(f"    ⚠️  WARNING: 模型输出超出Tanh输出范围±1，可能存在梯度饱和！")
                    except Exception:
                        # 任何诊断打印失败都不影响训练
                        pass
                    
                    total_grad_norm = 0.0
                    for param in self.model.parameters():
                        if param.grad is not None:
                            total_grad_norm += (param.grad.norm().item() ** 2)
                    total_grad_norm = total_grad_norm ** 0.5
                    print(f"[Step {self.step}] Gradient norm: {total_grad_norm:.6f}")
                    
                    print(f"[Step {self.step}] train_data stats: min={train_data.min().item():.6f}, max={train_data.max().item():.6f}, mean={train_data.mean().item():.6f}, std={train_data.std().item():.6f}")
                    target_diag = train_data.detach().float().reshape(-1)
                    target_q = torch.quantile(
                        target_diag,
                        torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99], device=target_diag.device),
                    )
                    target_sat = (target_diag.abs() >= 0.99).float().mean()
                    print(f"[Step {self.step}] target residual q01/q05/q50/q95/q99: "
                          f"{[round(float(v), 5) for v in target_q]}")
                    print(f"[Step {self.step}] target residual |x|>=0.99: {float(target_sat):.4%}")
                    print(f"[Step {self.step}] truth_data stats: min={truth_data.min().item():.6f}, max={truth_data.max().item():.6f}, mean={truth_data.mean().item():.6f}, std={truth_data.std().item():.6f}")
                    if cond_data is not None:
                        print(f"[Step {self.step}] cond_data stats: min={cond_data.min().item():.6f}, max={cond_data.max().item():.6f}, mean={cond_data.mean().item():.6f}, std={cond_data.std().item():.6f}")
                    
                    # ===== 辅助诊断：训练数据弱降水区残差分布（与推理时一致的分bin口径）=====
                    # 从truth_data和tp_baseline计算残差目标，观察训练目标中正/负弱降水残差比例
                    try:
                        if cond_data is not None and truth_data is not None:
                            # baseline_data(tp_norm)与truth_data的差异就是残差目标（近似，未过encode）
                            # cond_data shape: (T, B, n_members, H, W), baseline 取 n_members 第0位即tp
                            if hasattr(self, '_last_baseline') and self._last_baseline is not None:
                                base = self._last_baseline
                                if base.shape == truth_data.shape:
                                    res_target = (truth_data - base).detach().cpu().numpy().astype(np.float32)
                                    # 取第一个batch做统计，避免太重
                                    first = res_target[:, 0] if res_target.ndim == 5 else res_target[0]
                                    pos_wk = np.mean((first > 0) & (first < 0.85 / 20))  # 归一化空间下"弱正残差"估计
                                    neg_wk = np.mean((first < 0) & (first > -1.2 / 20))
                                    print(f"[Step {self.step}] 训练目标残差分布: 弱正残差比例≈{pos_wk:.2%}, 弱负残差比例≈{neg_wk:.2%}")
                                    print(f"[Step {self.step}] 训练目标残差范围: [{first.min():.4f}, {first.max():.4f}], mean={first.mean():.4f}")
                    except Exception:
                        pass
                    
                    self._plot_loss_curve()
            dist.barrier()

            if (self.update_ema_every > 0) and (self.step % self.update_ema_every == 0):
                self.step_ema()

            # 测试阶段每隔 save_and_sample_every 步生成输出
            # if (self.step in [999]) and (self.step != 0):
            if (self.step % self.save_and_sample_every == 0) and (self.step != 0):
                # 确定性模型无需检查transform_fn和otherlogs
                # 使用固定的验证数据，确保每次验证使用相同的batch
                evaluation_model = self.model if getattr(config, "evaluation_weights", "model") == "model" else self.ema_model
                ema_was_training = evaluation_model.training
                evaluation_model.eval()
                for i, batch in enumerate(self.fixed_val_batches):
                    # 处理气象数据格式
                    if isinstance(batch, dict):
                        batch_data = batch["forecast"].to(self.device)  # (T, B, 10, H, W)
                        batch_true = batch["truth"].to(self.device)
                    else:
                        batch_data = batch[: self.init_num_of_frame].to(self.device)
                        batch_true = batch

                    # 确保形状为 5D: (T, B, C, H, W)
                    if len(batch_data.shape) == 4:
                        batch_data = batch_data.unsqueeze(2)  # 变为 (T, B, 1, H, W)
                    elif len(batch_data.shape) == 3:
                        batch_data = batch_data.unsqueeze(1).unsqueeze(2)  # 变为 (T, 1, 1, H, W)
                    
                    # 模型预测 - 使用完整的预报序列作为输入
                    # 传入完整的forecast数据，而不仅仅是init_num_of_frame帧
                    residuals = evaluation_model.module.sample(
                        batch_data,
                        getattr(config, "forecast_lead_time", batch_data.shape[0]),
                        baseline_norm=batch['baseline'].to(self.device) if isinstance(batch, dict) else None,
                        forecast_context=batch.get('forecast_context') if isinstance(batch, dict) else None,
                        raw_ensemble_mm=(batch.get('raw_ensemble').to(self.device)
                                         if isinstance(batch, dict) and batch.get('raw_ensemble') is not None
                                         else None),
                    )
                    
                    # 保存原始预测结果用于nc文件（未经过激活函数处理）
                    residuals_raw = residuals
                    
                    # 反归一化到 [0, 1] 范围并添加非负约束，仅用于可视化
                    residual_vis_scale = self._residual_vis_scale()
                    residuals_vis = (self._decode_residual_prediction(residuals) + residual_vis_scale) / (
                        2.0 * residual_vis_scale
                    )
                    self.writer.add_video(
                        f"samples_device/device{self.device}/num{i}",
                        residuals_vis.clamp(0.0, 1.0).transpose(0, 1),
                        self.step // self.save_and_sample_every,
                    )
                    
                    # 处理真实帧数据格式
                    if isinstance(batch, dict):
                        self.writer.add_video(
                            f"true_frames/device{self.device}/num{i}",
                            batch_true.transpose(0, 1),
                            self.step // self.save_and_sample_every,
                        )
                    else:
                        self.writer.add_video(
                            f"true_frames/device{self.device}/num{i}",
                            batch.transpose(0, 1),
                            self.step // self.save_and_sample_every,
                        )
                    
                    # ===== 训练中期只做轻量级诊断，不再保存NC（避免产生多个冗余.nc文件） =====
                    # NC文件仅在训练结束时由 final_save() 统一保存，保证结果目录干净，只有一个最终NC
                    if isinstance(batch, dict) and self.device == 0:
                        forecast_norm = batch["forecast"][:, 0, :, :, :]  # (T, n_members, H, W)
                        truth_norm = batch["truth"][:, 0, 0, :, :]       # (T, H, W)
                        residuals_np = residuals_raw.detach().cpu().numpy()
                        if residuals_np.ndim == 5:
                            residuals_np = residuals_np[:, 0, 0, :, :]
                        elif residuals_np.ndim == 4:
                            residuals_np = residuals_np[:, 0, :, :]
                        print(f"[Step {self.step}] 中期诊断 batch{i}:")
                        print(f"  forecast_norm range: [{forecast_norm.min().item():.4f}, {forecast_norm.max().item():.4f}]")
                        print(f"  truth_norm range:    [{truth_norm.min().item():.4f}, {truth_norm.max().item():.4f}]")
                        print(f"  model_residual range:[{residuals_np.min():.4f}, {residuals_np.max():.4f}], mean={residuals_np.mean():.4f}")
                if self.device == 0:
                    self.save()
                dist.barrier()
                if ema_was_training:
                    evaluation_model.train()
                
                # 训练将正常进行到配置的训练步数，不再在step999停止

            self.step += 1
            if getattr(config, "select_on_validation", False) and (
                self.step % config.validation_every == 0 or self.step == self.train_num_steps
            ):
                if self.device == 0:
                    selector.check(self.step)
                dist.barrier()
        
        if self.device == 0:
            self.writer.flush()
            print(f"[训练结束] TensorBoard日志已刷新")
        
        if getattr(config, "select_on_validation", False):
            # Compose independent deterministic/probability winners before the
            # final model is restored on every distributed worker.
            if self.device == 0:
                selector.finalize_hybrid()
            dist.barrier()
            # last_trained.pt was saved by selector.check before restoring this candidate.
            selected = torch.load(self.results_folder / 'best_candidate.pt', map_location='cpu')
            self.model.module.load_state_dict(selected['model'], strict=True)
            if self.device == 0:
                print(f"[Selected] step={selected['step']}; {selected['selection']}")
            dist.barrier()
        # 内部最终评估使用选定的普通权重，与后续独立推理一致。
        self.final_save()
    
    def final_save(self):
        """Save training state only; independent inference owns NC production."""
        if self.device == 0:
            ds = self.dataset
            calibration = (ds.get_deterministic_calibration()
                           if hasattr(ds, 'get_deterministic_calibration') else None)
            payload = dict(forecast_min=float(ds.forecast_min), forecast_max=float(ds.forecast_max),
                           truth_min=float(ds.truth_min), truth_max=float(ds.truth_max))
            if calibration is not None:
                payload.update(
                    deterministic_cutoffs=np.asarray(calibration['cutoffs']),
                    deterministic_forecast_quantiles=np.asarray(calibration['forecast_quantiles']),
                    deterministic_truth_quantiles=np.asarray(calibration['truth_quantiles']),
                    deterministic_quantile_probabilities=np.asarray(calibration['probabilities']),
                    deterministic_wet_threshold=float(calibration['wet_threshold']),
                )
            np.savez(self.results_folder / "normalization_params.npz", **payload)
            self.save()
            self.writer.flush()
            self.writer.close()
            print(f"[Training complete] checkpoints and normalization: {self.results_folder}")
        dist.barrier()

