import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import argparse
import sys
import netCDF4 as nc
from scipy.ndimage import uniform_filter

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.unicode_minus': False,
})

CSI_THRESHOLDS = [0.1, 5.0]
FSS_WINDOWS = [3, 9]
FSS_THRESHOLD = 1.0
TP_THRESHOLD = 1.0

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_nc_data(filepath):
    """加载NC文件，支持新格式(time, lead_time, lat, lon)"""
    f = nc.Dataset(filepath, 'r')
    print(f"[NC] Loading: {filepath}")
    print(f"[NC] Variables: {list(f.variables.keys())}")

    truth = f.variables['truth'][:] if 'truth' in f.variables else None
    forecast = f.variables['forecast'][:] if 'forecast' in f.variables else None
    corrected = f.variables['corrected'][:] if 'corrected' in f.variables else None
    statistical_baseline = (f.variables['statistical_baseline'][:]
                            if 'statistical_baseline' in f.variables else None)
    lats = f.variables['lat'][:] if 'lat' in f.variables else None
    lons = f.variables['lon'][:] if 'lon' in f.variables else None

    land_mask = None
    if 'land_mask' in f.variables:
        lm_raw = f.variables['land_mask'][:]
        land_mask = lm_raw > 0.5

    sample_dates = None
    if 'time' in f.variables:
        sample_dates = []
        for i in range(len(f.variables['time'])):
            try:
                value = f.variables['time'][i]
                sample_dates.append(value.decode('utf-8') if isinstance(value, bytes) else str(value))
            except Exception:
                sample_dates.append(str(i))

    # 填充NaN
    if forecast is not None:
        forecast = np.nan_to_num(forecast, nan=0.0).astype(np.float32)
    if truth is not None:
        truth = np.nan_to_num(truth, nan=0.0).astype(np.float32)
    if corrected is not None:
        corrected = np.nan_to_num(corrected, nan=0.0).astype(np.float32)
    if statistical_baseline is not None:
        statistical_baseline = np.nan_to_num(
            statistical_baseline, nan=0.0).astype(np.float32)

    # The primary evaluation is deterministic ECMWF versus corrected forecast.
    # Do not load the very large member variables merely to draw an unused orange line.
    forecast_members = None
    corrected_members = None

    # 维度对齐检查
    if lats is not None and forecast is not None:
        h_dim, w_dim = forecast.shape[-2], forecast.shape[-1]
        lat_len, lon_len = len(lats), len(lons)
        if h_dim == lon_len and w_dim == lat_len:
            print("[NC] lat/lon 维度与数据不匹配，自动交换")
            forecast = np.swapaxes(forecast, -2, -1)
            if truth is not None:
                truth = np.swapaxes(truth, -2, -1)
            if corrected is not None:
                corrected = np.swapaxes(corrected, -2, -1)
            if statistical_baseline is not None:
                statistical_baseline = np.swapaxes(statistical_baseline, -2, -1)
            lats, lons = lons, lats
        # 对齐land_mask — 与test目录一致：使用scipy zoom order=0
        if land_mask is not None:
            lm_h, lm_w = land_mask.shape[-2], land_mask.shape[-1]
            if lm_h != lat_len or lm_w != lon_len:
                from scipy.ndimage import zoom
                lat_ratio = lat_len / lm_h
                lon_ratio = lon_len / lm_w
                land_mask = zoom(land_mask.astype(np.float32), (lat_ratio, lon_ratio), order=0) > 0.5

    f.close()
    print(f"[NC] Loaded: forecast={forecast.shape}, corrected={corrected.shape if corrected is not None else None}")
    print(f"[NC] lats=[{lats.min():.2f}, {lats.max():.2f}], lons=[{lons.min():.2f}, {lons.max():.2f}]")
    return (truth, forecast, corrected, statistical_baseline, lats, lons,
            land_mask, sample_dates, forecast_members, corrected_members)


def compute_csi(obs, pred, threshold):
    """CSI at given threshold — 与test/plot_results.py完全一致：使用 >= """
    mask = np.isfinite(obs) & np.isfinite(pred)
    o = obs[mask]
    p = pred[mask]
    o_rain = o >= threshold
    p_rain = p >= threshold
    H = int(np.sum(p_rain & o_rain))
    FA = int(np.sum(p_rain & ~o_rain))
    M = int(np.sum(~p_rain & o_rain))
    return H / (H + FA + M) if (H + FA + M) > 0 else 0.0


def compute_hard_fss(pred_2d, obs_2d, threshold, window_size):
    """FSS — 与test/plot_results.py完全一致：使用 >= """
    f_bin = (pred_2d >= threshold).astype(np.float64)
    o_bin = (obs_2d >= threshold).astype(np.float64)
    Pf = uniform_filter(f_bin, size=window_size, mode='constant')
    Po = uniform_filter(o_bin, size=window_size, mode='constant')
    num = np.sum((Pf - Po) ** 2)
    den = np.sum(Pf ** 2) + np.sum(Po ** 2) + 1e-8
    return float(1.0 - num / den)


def compute_tp_from_contingency(obs, pred, threshold, land_mask=None):
    """TP (Threat Performance) score based on contingency table.
    
    与test/plot_results.py完全一致。
    
    Contingency table:
      NA: forecast>=thr AND obs>=thr  (hit)
      NB: forecast<thr AND obs>=thr  (miss)
      NC: forecast>=thr AND obs<thr  (false alarm)
      ND: forecast<thr AND obs<thr   (correct negative)
    
    TS_j = NA / (NA + NB + NC)
    PC_j = (NA + ND) / (NA + NB + NC + ND)
    """
    if land_mask is not None:
        obs = obs[land_mask]
        pred = pred[land_mask]
    mask = np.isfinite(obs) & np.isfinite(pred)
    o = obs[mask]
    p = pred[mask]

    NA = int(np.sum((p >= threshold) & (o >= threshold)))
    NB = int(np.sum((p < threshold) & (o >= threshold)))
    NC = int(np.sum((p >= threshold) & (o < threshold)))
    ND = int(np.sum((p < threshold) & (o < threshold)))

    TS = NA / (NA + NB + NC) if (NA + NB + NC) > 0 else 0.0
    PC = (NA + ND) / (NA + NB + NC + ND) if (NA + NB + NC + ND) > 0 else 0.0

    return TS, PC


def compute_metrics_per_member(truth, forecast, corrected, lats, lons,
                               forecast_members=None, corrected_members=None,
                               lat_range=(15, 55), lon_range=(70, 140),
                               land_mask=None):
    """逐成员计算所有指标（与plot_metrics_vs_leadtime.py一致）

    Args:
        truth: (n_samples, T, H, W)
        forecast: (n_samples, T, H, W) — raw deterministic ECMWF forecast
        corrected: (n_samples, T, H, W)
        forecast_members: (n_samples, T, M, H, W) — M=10 members
        corrected_members: (n_samples, T, M, H, W)
    """
    if truth.ndim == 3:
        truth = truth[np.newaxis, :, :, :]
        forecast = forecast[np.newaxis, :, :, :]
        if corrected is not None:
            corrected = corrected[np.newaxis, :, :, :]
        if forecast_members is not None and forecast_members.ndim == 4:
            forecast_members = forecast_members[np.newaxis, :, :, :, :]
        if corrected_members is not None and corrected_members.ndim == 4:
            corrected_members = corrected_members[np.newaxis, :, :, :, :]

    n_samples, T, H, W = truth.shape

    # 裁剪到中国区域
    if lats is not None and lons is not None:
        lat_mask = (lats >= lat_range[0]) & (lats <= lat_range[1])
        lon_mask = (lons >= lon_range[0]) & (lons <= lon_range[1])
        truth = truth[:, :, lat_mask, :][:, :, :, lon_mask]
        forecast = forecast[:, :, lat_mask, :][:, :, :, lon_mask]
        if corrected is not None:
            corrected = corrected[:, :, lat_mask, :][:, :, :, lon_mask]
        if forecast_members is not None:
            forecast_members = forecast_members[:, :, :, lat_mask, :][:, :, :, :, lon_mask]
        if corrected_members is not None:
            corrected_members = corrected_members[:, :, :, lat_mask, :][:, :, :, :, lon_mask]
        if land_mask is not None:
            land_mask = land_mask[lat_mask, :][:, lon_mask]

    # 陆地掩码
    if land_mask is not None:
        land = land_mask.astype(bool)
    else:
        land = np.ones((H, W), dtype=bool)

    n_members = forecast_members.shape[2] if forecast_members is not None else 10

    print(f"\n[指标计算] 样本数={n_samples}, 时效={T}天, 成员数={n_members}")
    print(f"[指标计算] 数据shape: truth={truth.shape}, members={forecast_members.shape if forecast_members is not None else None}")
    print(f"[指标计算] 陆地占比: {np.mean(land):.2%}")

    # 逐成员累加器
    sum_rmse_f = np.zeros(T)
    sum_rmse_c = np.zeros(T)
    sum_mae_f = np.zeros(T)
    sum_mae_c = np.zeros(T)
    sum_acc_f = np.zeros(T)
    sum_acc_c = np.zeros(T)
    sum_ts_raw = np.zeros(T)
    sum_ts_corr = np.zeros(T)
    sum_pc_raw = np.zeros(T)
    sum_pc_corr = np.zeros(T)
    sum_csi_f = {th: np.zeros(T) for th in CSI_THRESHOLDS}
    sum_csi_c = {th: np.zeros(T) for th in CSI_THRESHOLDS}
    sum_fss_f = {ws: np.zeros(T) for ws in FSS_WINDOWS}
    sum_fss_c = {ws: np.zeros(T) for ws in FSS_WINDOWS}
    count = np.zeros(T, dtype=int)

    for si in range(n_samples):
        for t in range(T):
            obs_t = truth[si, t]
            obs_land = obs_t[land]
            o_anom = obs_land - obs_land.mean()
            obs_2d = obs_t.copy()
            obs_2d[~land] = 0.0

            # 红线(Raw Forecast)：始终使用forecast(即tp确定性预报)，与test目录一致
            raw_day = forecast[si, t][np.newaxis, :, :]  # (1, H, W) - tp确定性预报

            if corrected is not None:
                corr_day = corrected[si, t][np.newaxis, :, :]  # (1, H, W) - 订正后tp预报
            else:
                corr_day = raw_day

            # 对齐成员数：确保raw_day和corr_day成员数一致
            M_raw = raw_day.shape[0]
            M_corr = corr_day.shape[0]
            if M_raw == 1 and M_corr > 1:
                raw_day = np.repeat(raw_day, M_corr, axis=0)
                M = M_corr
            elif M_corr == 1 and M_raw > 1:
                corr_day = np.repeat(corr_day, M_raw, axis=0)
                M = M_raw
            else:
                M = max(M_raw, M_corr)

            for mi in range(M):
                raw_t = raw_day[mi]
                corr_t = corr_day[mi]

                raw_land = raw_t[land]
                corr_land = corr_t[land]

                # RMSE
                sum_rmse_f[t] += np.sqrt(np.mean((raw_land - obs_land) ** 2))
                sum_rmse_c[t] += np.sqrt(np.mean((corr_land - obs_land) ** 2))

                # MAE
                sum_mae_f[t] += np.mean(np.abs(raw_land - obs_land))
                sum_mae_c[t] += np.mean(np.abs(corr_land - obs_land))

                # ACC
                f_anom = raw_land - raw_land.mean()
                denom = np.sqrt(max(np.sum(f_anom ** 2) * np.sum(o_anom ** 2), 1e-10)) + 1e-10
                sum_acc_f[t] += np.sum(f_anom * o_anom) / denom

                p_anom = corr_land - corr_land.mean()
                denom2 = np.sqrt(max(np.sum(p_anom ** 2) * np.sum(o_anom ** 2), 1e-10)) + 1e-10
                sum_acc_c[t] += np.sum(p_anom * o_anom) / denom2

                # TP @ 1mm threshold (per member)
                ts_r, pc_r = compute_tp_from_contingency(obs_t, raw_t, TP_THRESHOLD, land)
                ts_c, pc_c = compute_tp_from_contingency(obs_t, corr_t, TP_THRESHOLD, land)
                sum_ts_raw[t] += ts_r
                sum_ts_corr[t] += ts_c
                sum_pc_raw[t] += pc_r
                sum_pc_corr[t] += pc_c

                # CSI @ multiple thresholds
                for th in CSI_THRESHOLDS:
                    sum_csi_f[th][t] += compute_csi(obs_land, raw_land, th)
                    sum_csi_c[th][t] += compute_csi(obs_land, corr_land, th)

                # FSS (2D field, ocean set to 0)
                raw_2d = raw_t.copy()
                raw_2d[~land] = 0.0
                corr_2d = corr_t.copy()
                corr_2d[~land] = 0.0
                for ws in FSS_WINDOWS:
                    sum_fss_f[ws][t] += compute_hard_fss(raw_2d, obs_2d, FSS_THRESHOLD, ws)
                    sum_fss_c[ws][t] += compute_hard_fss(corr_2d, obs_2d, FSS_THRESHOLD, ws)

            count[t] += M

        if (si + 1) % 5 == 0 or si == n_samples - 1:
            print(f"  Progress: {si + 1}/{n_samples}")

    # 求平均
    lead_times = np.arange(1, T + 1)
    rmse_f = sum_rmse_f / count
    rmse_c = sum_rmse_c / count
    mae_f = sum_mae_f / count
    mae_c = sum_mae_c / count
    acc_f = sum_acc_f / count
    acc_c = sum_acc_c / count
    csi_f = {th: sum_csi_f[th] / count for th in CSI_THRESHOLDS}
    csi_c = {th: sum_csi_c[th] / count for th in CSI_THRESHOLDS}
    fss_f = {ws: sum_fss_f[ws] / count for ws in FSS_WINDOWS}
    fss_c = {ws: sum_fss_c[ws] / count for ws in FSS_WINDOWS}

    # TP: 先对每个成员求平均，再按test/plot_results.py公式聚合
    ts_raw_avg = sum_ts_raw / count
    ts_corr_avg = sum_ts_corr / count
    pc_raw_avg = sum_pc_raw / count
    pc_corr_avg = sum_pc_corr / count

    ts_S_raw = np.mean(ts_raw_avg)
    ts_S_corr = np.mean(ts_corr_avg)

    ts_syn_raw = (ts_raw_avg + ts_S_raw) / (1.0 + ts_S_raw)
    ts_syn_corr = (ts_corr_avg + ts_S_corr) / (1.0 + ts_S_corr)

    tp_f = (ts_syn_raw + pc_raw_avg) / 2.0
    tp_c = (ts_syn_corr + pc_corr_avg) / 2.0

    print("[指标计算] 完成")

    return {
        'rmse_f': rmse_f, 'rmse_c': rmse_c,
        'mae_f': mae_f, 'mae_c': mae_c,
        'acc_f': acc_f, 'acc_c': acc_c,
        'tp_f': tp_f, 'tp_c': tp_c,
        'csi_f': csi_f, 'csi_c': csi_c,
        'fss_f': fss_f, 'fss_c': fss_c,
        'lead_times': lead_times,
        'n_members_total': count,
    }


def plot_metrics(metrics, output_path, corrected_label="Temporal U-Net", period_labels=None):
    """ECMWF deterministic baseline and corrected model, with one shared legend."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    panels = [("RMSE", "rmse", None, False), ("MAE", "mae", None, False),
              ("ACC", "acc", None, True), ("TP", "tp", None, True),
              ("CSI@0.1", "csi", 0.1, True), ("CSI@5.0", "csi", 5.0, True),
              ("FSS (w=3)", "fss", 3, True), ("FSS (w=9)", "fss", 9, True)]
    leads = metrics["lead_times"]
    for ax, (title, key, threshold, higher) in zip(axes.flat, panels):
        def values(source, suffix):
            value = source[key + suffix]
            return value[threshold] if threshold is not None else value
        raw = values(metrics, "_f")
        corrected = values(metrics, "_c")
        ax.plot(leads, raw, color="#D03030", label="ECMWF forecast", linewidth=1.8)
        ax.plot(leads, corrected, color="#2060C0", label=corrected_label, linewidth=1.8)
        ax.fill_between(leads, raw, corrected,
                        where=(corrected > raw if higher else corrected < raw),
                        color="#69A85A", alpha=.15)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Lead time (days)")
        if period_labels is not None:
            ax.set_xlabel("Lead window (daily-mean precipitation)")
            ax.set_xticks(leads)
            ax.set_xticklabels(period_labels, rotation=30, ha="right")
        ax.set_ylabel(title + (" (mm/day)" if key in ("rmse", "mae") else ""))
        ax.set_xlim(leads[0], leads[-1])
        ax.grid(alpha=.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    fig.savefig(os.path.splitext(output_path)[0] + ".pdf", bbox_inches="tight")
    plt.close(fig)


def save_csv(metrics, output_path, n_samples, comparison_label="model"):
    """保存CSV"""
    import pandas as pd
    lead_times = metrics['lead_times']
    rows = []
    for t in range(len(lead_times)):
        row = {
            "lead_time": int(lead_times[t]),
            "rmse_f": round(float(metrics['rmse_f'][t]), 4),
            "rmse_c": round(float(metrics['rmse_c'][t]), 4),
            "mae_f": round(float(metrics['mae_f'][t]), 4),
            "mae_c": round(float(metrics['mae_c'][t]), 4),
            "acc_f": round(float(metrics['acc_f'][t]), 4),
            "acc_c": round(float(metrics['acc_c'][t]), 4),
            "tp_f": round(float(metrics['tp_f'][t]), 4),
            "tp_c": round(float(metrics['tp_c'][t]), 4),
        }
        for th in CSI_THRESHOLDS:
            row[f"csi_{th}_f"] = round(float(metrics['csi_f'][th][t]), 4)
            row[f"csi_{th}_c"] = round(float(metrics['csi_c'][th][t]), 4)
        for ws in FSS_WINDOWS:
            row[f"fss_w{ws}_f"] = round(float(metrics['fss_f'][ws][t]), 4)
            row[f"fss_w{ws}_c"] = round(float(metrics['fss_c'][ws][t]), 4)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Saved CSV: {output_path}")

    # 打印ALL平均
    print(f"\n{'='*60}")
    print(f"  ALL Average: raw ECMWF vs {comparison_label} "
          f"(across all lead times, {n_samples} init dates)")
    print(f"{'='*60}")
    rmse_f = metrics['rmse_f']
    rmse_c = metrics['rmse_c']
    mae_f = metrics['mae_f']
    mae_c = metrics['mae_c']
    acc_f = metrics['acc_f']
    acc_c = metrics['acc_c']
    tp_f = metrics['tp_f']
    tp_c = metrics['tp_c']
    csi_f = metrics['csi_f']
    csi_c = metrics['csi_c']
    fss_f = metrics['fss_f']
    fss_c = metrics['fss_c']

    print(f"  RMSE:   raw={rmse_f.mean():.4f}  corr={rmse_c.mean():.4f}  "
          f"imp={(rmse_f.mean()-rmse_c.mean())/rmse_f.mean()*100:+.2f}%")
    print(f"  MAE:    raw={mae_f.mean():.4f}  corr={mae_c.mean():.4f}  "
          f"imp={(mae_f.mean()-mae_c.mean())/max(mae_f.mean(),1e-6)*100:+.2f}%")
    print(f"  ACC:    raw={acc_f.mean():.4f}  corr={acc_c.mean():.4f}  "
          f"imp={(acc_c.mean()-acc_f.mean())/max(abs(acc_f.mean()),1e-6)*100:+.2f}%")
    print(f"  TP:     raw={tp_f.mean():.4f}  corr={tp_c.mean():.4f}  "
          f"imp={(tp_c.mean()-tp_f.mean())/max(tp_f.mean(),1e-6)*100:+.2f}%")
    for th in CSI_THRESHOLDS:
        print(f"  CSI@{th}: raw={csi_f[th].mean():.4f}  corr={csi_c[th].mean():.4f}  "
              f"imp={(csi_c[th].mean()-csi_f[th].mean())/max(csi_f[th].mean(),1e-6)*100:+.2f}%")
    for ws in FSS_WINDOWS:
        print(f"  FSS_w{ws}: raw={fss_f[ws].mean():.4f}  corr={fss_c[ws].mean():.4f}  "
              f"imp={(fss_c[ws].mean()-fss_f[ws].mean())/max(fss_f[ws].mean(),1e-6)*100:+.2f}%")


def weekly_means(values):
    """(sample, lead, lat, lon); final incomplete week is not zero-padded."""
    return np.stack([values[:, start:start+7].mean(axis=1)
                     for start in range(0, values.shape[1], 7)], axis=1)


def main():
    parser = argparse.ArgumentParser(description="ECMWF-versus-corrected precipitation evaluation")
    parser.add_argument("nc_file")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_days", type=int, default=46)
    args = parser.parse_args()
    (truth, forecast, corrected, statistical_baseline,
     lats, lons, mask, dates, _, _) = load_nc_data(args.nc_file)
    if truth is None or forecast is None or corrected is None:
        raise ValueError("NC requires truth, deterministic forecast and corrected forecast")
    if truth.ndim != 4:
        raise ValueError("Expected sample/lead/grid fields")
    if args.max_days < 1 or truth.shape[1] < args.max_days:
        raise ValueError("Requested lead range is unavailable")
    truth, forecast, corrected = (x[:, :args.max_days] for x in (truth, forecast, corrected))
    if statistical_baseline is not None:
        statistical_baseline = statistical_baseline[:, :args.max_days]
    if not (truth.shape == forecast.shape == corrected.shape):
        raise ValueError("Evaluation field shapes differ")
    common = dict(lat_range=(15., 55.), lon_range=(70., 140.), land_mask=mask)
    metrics = compute_metrics_per_member(truth, forecast, corrected, lats, lons, **common)
    with nc.Dataset(args.nc_file) as source:
        status = getattr(source, "selection_status", "")
        passed = bool(getattr(source, "strict_validation_passed", 0))
        multiscale = bool(getattr(source, "weekly_enabled", 0))
        split_mean_model = bool(getattr(source, "split_mean", 0))
        frozen_mean_model = bool(getattr(source, "freeze_mean_head", 0))
        dual_decoder_model = bool(getattr(source, "dual_decoder", 0))
        allocation_model = bool(getattr(source, "weekly_allocation_enabled", 0))
        conditioned_model = bool(getattr(source, "weekly_conditioning_enabled", 0))
        eligible = bool(getattr(source, "candidate_eligible", 0))
    label = "Day-week U-Net + events" if multiscale else "TCN U-Net + events"
    if split_mean_model:
        label = "Spatial TCN (frozen mean)" if frozen_mean_model else "Mean-spatial TCN"
        if not eligible:
            label += " [candidate guard failed]"
    if dual_decoder_model:
        label = "Set-Regret Hurdle-Gated Dual-Decoder TCN U-Net (10 TP + 29 circulation)"
        if allocation_model:
            label = "Weekly-Amount Daily-Allocation TCN U-Net (10 TP + 29 circulation)"
            if conditioned_model:
                label = "Conditioned " + label
        if not eligible:
            label += " [candidate guard failed]"
    if status == "physical_anchor_fallback":
        label = "Training-only statistical anchor (neural residual not selected)"
    elif status == "ensemble_fallback":
        label = "Legacy ensemble fallback (not learned)"
    elif status in ("research_candidate", "last_trained"):
        label += " [validation passed]" if passed else " [validation not passed]"
    os.makedirs(args.output_dir, exist_ok=True)
    plot_metrics(metrics, os.path.join(args.output_dir, "metrics.png"), label)
    save_csv(metrics, os.path.join(args.output_dir, "model_metrics.csv"), len(truth), "model")
    week_truth, week_forecast, week_corrected = (
        weekly_means(v) for v in (truth, forecast, corrected))
    weekly_model = compute_metrics_per_member(
        week_truth, week_forecast, week_corrected, lats, lons, **common)
    labels = [f"D{start+1}-{min(start+7, args.max_days)}" for start in range(0, args.max_days, 7)]
    plot_metrics(weekly_model, os.path.join(args.output_dir, "weekly_metrics.png"),
                 label, period_labels=labels)
    save_csv(weekly_model, os.path.join(args.output_dir, "weekly_model_metrics.csv"),
             len(truth), "model")
    # Attribution-only tables: these quantify what the frozen traditional
    # calibration contributes without restoring a third curve to the main figures.
    if statistical_baseline is not None:
        anchor_metrics = compute_metrics_per_member(
            truth, forecast, statistical_baseline, lats, lons, **common)
        save_csv(anchor_metrics,
                 os.path.join(args.output_dir, "statistical_anchor_metrics.csv"),
                 len(truth), "training-only statistical anchor")
        weekly_anchor = compute_metrics_per_member(
            week_truth, week_forecast, weekly_means(statistical_baseline),
            lats, lons, **common)
        save_csv(weekly_anchor,
                 os.path.join(args.output_dir, "weekly_statistical_anchor_metrics.csv"),
                 len(truth), "training-only statistical anchor")
    print("[Weekly evaluation] CSV lead_time denotes window index: " + ", ".join(labels))
    print("[Weekly evaluation] thresholds apply to window mean in mm/day, NOT weekly totals")
    print(f"[Plot complete] {args.output_dir}")


if __name__ == "__main__":
    main()
