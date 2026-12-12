#!/usr/bin/env python3
"""Publication figures and tables for D15--46 subseasonal products."""
import argparse
import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import netCDF4 as nc
import numpy as np
from scipy.ndimage import uniform_filter

RAW_COLOR = "#4C78A8"
MODEL_COLOR = "#D55E00"
WINDOW_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#7A7A7A")
PANEL_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def set_publication_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0, "axes.titlesize": 7.5, "axes.labelsize": 7.0,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.65,
        "lines.linewidth": 1.25, "lines.markersize": 3.5,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })


def panel_label(ax, index):
    label = ""
    while index >= 0:
        index, letter = divmod(index, len(PANEL_ALPHABET))
        label = PANEL_ALPHABET[letter] + label
        index -= 1
    ax.text(-.12, 1.06, label, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom", ha="left")


def save_figure(fig, stem):
    def draw_with_layout_check():
        # Matplotlib otherwise emits the same constrained-layout warning once
        # for PNG and again for PDF, without identifying the affected figure.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", message="constrained_layout not applied.*",
                category=UserWarning)
            fig.canvas.draw()

    try:
        draw_with_layout_check()
    except UserWarning as error:
        if "constrained_layout not applied" not in str(error):
            raise
        width, height = fig.get_size_inches()
        fig.set_size_inches(width * 1.1, height * 1.5)
        try:
            draw_with_layout_check()
            print(f"[Figure layout] enlarged {stem.name} to "
                  f"{width * 1.1:.1f} × {height * 1.5:.1f} in", flush=True)
        except UserWarning as retry_error:
            if "constrained_layout not applied" not in str(retry_error):
                raise
            # Preserve readable axes when even the larger canvas cannot
            # satisfy the automatic layout solver.
            fig.set_layout_engine(None)
            grids = {ax.get_subplotspec().get_gridspec()
                     for ax in fig.axes
                     if ax.get_subplotspec() is not None}
            for grid in grids:
                grid.update(left=.12, right=.96, bottom=.10, top=.90,
                            hspace=.42, wspace=.35)
            fig.canvas.draw()
            print(f"[Figure layout] used fixed margins for {stem.name}",
                  flush=True)
    # Freeze the checked axes positions so PNG/PDF saving does not rerun the
    # layout solver with a different renderer and repeat the warning.
    fig.set_layout_engine(None)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight",
                facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def correlation(prediction, truth, mask):
    values = []
    for p, y in zip(prediction, truth):
        p, y = p[mask], y[mask]
        if np.std(p) > 1e-8 and np.std(y) > 1e-8:
            values.append(np.corrcoef(p, y)[0, 1])
    return float(np.mean(values)) if values else 0.0


def continuous_metrics(prediction, truth, mask):
    error = prediction[..., mask] - truth[..., mask]
    return {"RMSE": float(np.sqrt(np.mean(error**2))),
            "MAE": float(np.mean(np.abs(error))),
            "ACC": correlation(prediction, truth, mask)}


def event_metrics(prediction, truth, threshold, mask):
    valid = np.broadcast_to(mask, prediction.shape)
    p = (prediction >= threshold) & valid
    y = (truth >= threshold) & valid
    tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
    return float(tp / max(tp + fp + fn, 1))


def fss_components(prediction, truth, mask, threshold=1.0, window=3):
    weight = np.broadcast_to(mask, prediction.shape).astype(float)
    denominator = uniform_filter(weight, size=(1, window, window), mode="constant")
    pf = uniform_filter((prediction >= threshold)*weight,
                        size=(1, window, window), mode="constant")
    yf = uniform_filter((truth >= threshold)*weight,
                        size=(1, window, window), mode="constant")
    pf = pf/np.maximum(denominator, 1e-8)
    yf = yf/np.maximum(denominator, 1e-8)
    numerator = (np.square(pf-yf)*weight).sum((1, 2))
    scale = ((np.square(pf)+np.square(yf))*weight).sum((1, 2))
    return numerator, scale


def fss(prediction, truth, mask, threshold=1.0, window=3):
    numerator, scale = fss_components(prediction, truth, mask, threshold, window)
    return float(1-numerator.sum()/max(scale.sum(), 1e-8))


def risk_metrics(probability, observed, valid, mask, climatology):
    use = valid[..., mask]
    p = probability[..., mask][use].astype(float)
    y = observed[..., mask][use].astype(float)
    brier = float(np.mean((p-y)**2))
    clim = float(np.mean((climatology-y)**2))
    sample_clim = float(np.mean((y.mean()-y)**2))
    positive, negative = y.sum(), len(y)-y.sum()
    if positive and negative:
        order = np.argsort(p, kind="mergesort")
        sorted_p = p[order]
        ranks = np.empty(len(p), dtype=float)
        left = 0
        while left < len(p):
            right = left+1
            while right < len(p) and sorted_p[right] == sorted_p[left]:
                right += 1
            ranks[order[left:right]] = .5*(left+1+right)
            left = right
        auc = float((ranks[y.astype(bool)].sum()-positive*(positive+1)/2)
                    / (positive*negative))
        # Average precision integrates precision over recall at each distinct
        # forecast score, so tied ensemble probabilities share one cutoff.
        descending = np.argsort(-p, kind="mergesort")
        sorted_scores, sorted_events = p[descending], y[descending]
        cutoff = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(p)-1]
        true_positives = np.cumsum(sorted_events)[cutoff]
        precision = true_positives/(cutoff+1)
        ap = float(np.sum(precision*np.diff(np.r_[0., true_positives/positive])))
    else:
        auc = float("nan")
        ap = float("nan")
    reliability = []
    resolution = 0.0
    observed_frequency = y.mean()
    for lower in np.linspace(0, .9, 10):
        selected = (p >= lower) & (p < lower+.1 if lower < .9 else p <= 1)
        if selected.any():
            reliability.append(abs(p[selected].mean()-y[selected].mean()))
            resolution += selected.mean()*(y[selected].mean()-observed_frequency)**2
    return {"Brier": brier,
            "BSS_nominal_climatology": 1-brier/max(clim, 1e-8),
            "BSS_sample_climatology": (1-brier/sample_clim
                                       if sample_clim > 0 else float('nan')),
            "Observed_frequency": float(y.mean()),
            "Nominal_climatology": float(climatology),
            "Reliability_MAE": float(np.mean(reliability)) if reliability else 0.0,
            "ROC_AUC": auc, "PR_AUC": ap,
            "Probability_std": float(np.std(p)),
            "Brier_resolution": float(resolution)}


def high_end_metrics(probability, observed, valid, mask):
    """Counts and event rates for the forecast's upper probability range."""
    use = valid[..., mask]
    p = probability[..., mask][use].astype(float)
    y = observed[..., mask][use].astype(float)
    rows = []
    for lower, upper in ((0.4, 0.6), (0.6, 0.8), (0.8, 1.0)):
        selected = (p >= lower) & (p < upper if upper < 1 else p <= upper)
        count = int(selected.sum())
        rows.append({"bin": f"{lower:.1f}-{upper:.1f}",
                     "sample_count": count,
                     "forecast_mean": float(p[selected].mean()) if count else None,
                     "observed_frequency": float(y[selected].mean()) if count else None})
    # Fixed alert budgets compare ranking even when probability scales differ.
    for fraction in (.05, .10):
        top_count = max(1, int(np.ceil(fraction*len(p))))
        selected = np.argpartition(p, len(p)-top_count)[-top_count:]
        hits = int(y[selected].sum())
        rows.append({"bin": f"top-{round(100*fraction)}pct",
                     "sample_count": top_count,
                     "forecast_mean": float(p[selected].mean()),
                     "observed_frequency": float(y[selected].mean()),
                     "event_capture_rate": (float(hits/y.sum())
                                            if y.sum() else None),
                     "false_alarms": top_count-hits})
    return rows


def reliability_curve(probability, observed, valid, mask, bins=10,
                      bootstrap_samples=500, seed=2026):
    """Return fixed-bin reliability values and initialization-bootstrap CIs."""
    edges = np.linspace(0, 1, bins+1)
    forecast = np.full(bins, np.nan)
    frequency = np.full(bins, np.nan)
    lower_ci = np.full(bins, np.nan)
    upper_ci = np.full(bins, np.nan)
    count_by_initialization = np.zeros((len(probability), bins), dtype=np.int64)
    forecast_sum = np.zeros_like(count_by_initialization, dtype=float)
    event_sum = np.zeros_like(count_by_initialization, dtype=float)
    for initialization in range(len(probability)):
        use = valid[initialization][mask]
        p = probability[initialization][mask][use].astype(float)
        y = observed[initialization][mask][use].astype(float)
        for index, lower in enumerate(edges[:-1]):
            selected = ((p >= lower) &
                        (p < edges[index+1] if index < bins-1 else p <= 1))
            count_by_initialization[initialization, index] = selected.sum()
            forecast_sum[initialization, index] = p[selected].sum()
            event_sum[initialization, index] = y[selected].sum()
    count = count_by_initialization.sum(0)
    populated = count > 0
    forecast[populated] = forecast_sum.sum(0)[populated]/count[populated]
    frequency[populated] = event_sum.sum(0)[populated]/count[populated]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(probability),
                           size=(bootstrap_samples, len(probability)))
    bootstrap_count = count_by_initialization[indices].sum(1)
    bootstrap_events = event_sum[indices].sum(1)
    bootstrap_frequency = np.divide(
        bootstrap_events, bootstrap_count,
        out=np.full_like(bootstrap_events, np.nan), where=bootstrap_count > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lower_ci[populated], upper_ci[populated] = np.nanpercentile(
            bootstrap_frequency[:, populated], (2.5, 97.5), axis=0)
    return edges, forecast, frequency, count, lower_ci, upper_ci


def write_rows(path, rows):
    if not rows:
        raise ValueError(f'No rows to write: {path}')
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _amount_stat_components(prediction, truth, mask, threshold=5.0):
    p, y = prediction[..., mask], truth[..., mask]
    event_mask = np.broadcast_to(mask, prediction.shape)
    if np.ndim(threshold):
        event_mask = event_mask & np.isfinite(threshold) & (threshold > .1)
    event_p = (prediction >= threshold) & event_mask
    event_y = (truth >= threshold) & event_mask
    fss_num, fss_den = fss_components(
        prediction, truth, event_mask, threshold=threshold)
    acc = np.full(len(prediction), np.nan)
    for index in range(len(prediction)):
        if np.std(p[index]) > 1e-8 and np.std(y[index]) > 1e-8:
            acc[index] = np.corrcoef(p[index], y[index])[0, 1]
    return {
        "MSE": np.mean((p-y)**2, axis=1),
        "MAE": np.mean(np.abs(p-y), axis=1),
        "ACC": acc,
        "TP": (event_p & event_y).sum((1, 2)).astype(float),
        "FP": (event_p & ~event_y).sum((1, 2)).astype(float),
        "FN": (~event_p & event_y).sum((1, 2)).astype(float),
        "FSS_NUM": fss_num, "FSS_DEN": fss_den,
    }


def _amount_statistics(components, indices):
    tp = components["TP"][indices].sum()
    fp = components["FP"][indices].sum()
    fn = components["FN"][indices].sum()
    return np.asarray([
        np.sqrt(components["MSE"][indices].mean()),
        components["MAE"][indices].mean(),
        np.nanmean(components["ACC"][indices]),
        tp/max(tp+fp+fn, 1),
        1-components["FSS_NUM"][indices].sum()
        / max(components["FSS_DEN"][indices].sum(), 1e-8),
    ])


def _relative_skill(raw_values, model_values):
    signs = np.asarray([-1., -1., 1., 1., 1.])
    return 100*signs*(model_values-raw_values)/np.maximum(np.abs(raw_values), 1e-8)


def amount_bootstrap_skill(raw, model, truth, mask, samples, seed,
                           threshold=5.0):
    raw_components = _amount_stat_components(raw, truth, mask, threshold)
    model_components = _amount_stat_components(model, truth, mask, threshold)
    all_indices = np.arange(len(truth))
    point = _relative_skill(_amount_statistics(raw_components, all_indices),
                            _amount_statistics(model_components, all_indices))
    rng = np.random.default_rng(seed)
    draws = np.empty((samples, len(point)), dtype=float)
    for draw in range(samples):
        indices = rng.integers(0, len(truth), len(truth))
        draws[draw] = _relative_skill(
            _amount_statistics(raw_components, indices),
            _amount_statistics(model_components, indices))
    low, high = np.percentile(draws, (2.5, 97.5), axis=0)
    return point, low, high


def local_quantile_event_skill(raw, model, truth, threshold, mask, samples, seed):
    """Paired initialization-bootstrap CSI/FSS for one local weekly threshold."""
    valid = np.broadcast_to(mask, truth.shape) & np.isfinite(threshold) & (threshold > .1)
    if not valid.any():
        empty = np.full(2, np.nan)
        return empty, empty.copy(), empty.copy(), empty.copy(), empty.copy()
    observed = (truth >= threshold) & valid

    def components(field):
        forecast = (field >= threshold) & valid
        numerator, scale = fss_components(field, truth, valid, threshold, window=3)
        return np.stack(((forecast & observed).sum((1, 2)),
                         (forecast & ~observed).sum((1, 2)),
                         (~forecast & observed).sum((1, 2)),
                         numerator, scale), axis=1).astype(float)

    def scores(totals):
        csi_denominator = totals[..., 0]+totals[..., 1]+totals[..., 2]
        csi = np.divide(totals[..., 0], csi_denominator,
                        out=np.full_like(csi_denominator, np.nan),
                        where=csi_denominator > 0)
        fss_score = np.divide(totals[..., 3], totals[..., 4],
                              out=np.full_like(csi_denominator, np.nan),
                              where=totals[..., 4] > 0)
        return np.stack((csi, 1-fss_score), axis=-1)

    raw_components, model_components = components(raw), components(model)
    raw_score = scores(raw_components.sum(0))
    model_score = scores(model_components.sum(0))
    relative = np.divide(100*(model_score-raw_score), raw_score,
                         out=np.full(2, np.nan), where=raw_score > 1e-8)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(truth), size=(samples, len(truth)))
    sampled_raw = scores(raw_components[indices].sum(1))
    sampled_model = scores(model_components[indices].sum(1))
    sampled_relative = np.divide(
        100*(sampled_model-sampled_raw), sampled_raw,
        out=np.full_like(sampled_raw, np.nan), where=sampled_raw > 1e-8)
    low, high = np.full(2, np.nan), np.full(2, np.nan)
    for metric in range(2):
        finite = sampled_relative[:, metric][np.isfinite(sampled_relative[:, metric])]
        if finite.size:
            low[metric], high[metric] = np.percentile(finite, (2.5, 97.5))
    return raw_score, model_score, relative, low, high


def plot_local_quantile_event_skill(output, window_fields, mask, thresholds,
                                    quantiles, bootstrap_samples):
    """New weekly CSI/FSS figures; the existing P90 and daily plots stay separate."""
    requested = (67, 80, 90, 95)
    indices = [next((i for i, q in enumerate(quantiles)
                     if round(100*q) == label), None) for label in requested]
    if any(index is None for index in indices):
        raise ValueError('Local event plots require P67, P80, P90 and P95 thresholds')
    labels = [item[0] for item in window_fields]
    raw_scores = np.full((len(requested), len(window_fields), 2), np.nan)
    model_scores = np.full_like(raw_scores, np.nan)
    relative = np.full_like(raw_scores, np.nan)
    lower = np.full_like(raw_scores, np.nan)
    upper = np.full_like(raw_scores, np.nan)
    rows = []
    for q_row, (qlabel, q_index) in enumerate(zip(requested, indices)):
        for window, (window_label, raw, model, truth) in enumerate(window_fields):
            threshold = thresholds[:, window, q_index]
            result = local_quantile_event_skill(
                raw, model, truth, threshold, mask, bootstrap_samples,
                seed=6700+100*q_row+window)
            for destination, value in zip(
                    (raw_scores, model_scores, relative, lower, upper), result):
                destination[q_row, window] = value
            for metric_index, metric in enumerate(('CSI', 'FSS3')):
                rows.append({
                    'window': window_label, 'threshold': f'P{qlabel}',
                    'metric': metric, 'ECMWF': raw_scores[q_row, window, metric_index],
                    'corrected': model_scores[q_row, window, metric_index],
                    'relative_improvement_pct': relative[q_row, window, metric_index],
                    'ci95_low': lower[q_row, window, metric_index],
                    'ci95_high': upper[q_row, window, metric_index],
                    'bootstrap_unit': 'initialization',
                    'threshold_definition': 'training-grid-season-local-quantile'})
    write_rows(output/'subseasonal_local_quantile_event_skill.csv', rows)

    # Figure 1 follows the existing relative-improvement forest plot.
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 6.0), sharex='col',
                             constrained_layout=True)
    for q_row, qlabel in enumerate(requested):
        for metric_index, metric in enumerate(('CSI', 'FSS (3 × 3)')):
            ax = axes[q_row, metric_index]
            ax.axvline(0, color='#58616A', linestyle='--', linewidth=.7, zorder=1)
            for window in range(len(labels)):
                point = relative[q_row, window, metric_index]
                lo, hi = lower[q_row, window, metric_index], upper[q_row, window, metric_index]
                if not np.isfinite(point):
                    continue
                error = None
                if np.isfinite(lo) and np.isfinite(hi):
                    error = [[max(point-lo, 0)], [max(hi-point, 0)]]
                ax.errorbar(point, len(labels)-1-window, xerr=error,
                            fmt='o', color=WINDOW_COLORS[window], capsize=2,
                            elinewidth=.8, markersize=3.4, zorder=3)
            ax.set_yticks(np.arange(len(labels))[::-1], labels)
            ax.set_title(f'P{qlabel}  {metric}', loc='left', fontweight='bold')
            ax.grid(axis='x', color='#E4E8EB', linewidth=.5)
            ax.tick_params(axis='y', length=0)
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)
            if q_row == len(requested)-1:
                ax.set_xlabel('Relative improvement over ECMWF (%)')
    legend = [Line2D([0], [0], marker='o', linestyle='none',
                     color=WINDOW_COLORS[i], label=label)
              for i, label in enumerate(labels)]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, 1.005),
               ncol=5, frameon=False, columnspacing=.8)
    save_figure(fig, output/'subseasonal_local_quantile_event_improvement')

    # Figure 2 follows the paired absolute-score lines, with weekly windows
    # because local quantile thresholds apply to weekly accumulated rainfall.
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True,
                             constrained_layout=True)
    x = np.arange(len(labels))
    short_labels = [label.split(' ')[0] for label in labels]
    for metric_index, metric in enumerate(('CSI', 'FSS (3 × 3)')):
        values = np.stack((raw_scores[:, :, metric_index],
                           model_scores[:, :, metric_index]))
        finite = values[np.isfinite(values)]
        ymax = min(1., max(.2, np.ceil(float(finite.max())*11)/10)) if finite.size else 1.
        for q_row, qlabel in enumerate(requested):
            ax = axes[metric_index, q_row]
            ax.plot(x, raw_scores[q_row, :, metric_index], marker='s',
                    color=RAW_COLOR, linewidth=1.2, markersize=3)
            ax.plot(x, model_scores[q_row, :, metric_index], marker='o',
                    color=MODEL_COLOR, linewidth=1.3, markersize=3)
            ax.set_ylim(0, ymax)
            ax.set_xticks(x, short_labels, rotation=35, ha='right')
            ax.set_title(f'P{qlabel}  {metric}', loc='left', fontweight='bold')
            ax.grid(axis='y', color='#E4E8EB', linewidth=.5)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            if q_row == 0:
                ax.set_ylabel('Score')
            if metric_index == 1:
                ax.set_xlabel('Forecast window')
    fig.legend(handles=[Line2D([0], [0], color=RAW_COLOR, marker='s', label='ECMWF'),
                        Line2D([0], [0], color=MODEL_COLOR, marker='o', label='Corrected')],
               loc='lower center', bbox_to_anchor=(.5, 1.005), ncol=2, frameon=False)
    fig.text(.5, -.02, 'Weekly accumulation; D43–46 contains four days.',
             ha='center', va='top', fontsize=6, color='#59636B')
    save_figure(fig, output/'subseasonal_local_quantile_event_scores')


def plot_amount_skill(output, window_fields, mask, bootstrap_samples,
                      local_p90_thresholds):
    metric_labels = ("RMSE", "MAE", "ACC", "CSI local P90", "FSS local P90 (3 × 3)")
    fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
    y = np.arange(len(metric_labels))[::-1]
    rows = []
    for index, (label, raw, model, truth) in enumerate(window_fields):
        threshold = local_p90_thresholds[:, index]
        valid_thresholds = threshold[:, mask]
        valid_thresholds = valid_thresholds[np.isfinite(valid_thresholds)
                                            & (valid_thresholds > .1)]
        point, low, high = amount_bootstrap_skill(
            raw, model, truth, mask, bootstrap_samples, 1729+index,
            threshold=threshold)
        if not valid_thresholds.size:
            point[3:] = np.nan
            low[3:] = np.nan
            high[3:] = np.nan
        offset = (index-(len(window_fields)-1)/2)*.13
        xerr = np.vstack((np.maximum(point-low, 0),
                          np.maximum(high-point, 0)))
        ax.errorbar(point, y+offset, xerr=xerr,
                    fmt="o", color=WINDOW_COLORS[index], capsize=2.0,
                    elinewidth=.9, label=label, zorder=3)
        for metric, value, lo, hi in zip(metric_labels, point, low, high):
            rows.append({"window": label, "metric": metric,
                         "event_threshold_definition": "training-grid-season-P90",
                         "event_threshold_mean_mm": (
                             float(valid_thresholds.mean())
                             if valid_thresholds.size else None),
                         "relative_improvement_pct": value,
                         "ci95_low": lo, "ci95_high": hi})
    ax.axvline(0, color="#333333", linewidth=.75, linestyle="--", zorder=1)
    ax.set_yticks(y, metric_labels)
    ax.set_xlabel("Relative improvement over ECMWF (%)")
    ax.grid(axis="x", color="#D9D9D9", linewidth=.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    save_figure(fig, output/"subseasonal_amount_skill")
    write_rows(output/"subseasonal_amount_skill_bootstrap.csv", rows)


def plot_daily_lead_metrics(output, raw, model, truth, mask):
    """Plot unsmoothed, absolute daily scores using the amount-skill definitions."""
    metric_labels = ("RMSE", "MAE", "ACC", "CSI ≥ 10 mm", "FSS ≥ 10 mm (3 × 3)")
    units = ("mm/day", "mm/day", "correlation", "score", "score")
    higher_is_better = (False, False, True, True, True)
    n_leads = truth.shape[1]
    if raw.shape != truth.shape or model.shape != truth.shape:
        raise ValueError("Daily lead figure requires matching forecast, corrected and truth shapes")
    leads = np.arange(1, n_leads + 1)
    scores = np.empty((2, n_leads, len(metric_labels)), dtype=float)
    rows = []
    for day in range(n_leads):
        observed = truth[:, day]
        for source_index, forecast in enumerate((raw, model)):
            components = _amount_stat_components(
                forecast[:, day], observed, mask, threshold=10.0)
            scores[source_index, day] = _amount_statistics(
                components, np.arange(len(observed)))
        for metric_index, metric in enumerate(metric_labels):
            baseline, corrected = scores[:, day, metric_index]
            gain = (corrected-baseline) if higher_is_better[metric_index] else (baseline-corrected)
            rows.append({"lead_day": day+1, "metric": metric,
                         "unit": units[metric_index], "ECMWF": baseline,
                         "corrected": corrected, "absolute_improvement": gain})

    # A compact double-column figure: equal panel widths, restrained colour,
    # and a separate note for the auxiliary D1-14 period.
    fig = plt.figure(figsize=(7.2, 4.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 6, hspace=.26, wspace=.28)
    axes = [fig.add_subplot(grid[0, col:col+2]) for col in (0, 2, 4)]
    axes += [fig.add_subplot(grid[1, col:col+2]) for col in (1, 3)]
    baseline_color, corrected_color = RAW_COLOR, MODEL_COLOR
    for index, ax in enumerate(axes):
        baseline, corrected = scores[:, :, index]
        ax.axvspan(1, 14.5, color="#F3F5F6", linewidth=0, zorder=0)
        ax.plot(leads, baseline, color=baseline_color, linewidth=1.2, zorder=3)
        ax.plot(leads, corrected, color=corrected_color, linewidth=1.45, zorder=4)
        for boundary in (14.5, 21.5, 28.5, 35.5, 42.5):
            if boundary < n_leads:
                ax.axvline(boundary, color="#D9DEE2", linewidth=.55,
                           linestyle=(0, (2, 3)), zorder=1)
        ax.set_title(f"{PANEL_ALPHABET[index]}  {metric_labels[index]}",
                     loc="left", fontweight="bold", pad=6)
        ax.set_ylabel(units[index])
        ax.set_xlim(1, n_leads)
        ax.set_ylim(0, max(float(np.nanmax(scores[:, :, index]))*1.12, 1e-6))
        ax.set_xticks([day for day in (1, 14, 28, 42, 46)
                       if day <= n_leads])
        ax.grid(axis="y", color="#E7EAED", linewidth=.45, zorder=0)
        ax.tick_params(direction="out", length=2.3, width=.5, colors="#4A535B")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#7B858B")
        if index >= 3:
            ax.set_xlabel("Lead time (days)")
    legend = [Line2D([0], [0], color=baseline_color, lw=1.2, label="ECMWF"),
              Line2D([0], [0], color=corrected_color, lw=1.45, label="Corrected")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, 1.005),
               ncol=2, frameon=False, columnspacing=2.2)
    fig.text(.5, -.015,
             "Grey: D1–14 auxiliary period · dotted: weekly boundaries · CSI/FSS: ≥10 mm/day",
             ha="center", va="top", fontsize=6, color="#555F66")
    save_figure(fig, output/"subseasonal_daily_lead_metrics")
    write_rows(output/"subseasonal_daily_lead_metrics.csv", rows)


def annotated_heatmap(ax, values, row_labels, col_labels, title, cmap, norm,
                      suffix="", decimals=1):
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)), col_labels, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_title(title)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            rgba = image.cmap(image.norm(value))
            luminance = .2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            label = f"{value:.{decimals}f}{suffix}" if np.isfinite(value) else "N/A"
            ax.text(col, row, label, ha="center",
                    va="center", color="white" if luminance < .45 else "black",
                    fontsize=6.2)
    ax.tick_params(length=0)
    return image


def plot_probability_skill(output, labels, probability_lookup, quantile_labels):
    # The direct event head trains P90/P95. Lower quantiles pass through the
    # raw ensemble and belong in the CSV, not in a model-improvement heatmap.
    lower_quantiles = tuple(q for q in quantile_labels if q in ("P67", "P80", "P85"))
    lower_passthrough = all(
        np.isclose(probability_lookup[label][0][f"{q}_Brier"],
                   probability_lookup[label][1][f"{q}_Brier"], rtol=0, atol=1e-8)
        and np.isclose(probability_lookup[label][0][f"{q}_Probability_std"],
                       probability_lookup[label][1][f"{q}_Probability_std"],
                       rtol=0, atol=1e-8)
        for label in labels for q in lower_quantiles
    ) if lower_quantiles else False
    quantile_labels = tuple(q for q in quantile_labels if q in ("P90", "P95"))
    shape = (len(quantile_labels), len(labels))
    improvement, bss = np.empty(shape), np.empty(shape)
    spread = np.empty(shape)
    for col, label in enumerate(labels):
        raw, model = probability_lookup[label]
        for row, qlabel in enumerate(quantile_labels):
            improvement[row, col] = 100*(1-model[f"{qlabel}_Brier"]
                                          / raw[f"{qlabel}_Brier"])
            bss[row, col] = 100*model[f"{qlabel}_BSS_sample_climatology"]
            spread[row, col] = 100*model[f"{qlabel}_Probability_std"] / max(
                raw[f"{qlabel}_Probability_std"], 1e-8)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), constrained_layout=True)
    images = []
    images.append(annotated_heatmap(
        axes[0], improvement, quantile_labels, labels, "Brier improvement",
        "Blues", mcolors.Normalize(0, max(30, np.nanmax(improvement))), "%"))
    finite_bss = np.abs(bss[np.isfinite(bss)])
    limit = max(3., float(finite_bss.max()) if finite_bss.size else 3.)
    images.append(annotated_heatmap(
        axes[1], bss, quantile_labels, labels, "BSS vs sampled frequency",
        "RdBu", mcolors.TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), "%"))
    images.append(annotated_heatmap(
        axes[2], spread, quantile_labels, labels, "Probability std ratio",
        "viridis", mcolors.Normalize(0, 100), "%"))
    for index, (ax, image) in enumerate(zip(axes, images)):
        panel_label(ax, index)
        bar = fig.colorbar(image, ax=ax, orientation="horizontal", pad=.17,
                           fraction=.08, aspect=20)
        bar.ax.tick_params(labelsize=5.5)
    caption = ("P67–P85 probabilities follow the raw ensemble; all thresholds are reported in the CSV."
               if lower_passthrough else "All thresholds are reported in the CSV.")
    fig.text(.5, -.03, caption,
             ha="center", fontsize=6, color="#59636B")
    save_figure(fig, output/"subseasonal_probability_metrics")


def plot_reliability(output, labels, quantiles, rp, ep, events, valid, mask,
                     bootstrap_samples):
    primary = [index for index, q in enumerate(quantiles) if q >= .90-1e-6]
    fig = plt.figure(figsize=(7.2, 11.5),
                     constrained_layout=True)
    grid = fig.add_gridspec(2*len(labels), len(primary),
                            height_ratios=(4.0, .85)*len(labels))
    axes = np.empty((len(labels), len(primary)), dtype=object)
    hist_axes = np.empty_like(axes)
    bin_rows = []
    for row in range(len(labels)):
        for col, q_index in enumerate(primary):
            quantile = quantiles[q_index]
            grid_row = 2*row
            ax = fig.add_subplot(grid[grid_row, col])
            hist_ax = fig.add_subplot(grid[grid_row+1, col], sharex=ax)
            axes[row, col] = ax
            hist_axes[row, col] = hist_ax
            ax.plot((0, 1), (0, 1), color="#444444", linewidth=.75,
                    linestyle="--", zorder=1)
            for series, (name, values, color, marker) in enumerate((
                    ("ECMWF", ep, RAW_COLOR, "s"),
                    ("Corrected", rp, MODEL_COLOR, "o"))):
                edges, forecast, frequency, count, low, high = reliability_curve(
                    values[:, row, q_index], events[:, row, q_index],
                    valid[:, row, q_index], mask, bootstrap_samples=bootstrap_samples,
                    seed=5200+100*row+10*col+series)
                stable = count >= 30
                sparse = (count > 0) & ~stable
                for bin_index in range(len(count)):
                    bin_rows.append({
                        "window": labels[row], "threshold": f"P{round(100*quantile)}",
                        "source": name, "bin_left": edges[bin_index],
                        "bin_right": edges[bin_index+1],
                        "sample_count": int(count[bin_index]),
                        "forecast_mean": (float(forecast[bin_index])
                                          if count[bin_index] else None),
                        "observed_frequency": (float(frequency[bin_index])
                                               if count[bin_index] else None),
                        "ci95_low": (float(low[bin_index])
                                     if count[bin_index] else None),
                        "ci95_high": (float(high[bin_index])
                                      if count[bin_index] else None),
                        "sparse": bool(sparse[bin_index]),
                    })
                if stable.any():
                    positions = np.flatnonzero(stable)
                    runs = np.split(positions, np.flatnonzero(np.diff(positions) > 1)+1)
                    for run_index, selected in enumerate(runs):
                        yerr = np.vstack((
                            np.maximum(frequency[selected]-low[selected], 0),
                            np.maximum(high[selected]-frequency[selected], 0)))
                        ax.errorbar(forecast[selected], frequency[selected],
                                    yerr=yerr, color=color, marker=marker,
                                    markersize=3.4, markeredgecolor="white",
                                    markeredgewidth=.3, capsize=1.3,
                                    elinewidth=.55, linewidth=.8,
                                    label=name if run_index == 0 else None,
                                    zorder=3)
                if sparse.any():
                    ax.scatter(forecast[sparse], frequency[sparse], s=17,
                               facecolors="none", edgecolors=color,
                               linewidths=.85, zorder=4)
                    for x, y, n in zip(forecast[sparse], frequency[sparse], count[sparse]):
                        if x >= .4:
                            ax.annotate(f"{n}", (x, y), xytext=(2, 3),
                                        textcoords="offset points", fontsize=5,
                                        color=color)
                centers = .5*(edges[:-1]+edges[1:])
                proportions = count/max(count.sum(), 1)
                offset = (-.018, .018)[series]
                hist_ax.bar(centers+offset, proportions, width=.034,
                            color=color, alpha=.80, linewidth=0)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.grid(color="#E3E3E3", linewidth=.45)
            ax.tick_params(labelbottom=False)
            if row == 0:
                ax.set_title(f"P{round(100*quantile)} exceedance")
            if col == 0:
                ax.set_ylabel(f"{labels[row]}\nObserved frequency")
                hist_ax.set_ylabel("Use", labelpad=2)
            hist_ax.set_xlabel("Forecast probability" if row == len(labels)-1 else "")
            hist_ax.set_ylim(bottom=0)
            hist_ax.set_yticks([])
            hist_ax.grid(False)
            hist_ax.spines["top"].set_visible(False)
            hist_ax.spines["right"].set_visible(False)
            hist_ax.spines["left"].set_visible(False)
            if row == 0:
                hist_ax.tick_params(labelbottom=False)
            panel_label(ax, row*len(primary)+col)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(.5, 1.02))
    fig.text(.5, -.025,
             "Whiskers: initialization-bootstrap 95% CI · open points: n < 30 (not linked) · bars: bin use",
             ha="center", va="top", fontsize=5.7, color="#444444")
    save_figure(fig, output/"subseasonal_probability_reliability")
    write_rows(output/"subseasonal_probability_reliability_bins.csv", bin_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("nc_file")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        raise ValueError("At least 100 bootstrap samples are required")
    set_publication_style()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(args.nc_file) as ds:
        truth = np.asarray(ds["truth"][:]); raw = np.asarray(ds["forecast"][:])
        model = np.asarray(ds["corrected"][:]); mask = np.asarray(ds["land_mask"][:]) > .5
        rp = np.asarray(ds["risk_probability"][:]); ep = np.asarray(ds["ensemble_risk_probability"][:])
        events = np.asarray(ds["risk_event"][:]) > 0; valid = np.asarray(ds["risk_valid"][:]) > 0
        starts = np.asarray(ds["risk_window_start"][:]); ends = np.asarray(ds["risk_window_end"][:])
        quantiles = tuple(float(value) for value in ds["risk_quantile"][:])
        local_thresholds = np.asarray(ds["risk_threshold"][:])

    quantile_labels = tuple(f"P{round(100*q)}" for q in quantiles)
    p90_index = next(i for i, q in enumerate(quantiles) if abs(q-.90) < .01)
    labels = [f"D{start}-{end}" + (" (4 days)" if end-start+1 == 4 else "")
              for start, end in zip(starts, ends)]
    probability_rows, high_end_rows, amount_rows, window_fields = [], [], [], []
    probability_lookup = {}
    for w, (start, end) in enumerate(zip(starts, ends)):
        s, e = start-1, end
        observed_amount = truth[:, s:e].sum(1)
        raw_amount, model_amount = raw[:, s:e].sum(1), model[:, s:e].sum(1)
        window_fields.append((labels[w], raw_amount, model_amount, observed_amount))
        for source, field in (("ECMWF", raw_amount), ("Model", model_amount)):
            amount = continuous_metrics(field, observed_amount, mask)
            amount["Wet_CSI_ge0.1mm_accumulation"] = event_metrics(
                field, observed_amount, .1, mask)
            amount["Wet_CSI_ge5mm_accumulation"] = event_metrics(
                field, observed_amount, 5., mask)
            amount["Wet_FSS_3grid_ge1mm_accumulation"] = fss(
                field, observed_amount, mask)
            strong_thresholds = (15.0, 30.0, 60.0) if e-s == 4 else (25.0, 50.0, 100.0)
            for threshold in strong_thresholds:
                key = f"{threshold:g}"
                amount[f"CSI@Abs{key}mm"] = event_metrics(
                    field, observed_amount, threshold, mask)
                amount[f"FSS3@Abs{key}mm"] = fss(
                    field, observed_amount, mask, threshold=threshold)
            local_p90 = local_thresholds[:, w, p90_index]
            local_valid = mask[None] & np.isfinite(local_p90) & (local_p90 > .1)
            amount["CSI@local_P90"] = (
                event_metrics(field, observed_amount, local_p90, local_valid)
                if local_valid.any() else None)
            for neighborhood in (3, 9):
                amount[f"FSS{neighborhood}@local_P90"] = (
                    fss(field, observed_amount, local_valid,
                        threshold=local_p90, window=neighborhood)
                    if local_valid.any() else None)
            amount_rows.append({"window": labels[w], "window_days": e-s,
                                "source": source, **amount})
        source_rows = {}
        for source, probabilities in (("ECMWF ensemble", ep[:, w]), ("Model", rp[:, w])):
            row = {"window": labels[w], "source": source}
            brier_terms, climate_terms = [], []
            sample_brier_terms, sample_climate_terms = [], []
            for q_index, quantile in enumerate(quantiles):
                qlabel = quantile_labels[q_index]
                metrics = risk_metrics(probabilities[:, q_index], events[:, w, q_index],
                                       valid[:, w, q_index], mask, 1-quantile)
                for metric_name, value in metrics.items():
                    row[f"{qlabel}_{metric_name}"] = value
                if round(float(quantile), 2) >= .90:
                    for tail in high_end_metrics(
                            probabilities[:, q_index], events[:, w, q_index],
                            valid[:, w, q_index], mask):
                        high_end_rows.append({"window": labels[w],
                                              "source": source,
                                              "threshold": qlabel, **tail})
                brier_terms.append(metrics["Brier"])
                use = valid[:, w, q_index][..., mask]
                observed = events[:, w, q_index][..., mask][use].astype(float)
                climate_terms.append(float(np.mean(((1-quantile)-observed)**2)))
                sample_reference = float(np.mean((observed.mean()-observed)**2))
                if sample_reference > 0:
                    sample_brier_terms.append(metrics["Brier"])
                    sample_climate_terms.append(sample_reference)
            row["Mean_threshold_Brier"] = float(np.mean(brier_terms))
            row["Mean_threshold_Brier_skill_vs_nominal_climatology"] = float(
                1-np.mean(brier_terms)/max(np.mean(climate_terms), 1e-8))
            sample_reference = (float(np.mean(sample_climate_terms))
                                if sample_climate_terms else 0.)
            row["Mean_threshold_Brier_skill_vs_sample_climatology"] = (
                float(1-np.mean(sample_brier_terms)/sample_reference)
                if sample_reference > 0 else float('nan'))
            probability_rows.append(row); source_rows[source] = row
        probability_lookup[labels[w]] = (source_rows["ECMWF ensemble"], source_rows["Model"])

    write_rows(output/"subseasonal_amount_metrics.csv", amount_rows)
    write_rows(output/"subseasonal_probability_metrics.csv", probability_rows)
    write_rows(output/"subseasonal_probability_high_end.csv", high_end_rows)
    plot_amount_skill(output, window_fields, mask, args.bootstrap_samples,
                      local_thresholds[:, :, p90_index])
    plot_local_quantile_event_skill(output, window_fields, mask,
                                    local_thresholds, quantiles,
                                    args.bootstrap_samples)
    plot_daily_lead_metrics(output, raw, model, truth, mask)
    plot_probability_skill(output, labels, probability_lookup, quantile_labels)
    plot_reliability(output, labels, quantiles, rp, ep, events, valid, mask,
                     args.bootstrap_samples)
    print(f"[Subseasonal publication metrics] {output}")


if __name__ == "__main__":
    main()
