#!/usr/bin/env python3
"""Publication-quality spatial figures for D15--46 subseasonal products."""
import argparse
import warnings
from copy import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np

ACCUMULATION_LEVELS = (0, .5, 1, 2, 5, 10, 20, 40, 80, 160)
ACCUMULATION_TICKS = (0, 1, 5, 20, 80, 160)
ACCUMULATION_COLORS = (
    "#f7fbff", "#c6dbef", "#6baed6", "#41b6c4", "#78c679",
    "#c7e75f", "#fee08b", "#fdae61", "#d73027",
)
PANEL_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def set_publication_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0, "axes.titlesize": 7.5, "axes.labelsize": 7.0,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.linewidth": .65, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight",
                facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def panel_label(ax, index):
    label = ""
    while index >= 0:
        index, letter = divmod(index, len(PANEL_ALPHABET))
        label = PANEL_ALPHABET[letter] + label
        index -= 1
    ax.text(-.10, 1.04, label, transform=ax.transAxes,
            fontsize=9, fontweight="bold", ha="left", va="bottom")


def discrete_accumulation_scale():
    cmap = mcolors.ListedColormap(ACCUMULATION_COLORS, name="s2s_accumulation")
    cmap.set_bad("#E6E6E6"); cmap.set_over("#7a0177")
    return cmap, mcolors.BoundaryNorm(ACCUMULATION_LEVELS, cmap.N, clip=False)


def continuous_cmap(name):
    """Return a private colormap copy with missing/ocean cells in light grey."""
    cmap = copy(plt.get_cmap(name))
    cmap.set_bad("#E6E6E6")
    return cmap


def masked(field, land_mask):
    return np.where(land_mask, field, np.nan)


def format_map(ax, lons, lats, row, col, nrows):
    ax.set_xlim(float(np.min(lons)), float(np.max(lons)))
    ax.set_ylim(float(np.min(lats)), float(np.max(lats)))
    ax.tick_params(direction="out", length=2.2, pad=1.5)
    if col == 0:
        ax.set_ylabel("Latitude (°N)")
    else:
        ax.tick_params(labelleft=False)
    if row == nrows-1:
        ax.set_xlabel("Longitude (°E)")
    else:
        ax.tick_params(labelbottom=False)
    ax.set_facecolor("#E6E6E6")


def draw_map(ax, field, lons, lats, cmap, norm, title, row, col, nrows,
             land_mask):
    mesh = ax.pcolormesh(lons, lats, field, shading="nearest", cmap=cmap, norm=norm,
                         rasterized=True)
    ax.set_title(title, pad=3)
    format_map(ax, lons, lats, row, col, nrows)
    ax.contour(lons, lats, land_mask.astype(float), levels=(.5,),
               colors="#555555", linewidths=.35)
    return mesh


def bootstrap_significance(difference, samples=400, seed=2026):
    """Paired initialization bootstrap; True where the 95% interval excludes 0."""
    if len(difference) < 2:
        return np.zeros(difference.shape[1:], dtype=bool)
    rng = np.random.default_rng(seed)
    positive = np.zeros(difference.shape[1:], dtype=np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for _ in range(samples):
            indices = rng.integers(0, len(difference), len(difference))
            positive += np.nanmean(difference[indices], axis=0) > 0
    fraction = positive/float(samples)
    return (fraction <= .025) | (fraction >= .975)


def add_significance(ax, significant, improvement, lons, lats, land_mask):
    yy, xx = np.meshgrid(lats, lons, indexing="ij")
    selected = significant & (improvement > 0) & land_mask
    # Mark only robust improvements.  This avoids implying that significant
    # degradations are improvements and keeps the skill field readable.
    ax.scatter(xx[selected], yy[selected], s=.8, c="#202020", marker=".",
               linewidths=0, alpha=.42, rasterized=True)


def main_amount_figure(output, truth, raw, model, starts, ends, lons, lats,
                       land_mask, bootstrap_samples):
    windows = range(len(starts))
    records = []
    bias_values = []
    for w in windows:
        s, e = starts[w]-1, ends[w]
        observed = truth[:, s:e].sum(1)
        raw_amount = raw[:, s:e].sum(1)
        model_amount = model[:, s:e].sum(1)
        raw_bias = np.mean(raw_amount-observed, axis=0)
        model_bias = np.mean(model_amount-observed, axis=0)
        raw_mae = np.mean(np.abs(raw_amount-observed), axis=0)
        model_mae = np.mean(np.abs(model_amount-observed), axis=0)
        skill = 100*(raw_mae-model_mae)/np.maximum(raw_mae, .1)
        difference = np.abs(raw_amount-observed)-np.abs(model_amount-observed)
        significant = bootstrap_significance(
            np.where(land_mask[None], difference, np.nan),
            bootstrap_samples, 3100+w)
        records.append((observed.mean(0), raw_bias, model_bias, skill, significant))
        bias_values.extend((raw_bias[land_mask], model_bias[land_mask]))

    bias_limit = float(np.nanpercentile(np.abs(np.concatenate(bias_values)), 98))
    bias_limit = max(5., np.ceil(bias_limit/5)*5)
    skill_limit = 50.
    accumulation_cmap, accumulation_norm = discrete_accumulation_scale()
    bias_norm = mcolors.TwoSlopeNorm(vmin=-bias_limit, vcenter=0, vmax=bias_limit)
    skill_norm = mcolors.TwoSlopeNorm(vmin=-skill_limit, vcenter=0, vmax=skill_limit)
    fig, axes = plt.subplots(len(records), 4, figsize=(7.2, max(4.0, 1.3*len(records))),
                             constrained_layout=True, squeeze=False)
    titles = ("Observed accumulation", "ECMWF bias", "Corrected bias",
              "Local MAE improvement")
    for row, record in enumerate(records):
        fields = record[:4]
        for col, (field, title) in enumerate(zip(fields, titles)):
            if col == 0:
                mesh_amount = draw_map(axes[row, col], masked(field, land_mask),
                                       lons, lats, accumulation_cmap,
                                       accumulation_norm, title if row == 0 else "", row, col,
                                       len(records), land_mask)
            elif col < 3:
                mesh_bias = draw_map(axes[row, col], masked(field, land_mask),
                                     lons, lats, "RdBu", bias_norm,
                                     title if row == 0 else "", row, col, len(records), land_mask)
            else:
                mesh_skill = draw_map(axes[row, col], masked(np.clip(
                    field, -skill_limit, skill_limit), land_mask), lons, lats,
                    continuous_cmap("RdBu"), skill_norm,
                    title if row == 0 else "", row, col, len(records), land_mask)
                add_significance(axes[row, col], record[4], field,
                                 lons, lats, land_mask)
            panel_label(axes[row, col], row*4+col)
        axes[row, 0].text(-.30, .5, f"D{starts[row]}–{ends[row]}" +
                          (" (4 d)" if ends[row]-starts[row]+1 == 4 else ""),
                          transform=axes[row, 0].transAxes, rotation=90,
                          va="center", ha="center", fontweight="bold")
    cbar = fig.colorbar(mesh_amount, ax=axes[:, 0], orientation="horizontal",
                        pad=.10, fraction=.06, ticks=ACCUMULATION_TICKS,
                        extend="max")
    cbar.set_label("Accumulated precipitation (mm)")
    cbar = fig.colorbar(mesh_bias, ax=axes[:, 1:3], orientation="horizontal",
                        pad=.10, fraction=.06, extend="both")
    cbar.set_label("Mean bias (mm)")
    cbar = fig.colorbar(mesh_skill, ax=axes[:, 3], orientation="horizontal",
                        pad=.10, fraction=.06, extend="both")
    cbar.set_label("Local MAE improvement (%)\nDots: significant positive gain (95% paired bootstrap)")
    save_figure(fig, output/"subseasonal_amount_spatial_main")


def main_probability_figure(output, rp, ep, events, valid, starts, ends,
                            lons, lats, land_mask, bootstrap_samples,
                            quantile_index, quantile_label):
    windows = range(len(starts))
    fig, axes = plt.subplots(len(tuple(windows)), 4,
                             figsize=(7.2, max(4.0, 1.3*len(tuple(windows)))),
                             constrained_layout=True, squeeze=False)
    probability_norm = mcolors.Normalize(0, .7)
    skill_limit = .35
    skill_norm = mcolors.TwoSlopeNorm(vmin=-skill_limit, vcenter=0,
                                      vmax=skill_limit)
    titles = (f"Observed {quantile_label} frequency", "ECMWF probability",
              "Corrected probability", "Local Brier skill")
    for row, w in enumerate(windows):
        q = quantile_index
        use = valid[:, w, q]
        y = np.where(use, events[:, w, q], np.nan)
        raw_p = np.where(use, ep[:, w, q], np.nan)
        model_p = np.where(use, rp[:, w, q], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            observed_frequency = np.nanmean(y, axis=0)
            raw_mean = np.nanmean(raw_p, axis=0)
            model_mean = np.nanmean(model_p, axis=0)
            raw_bs = np.nanmean(np.square(raw_p-y), axis=0)
            model_bs = np.nanmean(np.square(model_p-y), axis=0)
        local_skill = 1-model_bs/np.maximum(raw_bs, 1e-6)
        difference = np.square(raw_p-y)-np.square(model_p-y)
        significant = bootstrap_significance(
            np.where(land_mask[None], difference, np.nan),
            bootstrap_samples, 4100+w)
        fields = (observed_frequency, raw_mean, model_mean, local_skill)
        for col, (field, title) in enumerate(zip(fields, titles)):
            if col < 3:
                mesh_probability = draw_map(
                    axes[row, col], masked(field, land_mask), lons, lats,
                    continuous_cmap("viridis"), probability_norm,
                    title if row == 0 else "", row, col, 2, land_mask)
            else:
                mesh_skill = draw_map(
                    axes[row, col], masked(np.clip(field, -skill_limit,
                                                   skill_limit), land_mask),
                    lons, lats, continuous_cmap("RdBu"), skill_norm,
                    title if row == 0 else "", row, col, 2,
                    land_mask)
                # draw_map outlines the native land/sea boundary; no external
                # shapefile or network download is required on the cluster.
                add_significance(axes[row, col], significant, field,
                                 lons, lats, land_mask)
            panel_label(axes[row, col], row*4+col)
        axes[row, 0].text(-.30, .5, f"D{starts[w]}–{ends[w]}" +
                          (" (4 d)" if ends[w]-starts[w]+1 == 4 else ""),
                          transform=axes[row, 0].transAxes, rotation=90,
                          va="center", ha="center", fontweight="bold")
    cbar = fig.colorbar(mesh_probability, ax=axes[:, :3], orientation="horizontal",
                        pad=.10, fraction=.06, extend="max")
    cbar.set_label(f"{quantile_label} exceedance frequency or probability")
    cbar = fig.colorbar(mesh_skill, ax=axes[:, 3], orientation="horizontal",
                        pad=.10, fraction=.06, extend="both")
    cbar.set_label("Local Brier skill relative to ECMWF\nDots: significant positive skill (95% paired bootstrap)")
    save_figure(fig, output/"subseasonal_probability_spatial_main")


def supplementary_figure(output, truth, raw, model, rp, ep, events, valid,
                         starts, ends, lons, lats, land_mask, case,
                         quantile_index, quantile_label):
    def select(values):
        if case >= 0:
            return values[case]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmean(values, axis=0)

    accumulation_cmap, accumulation_norm = discrete_accumulation_scale()
    probability_norm = mcolors.Normalize(0, 1)
    fig, axes = plt.subplots(len(starts), 6, figsize=(11.8, max(5.9, 1.3*len(starts))),
                             constrained_layout=True, squeeze=False)
    titles = ("Observed accumulation", "ECMWF accumulation",
              "Corrected accumulation", f"Observed {quantile_label} frequency",
              f"ECMWF {quantile_label} probability", f"Corrected {quantile_label} probability")
    for row, w in enumerate(range(len(starts))):
        s, e = starts[w]-1, ends[w]
        fields = (
            select(truth[:, s:e].sum(1)), select(raw[:, s:e].sum(1)),
            select(model[:, s:e].sum(1)),
            select(np.where(valid[:, w, quantile_index],
                            events[:, w, quantile_index], np.nan)),
            select(np.where(valid[:, w, quantile_index],
                            ep[:, w, quantile_index], np.nan)),
            select(np.where(valid[:, w, quantile_index],
                            rp[:, w, quantile_index], np.nan)),
        )
        for col, (field, title) in enumerate(zip(fields, titles)):
            if col < 3:
                amount_mesh = draw_map(axes[row, col], masked(field, land_mask),
                                       lons, lats, accumulation_cmap,
                                       accumulation_norm, title, row, col,
                                       len(starts), land_mask)
            else:
                probability_mesh = draw_map(
                    axes[row, col], masked(field, land_mask), lons, lats,
                    continuous_cmap("viridis"), probability_norm,
                    title, row, col, len(starts),
                    land_mask)
            panel_label(axes[row, col], row*6+col)
        axes[row, 0].text(-.26, .5, f"D{starts[w]}–{ends[w]}" +
                          (" (4 d)" if ends[w]-starts[w]+1 == 4 else ""),
                          transform=axes[row, 0].transAxes, rotation=90,
                          va="center", ha="center", fontweight="bold")
    bar = fig.colorbar(amount_mesh, ax=axes[:, :3], orientation="horizontal",
                       pad=.07, fraction=.035, ticks=ACCUMULATION_TICKS,
                       extend="max")
    bar.set_label("Accumulated precipitation (mm)")
    bar = fig.colorbar(probability_mesh, ax=axes[:, 3:], orientation="horizontal",
                       pad=.07, fraction=.035)
    bar.set_label(f"{quantile_label} exceedance frequency or probability")
    save_figure(fig, output/"subseasonal_spatial_supplementary")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("nc_file")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--case-index", type=int, default=-1,
                        help="test initialization index; omit for sample means")
    parser.add_argument("--bootstrap-samples", type=int, default=400)
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        raise ValueError("At least 100 bootstrap samples are required")
    set_publication_style()
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(args.nc_file) as ds:
        truth = np.asarray(ds["truth"][:]); raw = np.asarray(ds["forecast"][:])
        model = np.asarray(ds["corrected"][:]); rp = np.asarray(ds["risk_probability"][:])
        ep = np.asarray(ds["ensemble_risk_probability"][:]); events = np.asarray(ds["risk_event"][:])
        valid = np.asarray(ds["risk_valid"][:]) > 0
        starts = np.asarray(ds["risk_window_start"][:]); ends = np.asarray(ds["risk_window_end"][:])
        quantiles = np.asarray(ds["risk_quantile"][:], dtype=float)
        lats, lons = np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:])
        land_mask = np.asarray(ds["land_mask"][:]) > .5
    quantile_index = int(np.argmin(np.abs(quantiles-.95)))
    quantile_label = f"P{round(100*quantiles[quantile_index])}"
    if args.case_index >= len(truth):
        raise IndexError("case index exceeds available initializations")
    if args.case_index < 0:
        main_amount_figure(output, truth, raw, model, starts, ends, lons,
                           lats, land_mask, args.bootstrap_samples)
        main_probability_figure(output, rp, ep, events, valid, starts, ends,
                                lons, lats, land_mask, args.bootstrap_samples,
                                quantile_index, quantile_label)
    supplementary_figure(output, truth, raw, model, rp, ep, events, valid,
                         starts, ends, lons, lats, land_mask, args.case_index,
                         quantile_index, quantile_label)
    print(f"[Subseasonal publication spatial plots] {output}")


if __name__ == "__main__":
    main()
