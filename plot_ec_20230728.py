"""Plot the mean of 11 raw ECMWF tp fields valid on 2023-07-28.

The source is the 2023-06-17 initialization. In this project's convention,
the initialization date is forecast day 1, so the target is day 42 (index 41).
The mean includes deterministic tp and ten ensemble fields tp_2 through tp_11.
The plot does not difference neighboring lead times.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np

from data.china_mask import BOUNDARY_FILE, china_mask


INIT_DATE = date(2023, 6, 17)
TARGET_DATE = date(2023, 7, 28)
LEAD_INDEX = (TARGET_DATE - INIT_DATE).days
DEFAULT_SOURCE = Path(
    "/home/bingxing2/home/scx7exf/prep_data/ecmwf_tp_daily_noensmean/"
    "s2s_ecmf_20230617_tp_daily.nc"
)
DEFAULT_OUTPUT = Path("ec_tp_11field_mean_20230617_to_20230728.png")
FIELD_NAMES = ("tp",) + tuple(f"tp_{member}" for member in range(2, 12))
LEVELS = (0, 1, 10, 20, 30, 50, 1000)
COLORS = ("#ffcc00", "#66ff66", "#33cc33", "#00ffff", "#0099ff", "#0000ff")


def draw_china_boundary(ax, linewidth=0.8):
    """Draw the bundled vector coastline/border instead of a blocky grid mask."""
    with BOUNDARY_FILE.open(encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    for feature in features:
        if feature["properties"].get("ADMIN") not in ("China", "Taiwan"):
            continue
        geometry = feature["geometry"]
        polygons = (geometry["coordinates"] if geometry["type"] == "MultiPolygon"
                    else [geometry["coordinates"]])
        for polygon in polygons:
            for ring in polygon:
                points = np.asarray(ring, dtype=np.float64)
                ax.plot(points[:, 0], points[:, 1], color="#222222",
                        linewidth=linewidth, zorder=5, solid_joinstyle="round")


def add_grid_dots(ax, lon, lat, field, size):
    x, y = np.meshgrid(lon, lat)
    valid = ~np.ma.getmaskarray(field)
    ax.scatter(x[valid], y[valid], s=size, c="#174c82", alpha=0.55,
               linewidths=0, zorder=4, rasterized=True)


def coordinate(ds, names):
    for name in names:
        if name in ds.variables:
            values = np.ma.asarray(ds[name][:], dtype=np.float64).filled(np.nan)
            if values.ndim != 1 or not np.all(np.isfinite(values)):
                raise ValueError(f"Coordinate {name} must be a finite 1-D array")
            return values
    raise ValueError(f"Missing coordinate; tried {names}")


def mm_factor(tp):
    units = str(getattr(tp, "units", getattr(tp, "unit", ""))).lower()
    normalized = units.replace(" ", "").replace("²", "2").replace("−", "-")
    if normalized in ("mm", "millimeter", "millimeters", "kg/m2", "kgm-2",
                      "kgm**-2", "kgm^-2", "kg/m^2"):
        return 1.0
    if normalized in ("m", "meter", "meters"):
        return 1000.0
    raise ValueError(f"Unsupported tp units {units!r}; check the raw file before plotting in mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.source.is_file():
        parser.error(f"Forecast file not found: {args.source}")
    with nc.Dataset(args.source) as ds:
        missing = [name for name in FIELD_NAMES if name not in ds.variables]
        if missing:
            raise ValueError(f"Forecast file lacks required fields: {', '.join(missing)}")
        lat = coordinate(ds, ("latitude", "lat", "LAT", "LATITUDE"))
        lon = coordinate(ds, ("longitude", "lon", "LON", "LONGITUDE"))
        lat_keep = (lat >= 0) & (lat <= 55)
        lon_keep = (lon >= 70) & (lon <= 140)
        if not np.any(lat_keep) or not np.any(lon_keep):
            raise ValueError("Forecast file does not cover the China map region")
        total = np.zeros((int(lat_keep.sum()), int(lon_keep.sum())), dtype=np.float64)
        valid = np.ones(total.shape, dtype=bool)
        for name in FIELD_NAMES:
            variable = ds.variables[name]
            if (variable.ndim != 3 or variable.shape[1:] != (lat.size, lon.size)
                    or variable.shape[0] <= LEAD_INDEX):
                raise ValueError(f"Expected {name}(lead, lat, lon) through day 42; got {variable.shape}")
            # The project uses zero-based lead indexing: field[0] maps to init date.
            raw = np.ma.asarray(variable[LEAD_INDEX], dtype=np.float64).filled(np.nan)
            values = raw[np.ix_(lat_keep, lon_keep)] * mm_factor(variable)
            finite = np.isfinite(values)
            valid &= finite
            total += np.where(finite, values, 0.0)
        field = np.where(valid, total / len(FIELD_NAMES), np.nan)
        lat = lat[lat_keep]
        lon = lon[lon_keep]

    land = china_mask(lat, lon)
    field = np.ma.masked_where(~land | ~np.isfinite(field), field)
    if field.count() == 0:
        raise ValueError("No finite tp values inside the China mask")

    cmap = colors.ListedColormap(COLORS, name="ec_tp_11field_mean")
    cmap.set_bad("#ffffff")
    norm = colors.BoundaryNorm(LEVELS, cmap.N, clip=True)
    fig, ax = plt.subplots(figsize=(10, 6.6))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.22)
    mesh = ax.pcolormesh(lon, lat, field, shading="nearest", cmap=cmap, norm=norm,
                         rasterized=True)
    add_grid_dots(ax, lon, lat, field, size=3.3)
    draw_china_boundary(ax, linewidth=0.85)
    ax.set_xlim(70, 140)
    ax.set_ylim(15, 55)
    ax.set_aspect(1 / np.cos(np.deg2rad(35)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("ECMWF 11-field tp mean | Init 2023-06-17 | Target 2023-07-28 | Day 42")
    ax.set_facecolor("white")
    ax.grid(color="0.85", linewidth=0.35, alpha=0.55, zorder=0)
    if np.nanmin(lat) <= 10:
        inset = ax.inset_axes((0.84, 0.03, 0.15, 0.34))
        inset.pcolormesh(lon, lat, field, shading="nearest", cmap=cmap, norm=norm,
                         rasterized=True)
        add_grid_dots(inset, lon, lat, field, size=1.3)
        draw_china_boundary(inset, linewidth=0.55)
        inset.set_xlim(105, 125)
        inset.set_ylim(3, 25)
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_facecolor("white")
        for spine in inset.spines.values():
            spine.set_linewidth(0.75)

    bar_ax = fig.add_axes((0.08, 0.105, 0.89, 0.033))
    bar = fig.colorbar(mesh, cax=bar_ax, orientation="horizontal",
                       spacing="uniform", ticks=(1, 10, 20, 30, 50))
    bar.set_label("Mean raw tp (mm; ≥50 mm shown in dark blue)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {args.output}")
    print("Fields averaged: tp, tp_2 through tp_11 (equal weight).")
    print("Temporal meaning of raw tp must be checked separately.")


if __name__ == "__main__":
    main()
