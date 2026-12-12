"""Fixed-event accumulated rainfall versus initialization date (raw EC + optional corrected NC).

This standalone case-study reader does not change the training/validation loader.
The default 2023 case explicitly reads raw EC and CRA data from the sealed years.
"""
import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import netCDF4 as nc
import numpy as np
from scipy.interpolate import RegularGridInterpolator

import config_server as config
from data.china_mask import china_mask
from data.datasets.precipitation import convert_accumulated_precip_to_mm, get_var_units
from plot_ec_20230728 import coordinate, draw_china_boundary, mm_factor

DEFAULT_RUN_DIR = Path(__file__).resolve().parent / 'results/1'
# Actual initialization files confirmed by the user on the server.
# Shared with infer_rainstorm_case.py so inference and figure columns agree.
DEFAULT_INIT_DATES = ['2023-07-01', '2023-07-04', '2023-07-08',
                      '2023-07-15', '2023-07-18', '2023-07-22']
DISPLAY_GRID_DEGREES = 0.1  # Visualization only; original fields drive all scores.
EXPORT_DPI = 450


def parse_date(value):
    return datetime.strptime(value.replace('-', ''), '%Y%m%d')


def array(variable, key):
    return np.ma.asarray(variable[key], dtype=np.float64).filled(np.nan)


def regrid(field, lat, lon, target_lat, target_lon):
    """Validity-weighted interpolation; missing/ocean values do not become zero rain."""
    iy, ix = np.argsort(lat), np.argsort(lon)
    data = field[np.ix_(iy, ix)]
    valid = np.isfinite(data) & (data >= 0)
    y, x = np.meshgrid(target_lat, target_lon, indexing='ij')
    points = np.stack((y, x), axis=-1)
    numerator = RegularGridInterpolator((lat[iy], lon[ix]), np.where(valid, data, 0.),
                                        bounds_error=False, fill_value=0.)(points)
    weight = RegularGridInterpolator((lat[iy], lon[ix]), valid.astype(float),
                                     bounds_error=False, fill_value=0.)(points)
    return np.divide(numerator, weight, out=np.full(y.shape, np.nan), where=weight > 1e-6)


def decode_dates(variable):
    data = variable[:]
    if data.dtype.kind == 'S' and data.ndim == 2:
        data = nc.chartostring(data)
    return [parse_date(x.decode() if isinstance(x, bytes) else str(x)) for x in data]


def corrected_case(path, init, first, stop, lat, lon):
    with nc.Dataset(path) as ds:
        dates = decode_dates(ds['time'])
        if init not in dates:
            return None
        leads = np.asarray(ds['lead_time'][:], dtype=int)
        if not np.array_equal(leads, np.arange(1, len(leads) + 1)):
            raise ValueError('Corrected NC must use initialization date = D1')
        if stop > len(leads):
            return None
        daily = array(ds['corrected'], (dates.index(init), slice(first, stop)))
        accumulated = daily.sum(axis=0)  # NaN propagates if any event day is missing.
        return regrid(accumulated, coordinate(ds, ('lat', 'latitude')),
                      coordinate(ds, ('lon', 'longitude')), lat, lon)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument('--data-root', type=Path, default=Path(config.data_config['data_path']))
    parser.add_argument('--start', default='2023-07-29')
    parser.add_argument('--end', default='2023-08-01', help='Inclusive event end date')
    parser.add_argument('--init-dates', nargs='+', default=DEFAULT_INIT_DATES)
    parser.add_argument('--extent', nargs=4, type=float, default=[108, 121, 36, 44],
                        metavar=('WEST', 'EAST', 'SOUTH', 'NORTH'))
    parser.add_argument('--corrected-nc', type=Path, help='Optional separately prepared event predictions; no automatic inference')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.corrected_nc is None:
        args.corrected_nc = args.run_dir / 'rainstorm_process/case_predictions_2023.nc'
    if not args.corrected_nc.is_file():
        raise FileNotFoundError(
            f'Case predictions missing: {args.corrected_nc}. '
            'Run python infer_rainstorm_case.py first.')
    start, end = parse_date(args.start), parse_date(args.end)
    inits = sorted(set(map(parse_date, args.init_dates)))
    if end < start or not inits or any(init > start for init in inits):
        parser.error('Require start <= end and all initialization dates <= start')
    west, east, south, north = args.extent
    if west >= east or south >= north:
        parser.error('Invalid map extent')
    output = args.output_dir or args.run_dir / 'rainstorm_process'
    output.mkdir(parents=True, exist_ok=True)
    fields = ('tp',) + tuple(f'tp_{i}' for i in range(2, 12))
    cases, lat, lon = [], None, None
    record = []
    for init in inits:
        first, stop = (start - init).days, (end - init).days + 1
        path = args.data_root / 'ecmwf_tp_daily_noensmean' / f's2s_ecmf_{init:%Y%m%d}_tp_daily.nc'
        entry = dict(init_date=init.strftime('%Y-%m-%d'), lead_start=first + 1,
                     lead_end=stop, raw_file=str(path), status='missing file')
        case = None
        if path.is_file():
            with nc.Dataset(path) as ds:
                y = coordinate(ds, ('latitude', 'lat', 'LAT', 'LATITUDE'))
                x = coordinate(ds, ('longitude', 'lon', 'LON', 'LONGITUDE'))
                iy = np.flatnonzero((y >= south - 2) & (y <= north + 2))
                ix = np.flatnonzero((x >= west - 2) & (x <= east + 2))
                if not len(iy) or not len(ix):
                    raise ValueError(f'No grid in map extent: {path}')
                missing = [name for name in fields if name not in ds.variables]
                if missing:
                    raise ValueError(f'Missing EC fields {missing}: {path}')
                if any(ds[name].shape[0] < stop for name in fields):
                    entry['status'] = 'event outside forecast horizon'
                else:
                    y, x = y[iy], x[ix]
                    totals = []
                    for name in fields:
                        daily = array(ds[name], (slice(first, stop),
                                      slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1)))
                        if daily.shape != (stop - first, len(y), len(x)):
                            raise ValueError(f'Unexpected field dimensions: {path}:{name}')
                        daily = np.where(daily >= 0, daily, np.nan) * mm_factor(ds[name])
                        totals.append(daily.sum(axis=0))
                    if lat is None:
                        lat, lon = y, x
                    totals = [regrid(a, y, x, lat, lon) for a in totals]
                    case = [totals[0], np.stack(totals).mean(axis=0)]
                    entry['status'] = 'available'
        cases.append(case)
        record.append(entry)
    if lat is None:
        raise FileNotFoundError('No requested EC initialization covers the whole event; check --init-dates and --data-root')
    observed_days = []
    for i in range((end - start).days + 1):
        day = start + timedelta(days=i)
        path = args.data_root / 'CRA_truth_nc' / f'CRA_truth_{day:%Y%m%d}.nc'
        with nc.Dataset(path) as ds:
            var = ds['tp']
            data = array(var, (0,) * (var.ndim - 2) + (slice(None), slice(None)))
            data = convert_accumulated_precip_to_mm(
                data, get_var_units(var), var_label='case truth',
                truth_scale_factor=config.truth_scale_factor)
            observed_days.append(regrid(data, coordinate(ds, ('latitude', 'lat', 'LAT', 'LATITUDE')),
                                       coordinate(ds, ('longitude', 'lon', 'LON', 'LONGITUDE')), lat, lon))
    observed = np.stack(observed_days).sum(axis=0)
    land = china_mask(lat, lon) & np.isfinite(observed)
    names = ['EC deterministic tp', 'EC 11-field mean']
    if args.corrected_nc:
        if not args.corrected_nc.is_file():
            raise FileNotFoundError(args.corrected_nc)
        names.append('Corrected')
        for case, init, entry in zip(cases, inits, record):
            if case is not None:
                corrected = corrected_case(args.corrected_nc, init,
                                            entry['lead_start'] - 1, entry['lead_end'], lat, lon)
                case.append(corrected)
                entry['corrected_status'] = 'available' if corrected is not None else 'initialization/event absent in NC'
    levels = [0, 1, 10, 25, 50, 100, 150, 200, 300, 400, 600, 800]
    cmap = ListedColormap(['#ffffff', '#d9f0a3', '#addd8e', '#78c679', '#31a354',
                          '#a6cee3', '#1f78b4', '#225ea8', '#253494', '#88419d', '#dd1c77'])
    cmap.set_over('#67001f')
    norm = BoundaryNorm(levels, cmap.N)
    fig = plt.figure(figsize=(3.3 * max(len(inits), 3), 2.9 * (len(names) + 1)))
    grid = fig.add_gridspec(len(names) + 1, len(inits), hspace=.38, wspace=.12)
    display_lon = np.linspace(west, east, int(np.ceil((east - west) / DISPLAY_GRID_DEGREES)) + 1)
    display_lat = np.linspace(south, north, int(np.ceil((north - south) / DISPLAY_GRID_DEGREES)) + 1)
    display_land = china_mask(display_lat, display_lon)
    # Preserve missing-data support on the original grid while smoothing only
    # the displayed rainfall. No interpolated data enter metrics or saved NPZ.
    iy, ix = np.argsort(lat), np.argsort(lon)
    yy, xx = np.meshgrid(display_lat, display_lon, indexing='ij')
    display_points = np.stack((yy, xx), axis=-1)
    def panel(ax, field, title):
        source_valid = land & np.isfinite(field)
        display_field = regrid(np.where(source_valid, field, np.nan), lat, lon,
                               display_lat, display_lon)
        support = RegularGridInterpolator(
            (lat[iy], lon[ix]), source_valid[np.ix_(iy, ix)].astype(float),
            method='nearest', bounds_error=False, fill_value=0.)(display_points) > .5
        displayed = np.ma.masked_where(
            ~display_land | ~support | ~np.isfinite(display_field), display_field)
        mesh = ax.contourf(display_lon, display_lat, displayed,
                           levels=levels, cmap=cmap, norm=norm, extend='max',
                           corner_mask=False)
        draw_china_boundary(ax, linewidth=.7)
        ax.set(xlim=(west, east), ylim=(south, north), title=title)
        ax.set_aspect(1 / np.cos(np.deg2rad((south + north) / 2)))
        ax.tick_params(labelsize=8)
        return mesh
    obs_ax = fig.add_subplot(grid[0, len(inits) // 2])
    mesh = panel(obs_ax, observed, f'Observed | {start:%m/%d}-{end:%m/%d}')
    summary = []
    for row, name in enumerate(names):
        for col, (init, case, entry) in enumerate(zip(inits, cases, record)):
            ax = fig.add_subplot(grid[row + 1, col])
            field = None if case is None else case[row]
            if field is None:
                ax.set_axis_off()
                ax.text(.5, .5, 'Unavailable\n' + entry['init_date'], transform=ax.transAxes, ha='center')
                continue
            panel(ax, field, f'Init {init:%m/%d} | D{entry["lead_start"]}-{entry["lead_end"]}')
            if col == 0:
                ax.set_ylabel(name + '\nLatitude (N)', fontsize=9)
            if row == len(names) - 1:
                ax.set_xlabel('Longitude (E)')
            valid = land & np.isfinite(field)
            difference = field[valid] - observed[valid]
            summary.append(dict(init_date=entry['init_date'], source=name,
                                lead_start=entry['lead_start'], lead_end=entry['lead_end'],
                                valid_cells=int(valid.sum()),
                                mean_bias_mm=float(difference.mean()) if valid.any() else np.nan,
                                MAE_mm=float(np.abs(difference).mean()) if valid.any() else np.nan,
                                RMSE_mm=float(np.sqrt((difference ** 2).mean())) if valid.any() else np.nan))
    fig.suptitle(f'Fixed-event accumulated precipitation | {start:%Y-%m-%d} to {end:%Y-%m-%d} (inclusive)', y=.98)
    fig.subplots_adjust(top=.91, bottom=.12)
    bar = fig.colorbar(mesh, ax=fig.axes, orientation='horizontal', fraction=.025, pad=.06,
                       ticks=levels, extend='max', spacing='uniform')
    bar.set_label('Event accumulated precipitation (mm); initialization date = D1')
    fig.text(.5, .015, 'Display: linear interpolation to 0.1 degrees; original model grid unchanged.',
             ha='center', fontsize=9, color='0.35')
    fig.savefig(output / 'rainstorm_process.png', dpi=EXPORT_DPI, bbox_inches='tight')
    fig.savefig(output / 'rainstorm_process.pdf', bbox_inches='tight')
    plt.close(fig)
    with (output / 'rainstorm_process_metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    np.savez_compressed(output / 'rainstorm_process_fields.npz', lat=lat, lon=lon,
                        observed=observed, mask=land,
                        **{f'init_{init:%Y%m%d}_row_{j}': field for init, case in zip(inits, cases)
                           if case is not None for j, field in enumerate(case) if field is not None})
    metadata = dict(start=args.start, end=args.end, event_days=(end - start).days + 1,
                    sources=names, initializations=record, extent=args.extent,
                    corrected_nc=str(args.corrected_nc) if args.corrected_nc else None,
                    display_grid_degrees=DISPLAY_GRID_DEGREES, export_dpi=EXPORT_DPI,
                    display_interpolation='Validity-weighted linear interpolation for figure only; '
                                          'original grid retained for metrics and NPZ',
                    note='Standalone requested case study; no model fitting, inference or development split changes. '
                         '2023 raw/observed event data are explicitly read. Missing predictions are not synthesized.',
                    accumulation='Sum daily mm; missing days invalidate accumulation; init date = D1')
    (output / 'case_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Saved case figure, metrics, fields and metadata: {output}')
    if not args.corrected_nc:
        print('No corrected row: current validation NC is 2020-2021, not 2023. '
              'Use --corrected-nc only with separately prepared 2023 predictions.')


if __name__ == '__main__':
    main()
