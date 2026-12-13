"""Compare integrated 25 mm inference with the original NC and its offline replay."""
import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from data.rainfall_postprocess import POSTPROCESS_VERSION, THRESHOLD, apply_25mm_postprocessing
from diagnose_rainfall_transitions import LEADS, LEAD_SLICE, WINDOWS, input_layout, label, read, scores, write_csv

BEFORE_FIELD = 'corrected_before_25mm_postprocessing'
PERIODS = ((15, 46), *WINDOWS)
THRESHOLDS = (20, 25, 30, 50)
SOURCES = ('ec_tp', 'original_nc', 'new_inference_before', 'offline_replay', 'integrated')
BIN_LABELS = ('[24, 24.5)', '[24.5, 25)', 'exactly 25', '(25, 25.5)', '[25.5, 26)')


def anchor_field(ds, i, cells, shape):
    array = np.full((len(LEADS), shape[-2]*shape[-1]), np.nan, dtype=np.float32)
    array[:, cells] = read(ds, 'location_anchor', i)
    return array.reshape(shape)


def max_tile_error(previous, final, land, tile_size, windows):
    finite_land = land & np.isfinite(previous) & np.isfinite(final)
    delta = np.where(finite_land, final.astype(np.float64)-previous, 0)
    height, width = land.shape
    return max(abs(delta[start-15:stop-14, y:y+tile_size, x:x+tile_size].sum())
               for start, stop in windows
               for y in range(0, height, tile_size) for x in range(0, width, tile_size))


def compare(original, integrated):
    dates, lats, lons, land, old_cells = input_layout(original)
    new_dates, new_lats, new_lons, new_land, cells = input_layout(integrated)
    if (dates != new_dates or not np.array_equal(lats, new_lats) or not np.array_equal(lons, new_lons)
            or not np.array_equal(land, new_land)):
        raise ValueError('The two NCs must have matching validation dates, grids and land masks')
    step = int(getattr(original, 'checkpoint_step', -1))
    tile = int(original.redistribution_tile_grid_cells)
    if step != getattr(integrated, 'checkpoint_step', None) or tile != integrated.redistribution_tile_grid_cells:
        raise ValueError('The two NCs must have the same checkpoint step and tile size')
    if (getattr(integrated, 'rainfall_postprocessing', '') != POSTPROCESS_VERSION
            or BEFORE_FIELD not in integrated.variables
            or integrated[BEFORE_FIELD].shape != integrated['corrected'].shape):
        raise ValueError('The new NC must contain both pre- and postprocessed amounts')

    events = np.zeros((len(SOURCES), len(PERIODS), len(THRESHOLDS), 3), dtype=np.int64)
    amounts = np.zeros((len(SOURCES), len(WINDOWS), 3))
    hist = np.zeros((len(SOURCES)+1, len(BIN_LABELS)), dtype=np.int64)
    max_base_difference = max_offline_difference = max_balance_error = 0.0
    before_changed_cells = offline_changed_cells = short_lead_changes = changed_50 = valid_grid_days = 0
    exact_25_added = 0
    windows = tuple((start-1, stop) for start, stop in WINDOWS)
    for i, date in enumerate(dates):
        key = (i, LEAD_SLICE)
        raw, truth, previous, ensemble = (read(original, field, key) for field in
                                           ('forecast', 'truth', 'corrected', 'forecast_members'))
        before, final = (read(integrated, field, key) for field in (BEFORE_FIELD, 'corrected'))
        for name, reference in (('forecast', raw), ('truth', truth), ('forecast_members', ensemble)):
            if not np.array_equal(reference, read(integrated, name, key), equal_nan=True):
                raise ValueError(f'The two NCs have different {name} for {date:%Y-%m-%d}')
        anchor = anchor_field(original, i, old_cells, truth.shape)
        new_anchor = anchor_field(integrated, i, cells, truth.shape)
        valid = land & np.isfinite(raw) & np.isfinite(truth) & np.isfinite(ensemble).all(axis=-1)
        if not all(np.isfinite(field[valid]).all() for field in (anchor, new_anchor, previous, before, final)):
            raise ValueError(f'Missing rainfall on common verification cells for {date:%Y-%m-%d}')
        expected = apply_25mm_postprocessing(anchor, previous, ensemble, land, tile, windows)
        expected_from_new = apply_25mm_postprocessing(new_anchor, before, ensemble, land, tile, windows)
        if not np.array_equal(expected_from_new, final, equal_nan=True):
            raise ValueError(f'Integrated inference differs from its own replay for {date:%Y-%m-%d}')
        if valid.any():
            baseline_delta = np.abs(previous[valid]-before[valid])
            offline_delta = np.abs(expected[valid]-final[valid])
            max_base_difference = max(max_base_difference, float(baseline_delta.max()))
            max_offline_difference = max(max_offline_difference, float(offline_delta.max()))
            before_changed_cells += int(np.count_nonzero(baseline_delta))
            offline_changed_cells += int(np.count_nonzero(offline_delta))
        valid_grid_days += int(valid.sum())
        max_balance_error = max(max_balance_error, max_tile_error(before, final, land, tile, WINDOWS))
        early = (i, slice(0, 14))
        short_lead_changes += int(np.count_nonzero(
            ~np.isclose(read(integrated, BEFORE_FIELD, early), read(integrated, 'corrected', early),
                        rtol=0, atol=0, equal_nan=True)))
        changed_50 += int(np.count_nonzero(valid & ((before >= 50) != (final >= 50))))
        exact_25_added += int(np.count_nonzero(valid & (before < THRESHOLD) & (final == THRESHOLD)))

        forecasts = (raw, previous, before, expected, final)
        for j, field in enumerate((*forecasts, truth)):
            values = field[valid]
            hist[j] += [np.count_nonzero(mask) for mask in (
                (values >= 24) & (values < 24.5), (values >= 24.5) & (values < THRESHOLD),
                values == THRESHOLD, (values > THRESHOLD) & (values < 25.5),
                (values >= 25.5) & (values < 26))]
        for j, field in enumerate(forecasts):
            for w, (start, end) in enumerate(PERIODS):
                section = slice(start-15, end-14)
                use = valid[section]
                for q, threshold in enumerate(THRESHOLDS):
                    forecast_event = field[section] >= threshold
                    observed_event = truth[section] >= threshold
                    events[j, w, q] += ((use & forecast_event & observed_event).sum(),
                                        (use & forecast_event & ~observed_event).sum(),
                                        (use & ~forecast_event & observed_event).sum())
                if w:
                    complete = use.all(axis=0)
                    diff = (field[section, complete].sum(0, dtype=np.float64)
                            - truth[section, complete].sum(0, dtype=np.float64))
                    amounts[j, w-1] += (np.abs(diff).sum(), np.square(diff).sum(), len(diff))
    if not valid_grid_days:
        raise ValueError('No common validation cells')
    daily, weekly = [], []
    for j, source in enumerate(SOURCES):
        for w, (start, end) in enumerate(PERIODS):
            for q, threshold in enumerate(THRESHOLDS):
                h, f, m = events[j, w, q]
                daily.append(dict(source=source, window=label(start, end), threshold_mm_day=threshold,
                                  hits=int(h), false_alarms=int(f), misses=int(m), **scores(h, f, m)))
            if w:
                absolute, squared, count = amounts[j, w-1]
                weekly.append(dict(source=source, window=label(start, end), valid_cells=int(count),
                                   MAE=absolute/count if count else None,
                                   RMSE=np.sqrt(squared/count) if count else None))
    distribution = [dict(source=source, window='D15-46', rain_bin_mm_day=name, grid_days=int(count))
                    for source, counts in zip((*SOURCES, 'observed'), hist)
                    for name, count in zip(BIN_LABELS, counts)]
    metadata = dict(checkpoint_step=step, initializations=len(dates), valid_grid_days=valid_grid_days,
                    postprocessing=POSTPROCESS_VERSION, tile_size=tile, before_vs_original_changed_cells=before_changed_cells,
                    before_vs_original_max_abs_mm_day=max_base_difference,
                    integrated_vs_original_replay_changed_cells=offline_changed_cells,
                    integrated_vs_original_replay_max_abs_mm_day=max_offline_difference,
                    integrated_matches_replay_of_new_inputs=True,
                    max_exported_tile_window_balance_error_mm=max_balance_error,
                    changed_D1_D14_cells=short_lead_changes, changed_50mm_events=changed_50,
                    added_exact_25mm_cells=exact_25_added)
    return daily, weekly, distribution, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original_nc', type=Path)
    parser.add_argument('integrated_nc', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    with nc.Dataset(args.original_nc, 'r') as original, nc.Dataset(args.integrated_nc, 'r') as integrated:
        daily, weekly, distribution, metadata = compare(original, integrated)
    metadata.update(original_nc=str(args.original_nc.resolve()), integrated_nc=str(args.integrated_nc.resolve()))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'daily_scores.csv', daily)
    write_csv(output/'weekly_amount.csv', weekly)
    write_csv(output/'threshold_distribution.csv', distribution)
    (output/'verification_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(f'[Complete] 25 mm inference verification: {output}', flush=True)


if __name__ == '__main__':
    main()
