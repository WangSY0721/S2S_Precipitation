"""Trace D15–46 daily threshold crossings in existing development predictions."""
import argparse
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.ndimage import uniform_filter

from data.china_mask import china_mask
from data_split_policy import (
    HOLDOUT_END, HOLDOUT_SPLIT, HOLDOUT_START, VALIDATION_END, VALIDATION_START, require_development_split,
)
from verify_rainfall_changes import WINDOWS, label, read, scores

ROOT = Path(__file__).resolve().parent
THRESHOLDS = (25, 50)
LEADS = np.arange(15, 47)
LEAD_SLICE = slice(14, 46)
REGIONS = ('China', 'west of 105E', 'east of 105E')
# The three bits encode observed, before and after exceedance, in that order.
STATES = ('retained_correct_negative', 'added_false_alarm', 'removed_false_alarm',
          'retained_false_alarm', 'retained_miss', 'gained_hit', 'lost_hit', 'retained_hit')
CHANGED = (1, 2, 5, 6)
CASE_COLUMNS = ('threshold_mm_day', 'transition', 'init_date', 'valid_date', 'lead_day',
                'lat', 'lon', 'region', 'truth_mm_day', 'before_mm_day', 'after_mm_day',
                'change_mm_day', 'before_minus_threshold_mm_day', 'ec_tp_mm_day',
                'member_count_at_threshold', 'member_fraction_3x3')


def input_layout(ds, *, evaluation_split='validation'):
    label_in_file = getattr(ds, 'evaluation_split', '')
    if evaluation_split == HOLDOUT_SPLIT:
        if label_in_file != HOLDOUT_SPLIT:
            raise ValueError('Expected independent 2022–2023 prediction NetCDF')
        first_date, last_date = HOLDOUT_START, HOLDOUT_END
    else:
        require_development_split(evaluation_split)
        require_development_split(label_in_file)
        first_date, last_date = VALIDATION_START, VALIDATION_END
    missing = set(('time', 'lead_time', 'lat', 'lon', 'land_mask', 'forecast', 'truth',
                   'corrected', 'forecast_members', 'location_anchor', 'location_lead',
                   'location_flat_cell')) - ds.variables.keys()
    if missing:
        raise ValueError(f'Missing fields in the existing NC: {", ".join(sorted(missing))}')
    if 'redistribution_tile_grid_cells' not in ds.ncattrs():
        raise ValueError('Expected an inference NetCDF from the constrained redistribution run')
    dates = tuple(datetime.strptime(value.decode() if isinstance(value, bytes) else str(value), '%Y%m%d')
                  for value in ds['time'][:])
    if (not dates or len(set(dates)) != len(dates) or any(
            date.strftime('%Y%m%d') < first_date
            or (date + timedelta(days=45)).strftime('%Y%m%d') > last_date for date in dates)):
        raise ValueError(f'Initialization and verification dates must lie within {first_date}–{last_date}')
    if not (np.array_equal(ds['lead_time'][:], np.arange(1, 47))
            and np.array_equal(ds['location_lead'][:], LEADS)):
        raise ValueError('Expected D1–46 forecasts and a D15–46 redistribution anchor')
    lats, lons = np.asarray(ds['lat'][:]), np.asarray(ds['lon'][:])
    land = (read(ds, 'land_mask') > .5) & china_mask(lats, lons)
    shape = (len(dates), 46, len(lats), len(lons))
    for field in ('truth', 'forecast', 'corrected'):
        if ds[field].shape != shape:
            raise ValueError(f'{field} grid, dates or leads do not match the NetCDF coordinates')
    members = ds['forecast_members']
    names = str(getattr(members, 'tp_variable_names', '')).split(',')
    if members.shape != (*shape, 11) or names != ['tp', *[f'tp_{i}' for i in range(2, 12)]]:
        raise ValueError('Expected aligned EC fields tp and tp_2 through tp_11')
    cells = np.asarray(ds['location_flat_cell'][:], dtype=int)
    if (not land.any() or cells.ndim != 1 or np.any((cells < 0) | (cells >= land.size))
            or len(np.unique(cells)) != cells.size
            or not np.all(np.isin(np.flatnonzero(land), cells))
            or ds['location_anchor'].shape != (len(dates), len(LEADS), cells.size)):
        raise ValueError('The compact redistribution anchor does not match the verification grid')
    return dates, lats, lons, land, cells


def collect(ds, layout):
    dates, lats, lons, land, cells = layout
    west = lons[None, :] < 105
    regions = (land, land & west, land & ~west)
    lead_offsets = 8 * np.arange(len(LEADS))[:, None, None]
    counts = np.zeros((len(THRESHOLDS), len(REGIONS), len(LEADS), len(STATES)), dtype=np.int64)
    cases = []
    for i, date in enumerate(dates):
        key = (i, LEAD_SLICE)
        truth, raw, after = (read(ds, field, key) for field in ('truth', 'forecast', 'corrected'))
        ensemble = read(ds, 'forecast_members', key)
        before = np.full((len(LEADS), land.size), np.nan, dtype=np.float32)
        before[:, cells] = read(ds, 'location_anchor', i)
        before = before.reshape(truth.shape)
        valid = land & np.isfinite(truth) & np.isfinite(raw) & np.isfinite(ensemble).all(axis=-1)
        if not (np.isfinite(before[valid]).all() and np.isfinite(after[valid]).all()):
            raise ValueError(f'Missing before/after rain on common verification cells for {date:%Y-%m-%d}')
        neighbor_weight = uniform_filter(valid.astype(np.float64), size=(1, 3, 3), mode='constant')
        valid_dates = [(date + timedelta(days=int(lead)-1)).date().isoformat() for lead in LEADS]
        for q, threshold in enumerate(THRESHOLDS):
            state = (4*(truth >= threshold) + 2*(before >= threshold) + (after >= threshold))
            for j, region in enumerate(regions):
                use = valid & region
                counts[q, j] += np.bincount((lead_offsets+state)[use],
                                           minlength=len(LEADS)*8).reshape(-1, 8)
            member_count = (ensemble >= threshold).sum(axis=-1)
            neighbor_hits = uniform_filter((member_count*valid).astype(np.float64),
                                           size=(1, 3, 3), mode='constant')
            for transition in CHANGED:
                day, y, x = np.nonzero(valid & (state == transition))
                index = (day, y, x)
                # Every selected grid cell contributes to its own neighborhood.
                local_support = np.clip(neighbor_hits[index] / (11*neighbor_weight[index]), 0, 1)
                for d, row, col, support in zip(day, y, x, local_support):
                    point = (d, row, col)
                    cases.append(dict(zip(CASE_COLUMNS, (
                        threshold, STATES[transition], date.date().isoformat(), valid_dates[d],
                        int(LEADS[d]), lats[row], lons[col], REGIONS[1 if lons[col] < 105 else 2],
                        truth[point], before[point], after[point], after[point]-before[point],
                        float(before[point])-threshold, raw[point], int(member_count[point]), support,
                    ))))
    if not counts.any():
        raise ValueError('No common finite verification cells')
    return counts, cases


def transition_summary(counts):
    for q, threshold in enumerate(THRESHOLDS):
        for j, region in enumerate(REGIONS):
            for first, last in ((15, 46), *WINDOWS, *((d, d) for d in LEADS)):
                totals = counts[q, j, first-15:last-14].sum(0).tolist()
                _, added, removed, false_both, missed_both, gained, lost, hit_both = totals
                before = (hit_both+lost, false_both+removed, missed_both+gained)
                after = (hit_both+gained, false_both+added, missed_both+lost)
                yield dict(threshold_mm_day=threshold, region=region, window=label(first, last),
                           valid_grid_days=sum(totals), **dict(zip(STATES, totals)),
                           net_hits=gained-lost, net_false_alarms=added-removed,
                           **{f'{key}_before': value for key, value in scores(*before).items()},
                           **{f'{key}_after': value for key, value in scores(*after).items()})


def transition_profiles(cases):
    for threshold in THRESHOLDS:
        threshold_cases = [r for r in cases if r['threshold_mm_day'] == threshold]
        for first, last in ((15, 46), *WINDOWS):
            window_cases = [r for r in threshold_cases if first <= r['lead_day'] <= last]
            for region in REGIONS:
                for code in CHANGED:
                    selected = [r for r in window_cases if r['transition'] == STATES[code]
                                and (region == 'China' or r['region'] == region)]
                    row = dict(threshold_mm_day=threshold, region=region, window=label(first, last),
                               transition=STATES[code], grid_days=len(selected))
                    for field in ('truth_mm_day', 'before_minus_threshold_mm_day', 'change_mm_day',
                                  'member_count_at_threshold', 'member_fraction_3x3'):
                        values = [r[field] for r in selected]
                        quantiles = np.quantile(values, (.25, .50, .75)) if values else (None,)*3
                        row.update({f'{field}_{k}': v for k, v in zip(('p25', 'median', 'p75'), quantiles)})
                    row['share_before_within_5mm_of_threshold'] = (np.mean([
                        abs(r['before_minus_threshold_mm_day']) <= 5 for r in selected]) if selected else None)
                    row['share_at_least_one_member'] = (np.mean([
                        r['member_count_at_threshold'] > 0 for r in selected]) if selected else None)
                    yield row


def write_csv(path, rows, columns=None):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT/'results/1')
    args = parser.parse_args()
    nc_path = args.run_dir/'predictions/global_corrected.nc'
    output = args.run_dir/'threshold_transition_diagnostics'
    with nc.Dataset(nc_path, 'r') as ds:
        layout = input_layout(ds)
        counts, cases = collect(ds, layout)
        dates = layout[0]
        metadata = dict(source_nc=str(nc_path.resolve()), validation='2020-2021',
                        checkpoint_step=int(getattr(ds, 'checkpoint_step', -1)),
                        checkpoint_status=str(getattr(ds, 'selection_status', 'unknown')),
                        initializations=[d.date().isoformat() for d in dates], thresholds_mm_day=THRESHOLDS,
                        forecast_lead_days=[15, 46], date_convention='D1 is the initialization date',
                        domain='Common finite China land cells, matching rainfall_verification',
                        before='location_anchor (legacy amount)', after='corrected (redistributed amount)',
                        neighborhood='Mean EC 11-field exceedance fraction over valid China land cells in a 3x3 window, including its center. EC tp is included in the 11 fields.',
                        near_threshold='Before amount within 5 mm/day on either side of the threshold',
                        only_changed_cells_in_cases=True, changed_grid_days=len(cases))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'transition_summary.csv', list(transition_summary(counts)))
    write_csv(output/'transition_profiles.csv', list(transition_profiles(cases)))
    write_csv(output/'transition_cases.csv', cases, CASE_COLUMNS)
    (output/'diagnostic_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(f'[Complete] threshold transition diagnostics: {output}')


if __name__ == '__main__':
    main()
