"""Compare recipient rankings, probability gating and donor selection for 30 mm alert swaps."""
import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.ndimage import maximum_filter

from data.rainfall_swap_30mm import (
    DONOR_TARGET, MAX_TRANSFER, NEAR_THRESHOLD, THRESHOLD, rank_recipients, transfer_plan,
)
from diagnose_daily_event_30mm import (
    BOOTSTRAP_DAYS, BOOTSTRAP_DRAWS, SEED,
    bootstrap_by_year, metrics, paired_layout, with_full_period,
)
from diagnose_rainfall_transitions import LEAD_SLICE, WINDOWS, label, read, write_csv
from verify_25mm_inference import anchor_field
from verify_daily_event_30mm import PERIODS, PROBABILITY_FIELD, THRESHOLDS, YEARS
from verify_rainfall_changes import count_events

PROBABILITY_RANK = 'daily_probability_rank'
PROBABILITY_GATE = 'daily_probability_gate'
LOW_RISK_DONORS = 'daily_probability_low_risk_donors'
METHODS = ('off_amount_rank', 'member_support_rank', PROBABILITY_RANK, 'oracle_recipient')
OPPORTUNITIES = ('near_threshold_recipients', 'donors_with_capacity', 'tiles_with_swaps',
                 'tiles_with_recipient_choice', 'eligible_recipients', 'swaps',
                 'swaps_in_tiles_with_choice', 'transferred_mm')
GATE_OPPORTUNITIES = ('gated_swaps', 'skipped_swaps', 'gated_transferred_mm')
DONOR_OPPORTUNITIES = ('reselected_donors', 'tiles_with_reselected_donors')
SWAP_COLUMNS = (
    'init_date', 'window', 'method', 'donor_lead', 'donor_lat_index', 'donor_lon_index',
    'recipient_lead', 'recipient_lat_index', 'recipient_lon_index', 'transfer_mm',
    'donor_off_mm_day', 'recipient_off_mm_day', 'recipient_ec_tp_mm_day',
    'recipient_member_support', 'recipient_probability', 'donor_observed_event',
    'recipient_observed_event', 'hits_delta',
)


def replay_window(rain, anchor, valid, observed, raw, support, probability, start,
                  tile_size, donor_fraction, max_gain, init_date, methods):
    gate_enabled = PROBABILITY_GATE in methods
    donor_enabled = LOW_RISK_DONORS in methods
    results = np.broadcast_to(rain, (len(methods), *rain.shape)).copy()
    opportunities = np.zeros(len(OPPORTUNITIES))
    gated_swaps = 0
    gated_transfer = 0.
    reselected_donors = reselected_tiles = 0
    swaps = []
    max_error = 0.
    window = label(start, start + rain.shape[0] - 1)
    for y in range(0, rain.shape[1], tile_size):
        for x in range(0, rain.shape[2], tile_size):
            tile = np.s_[:, y:y + tile_size, x:x + tile_size]
            tile_shape = rain[tile].shape
            amounts, old, use, event, tp, nearby, head = [
                field[tile].ravel() for field in (rain, anchor, valid, observed, raw, support, probability)]
            available_donors, receivers, quota, transfer, eligible = transfer_plan(
                amounts, old, use, donor_fraction, max_gain)
            opportunities[:2] += eligible
            if not quota:
                continue
            donors = available_donors[:quota]
            choice = len(receivers) > quota
            opportunities[2:] += (1, int(choice), len(receivers), quota,
                                  quota if choice else 0, transfer * quota)

            plans = {}
            for method, ranking in zip(METHODS, (amounts, nearby, head, event)):
                # Apply forecasting scores first and use the off amount for ties.
                plans[method] = (donors, rank_recipients(receivers, amounts, ranking, quota))
            if gate_enabled:
                ranked_donors, ranked_receivers = plans[PROBABILITY_RANK]
                # Keep the original pairings so that the comparison isolates the gate.
                keep = head[ranked_receivers] > head[ranked_donors]
                accepted = int(keep.sum())
                gated_swaps += accepted
                gated_transfer += transfer * accepted
                plans[PROBABILITY_GATE] = (ranked_donors[keep], ranked_receivers[keep])

            if donor_enabled:
                gated_donors, gated_receivers = plans[PROBABILITY_GATE]
                order = np.lexsort((available_donors, amounts[available_donors], head[available_donors]))
                lowest_risk = available_donors[order[:len(gated_donors)]]
                replace = ~np.isin(gated_donors, lowest_risk)
                replacements = lowest_risk[~np.isin(lowest_risk, gated_donors)]
                # Keep the retained pairs and replace only donors outside the lowest-risk set.
                adjusted_donors = gated_donors.copy()
                adjusted_donors[replace] = replacements
                if np.any(head[adjusted_donors] >= head[gated_receivers]):
                    raise ValueError(f'Donor reselection broke the probability gate on {init_date} {window}')
                reselected_donors += len(replacements)
                reselected_tiles += int(bool(len(replacements)))
                plans[LOW_RISK_DONORS] = (adjusted_donors, gated_receivers)

            for method_index, method in enumerate(methods):
                selected_donors, selected_receivers = plans[method]
                updated = amounts.copy()
                updated[selected_donors] -= transfer
                updated[selected_receivers] += transfer
                if (np.any(updated[selected_donors] >= THRESHOLD)
                        or np.any(updated[selected_receivers] < THRESHOLD)
                        or any(np.count_nonzero(use & (updated >= limit)) !=
                               np.count_nonzero(use & (amounts >= limit)) for limit in THRESHOLDS)):
                    raise ValueError(f'Alert quota changed in {init_date} {window} for {method}')
                changed = np.concatenate((selected_donors, selected_receivers))
                if (np.any(updated[changed] < (1 - donor_fraction) * old[changed] - 1e-9)
                        or np.any(updated[changed] > old[changed] + max_gain + 1e-9)):
                    raise ValueError(f'Anchor-relative bounds violated on {init_date}')
                error = float(abs((updated[changed] - amounts[changed]).sum()))
                if error > 1e-8:
                    raise ValueError(f'Tile rain was not conserved on {init_date}')
                max_error = max(max_error, error)
                results[method_index][tile] = updated.reshape(tile_shape)

                for donor, receiver in zip(selected_donors, selected_receivers):
                    day0, row0, col0 = np.unravel_index(donor, tile_shape)
                    day1, row1, col1 = np.unravel_index(receiver, tile_shape)
                    source_observed = int(event[donor])
                    target_observed = int(event[receiver])
                    row = dict(
                        init_date=init_date, window=window, method=method,
                        donor_lead=start + day0, donor_lat_index=y + row0, donor_lon_index=x + col0,
                        recipient_lead=start + day1, recipient_lat_index=y + row1, recipient_lon_index=x + col1,
                        transfer_mm=transfer, donor_off_mm_day=amounts[donor], recipient_off_mm_day=amounts[receiver],
                        recipient_ec_tp_mm_day=tp[receiver], recipient_member_support=nearby[receiver],
                        recipient_probability=head[receiver], donor_observed_event=source_observed,
                        recipient_observed_event=target_observed, hits_delta=target_observed - source_observed)
                    if gate_enabled:
                        row.update(donor_probability=head[donor],
                                   probability_margin=float(head[receiver]) - float(head[donor]))
                    if donor_enabled:
                        row.update(donor_ec_tp_mm_day=tp[donor], donor_member_support=nearby[donor])
                    swaps.append(row)
    accounting = dict(zip(OPPORTUNITIES, [*(int(n) for n in opportunities[:-1]), float(opportunities[-1])]))
    if gate_enabled:
        accounting.update(gated_swaps=gated_swaps, skipped_swaps=accounting['swaps'] - gated_swaps,
                          gated_transferred_mm=gated_transfer)
    if donor_enabled:
        accounting.update(reselected_donors=reselected_donors, tiles_with_reselected_donors=reselected_tiles)
    return results, accounting, swaps, max_error


def collect(off, on, dates, land, cells, tile_size, donor_fraction, max_gain, methods):
    counts = np.zeros((len(dates), len(WINDOWS), 1 + len(methods), len(THRESHOLDS), 3), dtype=np.int64)
    errors = np.zeros((len(dates), len(WINDOWS), 1 + len(methods), 3))
    opportunities, swaps = [], []
    max_balance_error = 0.
    valid_grid_days = 0
    for i, date in enumerate(dates):
        init_date = date.strftime('%Y%m%d')
        key = (i, LEAD_SLICE)
        raw, truth, members, rain = (read(off, field, key)
                                     for field in ('forecast', 'truth', 'forecast_members', 'corrected'))
        rain = rain.astype(np.float64)
        anchor = anchor_field(off, i, cells, truth.shape).astype(np.float64)
        support = maximum_filter(members[..., 1:] >= THRESHOLD, size=(1, 3, 3, 1),
                                 mode='constant').mean(axis=-1)
        probability = np.full((len(truth), land.size), np.nan, dtype=np.float32)
        probability[:, cells] = read(on, PROBABILITY_FIELD, i)
        probability = probability.reshape(truth.shape)
        valid = land & np.isfinite(raw) & np.isfinite(truth) & np.isfinite(members).all(axis=-1)
        if (not np.isfinite(rain[valid]).all() or not np.isfinite(anchor[valid]).all()
                or not np.all((probability[valid] >= 0.) & (probability[valid] <= 1.))):
            raise ValueError(f'Incomplete rain, anchor or probability on {init_date}')
        valid_grid_days += int(valid.sum())
        observed = truth >= THRESHOLD
        for w, (start, end) in enumerate(WINDOWS):
            ix = slice(start - 15, end - 14)
            fields = [data[ix] for data in (rain, anchor, valid, observed, raw, support, probability)]
            replayed, found, detail, balance = replay_window(
                *fields, start, tile_size, donor_fraction, max_gain, init_date, methods)
            max_balance_error = max(max_balance_error, balance)
            opportunities.append(dict(init_date=init_date, year=str(date.year), window=label(start, end), **found))
            swaps.extend(detail)

            use, window_truth = valid[ix], truth[ix]
            complete = use.all(axis=0)
            for j, forecast in enumerate((rain[ix], *replayed)):
                for q, threshold in enumerate(THRESHOLDS):
                    counts[i, w, j, q] = count_events(forecast >= threshold, window_truth >= threshold, use)
                error = (forecast[:, complete] - window_truth[:, complete]).sum(axis=0, dtype=np.float64)
                errors[i, w, j] = (np.abs(error).sum(), np.square(error).sum(), len(error))
    if not valid_grid_days:
        raise ValueError('No common valid China land grid days in the forecast files')
    return with_full_period(counts), errors, opportunities, swaps, max_balance_error, valid_grid_days


def summarize(dates, counts, errors, opportunities, methods):
    sources = ('off', *methods)
    probability_index = sources.index(PROBABILITY_RANK)
    gate_enabled = PROBABILITY_GATE in methods
    opportunity_columns = OPPORTUNITIES + (GATE_OPPORTUNITIES if gate_enabled else ())
    comparisons = (('off', 0), ('forced_probability', probability_index)) if gate_enabled else ()
    if LOW_RISK_DONORS in methods:
        comparisons += (('probability_gate', sources.index(PROBABILITY_GATE)),)
        opportunity_columns += DONOR_OPPORTUNITIES
    groups = {year: np.array(sorted((i for i, date in enumerate(dates) if str(date.year) == year),
                                    key=dates.__getitem__)) for year in YEARS[1:]}
    draws, lengths = bootstrap_by_year(dates, groups)
    groups[YEARS[0]] = np.concatenate([groups[year] for year in YEARS[1:]])
    draws[YEARS[0]] = np.concatenate([draws[year] for year in YEARS[1:]], axis=1)
    daily, weekly, totals = [], [], []
    for year in YEARS:
        selected = groups[year]
        total = counts[selected].sum(axis=0)
        hit_draws = counts[..., 0][draws[year]].sum(axis=1)
        amount = errors[selected].sum(axis=0)
        for w, period in enumerate(PERIODS):
            window = label(*period)
            scope = dict(year=year, window=window)
            relevant = [row for row in opportunities if (year == YEARS[0] or row['year'] == year)
                        and (w == 0 or row['window'] == window)]
            totals.append(dict(**scope, **{key: sum(row[key] for row in relevant) for key in opportunity_columns}))
            for j, source in enumerate(sources):
                for q, threshold in enumerate(THRESHOLDS):
                    forecast = metrics(total[w, j, q])
                    reference = metrics(total[w, 0, q])
                    hit_vs_amount = forecast['hits'] - int(total[w, 1, q, 0])
                    low = high = None
                    if threshold == THRESHOLD and j:
                        paired = hit_draws[:, w, j, q] - hit_draws[:, w, 1, q]
                        low, high = np.percentile(paired, (2.5, 97.5)).tolist()
                    row = dict(
                        **scope, source=source, threshold_mm_day=threshold, **forecast,
                        hits_delta_vs_off=forecast['hits'] - reference['hits'],
                        false_alarms_delta_vs_off=forecast['false_alarms'] - reference['false_alarms'],
                        TS_delta_vs_off=forecast['TS'] - reference['TS'],
                        hits_delta_vs_off_amount_rank=hit_vs_amount,
                        hits_vs_off_amount_rank_p025=low, hits_vs_off_amount_rank_p975=high)
                    for name, base in comparisons:
                        if name != 'off':
                            comparison = metrics(total[w, base, q])
                            row[f'hits_delta_vs_{name}'] = forecast['hits'] - comparison['hits']
                            row[f'TS_delta_vs_{name}'] = forecast['TS'] - comparison['TS']
                        low = high = None
                        if threshold == THRESHOLD:
                            difference = hit_draws[:, w, j, q] - hit_draws[:, w, base, q]
                            low, high = np.percentile(difference, (2.5, 97.5)).tolist()
                        row.update({f'hits_vs_{name}_p025': low, f'hits_vs_{name}_p975': high})
                    daily.append(row)
                if w:
                    absolute, squared, n = amount[w - 1, j]
                    rmse = float(np.sqrt(squared / n)) if n else None
                    ref_rmse = float(np.sqrt(amount[w - 1, 0, 1] / n)) if n else None
                    row = dict(**scope, source=source, valid_cells=int(n),
                               MAE=absolute / n if n else None, RMSE=rmse,
                               RMSE_delta_vs_off=rmse - ref_rmse if n else None)
                    for name, base in comparisons:
                        if name != 'off':
                            comparison_rmse = float(np.sqrt(amount[w - 1, base, 1] / n)) if n else None
                            row[f'RMSE_delta_vs_{name}'] = rmse - comparison_rmse if n else None
                    weekly.append(row)
    return daily, weekly, totals, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path(__file__).resolve().parent / 'results' / '1')
    parser.add_argument('--probability-gate', action='store_true',
                        help='Also replay only probability-ranked pairs with a positive recipient-minus-donor margin')
    parser.add_argument('--low-risk-donors', action='store_true',
                        help='Include the probability gate and reselect donors for its accepted recipients')
    args = parser.parse_args()
    gate_enabled = args.probability_gate or args.low_risk_donors
    methods = (*METHODS, PROBABILITY_GATE) if gate_enabled else METHODS
    if args.low_risk_donors:
        methods += (LOW_RISK_DONORS,)
    pair = args.run_dir / 'predictions' / 'daily_event_30mm'
    off_path, on_path = (pair / arm / 'global_corrected.nc' for arm in ('off', 'on'))
    with nc.Dataset(off_path) as off, nc.Dataset(on_path) as on:
        dates, land, cells = paired_layout(off, on)
        tile_size = int(off.redistribution_tile_grid_cells)
        donor_fraction = float(off.redistribution_donor_fraction)
        max_gain = float(off.redistribution_max_gain_mm_day)
        if tile_size < 1 or not 0 < donor_fraction < 1 or not 0 < max_gain < np.inf:
            raise ValueError('Invalid redistribution constraints in the off prediction')
        counts, errors, opportunities, swaps, balance, n_valid = collect(
            off, on, dates, land, cells, tile_size, donor_fraction, max_gain, methods)
        metadata = dict(checkpoint_step=int(off.checkpoint_step), base_sha256=off.daily_event_30mm_base_sha256,
                        head_sha256=off.daily_event_30mm_checkpoint_sha256, off_nc=str(off_path), on_nc=str(on_path))

    daily, weekly, totals, block_lengths = summarize(dates, counts, errors, opportunities, methods)
    metadata.update(
        scope='Offline exchange applied to the saved off rainfall after 25 mm postprocessing',
        valid_grid_days=n_valid, initializations_by_year={year: sum(str(d.year) == year for d in dates)
                                                          for year in YEARS[1:]},
        tile_size=tile_size, windows=[label(*period) for period in WINDOWS],
        eligible_receiver_mm_day=[NEAR_THRESHOLD, THRESHOLD],
        eligible_receiver_interval='Lower bound included, upper bound excluded',
        max_transfer_mm=MAX_TRANSFER, donor_final_ceiling_mm_day=DONOR_TARGET,
        anchor_max_loss_fraction=donor_fraction, anchor_max_gain_mm_day=max_gain,
        max_tile_window_balance_error_mm=balance,
        budget=('Within each tile window, maximize swaps, then eligible recipients, then minimize the shared transfer'),
        donor_rule='Use the weakest off alerts among donors eligible at the chosen transfer',
        recipient_ties='Use higher off rainfall, then ascending lead/latitude-index/longitude-index',
        oracle_rule='Select observed events among the same eligible recipients with the same donors and quota',
        bootstrap=dict(target_calendar_days=BOOTSTRAP_DAYS, initializations_per_block=block_lengths,
                       replicates=BOOTSTRAP_DRAWS, seed=SEED),
    )
    output_name = 'daily_event_30mm_swap_replay'
    swap_columns = SWAP_COLUMNS
    if gate_enabled:
        output_name = 'daily_event_30mm_swap_gate_replay'
        swap_columns += ('donor_probability', 'probability_margin')
        metadata['probability_gate'] = dict(
            reference=PROBABILITY_RANK, source=PROBABILITY_GATE, minimum_exclusive_margin=0.,
            rule=('Reuse probability-ranked pairs and amounts. Apply a pair only when its recipient '
                  'probability exceeds its donor probability.'))
    if args.low_risk_donors:
        output_name = 'daily_event_30mm_swap_donor_replay'
        swap_columns += ('donor_ec_tp_mm_day', 'donor_member_support')
        metadata['low_risk_donors'] = dict(
            reference=PROBABILITY_GATE, source=LOW_RISK_DONORS,
            budget='Keep the gated recipient set, swap count and transferred amount in every tile and window.',
            rule=('Select the lowest-probability donors eligible at that transfer. Break ties by lower off rainfall '
                  'and then grid index. Keep existing pairs for retained donors and enforce the positive margin.'))
    output = args.run_dir / output_name
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'opportunity_summary.csv', totals)
    write_csv(output / 'opportunities_by_initialization.csv', opportunities)
    write_csv(output / 'replay_scores.csv', daily)
    write_csv(output / 'weekly_amount.csv', weekly)
    write_csv(output / 'swaps.csv', swaps, swap_columns)
    (output / 'replay_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'[Daily 30 mm swap replay] {output}')


if __name__ == '__main__':
    main()
