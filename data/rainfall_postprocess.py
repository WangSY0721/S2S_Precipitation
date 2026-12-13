"""Physical rainfall redistribution for 25 mm/day inference and replay."""
import numpy as np
from scipy.ndimage import uniform_filter

THRESHOLD = 25.0
POSTPROCESS_VERSION = '25mm_neighborhood_matched_budget_v1'
MIN_SUPPORT = .10
MAX_TOP_UP = 5.0
DONOR_FRACTION = .25
MAX_ALERTS_PER_TILE = 3


def neighborhood_support(ensemble, valid):
    count = (ensemble >= 25).sum(axis=-1)
    weight = uniform_filter(valid.astype(np.float64), size=(1, 3, 3), mode='constant')
    exceedances = uniform_filter((count*valid).astype(np.float64), size=(1, 3, 3), mode='constant')
    return np.clip(exceedances / (11*np.maximum(weight, 1e-12)), 0, 1)


def protect_window(anchor, current, support, valid, tile_size, support_min, fraction):
    """Restore only complete threshold crossings, funded by existing increments."""
    result = current.copy()
    eligible_total = restored_total = donor_total = 0
    moved_total = max_balance_error = 0.0
    for y in range(0, current.shape[1], tile_size):
        for x in range(0, current.shape[2], tile_size):
            tile = np.s_[:, y:y+tile_size, x:x+tile_size]
            old, now, local, mask = (v[tile].ravel() for v in (anchor, current, support, valid))
            eligible = np.flatnonzero(mask & (old >= 25) & (now < 25)
                                      & (local + 1e-12 >= support_min))
            eligible_total += len(eligible)
            if not len(eligible):
                continue
            # Ignore amounts below the existing exceedance threshold when assessing donor capacity.
            floor = np.where(now >= 50, 50., np.where(now >= 25, 25., 0.))
            capacity = np.where(mask, np.maximum(now-np.maximum(old, floor), 0), 0)
            available = capacity.sum()
            if available <= 0:
                continue
            cost = 25-now[eligible]
            rank = np.lexsort((eligible, cost, -local[eligible]))
            remaining = fraction*available
            recipients = []
            for k in rank:
                if cost[k] <= remaining:
                    recipients.append(eligible[k])
                    remaining -= cost[k]
            if not recipients:
                continue
            moved = float(np.sum(25-now[recipients]))
            adjusted = now - capacity*(moved/available)
            adjusted[recipients] = 25
            error = float(abs((adjusted[mask]-now[mask]).sum()))
            if error > 1e-8 or np.any(adjusted[mask] < 0):
                raise ValueError('Replay violated tile conservation or nonnegative rainfall')
            result[tile] = adjusted.reshape(result[tile].shape)
            max_balance_error = max(max_balance_error, error)
            restored_total += len(recipients)
            donor_total += int(np.count_nonzero(capacity))
            moved_total += moved
    return result, (eligible_total, restored_total, donor_total, moved_total, max_balance_error)


def member_strength(ensemble):
    """Relative intensity of the third-largest EC field at each grid cell."""
    return np.clip(np.partition(ensemble, -3, axis=-1)[..., -3]/THRESHOLD, 0, 2)


def matched_alerts(anchor, protected, support, strength, valid, tile_size, *, include_intensity=True):
    """Fund the same number of new events for both rankings in each tile."""
    output_count = 2 if include_intensity else 1
    fields = [protected.copy() for _ in range(output_count)]
    candidate_count = alert_count = 0
    moved = np.zeros(output_count)
    max_balance_error = 0.0
    for y in range(0, protected.shape[1], tile_size):
        for x in range(0, protected.shape[2], tile_size):
            tile = np.s_[:, y:y+tile_size, x:x+tile_size]
            old, current, near, upper, mask = (
                array[tile].ravel() for array in (anchor, protected, support, strength, valid))
            candidate_mask = (mask & (old < THRESHOLD) & (current < THRESHOLD)
                              & (current >= THRESHOLD-MAX_TOP_UP)
                              & (near+1e-12 >= MIN_SUPPORT))
            candidates = np.flatnonzero(candidate_mask)
            candidate_count += candidates.size
            if not candidates.size:
                continue
            # Withdraw only previous additions, up to the original amount and
            # any already-crossed event threshold.
            floor = np.where(current >= 50, 50.0, np.where(current >= THRESHOLD, THRESHOLD, 0.0))
            capacity = np.where(mask & ~candidate_mask,
                                np.maximum(current-np.maximum(old, floor), 0), 0)
            available = capacity.sum()
            if available <= 0:
                continue
            budget = DONOR_FRACTION*available
            cost = THRESHOLD-current[candidates]
            scores_by_method = (near[candidates], near[candidates]*upper[candidates])
            orders = [np.lexsort((candidates, cost, -score))[:MAX_ALERTS_PER_TILE]
                      for score in scores_by_method]
            count = min(int(np.count_nonzero(np.cumsum(cost[order]) <= budget)) for order in orders)
            if not count:
                continue
            alert_count += count
            for method, order in enumerate(orders[:output_count]):
                picked = order[:count]
                amount = float(cost[picked].sum())
                updated = current - capacity*(amount/available)
                updated[candidates[picked]] = THRESHOLD
                error = float(abs((updated[mask]-current[mask]).sum()))
                reversed_crossing = np.any(mask & (current >= THRESHOLD) & (updated < THRESHOLD))
                changed_50 = np.any(mask & ((current >= 50) != (updated >= 50)))
                if error > 1e-8 or reversed_crossing or changed_50 or np.any(updated[mask] < 0):
                    raise ValueError('Replay violated tile conservation or an existing exceedance')
                fields[method][tile] = updated.reshape(fields[method][tile].shape)
                moved[method] += amount
                max_balance_error = max(max_balance_error, error)
    return fields, candidate_count, alert_count, moved, max_balance_error


def apply_25mm_postprocessing(anchor, current, ensemble, land, tile_size, windows):
    """Apply the validated neighborhood rule to the late leads of one forecast."""
    anchor = np.asarray(anchor, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    first_lead, last_lead = windows[0][0], windows[-1][1]
    if (tile_size < 1 or anchor.shape != current.shape
            or land.shape != current.shape[-2:] or len(current) != last_lead-first_lead
            or ensemble.shape != (*current.shape, 11)):
        raise ValueError('25 mm postprocessing requires aligned late-lead fields and EC members')
    valid = land & np.isfinite(anchor) & np.isfinite(current) & np.isfinite(ensemble).all(axis=-1)
    support = neighborhood_support(ensemble, valid)
    strength = member_strength(ensemble)
    result = current.copy()
    for start, stop in windows:
        section = slice(start-first_lead, stop-first_lead)
        protected, _ = protect_window(anchor[section], current[section], support[section],
                                      valid[section], tile_size, MIN_SUPPORT, DONOR_FRACTION)
        fields, *_ = matched_alerts(anchor[section], protected, support[section], strength[section],
                                    valid[section], tile_size, include_intensity=False)
        # The intensity ranking participates in the matched alert count only.
        result[section] = fields[0]
    return result.astype(np.float32)
