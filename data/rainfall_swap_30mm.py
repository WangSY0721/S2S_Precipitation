"""Rain-conserving, probability-gated 30 mm exchanges after the 25 mm repair."""
from hashlib import sha256
from struct import Struct

import numpy as np

SWAP_VERSION = 'probability_gated_swap_d15_42_v1'
FIRST_LEAD = 15
LAST_LEAD = 42
THRESHOLD = 30.
NEAR_THRESHOLD = 27.
MAX_TRANSFER = THRESHOLD - NEAR_THRESHOLD
DONOR_TARGET = THRESHOLD - .01
LOW_EVENT = 25.
HIGH_EVENT = 50.
PROBABILITY_FIELD = 'location_daily_event_probability_30mm'
PAIR_DIGEST_FIELD = 'probability_swap_30mm_pair_sha256'
PAIR_STRUCT = Struct('<6id')


def transfer_plan(amount, anchor, valid, donor_fraction, max_gain):
    """Choose a common transfer and maximize the number of eligible swap pairs."""
    floor = np.maximum(LOW_EVENT, (1 - donor_fraction) * anchor)
    ceiling = np.minimum(np.nextafter(HIGH_EVENT, 0.), anchor + max_gain)
    receiver_mask = valid & (amount >= NEAR_THRESHOLD) & (amount < THRESHOLD)
    donor_mask = valid & (amount >= THRESHOLD) & (amount < HIGH_EVENT)
    receiver = np.flatnonzero(receiver_mask)
    donor = np.flatnonzero(donor_mask)
    r_low = np.maximum(THRESHOLD, floor[receiver]) - amount[receiver]
    r_high = np.minimum(MAX_TRANSFER, ceiling[receiver] - amount[receiver])
    d_low = amount[donor] - np.minimum(DONOR_TARGET, ceiling[donor])
    d_high = np.minimum(MAX_TRANSFER, amount[donor] - floor[donor])
    can_receive, can_donate = r_low <= r_high, d_low <= d_high
    receiver, r_low, r_high = receiver[can_receive], r_low[can_receive], r_high[can_receive]
    donor, d_low, d_high = donor[can_donate], d_low[can_donate], d_high[can_donate]
    eligible_counts = (int(receiver_mask.sum()), len(donor))
    if not len(receiver) or not len(donor):
        return donor[:0], receiver[:0], 0, 0., eligible_counts

    # Membership can grow at a lower endpoint and only shrink between endpoints.
    trials = np.unique(np.concatenate((r_low, d_low)))
    receive = (r_low <= trials[:, None]) & (trials[:, None] <= r_high)
    donate = (d_low <= trials[:, None]) & (trials[:, None] <= d_high)
    receiver_counts = receive.sum(axis=1)
    possible = np.minimum(receiver_counts, donate.sum(axis=1))
    # At the same quota, leave room for rankings to choose among more recipients.
    best = int(np.lexsort((trials, -receiver_counts, -possible))[0])
    quota = int(possible[best])
    if not quota:
        return donor[:0], receiver[:0], 0, 0., eligible_counts
    available_donors = donor[donate[best]]
    weakest_first = np.argsort(amount[available_donors], kind='stable')
    return available_donors[weakest_first], receiver[receive[best]], quota, float(trials[best]), eligible_counts


def rank_recipients(receivers, amounts, score, quota):
    order = np.lexsort((receivers, -amounts[receivers], -score[receivers].astype(float)))
    return receivers[order[:quota]]


def swap_digest(pairs):
    digest = sha256()
    for pair in pairs:
        digest.update(PAIR_STRUCT.pack(*pair))
    return digest.hexdigest()


def apply_probability_swaps(rain, anchor, probability, valid, tile_size, donor_fraction, max_gain, windows):
    """Return float32 rainfall and the exact donor, recipient and amount records."""
    if (rain.ndim != 3 or any(field.shape != rain.shape for field in (anchor, probability, valid))
            or not windows or windows[0][0] != FIRST_LEAD - 1
            or len(rain) != windows[-1][1] - windows[0][0]):
        raise ValueError('30 mm swaps require aligned rain, anchor, probability and lead windows')
    if (not np.isfinite(rain[valid]).all() or not np.isfinite(anchor[valid]).all()
            or not np.all((probability[valid] >= 0.) & (probability[valid] <= 1.))):
        raise ValueError('Invalid 30 mm swap inputs on the forecast grid')

    source = np.asarray(rain, dtype=np.float64)
    anchor = np.asarray(anchor, dtype=np.float64)
    result = source.copy()
    pairs = []
    for start, stop in windows:
        if stop > LAST_LEAD:
            continue
        lead_slice = slice(start - FIRST_LEAD + 1, stop - FIRST_LEAD + 1)
        for row in range(0, result.shape[1], tile_size):
            for col in range(0, result.shape[2], tile_size):
                tile = np.s_[lead_slice, row:row + tile_size, col:col + tile_size]
                shape = source[tile].shape
                amounts, old, head, use = (field[tile].ravel() for field in (source, anchor, probability, valid))
                donors, receivers, quota, transfer, _ = transfer_plan(
                    amounts, old, use, donor_fraction, max_gain)
                if not quota:
                    continue
                donors = donors[:quota]
                receivers = rank_recipients(receivers, amounts, head, quota)
                keep = head[receivers] > head[donors]
                donors, receivers = donors[keep], receivers[keep]
                updated = amounts.copy()
                updated[donors] -= transfer
                updated[receivers] += transfer
                result[tile] = updated.reshape(shape)
                for donor, recipient in zip(donors, receivers):
                    d0, y0, x0 = np.unravel_index(donor, shape)
                    d1, y1, x1 = np.unravel_index(recipient, shape)
                    pairs.append((start + d0 + 1, row + y0, col + x0,
                                  start + d1 + 1, row + y1, col + x1, transfer))
    return result.astype(np.float32), pairs
