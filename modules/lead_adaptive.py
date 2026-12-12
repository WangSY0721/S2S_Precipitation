"""Unified week-3--6 precipitation targets.

The scientific target starts at day 15.  All windows use the same accumulated
amount and ordered exceedance-probability definition; days 1--14 are only an
auxiliary representation-learning target.  Indices are zero based and stops
are exclusive throughout the codebase.
"""
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F


SUBSEASONAL_START = 14
RISK_WINDOWS = ((14, 21), (21, 28), (28, 35), (35, 42), (42, 46))
RISK_WINDOW_LABELS = ("D15-21", "D22-28", "D29-35", "D36-42", "D43-46")
RISK_QUANTILES = (0.67, 0.80, 0.85, 0.90, 0.95)
CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES = tuple(1.0-q for q in RISK_QUANTILES)
# The incomplete D43--46 tail is retained separately with lower loss weight.
RISK_WINDOW_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 0.25)
RISK_SEASON_BINS = 53
RISK_CATEGORY_COUNT = len(RISK_QUANTILES) + 1
CLIMATOLOGICAL_CATEGORY_PROBABILITIES = tuple(
    upper - lower for lower, upper in zip(
        (0.0,) + RISK_QUANTILES, RISK_QUANTILES + (1.0,)))


def category_labels(amount, thresholds):
    """Return ordered mutually exclusive categories for all risk thresholds."""
    if thresholds.shape[-3] != len(RISK_QUANTILES):
        raise ValueError(f'Category thresholds must contain {len(RISK_QUANTILES)} levels')
    return (amount.unsqueeze(-3) >= thresholds).sum(-3).long()


def category_probabilities_to_exceedance(probabilities):
    """Convert category probabilities to ordered threshold exceedances."""
    if probabilities.shape[-3] != RISK_CATEGORY_COUNT:
        raise ValueError(f'Expected {RISK_CATEGORY_COUNT} category probabilities')
    return torch.stack(tuple(probabilities[..., index:, :, :].sum(-3)
                             for index in range(1, RISK_CATEGORY_COUNT)), dim=-3)


def exceedance_to_category_probabilities(probabilities):
    """Convert ordered exceedances at all configured quantiles to categories."""
    if probabilities.shape[-3] != len(RISK_QUANTILES):
        raise ValueError(f'Expected {len(RISK_QUANTILES)} exceedance probabilities')
    return torch.cat((
        1 - probabilities[..., :1, :, :],
        probabilities[..., :-1, :, :] - probabilities[..., 1:, :, :],
        probabilities[..., -1:, :, :]), dim=-3)


def ensemble_category_probabilities(member_amounts, thresholds, prior_strength=2.0):
    """Dirichlet-smoothed ordered-category prior from ensemble members."""
    if member_amounts.ndim != 4 or thresholds.ndim != 4:
        raise ValueError('Members and thresholds must be (batch,member/q,height,width)')
    labels = (member_amounts.unsqueeze(2) >= thresholds.unsqueeze(1)).sum(2)
    counts = torch.stack([(labels == index).sum(1)
                          for index in range(RISK_CATEGORY_COUNT)], dim=-3).float()
    climate = counts.new_tensor(CLIMATOLOGICAL_CATEGORY_PROBABILITIES)
    climate = climate.view(*([1] * (counts.ndim - 3)), RISK_CATEGORY_COUNT, 1, 1)
    return ((counts + prior_strength * climate)
            / (member_amounts.shape[1] + prior_strength)).clamp_min(1e-6)


def seasonal_bin(date_string, bins=12):
    """Map a valid date to equal-width annual-phase bins (leap-year safe)."""
    date = datetime.strptime(str(date_string), "%Y%m%d")
    days = (datetime(date.year + 1, 1, 1) - datetime(date.year, 1, 1)).days
    phase = (date - datetime(date.year, 1, 1)).days / days
    return min(int(phase * bins), bins - 1)


def window_accumulations(values):
    """Return D15--28, D29--42 and D43--46 accumulated precipitation."""
    return torch.stack([values[start:stop].float().sum(0)
                        for start, stop in RISK_WINDOWS])


def spatially_pooled_quantiles(values, quantiles, land_mask, radius=1):
    """Pool nearby training fields for each centre pixel, without changing the target grid.

    Only valid land neighbours contribute. Outside the land mask, retain the
    centre-pixel estimate so the threshold tensor stays finite on the full grid.
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError('Threshold samples must be (initialization,height,width)')
    if radius not in (0, 1):
        raise ValueError('Threshold spatial radius must be 0 or 1')
    land_mask = np.asarray(land_mask, dtype=bool)
    if land_mask.shape != values.shape[1:]:
        raise ValueError('Threshold land mask must match the truth grid')
    result = np.quantile(values, quantiles, axis=0).astype(np.float32)
    if radius == 0 or not land_mask.any():
        return result
    height, width = land_mask.shape
    padded_values = np.pad(values, ((0, 0), (radius, radius), (radius, radius)),
                           constant_values=np.nan)
    padded_mask = np.pad(land_mask, radius, constant_values=False)
    neighbours = []
    for row in range(2*radius+1):
        for col in range(2*radius+1):
            neighbour_valid = padded_mask[row:row+height, col:col+width]
            neighbours.append(np.where(
                neighbour_valid[None],
                padded_values[:, row:row+height, col:col+width], np.nan))
    pooled = np.stack(neighbours).reshape(-1, height, width)
    result[:, land_mask] = np.nanquantile(
        pooled[:, land_mask], quantiles, axis=0).astype(np.float32)
    return result


def fit_training_risk_thresholds(dataset, max_samples=240, spatial_radius=1):
    """Fit grid/season/window risk thresholds from training truth only.

    Calling the precipitation base ``__getitem__`` deliberately skips the
    expensive 29-channel auxiliary reader. Evenly spaced initializations avoid
    over-representing the beginning of the training record.
    """
    from data.datasets.precipitation import PrecipitationDataset

    if max_samples <= 0:
        max_samples = len(dataset)
    if max_samples < 24:
        raise ValueError("At least 24 training samples are required for seasonal risks")
    if spatial_radius not in (0, 1):
        raise ValueError('Threshold spatial radius must be 0 or 1')
    count = min(int(max_samples), len(dataset))
    indices = np.linspace(0, len(dataset) - 1, count, dtype=int)
    grouped = [[[] for _ in RISK_WINDOWS] for _ in range(RISK_SEASON_BINS)]
    global_grouped = [[] for _ in RISK_WINDOWS]
    first_year, last_year = 9999, 0
    for number, index in enumerate(indices, 1):
        item = PrecipitationDataset.__getitem__(dataset, int(index))
        truth = item["raw_truth"].numpy()[:, 0].astype(np.float32)
        dates = item["target_dates"]
        if len(dates) < RISK_WINDOWS[-1][1] or any(
                not 5 <= int(day[4:6]) <= 9
                for day in dates[SUBSEASONAL_START:RISK_WINDOWS[-1][1]]):
            raise ValueError('Risk threshold training target leaves May-September')
        if dates[-1] > dataset.train_end_date:
            raise ValueError('Risk threshold training sample exceeds train end date')
        first_year = min(first_year, int(item['init_date'][:4]))
        last_year = max(last_year, int(item['init_date'][:4]))
        for window_index, (start, stop) in enumerate(RISK_WINDOWS):
            field = truth[start:stop].sum(axis=0)
            centre = dates[(start + stop - 1) // 2]
            grouped[seasonal_bin(centre, RISK_SEASON_BINS)][window_index].append(field)
            global_grouped[window_index].append(field)
        if number % 40 == 0 or number == count:
            print(f"[Lead-adaptive thresholds] {number}/{count} training initializations", flush=True)
    print(f'[Lead-adaptive thresholds] initialization years={first_year}-{last_year}; '
          f'target months=May-September; spatial radius={spatial_radius}', flush=True)

    height, width = global_grouped[0][0].shape
    land_mask = getattr(dataset, 'land_mask', None)
    if land_mask is None:
        land_mask = np.ones((height, width), dtype=bool)
    else:
        land_mask = np.asarray(land_mask, dtype=bool)
    if land_mask.shape != (height, width):
        raise ValueError('Training land mask does not match threshold grid')
    thresholds = np.empty((RISK_SEASON_BINS, len(RISK_WINDOWS), len(RISK_QUANTILES), height, width),
                          dtype=np.float32)
    for season in range(RISK_SEASON_BINS):
        for window_index in range(len(RISK_WINDOWS)):
            values = [field for offset in (-1, 0, 1)
                      for field in grouped[(season + offset) % RISK_SEASON_BINS][window_index]]
            # Sparse seasonal bins fall back to all training seasons, never to
            # validation/test data.
            if len(values) < 8:
                values = global_grouped[window_index]
            thresholds[season, window_index] = spatially_pooled_quantiles(
                np.stack(values), RISK_QUANTILES, land_mask,
                radius=spatial_radius)
    if not np.isfinite(thresholds).all() or np.any(thresholds < 0):
        raise ValueError("Invalid training-only precipitation risk thresholds")
    return thresholds


def phase_bins_from_context(context, windows=RISK_WINDOWS, bin_count=RISK_SEASON_BINS):
    """Recover annual-phase bins from known sin/cos calendar context."""
    bins = []
    for start, stop in windows:
        centre = (start + stop - 1) // 2
        sin_phase = context[centre, :, 0, 0, 0].float()
        cos_phase = context[centre, :, 1, 0, 0].float()
        phase = torch.remainder(torch.atan2(sin_phase, cos_phase), 2 * torch.pi)
        bins.append(torch.floor(phase / (2 * torch.pi) * bin_count).long().clamp(0, bin_count-1))
    return torch.stack(bins, dim=1)  # (batch, window)


def select_thresholds(thresholds, context):
    """Select (window,batch,quantile,H,W) thresholds for this initialization."""
    phase_bins = phase_bins_from_context(context)
    selected = []
    for window_index in range(len(RISK_WINDOWS)):
        selected.append(thresholds[phase_bins[:, window_index], window_index])
    return torch.stack(selected).permute(0, 1, 2, 3, 4)  # (window,batch,q,H,W)


def masked_mean(loss, land_mask):
    if land_mask is None:
        return loss.mean()
    mask = land_mask.float()
    if mask.ndim == 2:
        mask = mask.reshape(*([1] * (loss.ndim - 2)), *mask.shape)
    elif mask.ndim == 3:
        # Dataset masks use (batch,H,W).  Insert the channel dimension and,
        # for window-major tensors, the leading window dimension.
        mask = mask[:, None] if loss.ndim == 4 else mask[None, :, None]
    elif mask.ndim == 4:
        # (batch,channel,H,W) already matches an amount loss; probability
        # tensors additionally carry a leading window dimension.
        if loss.ndim == 5:
            mask = mask[None]
    if mask.ndim != loss.ndim:
        raise ValueError(
            f"Cannot broadcast {mask.ndim}D mask to {loss.ndim}D loss")
    if mask.shape[-2:] != loss.shape[-2:]:
        flat = mask.reshape(-1, 1, *mask.shape[-2:])
        flat = F.interpolate(flat, size=loss.shape[-2:], mode="nearest")
        mask = flat.reshape(*mask.shape[:-2], *loss.shape[-2:])
    mask = mask.expand_as(loss)
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def masked_pairwise_rank_loss(logits, labels, valid):
    """Small deterministic AUC surrogate over spatial event/non-event pairs.

    Brier/log losses alone can minimize risk by returning the climatological
    base rate everywhere.  Pairing several spatial offsets adds no target
    leakage, but rewards a higher logit at an observed event than at a
    non-event.  Calibration remains controlled by the proper scoring rules.
    """
    if logits.shape != labels.shape or logits.shape != valid.shape:
        raise ValueError('Ranking tensors must have identical shapes')
    flat_logits = logits.float().reshape(-1, logits.shape[-2] * logits.shape[-1])
    flat_labels = labels.float().reshape_as(flat_logits)
    flat_valid = valid.bool().reshape_as(flat_logits)
    losses = []
    width = flat_logits.shape[1]
    for shift in (1, max(width // 3, 1), max(width // 2, 1)):
        other_logits = torch.roll(flat_logits, shift, dims=1)
        other_labels = torch.roll(flat_labels, shift, dims=1)
        pairs = flat_valid & torch.roll(flat_valid, shift, dims=1)
        direction = flat_labels-other_labels
        pairs = pairs & (direction != 0)
        if pairs.any():
            losses.append(F.softplus(-direction[pairs]
                                     * (flat_logits-other_logits)[pairs]).mean())
    return torch.stack(losses).mean() if losses else logits.sum()*0
