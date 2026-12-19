"""Train paired daily rain decoders using frozen 2004–2019 same-day forecasts."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from data_split_policy import TRAIN_END, TRAIN_START
from modules.gridcell_shares import LEADS, WINDOWS
from modules.joint_daily_rain import (
    ARMS, CONDITIONAL_THRESHOLD, FALSE_ALARM_TOLERANCE_PERCENT, THRESHOLDS, VERSION, DailyRainDecoder,
)
from modules.location_intensity import daily_heavy_event_loss
from train_daily_event_30mm import LEARNING_RATE, POSITIVE_WEIGHT, SEED
from train_gridcell_shares import load_same_day_training_data, repaired_training_forecast
from train_temporal_allocation import EVENT_WEIGHT

LOGIT_SCALE_MM = 3.
AMOUNT_WEIGHTS = {'daily_log_amount': 1., 'daily_heavy_event': EVENT_WEIGHT, 'false_alarm_excess': .25}
AUXILIARY_WEIGHTS = {'exceedance_bce': .25, 'conditional_log_excess': .10}


def amount_losses(amount, baseline, observed, valid, feasible_30):
    current = torch.where(valid, amount, 0.)
    daily_error = F.smooth_l1_loss(current.log1p(), observed.log1p(), reduction='none')
    daily_loss = (daily_error * valid).sum() / valid.sum().clamp_min(1)
    event_loss = daily_heavy_event_loss(current, observed, valid, thresholds=THRESHOLDS)

    negatives = valid & feasible_30 & (observed < CONDITIONAL_THRESHOLD)
    reference = torch.where(valid, baseline, 0.)
    reference_soft = ((reference - CONDITIONAL_THRESHOLD) / LOGIT_SCALE_MM).sigmoid()
    predicted_soft = ((current - CONDITIONAL_THRESHOLD) / LOGIT_SCALE_MM).sigmoid()
    reference_false = (reference_soft * negatives).sum()
    predicted_false = (predicted_soft * negatives).sum()
    allowed = reference_false * (1 + FALSE_ALARM_TOLERANCE_PERCENT / 100.)
    false_alarm_loss = (predicted_false - allowed).clamp_min(0.) / reference_false.clamp_min(1.)
    return torch.stack((daily_loss, event_loss, false_alarm_loss))


def auxiliary_losses(logits, excess, observed, valid, thresholds):
    target = observed >= thresholds
    # Correct the weighted BCE log-odds offset so sigmoid(logits) estimates probability.
    errors = F.binary_cross_entropy_with_logits(
        logits + math.log(POSITIVE_WEIGHT), target.float(), reduction='none',
        pos_weight=logits.new_tensor(POSITIVE_WEIGHT))
    occurrence = (errors * valid).sum() / (valid.sum() * len(THRESHOLDS)).clamp_min(1)
    strong = valid & (observed >= CONDITIONAL_THRESHOLD)
    excess_truth = (observed - CONDITIONAL_THRESHOLD).clamp_min(0.)
    errors = F.smooth_l1_loss(excess.log1p(), excess_truth.log1p(), reduction='none')
    strength = (errors * strong).sum() / strong.sum().clamp_min(1)
    return torch.stack((occurrence, strength))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--same-day', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model, loader, land, identity = load_same_day_training_data(args.same_day)
    device = next(model.parameters()).device
    torch.manual_seed(SEED)
    control = DailyRainDecoder(identity['decoder_base_dim'], auxiliary=False).to(device)
    joint = DailyRainDecoder(identity['decoder_base_dim'], auxiliary=True).to(device)
    joint.decoder.load_state_dict(control.decoder.state_dict())
    heads = dict(zip(ARMS, (control, joint)))
    optimizer = torch.optim.AdamW([p for head in heads.values() for p in head.parameters()], lr=LEARNING_RATE)
    loss_weights = {ARMS[0]: AMOUNT_WEIGHTS, ARMS[1]: {**AMOUNT_WEIGHTS, **AUXILIARY_WEIGHTS}}
    weights = {arm: torch.tensor(list(values.values()), device=device) for arm, values in loss_weights.items()}
    totals = {arm: torch.zeros_like(values) for arm, values in weights.items()}
    thresholds = torch.tensor(THRESHOLDS, device=device).view(1, 1, -1, 1, 1)
    events = torch.zeros(len(THRESHOLDS), device=device, dtype=torch.long)
    first, last = WINDOWS[0][0], WINDOWS[-1][1]
    for index, batch in enumerate(loader, start=1):
        windows, same_day, forecast_valid = repaired_training_forecast(model, loader.dataset, batch, land)
        truth = batch['raw_truth'][first:last].to(device)
        optimizer.zero_grad(set_to_none=True)
        for window, (start, stop) in zip(windows, WINDOWS):
            section = slice(start - first, stop - first)
            mask, baseline, target = forecast_valid[section], same_day[section], truth[section]
            complete = mask.all(dim=0, keepdim=True)
            valid = complete & torch.isfinite(target)
            observed = torch.where(valid, target, 0.).clamp_min(0.)
            budget = torch.where(complete, baseline, 0.).sum(dim=0, keepdim=True)
            events += ((observed >= thresholds) & valid).sum(dim=(0, 1, 3, 4))
            for arm, head in heads.items():
                amount, logits, excess = head(window, baseline, mask)
                losses = amount_losses(amount, baseline, observed, valid, budget >= CONDITIONAL_THRESHOLD)
                if logits is not None:
                    losses = torch.cat((losses, auxiliary_losses(logits, excess, observed, valid, thresholds)))
                (losses.dot(weights[arm]) / len(WINDOWS)).backward()
                totals[arm] += losses.detach()
        for head in heads.values():
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if index == 1 or index % 25 == 0 or index == len(loader):
            means = {arm: dict(zip(loss_weights[arm], (total / (index * len(WINDOWS))).tolist()))
                     for arm, total in totals.items()}
            print(f'[Joint daily rain fit] {index}/{len(loader)} {means}', flush=True)
        del window, windows
    if (events == 0).any():
        raise RuntimeError('Training requires valid exceedances at all three thresholds')

    stats = dict(**identity, training_leads_inclusive=list(LEADS), train_start=TRAIN_START, train_end=TRAIN_END,
                 training_initializations=len(loader), training_passes=1, seed=SEED, learning_rate=LEARNING_RATE,
                 thresholds_mm_day=list(THRESHOLDS), conditional_threshold_mm_day=CONDITIONAL_THRESHOLD,
                 observed_exceedances=dict(zip(map(str, THRESHOLDS), events.tolist())),
                 probability_positive_weight=POSITIVE_WEIGHT, logit_scale_mm=LOGIT_SCALE_MM,
                 false_alarm_tolerance_percent=FALSE_ALARM_TOLERANCE_PERCENT,
                 loss_weights=loss_weights, mean_window_losses=means)
    torch.save(dict(format_version=VERSION, training=stats,
                    heads={arm: head.cpu().state_dict() for arm, head in heads.items()}), args.output)
    args.output.with_suffix('.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    print(f'[Joint daily rain fit] Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
