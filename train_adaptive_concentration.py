"""Train only the adaptive rain-share concentration head on 2004–2019."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from data_split_policy import TRAIN_END, TRAIN_START
from modules.adaptive_concentration import (
    EXPONENT_MAX, EXPONENT_MIN, THRESHOLD_MM, VERSION, AdaptiveConcentrationHead,
)
from modules.gridcell_shares import LEADS, WINDOWS, load_frozen_share_head
from modules.rain_redistribution import checkpoint_sha256
from train_daily_event_30mm import LEARNING_RATE, SEED
from train_gridcell_shares import load_same_day_training_data, repaired_training_forecast

LOGIT_SCALE_MM = 3.
LOSS_WEIGHTS = {'daily_log_amount': 1., 'missed_event': .20,
                'false_alarm': 1., 'false_alarm_excess': .25}


def concentration_losses(amount, same_day, truth, valid, has_budget):
    observed = torch.where(valid, truth, 0.).clamp_min(0.)
    current = torch.where(valid, amount, 0.)
    error = F.smooth_l1_loss(current.log1p(), observed.log1p(), reduction='none')
    daily = (error * valid).sum() / valid.sum().clamp_min(1)

    eligible = valid & has_budget
    positive = eligible & (observed >= THRESHOLD_MM)
    negative = eligible & ~positive
    logits = (current - THRESHOLD_MM) / LOGIT_SCALE_MM
    miss = (F.softplus(-logits) * positive).sum() / positive.sum().clamp_min(1)
    false_alarm = (F.softplus(logits) * negative).sum() / negative.sum().clamp_min(1)
    baseline_logits = (torch.where(valid, same_day, 0.) - THRESHOLD_MM) / LOGIT_SCALE_MM
    baseline_false = (baseline_logits.sigmoid() * negative).sum()
    predicted_false = (logits.sigmoid() * negative).sum()
    excess = (predicted_false - baseline_false).clamp_min(0.) / baseline_false.clamp_min(1.)
    return torch.stack((daily, miss, false_alarm, excess)), positive.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--same-day', type=Path, required=True)
    parser.add_argument('--shares', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model, loader, land, identity = load_same_day_training_data(args.same_day)
    device = next(model.parameters()).device
    share_head = load_frozen_share_head(args.shares, identity, device)
    torch.manual_seed(SEED)
    head = AdaptiveConcentrationHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE)
    weights = torch.tensor(tuple(LOSS_WEIGHTS.values()), device=device)
    totals = torch.zeros_like(weights)
    events = torch.zeros((), dtype=torch.long, device=device)
    first, last = WINDOWS[0][0], WINDOWS[-1][1]
    for index, batch in enumerate(loader, start=1):
        windows, same_day, forecast_valid = repaired_training_forecast(model, loader.dataset, batch, land)
        truth = batch['raw_truth'][first:last].to(device)
        optimizer.zero_grad(set_to_none=True)
        for window, (start, stop) in zip(windows, WINDOWS):
            section = slice(start - first, stop - first)
            mask, baseline, observed = forecast_valid[section], same_day[section], truth[section]
            complete = mask.all(dim=0, keepdim=True)
            with torch.no_grad():
                frozen = share_head(window, baseline, mask)
                has_budget = torch.where(complete, frozen, 0.).sum(dim=0, keepdim=True) >= THRESHOLD_MM
            amount, _ = head(frozen, window.rain.ensemble, mask)
            valid = complete & torch.isfinite(observed)
            losses, positive = concentration_losses(amount, baseline, observed, valid, has_budget)
            (losses.dot(weights) / len(WINDOWS)).backward()
            totals += losses.detach()
            events += positive
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if index == 1 or index % 25 == 0 or index == len(loader):
            means = dict(zip(LOSS_WEIGHTS, (totals / (index * len(WINDOWS))).tolist()))
            print(f'[Adaptive concentration fit] {index}/{len(loader)} {means}', flush=True)
        del window, windows
    if not int(events):
        raise RuntimeError('No eligible 30 mm events in the training sample')

    stats = dict(**identity, gridcell_shares_checkpoint_sha256=checkpoint_sha256(args.shares),
                 training_leads_inclusive=list(LEADS), train_start=TRAIN_START, train_end=TRAIN_END,
                 training_initializations=len(loader), training_passes=1, seed=SEED,
                 learning_rate=LEARNING_RATE, threshold_mm_day=THRESHOLD_MM,
                 exponent_bounds=[EXPONENT_MIN, EXPONENT_MAX], logit_scale_mm=LOGIT_SCALE_MM,
                 eligible_observed_30mm_events=int(events), loss_weights=LOSS_WEIGHTS,
                 mean_window_losses=means)
    torch.save(dict(format_version=VERSION, training=stats, head=head.cpu().state_dict()), args.output)
    args.output.with_suffix('.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    print(f'[Adaptive concentration fit] Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
