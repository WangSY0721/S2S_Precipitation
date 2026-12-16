"""Move a bounded part of legacy rain within each region and forecast window."""
from hashlib import sha256
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from modules.lead_adaptive import RISK_WINDOWS

DAILY_EVENT_THRESHOLD_MM = 30.0
DAILY_EVENT_CHECKPOINT_VERSION = 1
ALLOCATION_CHECKPOINT_VERSION = 1
ALLOCATION_ARMS = ('same_day', 'adjacent_day')


def checkpoint_sha256(path):
    digest = sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class RedistributionWindow(NamedTuple):
    start: int
    anchor: torch.Tensor
    ensemble: torch.Tensor
    upper: torch.Tensor
    score: torch.Tensor
    capacity: torch.Tensor
    land: torch.Tensor
    off: torch.Tensor


class AllocationWindow(NamedTuple):
    rain: RedistributionWindow
    rain_features: torch.Tensor
    decoder_features: tuple
    padded_hw: tuple
    crop_origin: tuple


class TemporalAllocationHead(nn.Module):
    """Predict a continuous change to the frozen rain allocation score."""

    def __init__(self, base_dim, arm):
        super().__init__()
        if arm not in ALLOCATION_ARMS:
            raise ValueError(f'Unknown temporal allocation arm: {arm}')
        self.arm = arm
        self.project = nn.Sequential(nn.Conv2d(4 * base_dim, 12, 1), nn.SiLU())
        self.spatial = nn.Sequential(nn.Conv2d(36, 12, 3, padding=1), nn.SiLU())
        self.output = nn.Conv2d(12 + 8, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, window):
        start = window.rain.start
        days, batch, _, height, width = window.rain.anchor.shape
        stop = start + days
        precip, circulation = window.decoder_features
        if self.arm == 'adjacent_day':
            # Read across budget-window boundaries. Replicate D46 at the forecast edge.
            leads = torch.arange(start - 1, stop + 1, device=precip.device).clamp(0, len(precip) - 1)
        else:
            leads = slice(start, stop)
        decoded = torch.cat((precip[leads], circulation[leads]), dim=2)
        projected = self.project(decoded.flatten(0, 1).float()).unflatten(0, (len(decoded), batch))
        if self.arm == 'adjacent_day':
            current = projected[1:-1]
            previous, following = projected[:-2] - current, projected[2:] - current
        else:
            current = projected
            previous = following = torch.zeros_like(current)
        context = self.spatial(torch.cat((current, previous, following), dim=2).flatten(0, 1))
        context = F.interpolate(context, size=window.padded_hw, mode='bilinear', align_corners=False)
        top, left = window.crop_origin
        context = context[..., top:top + height, left:left + width]
        features = torch.cat((context, window.rain_features.flatten(0, 1)), dim=1)
        return self.output(features).reshape_as(window.rain.anchor).tanh()


class DailyRainEventHead(nn.Module):
    """Estimate daily 30 mm exceedance and adjust only redistribution priority."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(9, 16, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(16, 1, 1))
        nn.init.constant_(self.net[-1].bias, -3.5)
        self.priority_logit = nn.Parameter(torch.zeros(()))

    def forward(self, window):
        anchor = window.anchor.flatten(0, 1)
        ensemble = window.ensemble.flatten(0, 1)
        members = ensemble[:, 1:]
        local = [(members >= threshold).float().mean(1, keepdim=True)
                 for threshold in (25., DAILY_EVENT_THRESHOLD_MM, 50.)]
        nearby = F.max_pool2d((members >= DAILY_EVENT_THRESHOLD_MM).float(),
                              3, stride=1, padding=1).mean(1, keepdim=True)
        amounts = torch.cat((anchor, window.off.flatten(0, 1), ensemble[:, :1],
                             window.upper.flatten(0, 1)), dim=1)
        lead = torch.arange(window.start + 1, window.start + 1 + len(window.anchor),
                            device=anchor.device, dtype=anchor.dtype)
        lead = (lead[:, None, None, None, None] / RISK_WINDOWS[-1][1]).expand_as(window.anchor)
        features = torch.cat((amounts.clamp_min(0).log1p() / 4, *local, nearby,
                              lead.flatten(0, 1)), dim=1)
        return self.net(features).reshape_as(window.anchor)

    def priority_boost(self, probability):
        # Keep the perturbation bounded and concentrate it on the higher scores.
        return 1.5 * self.priority_logit.sigmoid() * probability / (probability + .10)


class RainRedistributor(nn.Module):
    tile_size = 8
    donor_fraction = 0.25
    max_gain_mm_day = 15.0
    upper_weight = 0.50

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.diagnostic_windows = None
        self.daily_event_head = None
        self.daily_event_probability_only = False
        self.daily_event_fit_windows = None
        self.temporal_allocation_head = None
        self.allocation_fit_windows = None

    @property
    def needs_allocation_features(self):
        return self.temporal_allocation_head is not None or self.allocation_fit_windows is not None

    def _redistribute(self, anchor, preference, birth_capacity, mask):
        height, width = anchor.shape[-2:]
        tile = self.tile_size
        pad = (0, (-width) % tile, 0, (-height) % tile)

        def tiles(field):
            return F.pad(field, pad).reshape(*field.shape[:3], (height+pad[3])//tile,
                                            tile, (width+pad[1])//tile, tile)

        dimensions = (0, 4, 6)  # lead days and cells within each tile
        donor = tiles(self.donor_fraction * anchor * mask)
        candidate = tiles(mask * (self.donor_fraction * anchor * preference.exp()
                                 + birth_capacity * preference.clamp_min(0)))
        available = donor.sum(dimensions, keepdim=True)
        demand = candidate.sum(dimensions, keepdim=True)
        ratio = available / torch.where(demand > 0, demand, torch.ones_like(demand))
        proposed = candidate * ratio - donor
        max_gain = proposed.amax(dimensions, keepdim=True)
        adjustment = proposed * (self.max_gain_mm_day /
                                 max_gain.clamp_min(self.max_gain_mm_day))
        return anchor + adjustment.reshape(*anchor.shape[:3], height+pad[3],
                                           width+pad[1])[..., :height, :width]

    def route_daily_event(self, window, head):
        logits = head(window)
        preference = (window.score + head.priority_boost(logits.sigmoid())).tanh()
        corrected = self._redistribute(window.anchor, preference, window.capacity, window.land)
        return corrected, logits, preference

    def route_allocation(self, window, head):
        rain = window.rain
        preference = (rain.score + head(window)).tanh()
        return self._redistribute(rain.anchor, preference, rain.capacity, rain.land), preference

    def forward(self, amounts, members, land_mask, original_hw, decoder_features=None):
        if members.shape[2] != 11 or len(amounts) != RISK_WINDOWS[-1][1]:
            raise ValueError('Rain redistribution requires 11 EC fields and D1–46')
        if self.needs_allocation_features and (
                decoder_features is None or self.daily_event_head is not None
                or self.daily_event_fit_windows is not None):
            raise ValueError('Temporal allocation needs decoder features and a dedicated run')
        # The base model is trained with its original losses. The daily event
        # objective updates the redistribution head through a detached anchor.
        amounts = amounts.detach().float()
        members = members.detach().float()
        padded_h, padded_w = amounts.shape[-2:]
        h, w = original_hw
        top, left = (padded_h-h)//2, (padded_w-w)//2
        crop = (..., slice(top, top+h), slice(left, left+w))
        land = (land_mask[crop] > .5).to(amounts.dtype)
        output = [amounts[:RISK_WINDOWS[0][0]]]
        for index, (start, stop) in enumerate(RISK_WINDOWS):
            anchor = amounts[start:stop][crop]
            ensemble = members[start:stop][crop]
            tp = ensemble[:, :, :1]
            upper = ensemble[:, :, 1:].kthvalue(9, dim=2, keepdim=True).values
            fractions = torch.stack([(ensemble >= t).float().mean(2)
                                     for t in (10., 25., 50.)], dim=2)
            near = F.avg_pool2d(fractions.flatten(0, 1), 3, stride=1, padding=1,
                                count_include_pad=False).reshape_as(fractions)
            reference = torch.lerp(tp, upper, self.upper_weight)
            proposal = reference + 15*near[:, :, 1:2] + 25*near[:, :, 2:3]
            features = torch.cat((torch.log1p(anchor)/4, torch.log1p(tp)/4,
                                  torch.log1p(upper)/4, torch.log1p(proposal)/4,
                                  near, torch.full_like(anchor, index/(len(RISK_WINDOWS)-1))), dim=2)
            score = self.net(features.flatten(0, 1)).float().reshape_as(anchor)
            preference = score.tanh()
            capacity = 0.25*proposal
            corrected = self._redistribute(anchor, preference, capacity, land)
            if (self.needs_allocation_features or self.daily_event_fit_windows is not None
                    or self.daily_event_head is not None):
                window = RedistributionWindow(
                    start, anchor, ensemble, upper, score, capacity, land, corrected)
                if self.daily_event_fit_windows is not None:
                    self.daily_event_fit_windows.append(window)
                if self.daily_event_head is not None:
                    if self.daily_event_probability_only:
                        logits = self.daily_event_head(window)
                    else:
                        corrected, logits, preference = self.route_daily_event(window, self.daily_event_head)
                if self.needs_allocation_features:
                    allocation = AllocationWindow(window, features, decoder_features,
                                                  (padded_h, padded_w), (top, left))
                    if self.allocation_fit_windows is not None:
                        self.allocation_fit_windows.append(allocation)
                    if self.temporal_allocation_head is not None:
                        corrected, preference = self.route_allocation(allocation, self.temporal_allocation_head)
            padding = (left, padded_w-w-left, top, padded_h-h-top)
            output.append(amounts[start:stop] + F.pad(corrected-anchor, padding))
            if self.diagnostic_windows is not None:
                self.diagnostic_windows.append({
                    'location_anchor': anchor,
                    'location_proposal': proposal,
                    'location_score': proposal * preference.exp(),
                    'location_upper_weight': torch.full_like(anchor, self.upper_weight),
                })
                if self.daily_event_head is not None:
                    self.diagnostic_windows[-1]['location_daily_event_probability_30mm'] = logits.sigmoid()
        return torch.cat(output)
