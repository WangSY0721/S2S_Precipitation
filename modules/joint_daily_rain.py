"""Decode daily rainfall with a frozen grid-cell window total."""
import torch
from torch import nn
from torch.nn import functional as F

from modules.gridcell_shares import LEADS, SHARE_FEATURE_CHANNELS, GridcellShareHead

VERSION = 1
THRESHOLDS = (25, 30, 50)
CONDITIONAL_THRESHOLD = 30
ARMS = ('amount_only', 'joint_daily_rain')
BASELINE_FIELD = 'corrected_before_joint_daily_rain'
CONTROL_FIELD = 'corrected_joint_amount_only'
PROBABILITY_FIELD = 'joint_daily_exceedance_probability'
EXCESS_FIELD = 'joint_daily_excess_above_30mm'
LEAD_DIM = 'joint_daily_lead'
THRESHOLD_DIM = 'joint_daily_threshold_mm_day'
FALSE_ALARM_TOLERANCE_PERCENT = 5


class DailyRainDecoder(nn.Module):
    def __init__(self, base_dim, auxiliary):
        super().__init__()
        self.decoder = GridcellShareHead(base_dim, conditioning_channels=4)
        self.event = None
        if auxiliary:
            self.event = nn.Sequential(nn.Conv2d(SHARE_FEATURE_CHANNELS, 16, 3, padding=1), nn.SiLU(),
                                       nn.Conv2d(16, 4, 1))
            # Start near rare-event probabilities and a conditional excess of about 13 mm.
            with torch.no_grad():
                self.event[-1].bias.copy_(torch.tensor([-3.6, -.43, 1.1, 1.]))

    def forward(self, window, baseline, forecast_valid):
        complete = forecast_valid.all(dim=0, keepdim=True)
        rain = torch.where(complete, baseline, 0.)
        total = rain.sum(dim=0, keepdim=True)
        features = self.decoder.share_features(window, rain, total)
        if self.event is None:
            conditioning = torch.zeros_like(features[:, :4])
            logits = excess = None
        else:
            first, gap_30, gap_50, strength = self.event(features).split(1, dim=1)
            middle = first - F.softplus(gap_30)
            logits = torch.cat((first, middle, middle - F.softplus(gap_50)), dim=1)
            excess = 10. * F.softplus(strength)
            conditioning = torch.cat((logits / 4., excess.log1p() / 4.), dim=1)
            logits = logits.unflatten(0, baseline.shape[:2])
            excess = excess.reshape_as(baseline)
        inputs = torch.cat((features, conditioning), dim=1)
        amount = self.decoder.allocate(inputs, rain, total, window.rain.ensemble)
        return torch.where(complete, amount, baseline), logits, excess


def load_frozen_decoders(path, identity, device):
    checkpoint = torch.load(path, map_location='cpu')
    training = checkpoint['training']
    if (checkpoint['format_version'] != VERSION
            or training['training_leads_inclusive'] != list(LEADS)
            or training['thresholds_mm_day'] != list(THRESHOLDS)
            or training['conditional_threshold_mm_day'] != CONDITIONAL_THRESHOLD
            or any(training.get(name) != value for name, value in identity.items())):
        raise ValueError('Daily rain decoders do not match the frozen same-day model')
    decoders = []
    for arm in ARMS:
        decoder = DailyRainDecoder(identity['decoder_base_dim'], auxiliary=(arm == ARMS[1]))
        decoder.load_state_dict(checkpoint['heads'][arm], strict=True)
        decoders.append(decoder.to(device).eval().requires_grad_(False))
    return tuple(decoders)
