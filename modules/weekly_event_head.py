"""Weekly local heavy-rain probabilities from the uncorrected ensemble."""
import torch
from torch import nn
from torch.nn import functional as F

from modules.lead_adaptive import RISK_WINDOWS
from modules.member_correction import window_probabilities


class WeeklyEventHead(nn.Module):
    def __init__(self, auxiliary_channels, shared_channels=0, hidden=32):
        super().__init__()
        # Local member statistics, within-week peaks and nearby ensemble
        # agreement complement the two temporal decoder feature streams.
        self.net = nn.Sequential(
            nn.Conv2d(auxiliary_channels + shared_channels + 19, hidden, 3, padding=1),
            nn.GroupNorm(4, hidden), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2),
            nn.GroupNorm(4, hidden), nn.SiLU(),
            nn.Conv2d(hidden, 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, raw_members, auxiliary, thresholds, shared_features=(),
                bandwidth_mm=5.0, spread_fraction=0.25):
        if (raw_members.ndim != 5 or raw_members.shape[:2] != auxiliary.shape[:2]
                or raw_members.shape[2] not in (10, 11)
                or raw_members.shape[-2:] != auxiliary.shape[-2:]):
            raise ValueError('Event head needs aligned 10- or 11-field and auxiliary sequences')
        baseline, _ = window_probabilities(
            raw_members, thresholds, bandwidth_mm=bandwidth_mm,
            spread_fraction=spread_fraction)
        outputs = []
        for index, (start, stop) in enumerate(RISK_WINDOWS):
            members = raw_members[start:stop].sum(0).clamp_min(0)
            threshold = thresholds[index, :, 3:5].clamp_min(0)
            mean = members.mean(1, keepdim=True)
            spread = members.std(1, keepdim=True, unbiased=False)
            sorted_members = members.sort(1).values
            fraction = (members[:, :, None] >= threshold[:, None]).float().mean(1)
            distance = ((members[:, :, None] - threshold[:, None])
                        / (threshold[:, None] + 10)).mean(1).clamp(-3, 3)
            daily_mean = raw_members[start:stop].mean(2)
            daily_peak = daily_mean.amax(0).unsqueeze(1)
            peak_mean = raw_members[start:stop].amax(0).mean(1, keepdim=True)
            active_days = (daily_mean.unsqueeze(2) >=
                           threshold[None, :, :1] / (stop-start)).float().mean(0)
            near3 = F.avg_pool2d(fraction, 3, stride=1, padding=1)
            near7 = F.avg_pool2d(fraction, 7, stride=1, padding=3)
            local_max = F.max_pool2d(fraction, 5, stride=1, padding=2)
            features = torch.cat((
                torch.log1p(mean) / 5, torch.log1p(spread) / 5,
                torch.log1p(sorted_members[:, 2:3]) / 5,
                torch.log1p(sorted_members[:, 7:8]) / 5,
                fraction, distance,
                torch.log1p(threshold) / 5,
                torch.log1p(daily_peak) / 3,
                torch.log1p(peak_mean) / 3,
                active_days, near3, near7, local_max,
                auxiliary[start:stop].mean(0).detach(),
                *(feature[start:stop].mean(0).detach()
                  for feature in shared_features),
                *(feature[start:stop].amax(0).detach()
                  for feature in shared_features),
            ), dim=1)
            if features.shape[1] != self.net[0].in_channels:
                raise ValueError('Weekly event feature count disagrees with event head')
            adjustment = self.net(features)
            base90 = baseline[index, :, 3:4].clamp(1e-4, 1-1e-4)
            base95 = baseline[index, :, 4:5].clamp(1e-4, 1-1e-4)
            p90 = torch.sigmoid(torch.logit(base90) + adjustment[:, :1])
            conditional95 = (base95 / base90).clamp(1e-4, 1-1e-4)
            p95 = p90 * torch.sigmoid(
                torch.logit(conditional95) + adjustment[:, 1:2])
            outputs.append(torch.cat((baseline[index, :, :3], p90, p95), dim=1))
        return torch.stack(outputs), baseline
