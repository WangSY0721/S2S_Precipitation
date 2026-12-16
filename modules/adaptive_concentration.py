"""Learn a per-cell rain concentration exponent using forecast-only features."""
import torch
from torch import nn

VERSION = 1
EXPONENT_MIN, EXPONENT_MAX = 1., 3.
THRESHOLD_MM = 30.
BEFORE_FIELD = 'corrected_before_adaptive_concentration'
EXPONENT_FIELD = 'adaptive_concentration_exponent'


class AdaptiveConcentrationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4, 8, 1), nn.SiLU(), nn.Conv2d(8, 1, 1))
        # Start from the fixed exponent 2.0 control.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, amount, members, forecast_valid):
        complete = forecast_valid.all(dim=0, keepdim=True)
        rain = torch.where(complete, amount, 0.)
        total = rain.sum(dim=0, keepdim=True)
        share = rain / torch.where(total > 0., total, 1.)
        largest, index = share.topk(2, dim=0)
        fraction = (members >= THRESHOLD_MM).float().mean(dim=2, keepdim=True)
        peak_support = fraction.gather(0, index[:1]).squeeze(0)
        features = torch.cat((total.squeeze(0).log1p() / 4., largest[0],
                              largest[0] - largest[1], peak_support), dim=1)
        power = EXPONENT_MIN + (EXPONENT_MAX - EXPONENT_MIN) * self.net(features).sigmoid()
        positive = share > 0.
        log_share = torch.where(positive, share, 1.).log()
        weight = torch.where(positive, (log_share * power.unsqueeze(0)).exp(), 0.)
        weight_sum = weight.sum(dim=0, keepdim=True)
        corrected = total * (weight / torch.where(weight_sum > 0., weight_sum, 1.))
        return torch.where(complete, corrected, amount), power
