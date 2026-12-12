"""Forecast-known calendar/grid conditions; no fitted or observed information."""
from datetime import datetime
import numpy as np
import torch


def forecast_context(target_dates, latitudes, longitudes, raw_members):
    dates = [datetime.strptime(date, '%Y%m%d') for date in target_dates]
    phase = np.array([(d - datetime(d.year, 1, 1)).days /
                      (datetime(d.year + 1, 1, 1) - datetime(d.year, 1, 1)).days
                      for d in dates]) * (2 * np.pi)
    context = np.empty((len(dates), 5, len(latitudes), len(longitudes)), np.float32)
    context[:, 0] = np.sin(phase)[:, None, None]
    context[:, 1] = np.cos(phase)[:, None, None]
    context[:, 2] = (np.arange(len(dates)) / 45.)[:, None, None]
    context[:, 3] = np.asarray(latitudes)[None, :, None] / 90.
    context[:, 4] = np.asarray(longitudes)[None, None, :] / 180.
    members = torch.as_tensor(raw_members, dtype=torch.float32).clamp_min(0)
    if (members.ndim != 4 or members.shape[0] != len(dates)
            or members.shape[1] not in (10, 11)
            or members.shape[2:] != (len(latitudes), len(longitudes))):
        raise ValueError(
            'Physical EC fields must have shape (dates, 10 or 11, lat, lon); '
            f'got {tuple(members.shape)} for '
            f'{len(dates)} dates and grid {len(latitudes)}x{len(longitudes)}')
    quantiles = torch.quantile(members, torch.tensor([.1, .5, .9]), dim=1).permute(1, 0, 2, 3)
    stats = torch.cat((torch.log1p(members.mean(1, keepdim=True)),
                       torch.log1p(members.std(1, unbiased=False, keepdim=True)),
                       torch.log1p(quantiles),
                       *[(members >= threshold).float().mean(1, keepdim=True)
                         for threshold in (.1, 1., 5.)]), dim=1)
    return torch.cat((torch.from_numpy(context), stats), dim=1)
