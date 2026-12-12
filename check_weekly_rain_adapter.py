"""Preflight for the bounded direct-event weekly rain adjustment."""
import torch

from modules.lead_adaptive import RISK_WINDOWS
from modules.rain_redistribution import RainRedistributor
from modules.weekly_rain_adapter import WeeklyRainAdapter


def main():
    torch.manual_seed(11)
    batch, height, width = 2, 5, 6
    members = torch.rand(46, batch, 10, height, width) * 8
    amounts = (torch.rand(46, batch, 1, height, width) * 5).requires_grad_()
    auxiliary = torch.randn(46, batch, 3, height, width)
    shared = (torch.randn(46, batch, 4, height, width, requires_grad=True),
              torch.randn(46, batch, 4, height, width, requires_grad=True))
    thresholds = torch.tensor([10., 15., 20., 25., 35.]).view(
        1, 1, 5, 1, 1).expand(5, batch, 5, height, width)
    probabilities = torch.rand(5, batch, 5, height, width,
                               requires_grad=True)
    mask = torch.ones(height, width)
    mask[:, -1] = 0
    adapter = WeeklyRainAdapter(3, 16)
    neutral = adapter(amounts, members, auxiliary, thresholds,
                      probabilities, shared, mask)
    torch.testing.assert_close(neutral, amounts, atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        adapter.net[-1].bias.fill_(0.3)
    corrected = adapter(amounts, members, auxiliary, thresholds,
                        probabilities, shared, mask)
    assert corrected.shape == amounts.shape
    torch.testing.assert_close(corrected[:RISK_WINDOWS[0][0]],
                               amounts[:RISK_WINDOWS[0][0]])
    assert torch.isfinite(corrected).all() and (corrected >= 0).all()
    torch.testing.assert_close(corrected[..., -1], amounts[..., -1])
    for start, stop in RISK_WINDOWS:
        change = corrected[start:stop].sum(0) - amounts[start:stop].sum(0)
        assert change.abs().amax() <= 15.0001
    permuted = adapter(amounts, members[:, :, torch.randperm(10)],
                       auxiliary, thresholds, probabilities, shared, mask)
    torch.testing.assert_close(corrected, permuted, atol=1e-5, rtol=1e-5)
    corrected.sum().backward()
    assert amounts.grad is not None and amounts.grad.abs().sum() > 0
    assert adapter.net[-1].weight.grad is not None
    assert adapter.net[-1].weight.grad.abs().sum() > 0
    assert probabilities.grad is None
    assert all(feature.grad is None for feature in shared)
    print('Weekly rain adapter: neutral start, bound, conservation, permutation and gradients OK')

    # A partial tile, a masked column and an entirely dry tile.
    router = RainRedistributor()
    anchor = torch.rand(46, 2, 1, 9, 11) * 30
    anchor[..., 8:, 8:] = 0
    anchor.requires_grad_()
    fields = torch.rand(46, 2, 11, 9, 11) * 60
    land = torch.ones(1, 1, 9, 11)
    land[..., 0] = 0
    neutral = router(anchor, fields, land, (9, 11))
    torch.testing.assert_close(neutral, anchor, atol=1e-6, rtol=0)
    neutral[-1, :, :, 1:3, 5:7].mean().backward()
    assert anchor.grad is None and router.net[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        router.net[-1].bias.fill_(0.6)
        routed = router(anchor, fields, land, (9, 11))
        assert torch.isfinite(routed).all() and (routed >= 0).all()
        torch.testing.assert_close(routed[:14], anchor[:14])
        torch.testing.assert_close(routed[..., 0], anchor[..., 0])
        assert (routed-anchor).abs().max() > 0
        assert (routed-anchor).max() <= router.max_gain_mm_day + 1e-4
        assert (routed >= (1-router.donor_fraction)*anchor - 1e-5).all()
        for start, stop in RISK_WINDOWS:
            for h in (0, 8):
                for w in (0, 8):
                    before = anchor[start:stop, ..., h:h+8, w:w+8].sum((0, -2, -1))
                    after = routed[start:stop, ..., h:h+8, w:w+8].sum((0, -2, -1))
                    torch.testing.assert_close(after, before, atol=1e-5, rtol=1e-6)
    print('Rain redistribution: neutral start, isolated gradients, bounds and tile conservation OK')


if __name__ == '__main__':
    main()
