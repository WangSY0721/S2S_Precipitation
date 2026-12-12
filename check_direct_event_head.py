"""Server preflight for the independent weekly strong-rain head."""
import torch

from modules.weekly_event_head import WeeklyEventHead


def check_head(n_members):
    torch.manual_seed(7)
    members = torch.rand(46, 2, n_members, 8, 8) * 12
    auxiliary = torch.randn(46, 2, 34, 8, 8)
    shared = (torch.randn(46, 2, 8, 8, 8, requires_grad=True),
              torch.randn(46, 2, 8, 8, 8, requires_grad=True))
    thresholds = torch.tensor([5., 15., 22., 30., 42.]).view(
        1, 1, 5, 1, 1).expand(5, 2, 5, 8, 8)
    head = WeeklyEventHead(34, 32)
    probability, baseline = head(members, auxiliary, thresholds, shared)
    assert probability.shape == (5, 2, 5, 8, 8)
    assert torch.isfinite(probability).all()
    assert ((probability >= 0) & (probability <= 1)).all()
    assert (probability[:, :, 4] <= probability[:, :, 3]).all()
    permuted = head(members[:, :, torch.randperm(n_members)], auxiliary,
                    thresholds, shared)[0]
    torch.testing.assert_close(probability, permuted, atol=1e-6, rtol=1e-6)
    loss = probability[:, :, 3:5].square().mean()
    loss.backward()
    assert head.net[-1].weight.grad is not None
    assert head.net[-1].weight.grad.abs().sum() > 0
    assert all(feature.grad is None for feature in shared)
    assert (baseline[:, :, 4] <= baseline[:, :, 3]).all()
    print('Direct weekly event head: shape, order, permutation and gradients OK')


def main():
    for n_members in (10, 11):
        check_head(n_members)
    # Cover the new 45-channel path through amount allocation, independent
    # event probabilities, inference and a complete backward pass.
    from modules.deterministic_correction import DeterministicCorrection
    from modules.lead_adaptive import RISK_SEASON_BINS, RISK_WINDOWS, RISK_QUANTILES
    from modules.validation_selection import ValidationSelector
    from data.forecast_context import forecast_context
    from datetime import datetime, timedelta
    h = w = 16
    thresholds = torch.arange(len(RISK_QUANTILES)).float().view(
        1, 1, -1, 1, 1).expand(
            RISK_SEASON_BINS, len(RISK_WINDOWS), -1, h, w).clone() + 10
    model = DeterministicCorrection(
        simple_unet_dim=8, n_ensemble_channels=45,
        n_tp_members=11, n_auxiliary_channels=34,
        norm_type='group', temporal_enabled=True, dual_decoder=True,
        member_set_attention_enabled=True,
        weekly_allocation_enabled=True, weekly_conditioning_enabled=True,
        allocation_reweighting_enabled=True, lead_adaptive_enabled=True,
        direct_event_enabled=True, separate_location_intensity=True,
        daily_heavy_event_loss_weight=.10,
        risk_thresholds=thresholds, forecast_min=0., forecast_max=40.,
        mean_land_mask=torch.ones(h, w).tolist(), split_mean=True,
        freeze_mean_head=True, confidence_gate_enabled=False,
        decomposition_loss_weight=0., confidence_loss_weight=0.)
    forecast = torch.rand(46, 1, 45, h, w)
    members = torch.rand(46, 1, 11, h, w) * 5
    members[18:20, :, 0, 4:6, 4:6] = 0.
    truth = torch.rand(46, 1, 1, h, w) * 6
    truth[18:20, :, :, 4:6, 4:6] = 55.
    baseline = members[:, :, :1] / 20 - 1
    dates = [(datetime(2020, 5, 1) + timedelta(days=i)).strftime('%Y%m%d')
             for i in range(46)]
    context = forecast_context(
        dates, torch.linspace(15, 55, h).numpy(),
        torch.linspace(70, 140, w).numpy(), members[:, 0]).unsqueeze(1)
    assert context.shape == (46, 1, 13, h, w)
    ValidationSelector.check_initial_baseline(model, dict(
        forecast=forecast[:, 0], baseline=baseline[:, 0],
        forecast_context=context[:, 0], raw_ensemble=members[:, 0]))
    assert model.architecture_metadata()['separate_location_intensity']
    decoder = model.simple_unet.location_intensity

    def train_loss():
        return model(torch.zeros_like(truth), cond_video=forecast,
                     baseline_video=baseline, raw_truth_mm=truth,
                     raw_ensemble_mm=members, forecast_context=context,
                     land_mask=torch.ones(1, h, w), clim_truth_mm=torch.zeros_like(truth))

    model.train()
    gate_optimizer = torch.optim.SGD([decoder.correction_gate], lr=.1)
    first_loss = train_loss()
    assert torch.isfinite(first_loss)
    first_loss.backward()
    gate_gradient = decoder.correction_gate.grad
    assert gate_gradient is not None and torch.isfinite(gate_gradient) and gate_gradient.abs() > 0
    gate_optimizer.step()
    assert decoder.correction_gate.item() != 0
    model.zero_grad(set_to_none=True)
    loss = train_loss()
    assert torch.isfinite(loss)
    loss.backward()
    assert model.weekly_event_head.net[-1].weight.grad is not None
    for layer in (decoder.location[-1], decoder.intensity[-1], decoder.week_scale):
        grad = layer.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert model._last_loss_dict['weighted_daily_heavy_event_loss'] > 0
    model.eval()
    with torch.no_grad():
        residual = model.sample(forecast, 46, baseline_norm=baseline,
                                forecast_context=context, raw_ensemble_mm=members)
        amounts = model._denormalize_forecast(baseline + model.decode_residual_prediction(residual))
        totals = torch.stack([amounts[start:stop].mean(0) for start, stop in RISK_WINDOWS])
    assert residual.shape == (46, 1, 1, h, w)
    assert residual[14:].abs().max() > 0
    assert model.diagnostic_window_probabilities.shape == (5, 1, 5, h, w)
    assert torch.isfinite(amounts).all() and amounts.min() >= -1e-5
    torch.testing.assert_close(totals, model.simple_unet.weekly_means_live[2:])
    print('45-channel model: initial anchor, trainable correction, weekly conservation and gradients OK')


if __name__ == '__main__':
    main()
