"""Small server-side checks for the member-correction path."""
import torch

from modules.member_correction import MemberCorrection, empirical_crps, window_probabilities
from modules.deterministic_correction import DeterministicCorrection
from modules.lead_adaptive import RISK_SEASON_BINS, RISK_WINDOWS, RISK_QUANTILES


def main():
    torch.manual_seed(7)
    raw = torch.rand(46, 2, 10, 8, 8) * 5
    amount = (raw.mean(2, keepdim=True) + 0.3).requires_grad_()
    auxiliary = torch.rand(46, 2, 34, 8, 8)
    model = MemberCorrection()
    corrected = model(raw, amount, auxiliary)
    order = torch.tensor([7, 1, 4, 2, 9, 0, 6, 3, 8, 5])
    permuted = model(raw[:, :, order], amount, auxiliary)
    assert corrected.shape == raw.shape
    assert corrected.min() >= 0
    torch.testing.assert_close(corrected.mean(2, keepdim=True), amount,
                               atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(permuted, corrected[:, :, order])
    low_amount = torch.full_like(amount, 0.1)
    torch.testing.assert_close(
        model(raw, low_amount, auxiliary).mean(2, keepdim=True),
        low_amount, atol=1e-5, rtol=1e-5)
    thresholds = torch.arange(5).float().view(1, 1, 5, 1, 1).expand(5, 2, 5, 8, 8)
    probability, windows = window_probabilities(corrected, thresholds)
    assert probability.shape == (5, 2, 5, 8, 8)
    assert torch.all(probability[:, :, 1:] <= probability[:, :, :-1])
    # A 20-mm margin should still have a usable gradient for overconfident
    # false alarms; the former 1-mm kernel was effectively saturated here.
    high_members = torch.full((46, 1, 10, 1, 1), 65./7.,
                              requires_grad=True)
    high_thresholds = torch.full((5, 1, 5, 1, 1), 45.)
    high_probability = window_probabilities(
        high_members, high_thresholds, bandwidth_mm=5.,
        spread_fraction=.25)[0][0, 0, 0, 0, 0]
    assert high_probability < .99
    high_probability.backward()
    first_window_start = RISK_WINDOWS[0][0]
    assert high_members.grad[first_window_start, 0, 0, 0, 0] > 1e-4
    assert high_members.grad[0, 0, 0, 0, 0] == 0
    score = empirical_crps(windows, torch.full_like(windows[:, :, :1], 15.)).mean()
    score.backward()
    assert model.net[-1].weight.grad is not None
    assert torch.isfinite(model.net[-1].weight.grad).all()
    assert amount.grad is not None and torch.count_nonzero(amount.grad) > 0
    # Exercise the actual default member path through the dual decoder,
    # risk output, training loss and inference. A standalone head test cannot
    # catch wrong legacy risk-head input channels.
    h = w = 16
    thresholds = torch.arange(len(RISK_QUANTILES)).float().view(
        1, 1, -1, 1, 1).expand(
            RISK_SEASON_BINS, len(RISK_WINDOWS), -1, h, w).clone() + 10
    full = DeterministicCorrection(
        simple_unet_dim=8, n_ensemble_channels=44,
        n_tp_members=10, n_auxiliary_channels=34,
        norm_type='group', temporal_enabled=True, dual_decoder=True,
        weekly_allocation_enabled=True, weekly_conditioning_enabled=True,
        allocation_reweighting_enabled=True, lead_adaptive_enabled=True,
        member_correction_enabled=True, risk_thresholds=thresholds,
        member_probability_bandwidth_mm=5.,
        member_probability_spread_fraction=.25,
        subseasonal_strong_amount_loss_weight=.12,
        forecast_min=0., forecast_max=40.,
        mean_land_mask=torch.ones(h, w).tolist(),
        split_mean=True, freeze_mean_head=True,
        confidence_gate_enabled=False, decomposition_loss_weight=0.,
        confidence_loss_weight=0., risk_rank_loss_weight=0.)
    forecast = torch.rand(46, 1, 44, h, w)
    raw_members = torch.rand(46, 1, 10, h, w) * 5
    truth = torch.rand(46, 1, 1, h, w) * 6
    baseline = raw_members.mean(2, keepdim=True) / 20 - 1
    context = torch.zeros(46, 1, 13, h, w)
    context[:, :, 1] = 1
    residual = full.sample(forecast, 46, baseline_norm=baseline,
                           forecast_context=context,
                           raw_ensemble_mm=raw_members)
    assert residual.shape == (46, 1, 1, h, w)
    assert full.diagnostic_corrected_members.shape == (46, 1, 10, h, w)
    assert full.diagnostic_corrected_members.min() >= 0
    amount_from_residual = full._denormalize_forecast(
        baseline + full.decode_residual_prediction(residual)).clamp_min(0)
    torch.testing.assert_close(
        torch.from_numpy(full.diagnostic_corrected_members).mean(2, keepdim=True),
        amount_from_residual.cpu(), atol=1e-3, rtol=1e-5)
    full.train()
    loss = full(torch.zeros_like(truth), cond_video=forecast,
                baseline_video=baseline, raw_truth_mm=truth,
                raw_ensemble_mm=raw_members, forecast_context=context,
                land_mask=torch.ones(1, h, w),
                clim_truth_mm=torch.zeros_like(truth))
    assert torch.isfinite(loss)
    loss.backward()
    assert full.member_correction.net[-1].weight.grad is not None
    ordinal = DeterministicCorrection(
        simple_unet_dim=8, n_ensemble_channels=44,
        n_tp_members=10, n_auxiliary_channels=34,
        norm_type='group', temporal_enabled=True, dual_decoder=True,
        weekly_allocation_enabled=True, weekly_conditioning_enabled=True,
        allocation_reweighting_enabled=True, lead_adaptive_enabled=True,
        ordinal_distribution_enabled=True, risk_thresholds=thresholds,
        forecast_min=0., forecast_max=40.,
        mean_land_mask=torch.ones(h, w).tolist(), split_mean=True,
        freeze_mean_head=True, confidence_gate_enabled=False,
        decomposition_loss_weight=0., confidence_loss_weight=0.)
    ordinal.sample(forecast, 46, baseline_norm=baseline,
                   forecast_context=context, raw_ensemble_mm=raw_members)
    assert ordinal.diagnostic_window_probabilities.shape == (5, 1, 5, h, w)
    print('Member correction checks passed')


if __name__ == '__main__':
    main()
