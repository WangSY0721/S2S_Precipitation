"""Physical-loss tests run before cluster training."""
import torch
from modules.multiscale_losses import (
    accumulation_fss_loss, lead_weighted_tp_loss,
    multiquantile_strong_event_losses,
    strong_accumulation_amount_loss,
    weekly_mean_loss, soft_csi_loss)


def main():
    torch.set_num_threads(2)
    truth = torch.zeros(46, 1, 1, 2, 3)
    prediction = truth.clone()
    prediction[42:] = 2
    prediction.requires_grad_()
    mask = torch.ones(2, 3)
    mask[:, -1] = 0
    loss = weekly_mean_loss(prediction, truth, mask, scale_mm=2)
    torch.testing.assert_close(loss, torch.tensor(4/46))
    loss.backward()
    assert torch.all(prediction.grad[42:, ..., :2] > 0)
    assert torch.count_nonzero(prediction.grad[..., -1]) == 0
    assert weekly_mean_loss(truth, truth, mask) == 0
    corrupt = truth.clone()
    corrupt[..., -1] = 999
    torch.testing.assert_close(weekly_mean_loss(prediction, corrupt, mask, 2), loss)
    empty_loss = weekly_mean_loss(prediction, truth, torch.zeros_like(mask))
    assert empty_loss == 0
    obs = torch.tensor([[[[0., 6., 0.]]]])
    pred = torch.tensor([[[[2., 4., 200.]]]], requires_grad=True)
    event_mask = torch.tensor([[1., 1., 0.]])
    event_loss, score = soft_csi_loss(pred, obs, event_mask)
    event_loss.backward()
    assert pred.grad[0, 0, 0, 0] > 0, "False alarms should be reduced"
    assert pred.grad[0, 0, 0, 1] < 0, "Missed events should be increased"
    assert pred.grad[0, 0, 0, 2] == 0, "Ocean gradient must be zero"
    assert torch.isfinite(event_loss) and 0 <= score <= 1
    dry_loss, _ = soft_csi_loss(torch.full_like(obs, -10.), torch.zeros_like(obs), event_mask)
    assert torch.isfinite(dry_loss)
    cumulative_truth = torch.zeros(5, 1, 1, 4, 4)
    cumulative_truth[-1] = 20.
    local_p90 = torch.full_like(cumulative_truth, 30.)
    local_p90[-1] = 15.
    matched = accumulation_fss_loss(
        cumulative_truth, cumulative_truth, torch.ones(4, 4),
        strong_thresholds=local_p90)[0]
    missed = accumulation_fss_loss(
        torch.zeros_like(cumulative_truth), cumulative_truth,
        torch.ones(4, 4), strong_thresholds=local_p90)[0]
    assert matched < missed, 'Four-day tail must use its own P90 threshold'
    try:
        accumulation_fss_loss(cumulative_truth, cumulative_truth,
                              torch.ones(4, 4), strong_thresholds=local_p90[:4])
    except ValueError:
        pass
    else:
        raise AssertionError('Strong-event threshold shape mismatch must fail')
    strong_truth = torch.zeros(5, 1, 1, 2, 2)
    strong_truth[0, 0, 0, 0, 0] = 60.
    strong_prediction = torch.zeros_like(strong_truth, requires_grad=True)
    strong_thresholds = torch.full((5, 1, 2, 2, 2), 30.)
    strong_thresholds[:, :, 1] = 50.
    strong_loss = strong_accumulation_amount_loss(
        strong_prediction, strong_truth, strong_thresholds,
        torch.tensor([[1., 0.], [1., 1.]]), (1., 1., 1., 1., .25),
        (7, 7, 7, 7, 4))
    strong_loss.backward()
    assert strong_loss > 0
    assert strong_prediction.grad[0, 0, 0, 0, 0] < 0
    assert torch.count_nonzero(strong_prediction.grad[..., 1]) == 0
    event_truth = torch.zeros(5, 1, 1, 3, 3)
    event_truth[0, 0, 0, 1, 1] = 40.
    event_thresholds = torch.tensor([10., 20., 30., 35.]).view(
        1, 1, 4, 1, 1).expand(5, 1, 4, 3, 3)
    event_forecast = torch.zeros_like(event_truth)
    event_forecast[0, 0, 0, 0, 0] = 30.
    event_forecast.requires_grad_()
    csi, fss, _, _ = multiquantile_strong_event_losses(
        event_forecast, event_truth, event_thresholds, torch.ones(3, 3))
    csi_gradient = torch.autograd.grad(
        csi, event_forecast, retain_graph=True)[0]
    assert csi_gradient[0, 0, 0, 1, 1] < 0, 'CSI must raise a missed event'
    assert csi_gradient[0, 0, 0, 0, 0] > 0, 'CSI must suppress a false alarm'
    (csi + fss).backward()
    assert torch.isfinite(csi + fss)
    assert event_forecast.grad[0, 0, 0, 1, 1] < 0
    # FSS intentionally rewards near misses, so its gradient can oppose
    # pointwise CSI at the neighbouring false-alarm grid cell.
    better = event_truth.clone()
    good_csi, good_fss, _, _ = multiquantile_strong_event_losses(
        better, event_truth, event_thresholds, torch.ones(3, 3))
    assert good_csi < csi and good_fss < fss
    # Formula check: one lead, one hit, one correct negative.
    tp_truth = torch.tensor([[[[[2., 0.]]]]])
    tp_perfect = torch.tensor([[[[[2., 0.]]]]])
    tp_loss, tp_score = lead_weighted_tp_loss(
        tp_perfect, tp_truth, torch.ones(1, 2), temperature=20.)
    assert tp_score > .999 and tp_loss < .001
    tp_dry_loss, tp_dry_score = lead_weighted_tp_loss(
        torch.zeros_like(tp_truth), torch.zeros_like(tp_truth),
        torch.ones(1, 2), temperature=20.)
    torch.testing.assert_close(tp_dry_score, torch.tensor(.5), atol=1e-5, rtol=0)
    assert tp_dry_loss > 0, 'The supplied PC is accuracy, not precision'
    tp_pred = torch.tensor([[[[[.8, .3]]]]], requires_grad=True)
    tp_loss, _ = lead_weighted_tp_loss(
        tp_pred, tp_truth, torch.ones(1, 2), temperature=5.)
    tp_loss.backward()
    assert tp_pred.grad[0, 0, 0, 0, 0] < 0, 'A missed event needs a positive amount gradient'
    assert tp_pred.grad[0, 0, 0, 0, 1] > 0, 'A false alarm needs a negative amount gradient'
    # Later leads retain their own contingency scores and explicit weights.
    two_leads = torch.cat((tp_perfect, torch.zeros_like(tp_perfect)))
    _, weighted_score = lead_weighted_tp_loss(
        two_leads, tp_truth.expand_as(two_leads), torch.ones(1, 2),
        temperature=20., lead_weights=(1., .25))
    # TS_S=(1*1+.25*0)/1.25=.8; second-lead TS_syn=.8/1.8.
    expected_tp = (1. + .25*((.8/1.8 + .5)/2.))/1.25
    torch.testing.assert_close(weighted_score, torch.tensor(expected_tp),
                               atol=1e-5, rtol=0)
    print("MULTISCALE CHECK PASSED: partial-week weighting, masks, finite loss, hit/miss gradients")


if __name__ == "__main__":
    main()
