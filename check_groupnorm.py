"""Small CPU smoke check, run before the expensive cluster training job."""
import torch
from modules.deterministic_correction import DeterministicCorrection


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    multivar = DeterministicCorrection(
        simple_unet_dim=16, n_ensemble_channels=39, norm_type='group', norm_groups=8)
    multivar.eval()
    fields = torch.randn(2, 1, 39, 27, 47)
    corrected = multivar.sample(fields, 2)
    assert corrected.shape == (2, 1, 1, 27, 47) and torch.isfinite(corrected).all()
    multivar.simple_unet(multivar._append_lead_time(torch.randn(1, 39, 32, 48), 0))[0].square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in multivar.parameters() if p.grad is not None)
    try:
        multivar.sample(fields[:, :, :10], 2)
    except ValueError:
        pass
    else:
        raise AssertionError("Channel mismatch must not be silently padded or truncated")
    del multivar
    model = DeterministicCorrection(simple_unet_dim=16, norm_type='group', norm_groups=8)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    assert any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())
    inputs = torch.randn(1, 11, 32, 48)
    model.train()
    train_output = model.simple_unet(inputs)[0]
    train_output.square().mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    model.eval()
    with torch.no_grad():
        eval_output = model.simple_unet(inputs)[0]
    torch.testing.assert_close(train_output.detach(), eval_output, rtol=1e-5, atol=1e-6)
    restored = DeterministicCorrection(simple_unet_dim=16, norm_type='group', norm_groups=8)
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored.simple_unet(inputs)[0], eval_output)
    # Zero heads must produce exactly zero residual for the real rectangular grid.
    with torch.no_grad():
        for branch in model.simple_unet.pimd.branches:
            branch.branch[-1].weight.zero_()
            branch.branch[-1].bias.zero_()
        frames = torch.randn(2, 1, 10, 27, 47)
        torch.testing.assert_close(model.sample(frames, 2), torch.zeros(2, 1, 1, 27, 47))
    from modules.validation_selection import metric_rows, summarize_rows, candidate_score
    import numpy as np
    truth = np.zeros((46, 5, 7), dtype=np.float32)
    truth[:, 2:4, 2:5] = 6
    mask = np.ones((5, 7), dtype=bool)
    perfect = summarize_rows(metric_rows(truth, truth, mask))
    assert perfect['MAE'] == 0 and perfect['CSI@0.1'] == 1 and perfect['FSS@9'] == 1
    wet = summarize_rows(metric_rows(truth+6, truth, mask))
    assert wet['bias'] == 6 and wet['CSI@0.1'] < 1
    candidate = {k: wet for k in ('day1_13', 'day14_46', 'all')}
    baseline = {k: perfect for k in candidate}
    _, reasons = candidate_score(candidate, baseline)
    assert reasons, 'Uniform rain must never pass validation selection'
    # Truth outside the land mask cannot affect any metric, including FSS.
    mask[0] = False
    corrupted = truth.copy()
    corrupted[:, 0] = 500
    np.testing.assert_allclose(metric_rows(truth, truth, mask), metric_rows(truth, corrupted, mask))
    from modules.deterministic_correction import regional_bias_loss
    prediction = torch.tensor([[[[2., 99.]]], [[[0., 99.]]]], requires_grad=True)
    target = torch.ones_like(prediction)
    loss, bias = regional_bias_loss(prediction, target, torch.tensor([[1., 0.]]), 5.)
    torch.testing.assert_close(loss, torch.tensor(0.04))
    torch.testing.assert_close(bias, torch.tensor(0.))
    loss.backward()
    assert prediction.grad[0,0,0,0] > 0 and prediction.grad[1,0,0,0] < 0
    assert torch.count_nonzero(prediction.grad[:,:,:,1]) == 0
    zero_loss, _ = regional_bias_loss(target, target, None, 5.)
    assert zero_loss == 0
    # Exercise real torch checkpoint IO: a rejected learned model must survive.
    from modules.validation_selection import ValidationSelector
    from types import SimpleNamespace
    from pathlib import Path
    import tempfile
    toy = torch.nn.Linear(1, 1)
    toy.norm_type, toy.norm_groups = 'group', 8
    with tempfile.TemporaryDirectory(prefix='s2s_checkpoint_smoke_') as tmp:
        selector = object.__new__(ValidationSelector)
        selector.trainer = SimpleNamespace(model=SimpleNamespace(module=toy), results_folder=Path(tmp))
        selector.config = SimpleNamespace(target_schema='ensemble_direct_v1', train_end_date='20191231',
            validation_end_date='20211231', bias_loss_weight=.05, bias_loss_scale_mm=5.)
        selector.indices, selector.history = [0], []
        selector.best_score, selector.best_candidate_score = 0., None
        selector.baseline = baseline
        with torch.no_grad():
            toy.weight.zero_()
        selector.save(0, False, baseline, kind='ensemble_fallback', score=0.)
        with torch.no_grad():
            toy.weight.fill_(1.)
        selector.evaluate = lambda model: candidate
        selector.check(500)
        # This checkpoint was just created by this test and contains NumPy metadata.
        saved = torch.load(Path(tmp)/'best_candidate.pt', map_location='cpu', weights_only=False)
        assert saved['step'] == 500 and saved['selection']['kind'] == 'research_candidate'
        assert not saved['selection']['learned_improvement']
        assert saved['model']['weight'].item() == 1.
        assert torch.load(Path(tmp)/'last_trained.pt', map_location='cpu', weights_only=False)['model']['weight'].item() == 1.
        assert torch.load(Path(tmp)/'best_validation.pt', map_location='cpu', weights_only=False)['model']['weight'].item() == 0.
    print('[CHECK PASSED] GroupNorm covers backbone/PIMD; gradients finite; train/eval and state reload agree.')
    print('[CHECK PASSED] Zero residual identity, metrics, land masking and wet-bias rejection.')
    print('[CHECK PASSED] Bias loss gradients correct; opposite sample biases do not cancel; ocean excluded.')
    print('[CHECK PASSED] Rejected candidate/last weights saved separately from zero fallback.')


if __name__ == '__main__':
    main()
