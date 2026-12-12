"""CPU preflight: temporal dependence, batch isolation, supervised backward, reload."""
import tempfile
from pathlib import Path
import torch
from modules.deterministic_correction import DeterministicCorrection


def main():
    torch.set_num_threads(2)
    torch.manual_seed(123)
    kwargs = dict(simple_unet_dim=16, n_ensemble_channels=10, norm_type="group",
                  temporal_enabled=True, weekly_enabled=False, split_mean=True,
                  mean_land_mask=torch.ones(27, 47).tolist(),
                  physical_event_objective="soft_csi", forecast_min=0., forecast_max=40.,
                  positive_residual_clip_value=2., negative_residual_clip_value=2.)
    model = DeterministicCorrection(**kwargs).eval()
    frames = torch.randn(46, 2, 10, 27, 47)
    original = model.sample(frames, 46)
    # Spatial component has zero land mean; mean head determines pre-decode mean.
    with torch.no_grad():
        model.simple_unet.mean_head.bias.fill_(.25)
        centered = model.sample(frames[:, :1], 46)
        torch.testing.assert_close(centered.mean((-2, -1)), torch.full((46, 1, 1), .25),
                                   atol=1e-5, rtol=1e-5)
        model.simple_unet.mean_head.bias.zero_()
    assert original.shape == (46, 2, 1, 27, 47) and torch.isfinite(original).all()
    changed = frames.clone()
    changed[20, 0] += torch.randn_like(changed[20, 0]) * 3
    altered = model.sample(changed, 46)
    assert (altered[21, 0] - original[21, 0]).abs().max() > 1e-8, "No cross-lead dependence"
    torch.testing.assert_close(altered[:, 1], original[:, 1], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(model.sample(frames[:, :1], 46)[:, 0], original[:, 0],
                               atol=1e-5, rtol=1e-4)
    # Forward loss uses padded full sequence; zero regression heads preserve baseline.
    for branch in model.simple_unet.pimd.branches:
        torch.nn.init.zeros_(branch.branch[-1].weight)
        torch.nn.init.zeros_(branch.branch[-1].bias)
    torch.testing.assert_close(model.sample(frames[:, :1], 46), torch.zeros(46, 1, 1, 27, 47))
    model.train()
    short = frames[:5, :1]
    targets = torch.randn(5, 1, 1, 27, 47) * .1
    truth = torch.rand_like(targets) * 8
    mask = torch.ones(27, 47)
    mask[:, -1] = 0
    baseline = torch.full_like(targets, -.8)
    def loss_for(obs):
        return model(targets, cond_video=short, raw_truth_mm=obs,
                     baseline_video=baseline, land_mask=mask)
    loss = loss_for(truth)
    assert torch.isfinite(loss) and model._last_loss_dict["event_bce_loss"] > 0
    loss.backward()
    # Zero output weights learn first; upstream dependence is checked after an update.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for name in ("mean_head", "event_head"):
        grads = [p.grad for n, p in model.named_parameters() if name in n and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0, f"No gradient in {name}"
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss_for(truth).backward()
    temporal_grads = [p.grad for n, p in model.named_parameters()
                      if 'temporal' in n and p.grad is not None]
    assert temporal_grads and all(torch.isfinite(g).all() for g in temporal_grads)
    assert sum(g.abs().sum().item() for g in temporal_grads) > 0
    model.eval()
    with torch.no_grad():
        corrupted = truth.clone()
        corrupted[..., -1] = 999
        torch.testing.assert_close(loss_for(corrupted), loss_for(truth))
        padded = torch.randn(5, 1, 10, 32, 48)
        _, _, logits = model._sequence_outputs(padded)
        assert torch.all(logits[:, :, 0] >= logits[:, :, 1])
        assert torch.all(logits[:, :, 1] >= logits[:, :, 2])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "roundtrip.pt"
        torch.save({"model": model.state_dict(), "architecture": model.architecture_metadata()}, path)
        saved = torch.load(path, map_location="cpu")
        restored_kwargs = dict(kwargs)
        restored_kwargs.update(saved["architecture"])
        restored = DeterministicCorrection(**restored_kwargs).eval()
        restored.load_state_dict(saved["model"], strict=True)
        torch.testing.assert_close(restored.sample(short, 5), model.sample(short, 5))
    frozen = DeterministicCorrection(**kwargs, freeze_mean_head=True).train()
    assert all(not p.requires_grad for p in frozen.simple_unet.mean_head.parameters())
    optimizer = torch.optim.AdamW((p for p in frozen.parameters() if p.requires_grad), lr=1e-3)
    # sample() deliberately disables autograd; exercise the real training path.
    optimizer.zero_grad(set_to_none=True)
    frozen_loss = frozen(targets, cond_video=short, raw_truth_mm=truth,
                         baseline_video=baseline, land_mask=mask)
    assert frozen_loss.requires_grad and torch.isfinite(frozen_loss)
    frozen_loss.backward()
    assert all(p.grad is None for p in frozen.simple_unet.mean_head.parameters())
    trainable_grads = [p.grad for p in frozen.parameters() if p.requires_grad and p.grad is not None]
    assert trainable_grads and all(torch.isfinite(g).all() for g in trainable_grads)
    assert any(torch.count_nonzero(g).item() for g in trainable_grads), "No training gradient"
    optimizer.step()
    frozen.eval()
    assert not frozen.sample(short, 5).requires_grad, "Inference must remain gradient-free"
    torch.testing.assert_close(frozen.sample(short, 5).mean((-2, -1)),
                               torch.zeros(5, 1, 1), atol=1e-5, rtol=0)
    assert all(torch.count_nonzero(p).item() == 0 for p in frozen.simple_unet.mean_head.parameters())
    assert frozen.architecture_metadata()['freeze_mean_head']
    dual_kwargs = dict(kwargs, n_ensemble_channels=39, dual_decoder=True,
                       freeze_mean_head=True,
                       n_tp_members=10, n_auxiliary_channels=29,
                       occurrence_residual_gate_enabled=True,
                       occurrence_gate_power=2.0, dry_amount_loss_weight=.03,
                       confidence_oracle_temperature=.002,
                       confidence_oracle_margin=.0005,
                       member_set_attention_enabled=True,
                       member_attention_heads=4,
                       baseline_regret_loss_weight=.03,
                       baseline_regret_margin=.0005,
                       baseline_regret_temperature=.002)
    dual = DeterministicCorrection(**dual_kwargs).eval()
    multivar = torch.randn(5, 1, 39, 27, 47)
    dual_output = dual.sample(multivar, 5)
    # The calibrated occurrence gate suppresses only rain-adding residuals.
    with torch.no_grad():
        for branch in dual.simple_unet.pimd.branches:
            branch.branch[-1].weight.zero_()
            branch.branch[-1].bias.zero_()
        dual.simple_unet.circulation_residual_head.weight.zero_()
        dual.simple_unet.circulation_residual_head.bias.zero_()
        dual.simple_unet.confidence_gate_enabled = False
        dual.simple_unet.mean_head.bias.fill_(.2)
        dual.simple_unet.occurrence_residual_gate_enabled = False
        positive_raw = dual.sample(multivar, 5)
        dual.simple_unet.occurrence_residual_gate_enabled = True
        dual.simple_unet.event_head.bias[0] = -20
        positive_dry = dual.sample(multivar, 5)
        dual.simple_unet.event_head.bias[0] = 20
        positive_wet = dual.sample(multivar, 5)
        assert positive_dry.abs().max() < 1e-6
        torch.testing.assert_close(positive_wet, positive_raw, atol=1e-6, rtol=1e-5)
        dual.simple_unet.mean_head.bias.fill_(-.2)
        dual.simple_unet.event_head.bias[0] = -20
        negative_gated = dual.sample(multivar, 5)
        dual.simple_unet.occurrence_residual_gate_enabled = False
        negative_raw = dual.sample(multivar, 5)
        torch.testing.assert_close(negative_gated, negative_raw, atol=1e-6, rtol=1e-5)
        dual.simple_unet.mean_head.bias.zero_()
        dual.simple_unet.event_head.bias.zero_()
        dual.simple_unet.confidence_gate_enabled = True
        dual.simple_unet.occurrence_residual_gate_enabled = True
    torch.testing.assert_close(dual.sample(multivar, 5), torch.zeros_like(targets))
    with torch.no_grad():
        _, _, base_events = dual._sequence_outputs(multivar)
        changed_aux = multivar.clone()
        changed_aux[:, :, 10:] += torch.randn_like(changed_aux[:, :, 10:]) * .5
        _, _, changed_events = dual._sequence_outputs(changed_aux)
        # Both event heads are deliberately zero: initial logits must be constant.
        torch.testing.assert_close(changed_events, base_events)
    dual.train()
    dual_optimizer = torch.optim.AdamW(
        (p for p in dual.parameters() if p.requires_grad), lr=1e-3)
    dual.zero_grad(set_to_none=True)
    dual_loss = dual(targets, cond_video=multivar, raw_truth_mm=truth,
                     baseline_video=baseline, land_mask=mask)
    assert dual._last_loss_dict['local_component_loss'] >= 0
    assert dual._last_loss_dict['circulation_component_loss'] >= 0
    assert dual._last_loss_dict['weighted_decomposition_loss'] >= 0
    assert 0 <= dual._last_loss_dict['event_soft_pod'] <= 1
    assert dual._last_loss_dict['occurrence_tversky_loss'] >= 0
    assert dual._last_loss_dict['dry_amount_loss'] >= 0
    assert dual._last_loss_dict['wet_intensity_loss'] >= 0
    assert dual._last_loss_dict['confidence_loss'] >= 0
    assert dual._last_loss_dict['baseline_regret_loss'] >= 0
    assert 0 <= dual._last_loss_dict['baseline_regret_violation_fraction'] <= 1
    assert 0 <= dual._last_loss_dict['confidence_mean'] <= 1
    assert torch.isfinite(dual_loss)
    dual_loss.backward()
    for name in ('circulation_residual_head', 'circulation_event_head', 'event_head'):
        grads = [p.grad for n, p in dual.named_parameters() if name in n and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), f'Bad initial gradients in {name}'
        assert sum(g.abs().sum().item() for g in grads) > 0, f'No initial gradient in {name}'
    dual_optimizer.step()
    dual_optimizer.zero_grad(set_to_none=True)
    # Once the zero heads have learned, gradients must reach both full decoders.
    trained_loss = dual(targets, cond_video=multivar, raw_truth_mm=truth,
                        baseline_video=baseline, land_mask=mask)
    assert torch.isfinite(trained_loss)
    trained_loss.backward()
    for name in ('member_encoder', 'member_set_attention', 'member_query',
                 'circulation_up', 'circulation_temporal',
                 'circulation_residual_head', 'circulation_event_head'):
        grads = [p.grad for n,p in dual.named_parameters() if name in n and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), f'Bad gradients in {name}'
        assert sum(g.abs().sum().item() for g in grads)>0, f'No gradient in {name}'
    confidence_grads = [p.grad for n,p in dual.named_parameters()
                        if 'confidence_head' in n and p.grad is not None]
    assert confidence_grads and sum(g.abs().sum().item() for g in confidence_grads) > 0
    dual.eval()
    dual_output = dual.sample(multivar, 5)
    assert dual_output.abs().max() > 1e-8, 'Training failed to leave the ensemble baseline'
    permuted = multivar.clone()
    permuted[:, :, :10] = multivar[:, :, torch.randperm(10)]
    torch.testing.assert_close(dual.sample(permuted, 5), dual_output, atol=2e-6, rtol=2e-5)
    with torch.no_grad():
        _, _, base_events = dual._sequence_outputs(multivar)
        _, _, changed_events = dual._sequence_outputs(changed_aux)
        assert not torch.allclose(changed_events, base_events), 'Trained circulation decoder ignores auxiliaries'
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'dual.pt'
        torch.save({'model':dual.state_dict(),'architecture':dual.architecture_metadata()},path)
        saved = torch.load(path,map_location='cpu')
        restored_kwargs = dict(kwargs, n_ensemble_channels=39)
        restored_kwargs.update(saved['architecture'])
        reloaded = DeterministicCorrection(**restored_kwargs).eval()
        reloaded.load_state_dict(saved['model'],strict=True)
        torch.testing.assert_close(reloaded.sample(multivar,5),dual_output)
    # The production schema adds five constant climate channels after the
    # 29 atmospheric fields; the dual circulation encoder must accept 34.
    extended_kwargs = dict(dual_kwargs, n_ensemble_channels=44,
                           n_auxiliary_channels=34)
    extended = DeterministicCorrection(**extended_kwargs).eval()
    with torch.no_grad():
        extended_output = extended.sample(torch.randn(2, 1, 44, 27, 47), 2)
    assert extended_output.shape == (2, 1, 1, 27, 47)
    print("TEMPORAL CHECK PASSED: frozen mean head; 46 leads; cross-lead influence; batch isolation; "
          "zero identity; event/TCN gradients; ocean masking; ordered events; checkpoint reload; "
          "39/44-channel independent encoders/decoders; TP permutation invariance; "
          "lead/grid-conditioned member set attention; smooth baseline regret; "
          "circulation background/event supervision; calibrated positive-residual gate")


if __name__ == "__main__":
    main()
