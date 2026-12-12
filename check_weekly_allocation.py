"""CPU checks of physical consistency, train/infer agreement and gradient paths."""
import tempfile
from pathlib import Path
import torch
from modules.weekly_allocation import allocate_week
from modules.deterministic_correction import DeterministicCorrection
from data.deterministic_calibration import (
    apply_leadwise_hurdle_quantiles,
    fit_leadwise_hurdle_quantiles,
    serialize_calibration,
)


def main():
    torch.manual_seed(123)
    torch.set_num_threads(2)
    check_statistical_calibration()
    for days in (4, 7):
        base = torch.rand(days, 2, 1, 3, 4) * 6
        base[..., 0, 0] = 0
        zero = torch.zeros_like(base)
        identity, _ = allocate_week(base, zero[0], zero)
        torch.testing.assert_close(identity, base)
        corrected, mean = allocate_week(base, zero[0] + .5, torch.randn_like(base))
        assert torch.isfinite(corrected).all() and (corrected >= 0).all()
        torch.testing.assert_close(corrected.mean(0), mean)
        assert corrected[..., 0, 0].sum() > 0, 'Cannot create rain in dry weeks'
    kwargs = dict(simple_unet_dim=16, n_ensemble_channels=39, norm_type='group',
                  temporal_enabled=True, dual_decoder=True, split_mean=True,
                  freeze_mean_head=True, mean_land_mask=torch.ones(17, 19).tolist(),
                  member_set_attention_enabled=True, confidence_gate_enabled=False,
                  occurrence_residual_gate_enabled=False, decomposition_loss_weight=0.,
                  occurrence_loss_weight=0., dry_amount_loss_weight=0.,
                  wet_intensity_loss_weight=0., confidence_loss_weight=0.,
                  baseline_regret_loss_weight=0., weekly_allocation_enabled=True,
                  weekly_objective_enabled=True, weekly_loss_weight=.02,
                  event_loss_weight=.01, forecast_min=0., forecast_max=40.,
                  positive_residual_clip_value=2., negative_residual_clip_value=2.)
    model = DeterministicCorrection(**kwargs)
    forecast = torch.randn(11, 1, 39, 17, 19)
    physical_base = torch.rand(11, 1, 1, 17, 19) * 5
    physical_base[..., 0, 0] = 0
    baseline = physical_base / 20 - 1
    model.eval()
    initial = model.sample(forecast, 11, baseline_norm=baseline)
    torch.testing.assert_close(initial, torch.zeros_like(initial), atol=1e-6, rtol=0)
    truth = torch.rand_like(physical_base) * 7
    target = (truth - physical_base) / 40
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    mask = torch.ones(17, 19)
    mask[:, -1] = 0
    model.train()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = model(target, cond_video=forecast, baseline_video=baseline,
                     raw_truth_mm=truth, land_mask=mask, clim_truth_mm=torch.zeros_like(truth))
        assert torch.isfinite(loss)
        loss.backward()
        unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f'DDP would encounter unused parameters: {unused}'
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
    for group in ('week_amount', 'day_allocation', 'circulation_temporal', 'member_set_attention'):
        assert sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                   if group in n and p.grad is not None) > 0, group
    model.eval()
    expected = model.sample(forecast, 11, baseline_norm=baseline)
    means = model.simple_unet.weekly_means_live.detach().clone()
    # Network pads 17x19 to 32x32; compare only original cells.
    means = means[..., 7:24, 6:25]
    physical = physical_base + expected * 40
    assert physical.min() >= -1e-5
    torch.testing.assert_close(torch.stack([physical[:7].mean(0), physical[7:].mean(0)]),
                               means, atol=2e-5, rtol=1e-5)
    permuted = forecast.clone()
    permuted[:, :, :10] = forecast[:, :, torch.randperm(10)]
    torch.testing.assert_close(model.sample(permuted, 11, baseline_norm=baseline), expected,
                               atol=2e-6, rtol=2e-5)
    with torch.no_grad():
        loss1 = model(target, cond_video=forecast, baseline_video=baseline,
                      raw_truth_mm=truth, land_mask=mask)
        changed = truth.clone()
        changed[..., -1] = 1000
        loss2 = model(target, cond_video=forecast, baseline_video=baseline,
                      raw_truth_mm=changed, land_mask=mask)
        torch.testing.assert_close(loss1, loss2)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'weekly.pt'
        torch.save({'state': model.state_dict(), 'architecture': model.architecture_metadata()}, path)
        saved = torch.load(path, map_location='cpu', weights_only=False)
        restored_kwargs = dict(kwargs)
        restored_kwargs.update(saved['architecture'])
        restored = DeterministicCorrection(**restored_kwargs).eval()
        restored.load_state_dict(saved['state'], strict=True)
        torch.testing.assert_close(restored.sample(forecast, 11, baseline_norm=baseline), expected)
    full = torch.randn(46, 2, 39, 17, 19)
    full_base = torch.full((46, 2, 1, 17, 19), -.85)
    out = model.sample(full, 46, baseline_norm=full_base)
    assert out.shape == (46, 2, 1, 17, 19) and torch.isfinite(out).all()
    torch.testing.assert_close(model.sample(full, 7, baseline_norm=full_base), out[:7])
    changed_full = full.clone()
    changed_full[:, 0] += .5
    changed_out = model.sample(changed_full, 46, baseline_norm=full_base)
    torch.testing.assert_close(changed_out[:, 1], out[:, 1], atol=1e-6, rtol=1e-5)
    # A plain training-mode forward without padding must match the public inference path.
    padded = torch.randn(11, 1, 39, 32, 32)
    padded_base = torch.full((11, 1, 1, 32, 32), -.8)
    with torch.no_grad():
        direct = model._sequence_outputs(padded, baseline_norm=padded_base)[0]
    torch.testing.assert_close(direct, model.sample(padded, 11, baseline_norm=padded_base))
    print('WEEKLY ALLOCATION CHECK PASSED: zero identity, dry/partial weeks, physical consistency, '
          'two-step gradients, no unused parameters, permutation invariance, masking, reload')
    check_conditioned(kwargs)


def check_conditioned(kwargs):
    from datetime import datetime, timedelta
    from types import SimpleNamespace
    import numpy as np
    # Load lightweight data helpers without requiring netCDF4 in CPU-only checks.
    import importlib.util
    def load_helper(name):
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parent/'data'/f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    forecast_context = load_helper('forecast_context').forecast_context
    precipitation_collate_fn = load_helper('transposed_collate').precipitation_collate_fn
    from modules.validation_selection import ValidationSelector
    from modules.weekly_allocation import positive_amount
    negative = torch.tensor([-5., -1., 0., .01], requires_grad=True)
    positive_amount(negative).sum().backward()
    assert (negative.grad > 0).all(), 'Nonnegative output has a dead gradient'
    # A common allocation shift must not smear one wet day over dry days.
    peaked = torch.tensor([0., 0., 0., 0., 0., 0., 7.]).reshape(7, 1, 1, 1, 1)
    common = torch.full_like(peaked, 2.)
    redistributed, _ = allocate_week(peaked, torch.zeros_like(peaked[0]), common, smooth=True,
                                     support_preserving=True)
    torch.testing.assert_close(redistributed, peaked, atol=1e-6, rtol=0)
    intermittent = torch.tensor([0., .2, 0., 3., 0., 0., 1.]).reshape(7, 1, 1, 1, 1)
    unchanged, _ = allocate_week(intermittent, torch.zeros_like(intermittent[0]),
                                 torch.zeros_like(intermittent), smooth=True,
                                 support_preserving=True)
    torch.testing.assert_close(unchanged, intermittent, atol=1e-6, rtol=0)
    learned = torch.zeros_like(intermittent)
    learned[0] = 3.
    support_preserved, _ = allocate_week(
        intermittent, torch.zeros_like(intermittent[0]), learned, smooth=True,
        support_preserving=True)
    assert support_preserved[0].item() == 0, 'Reweighting created drizzle on a baseline-dry day'
    event_weight = torch.zeros_like(intermittent)
    event_weight[1] = 2.
    event_reweighted, event_mean = allocate_week(
        intermittent, torch.zeros_like(intermittent[0]), torch.zeros_like(intermittent),
        smooth=True, support_preserving=True, event_log_weight=event_weight)
    torch.testing.assert_close(event_reweighted.mean(0), event_mean)
    assert event_reweighted[1].item() > intermittent[1].item()
    birth = torch.zeros_like(intermittent)
    birth[0] = .1
    event_created, event_mean = allocate_week(
        intermittent, torch.zeros_like(intermittent[0]), torch.zeros_like(intermittent),
        smooth=True, support_preserving=True, event_birth_score=birth)
    assert event_created[0].item() > 0, 'Conditioned event evidence cannot create a missed event'
    torch.testing.assert_close(event_created.mean(0), event_mean)
    shrink = torch.zeros_like(intermittent)
    shrink[1] = .3
    support_pruned, hurdle_mean = allocate_week(
        intermittent, torch.zeros_like(intermittent[0]), torch.zeros_like(intermittent),
        smooth=True, support_preserving=True, support_shrink=shrink)
    assert support_pruned[1].item() == 0, 'Hurdle shrinkage did not remove weak-rain support'
    torch.testing.assert_close(support_pruned.mean(0), hurdle_mean)
    tail_weight = torch.zeros_like(intermittent)
    tail_weight[3] = 1.
    tail_concentrated, tail_mean = allocate_week(
        intermittent, torch.zeros_like(intermittent[0]), torch.zeros_like(intermittent),
        smooth=True, support_preserving=True, tail_log_weight=tail_weight)
    assert tail_concentrated[3].item() > intermittent[3].item()
    torch.testing.assert_close(tail_concentrated.mean(0), tail_mean)
    kwargs = dict(kwargs, weekly_conditioning_enabled=True,
                  allocation_reweighting_enabled=True,
                  allocation_support_preserving_enabled=True,
                  event_conditioned_allocation_enabled=True,
                  occurrence_log_weight_scale=2., heavy_log_weight_scale=.75,
                  event_birth_score_max_mm=.15,
                  hurdle_tail_allocation_enabled=True,
                  support_shrink_max_mm=.5, tail_concentration_scale=1.,
                  lead_correction_gating_enabled=True,
                  lead_correction_days=(1, 10, 20, 30, 46),
                  lead_correction_strengths=(.35, .4, .65, .85, 1.),
                  support_fraction_loss_weight=.02, daily_tail_mass_loss_weight=.02,
                  weekly_bias_anchor_enabled=True,
                  regional_mean_change_limit_mm=.03,
                  allocation_stability_loss_weight=.002,
                  weekly_csi5_loss_weight=.01, weekly_fss_loss_weight=.005,
                  weekly_tail_loss_weight=.01,
                  occurrence_loss_weight=.005, dry_amount_loss_weight=.002,
                  wet_intensity_loss_weight=.015)
    model = DeterministicCorrection(**kwargs)
    dates = [(datetime(2020, 2, 15) + timedelta(days=i)).strftime('%Y%m%d') for i in range(46)]
    physical_members = torch.rand(46, 10, 17, 19)*8
    physical_members[..., 0, 0] = 0
    context = forecast_context(dates, np.linspace(55, 15, 17), np.linspace(70, 140, 19), physical_members)
    assert context.shape == (46, 13, 17, 19)
    torch.testing.assert_close(context[:, 0].square()+context[:, 1].square(),
                               torch.ones_like(context[:, 0]))
    torch.testing.assert_close(context[:, 5], torch.log1p(physical_members.mean(1)))
    torch.testing.assert_close(context[:, 10], (physical_members >= .1).float().mean(1))
    torch.testing.assert_close(context, forecast_context(
        dates, np.linspace(55, 15, 17), np.linspace(70, 140, 19),
        physical_members[:, torch.randperm(10)]))
    eleven_fields = torch.cat((physical_members[:, :1] + 20, physical_members), dim=1)
    eleven_context = forecast_context(
        dates, np.linspace(55, 15, 17), np.linspace(70, 140, 19), eleven_fields)
    assert eleven_context.shape == context.shape
    torch.testing.assert_close(eleven_context[:, 5], torch.log1p(eleven_fields.mean(1)))
    torch.testing.assert_close(eleven_context[:, 10], (eleven_fields >= .1).float().mean(1))
    torch.testing.assert_close(eleven_context, forecast_context(
        dates, np.linspace(55, 15, 17), np.linspace(70, 140, 19),
        eleven_fields[:, torch.randperm(11)]))
    for invalid in (eleven_fields[:, :9], eleven_fields[:-1],
                    eleven_fields[..., :-1], eleven_fields[0]):
        try:
            forecast_context(dates, np.linspace(55, 15, 17), np.linspace(70, 140, 19), invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid EC field count/dates/grid/rank must fail')
    # The output anchor is the separately supplied deterministic forecast, not
    # the mean of the ten ensemble input channels.
    baseline = physical_members[:, :1]/20-1
    sample = dict(forecast=torch.cat((physical_members/20-1, torch.randn(46, 29, 17, 19)), 1),
                  baseline=baseline, raw_baseline=physical_members[:, :1],
                  raw_ensemble=physical_members,
                  raw_truth=torch.rand(46, 1, 17, 19)*8, raw_forecast=physical_members[:, :1],
                  truth=torch.rand(46, 1, 17, 19), forecast_context=context,
                  land_mask=torch.ones(17, 19), init_date='20200214', target_dates=dates)
    batch = precipitation_collate_fn([sample, sample])
    assert batch['forecast_context'].shape == (46, 2, 13, 17, 19)
    class Dataset:
        evaluation_split = 'validation'
        def __len__(self): return 1
        def __getitem__(self, index): return sample
        def denormalize(self, value, kind): return (value+1)*20
    with tempfile.TemporaryDirectory() as directory:
        trainer = SimpleNamespace(model=SimpleNamespace(module=model), val_dataset=Dataset(),
                                  results_folder=Path(directory))
        selector = ValidationSelector(trainer)
        assert (Path(directory)/'best_validation.pt').exists()
        # Exercise the actual validation prediction path, not only core.sample.
        assert np.isfinite(selector.evaluate(model)['all']['RMSE'])
    forecast = batch['forecast'][:, :1]
    base = batch['baseline'][:, :1]
    context = batch['forecast_context'][:, :1]
    truth = batch['raw_truth'][:, :1]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(2):
        optimizer.zero_grad()
        loss = model(torch.zeros_like(base), cond_video=forecast, baseline_video=base,
                     raw_truth_mm=truth, land_mask=torch.ones(17, 19), forecast_context=context)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.requires_grad)
        optimizer.step()
    assert 'allocation_stability_loss' in model._last_loss_dict
    assert 'weighted_weekly_structure_loss' in model._last_loss_dict
    for name in ('context_encoder', 'week_amount', 'day_allocation', 'circulation_temporal'):
        assert sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                   if name in n and p.grad is not None) > 0, name
    output = model.sample(forecast, 46, baseline_norm=base, forecast_context=context)
    for key in ('event_log_weight_abs', 'event_birth_score_mean_mm',
                'event_occurrence_probability_mean', 'event_heavy_probability_mean',
                'support_shrink_mean_mm', 'support_shrink_active_fraction',
                'tail_log_weight_abs', 'tail_log_weight_active_fraction',
                'lead_correction_strength_mean', 'lead_correction_strength_d1',
                'lead_correction_strength_d46'):
        assert key in model.simple_unet.last_decoder_components
    assert abs(float(model.simple_unet.last_decoder_components[
        'lead_correction_strength_d1']) - .35) < 1e-6
    assert abs(float(model.simple_unet.last_decoder_components[
        'lead_correction_strength_d46']) - 1.) < 1e-6
    torch.testing.assert_close(model.sample(forecast, 7, baseline_norm=base,
                                            forecast_context=context), output[:7])
    reconstructed = (base+1)*20 + output*40
    assert reconstructed.min() >= -1e-5
    means = model.simple_unet.weekly_means_live[..., 7:24, 6:25]
    torch.testing.assert_close(torch.stack([reconstructed[i:i+7].mean(0) for i in range(0, 46, 7)]),
                               means, atol=2e-5, rtol=1e-5)
    base_mm = (base+1)*20
    for start in range(0, 46, 7):
        change = reconstructed[start:start+7].mean(0) - base_mm[start:start+7].mean(0)
        assert change.mean().abs() <= .0301
    changed = forecast.clone()
    changed[:, :, :10] = forecast[:, :, torch.randperm(10)]
    torch.testing.assert_close(model.sample(changed, 46, baseline_norm=base, forecast_context=context),
                               output, atol=2e-6, rtol=2e-5)
    changed_context = context.clone()
    changed_context[:, :, :2] *= -1
    assert not torch.allclose(model.sample(forecast, 46, baseline_norm=base,
                                          forecast_context=changed_context), output)
    both = model.sample(batch['forecast'], 46, baseline_norm=batch['baseline'],
                        forecast_context=batch['forecast_context'])
    altered_context = batch['forecast_context'].clone()
    altered_context[:, 0, :2] *= -1
    altered = model.sample(batch['forecast'], 46, baseline_norm=batch['baseline'],
                           forecast_context=altered_context)
    torch.testing.assert_close(both[:, 1], altered[:, 1], atol=1e-6, rtol=1e-5)
    restored = DeterministicCorrection(**{**kwargs, **model.architecture_metadata()})
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored.sample(forecast, 46, baseline_norm=base, forecast_context=context), output)
    try:
        model.sample(forecast, 46, baseline_norm=base)
    except ValueError:
        pass
    else:
        raise AssertionError('Missing calendar context was silently accepted')
    print('CONDITIONED REWEIGHTING CHECK PASSED: event-conditioned mass allocation, calendar/grid collate, '
          'selector integration, 46 leads, finite gradients, stability loss, physical consistency, '
          'permutation, condition sensitivity, checkpoint reload')


def check_statistical_calibration():
    import numpy as np
    rng = np.random.default_rng(42)
    forecast, truth = [], []
    for lead in range(46):
        f = rng.gamma(1.3, 2.0 + lead/100, 2000).astype(np.float32)
        y = rng.gamma(1.0, 3.0 + lead/80, 2000).astype(np.float32)
        f[rng.random(len(f)) < .30] = 0
        y[rng.random(len(y)) < .52] = 0
        forecast.append([f])
        truth.append([y])
    calibration = fit_leadwise_hurdle_quantiles(forecast, truth)
    field = np.stack([values[0][:100].reshape(10, 10) for values in forecast])
    corrected = apply_leadwise_hurdle_quantiles(field, serialize_calibration(calibration))
    assert corrected.shape == field.shape and np.isfinite(corrected).all()
    assert np.all(corrected[field == 0] == 0), 'Statistical calibration created rain from exact dry cells'
    assert np.all((corrected == 0) | (corrected >= .1))


if __name__ == '__main__':
    main()
