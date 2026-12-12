"""Training-only statistical calibration for the deterministic TP anchor.

The calibration is deliberately small and transparent: each lead has a
wet-frequency-matching cutoff followed by empirical quantile mapping of
positive amounts.  Parameters are smoothed along lead time and then frozen for
validation/test use.  No validation or test observations enter the fit.
"""
import numpy as np


QUANTILE_PROBABILITIES = np.asarray(
    [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995],
    dtype=np.float64,
)


def _smooth_leads(values, window):
    values = np.asarray(values, dtype=np.float64)
    if window <= 1 or len(values) <= 1:
        return values
    radius = window // 2
    result = np.empty_like(values)
    for lead in range(len(values)):
        start, stop = max(0, lead - radius), min(len(values), lead + radius + 1)
        result[lead] = np.nanmedian(values[start:stop], axis=0)
    return result


def _strictly_increasing(values, epsilon=1e-4):
    values = np.asarray(values, dtype=np.float64).copy()
    for index in range(1, len(values)):
        values[index] = max(values[index], values[index - 1] + epsilon)
    return values


def fit_leadwise_hurdle_quantiles(
    forecast_samples,
    truth_samples,
    *,
    wet_threshold=0.1,
    smoothing_window=7,
):
    """Fit lead-dependent occurrence and conditional-amount calibration.

    ``forecast_samples`` and ``truth_samples`` are lists (one list per lead)
    containing paired one-dimensional land-point arrays from training data.
    """
    if len(forecast_samples) != len(truth_samples) or not forecast_samples:
        raise ValueError("Forecast/truth calibration leads must align and be nonempty")
    n_leads = len(forecast_samples)
    n_quantiles = len(QUANTILE_PROBABILITIES)
    cutoffs = np.zeros(n_leads, dtype=np.float64)
    forecast_quantiles = np.zeros((n_leads, n_quantiles), dtype=np.float64)
    truth_quantiles = np.zeros_like(forecast_quantiles)
    truth_wet_fraction = np.zeros(n_leads, dtype=np.float64)
    sample_counts = np.zeros(n_leads, dtype=np.int64)

    for lead in range(n_leads):
        if not forecast_samples[lead] or not truth_samples[lead]:
            raise ValueError(f"Missing deterministic calibration values at lead {lead + 1}")
        forecast = np.concatenate(forecast_samples[lead]).astype(np.float64, copy=False)
        truth = np.concatenate(truth_samples[lead]).astype(np.float64, copy=False)
        valid = np.isfinite(forecast) & np.isfinite(truth)
        forecast, truth = forecast[valid], truth[valid]
        if forecast.size < 100:
            raise ValueError(f"Insufficient deterministic calibration values at lead {lead + 1}")
        sample_counts[lead] = forecast.size
        wet_fraction = float(np.mean(truth >= wet_threshold))
        truth_wet_fraction[lead] = wet_fraction
        cutoff = float(np.quantile(forecast, np.clip(1.0 - wet_fraction, 0.0, 1.0)))
        cutoffs[lead] = max(0.0, cutoff)
        forecast_wet = forecast[forecast > cutoffs[lead]]
        truth_wet = truth[truth >= wet_threshold]
        if forecast_wet.size < 50 or truth_wet.size < 50:
            raise ValueError(f"Insufficient wet calibration values at lead {lead + 1}")
        forecast_quantiles[lead] = np.quantile(forecast_wet, QUANTILE_PROBABILITIES)
        truth_quantiles[lead] = np.quantile(truth_wet, QUANTILE_PROBABILITIES)

    cutoffs = _smooth_leads(cutoffs, smoothing_window)
    forecast_quantiles = _smooth_leads(forecast_quantiles, smoothing_window)
    truth_quantiles = _smooth_leads(truth_quantiles, smoothing_window)
    truth_wet_fraction = _smooth_leads(truth_wet_fraction, smoothing_window)
    for lead in range(n_leads):
        # Independent robust smoothing can very slightly invert the occurrence
        # cutoff and the first wet-amount knot. Keep the hurdle boundary below
        # the conditional mapping domain instead of collapsing all source knots.
        cutoffs[lead] = min(cutoffs[lead], forecast_quantiles[lead, 0])
        forecast_quantiles[lead, 0] = max(forecast_quantiles[lead, 0], cutoffs[lead])
        forecast_quantiles[lead] = _strictly_increasing(forecast_quantiles[lead])
        truth_quantiles[lead] = np.maximum.accumulate(
            np.maximum(truth_quantiles[lead], wet_threshold)
        )

    return {
        "version": "leadwise_hurdle_quantile_v1",
        "wet_threshold": float(wet_threshold),
        "smoothing_window": int(smoothing_window),
        "probabilities": QUANTILE_PROBABILITIES.astype(np.float32),
        "cutoffs": cutoffs.astype(np.float32),
        "forecast_quantiles": forecast_quantiles.astype(np.float32),
        "truth_quantiles": truth_quantiles.astype(np.float32),
        "truth_wet_fraction": truth_wet_fraction.astype(np.float32),
        "sample_counts": sample_counts,
    }


def validate_calibration(calibration, n_leads=None):
    required = (
        "wet_threshold",
        "probabilities",
        "cutoffs",
        "forecast_quantiles",
        "truth_quantiles",
    )
    if calibration is None or any(key not in calibration for key in required):
        raise ValueError("Missing deterministic calibration fields")
    cutoffs = np.asarray(calibration["cutoffs"], dtype=np.float32)
    forecast_quantiles = np.asarray(calibration["forecast_quantiles"], dtype=np.float32)
    truth_quantiles = np.asarray(calibration["truth_quantiles"], dtype=np.float32)
    probabilities = np.asarray(calibration["probabilities"], dtype=np.float32)
    if n_leads is not None and len(cutoffs) != n_leads:
        raise ValueError(f"Calibration has {len(cutoffs)} leads; expected {n_leads}")
    if forecast_quantiles.shape != truth_quantiles.shape:
        raise ValueError("Forecast/truth calibration quantiles do not align")
    if forecast_quantiles.shape != (len(cutoffs), len(probabilities)):
        raise ValueError("Invalid calibration quantile shape")
    if not all(np.all(np.isfinite(value)) for value in (
            cutoffs, forecast_quantiles, truth_quantiles, probabilities)):
        raise ValueError("Nonfinite deterministic calibration parameters")
    return {
        **calibration,
        "wet_threshold": float(calibration["wet_threshold"]),
        "probabilities": probabilities,
        "cutoffs": cutoffs,
        "forecast_quantiles": forecast_quantiles,
        "truth_quantiles": truth_quantiles,
        "truth_wet_fraction": np.asarray(
            calibration.get("truth_wet_fraction", np.full(len(cutoffs), np.nan)),
            dtype=np.float32,
        ),
        "sample_counts": np.asarray(
            calibration.get("sample_counts", np.zeros(len(cutoffs))), dtype=np.int64
        ),
    }


def serialize_calibration(calibration):
    calibration = validate_calibration(calibration)
    result = {}
    for key, value in calibration.items():
        result[key] = value.tolist() if isinstance(value, np.ndarray) else value
    return result


def apply_leadwise_hurdle_quantiles(forecast, calibration):
    """Apply frozen calibration to ``(lead, lat, lon)`` deterministic TP."""
    forecast = np.asarray(forecast, dtype=np.float32)
    if forecast.ndim != 3:
        raise ValueError(f"Expected deterministic forecast (lead,lat,lon), got {forecast.shape}")
    calibration = validate_calibration(calibration, n_leads=forecast.shape[0])
    result = np.zeros_like(forecast)
    for lead in range(forecast.shape[0]):
        source = np.maximum(forecast[lead], 0.0)
        # Strict comparison is important when the fitted cutoff is zero: raw
        # deterministic dry cells must stay exactly dry.
        wet = source > calibration["cutoffs"][lead]
        if not np.any(wet):
            continue
        x = calibration["forecast_quantiles"][lead]
        y = calibration["truth_quantiles"][lead]
        values = source[wet]
        mapped = np.interp(values, x, y)
        # Linear upper-tail extrapolation avoids capping unseen extremes.
        upper = values > x[-1]
        if np.any(upper):
            slope = np.clip((y[-1] - y[-2]) / max(float(x[-1] - x[-2]), 1e-4), 0.25, 4.0)
            mapped[upper] = y[-1] + slope * (values[upper] - x[-1])
        result[lead, wet] = np.maximum(mapped, calibration["wet_threshold"])
    return result.astype(np.float32)
