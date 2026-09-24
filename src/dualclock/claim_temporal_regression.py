from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scipy.special import log_ndtr

from .claim_model import Prediction, _feature_sequence

from .io import read_json, write_json

TEMPORAL_REGRESSION_VERSION = "source_gaussian_version_duration_v1"

FEATURE_INDICES = (63, 64, 65, 66, 59, 60, 61, 70)

FEATURE_NAMES = (
    "short_time_cue_count_over_4",
    "deliberation_cue_count_over_4",
    "checking_cue_count_over_4",
    "affirmation_cue_count_over_4",
    "repair_marker_count_over_4",
    "hesitation_count_over_4",
    "prefix_token_count_over_100",
    "timing_cue_ever_seen",
)

def retained_version_ages(trace):
    """Full causal clock: missing/blank values retain; changed nonempty values reset."""
    ages = np.zeros(len(trace.observations), dtype=np.float64)
    retained = None
    arrived = None
    previous_time = -np.inf
    for i, observation in enumerate(trace.observations):
        now = float(observation.time_s)
        if not np.isfinite(now) or now < previous_time:
            raise ValueError("version age requires finite nondecreasing observation times")
        current = observation.current_value
        if current and current.strip() and current != retained:
            retained, arrived = current, now
        ages[i] = 0.0 if arrived is None else now - arrived
        previous_time = now
    return ages

def causal_duration_features(trace):
    full = _feature_sequence(trace, text_features=True, semantic_features=True)
    if full.shape[1] != 71:
        raise ValueError("duration model expects the frozen 71-column causal feature contract")
    return full[:, FEATURE_INDICES].astype(np.float64)

def _normal_log_interval(lower, upper):
    """log(Phi(upper)-Phi(lower)), avoiding subtraction near the upper tail."""
    right = lower >= 0
    high = np.where(right, log_ndtr(-lower), log_ndtr(upper))
    low = np.where(right, log_ndtr(-upper), log_ndtr(lower))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return high + np.log(-np.expm1(np.minimum(0.0, low - high)))

def truncated_remaining_cdf(location, age, sigma, horizons, maximum_horizon):
    """Stable conditional normal CDF with exact zero and H endpoints."""
    location, age = np.broadcast_arrays(np.asarray(location, float), np.asarray(age, float))
    query = np.asarray(horizons, dtype=np.float64)
    if (
        not np.isfinite(location).all()
        or not np.isfinite(age).all()
        or np.any(age < 0)
        or not np.isfinite(sigma)
        or sigma <= 0
        or not np.isfinite(maximum_horizon)
        or maximum_horizon <= 0
        or query.ndim != 1
        or not len(query)
        or not np.isfinite(query).all()
        or np.any(np.diff(query) <= 0)
        or query[0] < 0
        or query[-1] > maximum_horizon
    ):
        raise ValueError("invalid Gaussian duration parameters or conditional CDF horizons")
    lower = (age - location) / sigma
    upper = (age + maximum_horizon - location) / sigma
    partial = (age[..., None] + query - location[..., None]) / sigma
    denominator = _normal_log_interval(lower, upper)
    numerator = _normal_log_interval(lower[..., None], partial)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        cdf = np.exp(np.minimum(0.0, numerator - denominator[..., None]))
        width = maximum_horizon / sigma
        # Bound the change of log normal density across the entire interval.
        # When it is negligible, the conditional law is uniform. This also
        # avoids catastrophic CDF cancellation for sigma=1e16 or larger.
        nearly_uniform = np.abs(lower) * width + 0.5 * width * width <= 1e-12
        cdf = np.where(nearly_uniform[..., None], query / maximum_horizon, cdf)
    # At unrepresentable extreme tails the truncated law approaches the nearest
    # interval endpoint. Ordinary tails use the log-CDF difference above.
    endpoint_limit = (location <= age).astype(float)[..., None]
    cdf = np.where(np.isfinite(cdf), cdf, endpoint_limit)
    cdf[..., query == 0] = 0.0
    cdf[..., query == maximum_horizon] = 1.0
    return np.maximum.accumulate(np.clip(cdf, 0.0, 1.0), axis=-1)

@dataclass
class TemporalRegressionModel:
    feature_mean: np.ndarray
    feature_std: np.ndarray
    coefficients: np.ndarray
    intercept: float
    sigma_s: float
    alpha: float
    scale_multiplier: float
    horizons: tuple[float, ...]
    fit_report: dict

    def conditional_cdf(self, trace, horizons=None):
        features = causal_duration_features(trace)
        location = (
            self.intercept + ((features - self.feature_mean) / self.feature_std) @ self.coefficients
        )
        return truncated_remaining_cdf(
            location,
            retained_version_ages(trace),
            self.sigma_s,
            self.horizons if horizons is None else horizons,
            self.horizons[-1],
        )

    def save(self, path):
        write_json(
            path,
            {
                "version": TEMPORAL_REGRESSION_VERSION,
                "feature_indices": FEATURE_INDICES,
                "feature_names": FEATURE_NAMES,
                "feature_mean": self.feature_mean.tolist(),
                "feature_std": self.feature_std.tolist(),
                "coefficients": self.coefficients.tolist(),
                "intercept": self.intercept,
                "sigma_s": self.sigma_s,
                "alpha": self.alpha,
                "scale_multiplier": self.scale_multiplier,
                "horizons": self.horizons,
                "fit_report": self.fit_report,
            },
        )

def load_temporal_regression(path):
    data = read_json(path)
    if data.pop("version") != TEMPORAL_REGRESSION_VERSION:
        raise ValueError("unsupported temporal regression version")
    if tuple(data.pop("feature_indices")) != FEATURE_INDICES:
        raise ValueError("temporal regression feature-column contract changed")
    if tuple(data.pop("feature_names")) != FEATURE_NAMES:
        raise ValueError("temporal regression feature-name contract changed")
    for key in ("feature_mean", "feature_std", "coefficients"):
        data[key] = np.asarray(data[key], dtype=np.float64)
    data["horizons"] = tuple(data["horizons"])
    return TemporalRegressionModel(**data)

def replace_temporal_shape(model, traces, core_predictions):
    """Return fresh Predictions preserving every non-shape mass byte-for-byte."""
    output = {}
    for trace in traces:
        core = core_predictions[trace.trace_id]
        if core.horizons[-1] != model.horizons[-1]:
            raise ValueError("shape replacement and core total future mass must share H")
        if not np.array_equal(core.times, np.asarray([o.time_s for o in trace.observations])):
            raise ValueError("core predictions do not align with trace observations")
        cdf = model.conditional_cdf(trace, core.horizons)
        future = (core.future_cdf[:, -1:] * cdf).astype(core.future_cdf.dtype)
        future[:, -1] = core.future_cdf[:, -1]
        output[trace.trace_id] = Prediction(
            core.times.copy(),
            core.ongoing.copy(),
            future,
            core.terminal.copy(),
            core.horizons,
            core.tail.copy(),
            core.no_event.copy(),
        )
    return output
