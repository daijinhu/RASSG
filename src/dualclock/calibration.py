"""Causal event-probability calibration."""
import json
import numpy as np
from scipy.special import expit
from .claim_model import Prediction, _feature_sequence


def predict_probability(path, trace):
    with open(path) as handle:
        model = json.load(handle)
    x = _feature_sequence(trace, text_features=True, semantic_features=True)
    mean, std, weights = (np.asarray(model[k]) for k in ("feature_mean", "feature_std", "coefficients"))
    if any(a.shape != (71,) for a in (mean, std, weights)) or np.any(std <= 0):
        raise ValueError("Invalid calibration feature contract")
    return expit(((x - mean) / std) @ weights + model["intercept"])


def rescale_event_mass(prediction, rho):
    """Preserve GRU event proportions and conditional timing, changing only rho.

    Exactly empty event/non-event components cannot be assigned positive mass:
    raise rather than invent a temporal shape or terminal/no-event allocation.
    Ratios are formed before multiplication to avoid overflow for tiny masses.
    Caller must supply a total-event forecast. A pure repair detector's p0-only
    output is semantically incompatible with this total future/ongoing rho.
    """
    rho = np.asarray(rho, dtype=float)
    if (
        rho.shape != prediction.ongoing.shape
        or not np.isfinite(rho).all()
        or np.any((rho < 0) | (rho > 1))
    ):
        raise ValueError("rho must be finite, aligned and in [0, 1]")
    cdf = np.asarray(prediction.future_cdf, dtype=float)
    masses = np.stack(
        [prediction.ongoing, cdf[:, -1], prediction.tail, prediction.terminal, prediction.no_event],
        axis=1,
    )
    if (
        not np.isfinite(masses).all()
        or np.any(masses < 0)
        or not np.isfinite(cdf).all()
        or np.any(cdf < 0)
        or np.any(np.diff(cdf, axis=1) < -1e-12)
        or not np.allclose(masses.sum(axis=1), 1, atol=2e-6, rtol=0)
    ):
        raise ValueError("Prediction must contain normalized nonnegative masses and monotone CDF")
    event, non_event = masses[:, :3].sum(axis=1), masses[:, 3:].sum(axis=1)
    if np.any((event == 0) & (rho > 0)) or np.any((non_event == 0) & (rho < 1)):
        raise ValueError(
            "cannot allocate mass to an exactly empty component without inventing proportions"
        )
    event_divisor = np.where(event > 0, event, 1)
    non_divisor = np.where(non_event > 0, non_event, 1)
    return Prediction(
        prediction.times.copy(),
        masses[:, 0] / event_divisor * rho,
        cdf / event_divisor[:, None] * rho[:, None],
        masses[:, 3] / non_divisor * (1 - rho),
        prediction.horizons,
        masses[:, 2] / event_divisor * rho,
        masses[:, 4] / non_divisor * (1 - rho),
    )
