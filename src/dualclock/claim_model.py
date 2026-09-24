from __future__ import annotations

import copy

import hashlib

import json

import math

import re

from dataclasses import asdict, dataclass

from pathlib import Path

from typing import Any

import numpy as np

from .model import require_torch

from .schema import Trace, validate_trace_sources

from .survival_events import EVENT_LABEL_VERSION

from .survival_gate import _rassg_sequence, validate_training_provenance

from .training import seed_everything

MODEL_VERSION = "claim_sequence_m1_v1"

SUPPORTED_EVENT_LABEL_VERSIONS = frozenset(
    {EVENT_LABEL_VERSION, "semantic_supersession_v3_current_terminal"}
)

DEFAULT_HORIZONS = (0.16, 0.32, 0.64, 0.96, 1.28, 1.92, 2.88, 4.0)

_TEXT_BUCKETS = 32

_TEXT_WIDTH = _TEXT_BUCKETS + 4

_REPAIR = re.compile(
    r"\b(?:no|sorry|actually|instead|correction|rather)\b|\u4e0d\u5bf9|\u6539\u6210|\u6539\u4e3a|\u4e0d\u662f|\u66f4\u6b63", re.I
)

_HESITATION = re.compile(r"\b(?:uh|um|erm|hmm|well)\b|\u55ef|\u5443|\u90a3\u4e2a", re.I)

_SEMANTIC_CUE_GROUPS = (
    frozenset("quick quickly brief briefly soon short shortly".split()),
    frozenset(
        "think thinks thinking thought consider considers considering considered "
        "reflect reflects reflecting reflected".split()
    ),
    frozenset(
        "check checks checking checked review reviews reviewing reviewed "
        "verify verifies verifying verified".split()
    ),
    frozenset("yes right correct correctly keep keeps keeping kept".split()),
)

_SEMANTIC_FEATURE_NAMES = (
    "short_time_cue_count_over_4",
    "deliberation_cue_count_over_4",
    "checking_cue_count_over_4",
    "affirmation_cue_count_over_4",
    "elapsed_since_new_timing_cue_over_4s",
    "retained_version_age_over_4s",
    "prefix_length_high_water_growth_over_20",
    "timing_cue_ever_seen",
)

@dataclass(frozen=True)
class ClaimModelConfig:
    variant: str = "multi"
    seed: int = 0
    hidden_dim: int = 64
    epochs: int = 40
    patience: int = 6
    lr: float = 1e-3
    batch_size: int = 32
    version_balance: bool = True
    boundary_weight: float = 0.0
    horizons: tuple[float, ...] = DEFAULT_HORIZONS
    text_features: bool = True
    threads: int = 2
    conditional_time_weight: float = 0.0
    semantic_features: bool = False

    def __post_init__(self) -> None:
        if self.variant not in {"multi", "merged", "single", "repair", "binary", "factorized"}:
            raise ValueError("unknown claim-model variant")
        if any(
            v < 1
            for v in (self.hidden_dim, self.epochs, self.patience, self.batch_size, self.threads)
        ):
            raise ValueError(
                "dimensions, epochs, patience, batch size, and threads must be positive"
            )
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not math.isfinite(self.boundary_weight) or self.boundary_weight < 0:
            raise ValueError("boundary_weight must be finite and non-negative")
        if not math.isfinite(self.conditional_time_weight) or self.conditional_time_weight < 0:
            raise ValueError("conditional_time_weight must be finite and non-negative")
        if (
            not self.horizons
            or any(not math.isfinite(h) or h <= 0 for h in self.horizons)
            or any(b <= a for a, b in zip(self.horizons, self.horizons[1:], strict=False))
        ):
            raise ValueError("horizons must be finite, positive, and strictly increasing")
        object.__setattr__(self, "horizons", tuple(float(h) for h in self.horizons))

@dataclass
class Prediction:
    times: np.ndarray
    ongoing: np.ndarray
    future_cdf: np.ndarray
    terminal: np.ndarray
    horizons: tuple[float, ...]
    tail: np.ndarray | None = None
    no_event: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.tail is None:
            self.tail = np.zeros_like(self.ongoing)
        if self.no_event is None:
            self.no_event = np.maximum(
                0.0, 1.0 - self.ongoing - self.terminal - self.tail - self.future_cdf[:, -1]
            )

    def future_at(self, row: int, horizon: float) -> float:
        """Unconditional strictly-positive-delay CDF; extrapolation stops at H."""
        if not math.isfinite(horizon):
            raise ValueError("horizon must be finite")
        if horizon <= 0:
            return 0.0
        return float(np.interp(horizon, (0.0, *self.horizons), (0.0, *self.future_cdf[row])))

    def cdf_at(self, row: int, horizon: float) -> float:
        """P(0 <= supersession delay <= horizon), including the atom at zero."""
        if horizon < 0:
            return 0.0
        return float(self.ongoing[row]) + self.future_at(row, horizon)

def _semantic_sequence(trace: Trace) -> np.ndarray:
    """Eight causal features in ``_SEMANTIC_FEATURE_NAMES`` order, all in [0, 1].

    The first four features count exact lowercase tokens in the fixed lexical
    classes above, capped at four and divided by four. The first three classes
    are timing cues. A cue arrives when its class count exceeds that class's
    historical maximum; deletion/reappearance or same-count synonym replacement
    does not restart the clock. Elapsed time since the latest such arrival is
    capped at four seconds and divided by four; it is zero before any cue.

    Version age starts at the first nonempty current_value and restarts only at
    a different nonempty value. Missing/blank parses retain the previous version.
    This age is also capped at four seconds and divided by four. Prefix growth
    is the current token count above its historical maximum, capped at 20 and
    divided by 20. The last feature records whether a timing cue has ever arrived.

    Only arrived prefix_texts, observation times, and current parser values are
    read. If prefix_texts is absent, lexical/cue/growth features stay zero while
    version age remains available. No label, final transcript, split, or regime
    metadata is consulted.
    """
    texts = trace.metadata.get("prefix_texts")
    if texts is not None and (
        not isinstance(texts, (list, tuple)) or len(texts) != len(trace.observations)
    ):
        raise ValueError(f"{trace.trace_id}: prefix_texts must align with observations")
    features = np.zeros((len(trace.observations), len(_SEMANTIC_FEATURE_NAMES)), dtype=np.float32)
    cue_high_water = np.zeros(3, dtype=np.int64)
    token_high_water = 0
    cue_arrival: float | None = None
    version_arrival: float | None = None
    retained_value: str | None = None
    for i, observation in enumerate(trace.observations):
        text = "" if texts is None else texts[i]
        if not isinstance(text, str):
            raise ValueError(f"{trace.trace_id}: every prefix_text must be a string")
        tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
        counts = np.array(
            [sum(token in group for token in tokens) for group in _SEMANTIC_CUE_GROUPS]
        )
        if np.any(counts[:3] > cue_high_water):
            cue_arrival = observation.time_s
        cue_high_water = np.maximum(cue_high_water, counts[:3])
        current = observation.current_value
        if current and current.strip() and current != retained_value:
            retained_value = current
            version_arrival = observation.time_s
        cue_elapsed = 0.0 if cue_arrival is None else observation.time_s - cue_arrival
        version_age = 0.0 if version_arrival is None else observation.time_s - version_arrival
        features[i, :4] = np.minimum(counts, 4) / 4.0
        features[i, 4:] = (
            min(4.0, max(0.0, cue_elapsed)) / 4.0,
            min(4.0, max(0.0, version_age)) / 4.0,
            min(20, max(0, len(tokens) - token_high_water)) / 20.0,
            float(cue_arrival is not None),
        )
        token_high_water = max(token_high_water, len(tokens))
    return features

def _feature_sequence(
    trace: Trace, text_features: bool, semantic_features: bool = False
) -> np.ndarray:
    features = _rassg_sequence(trace)
    if text_features:
        texts = trace.metadata.get("prefix_texts")
        lexical = np.zeros((len(trace.observations), _TEXT_WIDTH), dtype=np.float32)
        if texts is not None:
            if not isinstance(texts, (list, tuple)) or len(texts) != len(trace.observations):
                raise ValueError(f"{trace.trace_id}: prefix_texts must align with observations")
            for i, text in enumerate(texts):
                if not isinstance(text, str):
                    raise ValueError(f"{trace.trace_id}: every prefix_text must be a string")
                tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
                for token in tokens:
                    digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                    lexical[i, int.from_bytes(digest, "little") % _TEXT_BUCKETS] += 1
                lexical[i, :_TEXT_BUCKETS] /= max(1, len(tokens))
                lexical[i, -4:] = (
                    min(4, len(_REPAIR.findall(text))) / 4,
                    min(4, len(_HESITATION.findall(text))) / 4,
                    min(100, len(tokens)) / 100,
                    1.0,
                )
        features = np.concatenate((features, lexical), axis=1)
    if semantic_features:
        features = np.concatenate((features, _semantic_sequence(trace)), axis=1)
    if not np.isfinite(features).all():
        raise ValueError(f"{trace.trace_id}: non-finite causal feature")
    return features.astype(np.float32)

def _bin_horizons(config: ClaimModelConfig) -> tuple[float, ...]:
    return (
        config.horizons
        if config.variant in {"multi", "merged", "factorized"}
        else (config.horizons[-1],)
    )

def _prediction_horizons(config: ClaimModelConfig) -> tuple[float, ...]:
    if config.variant == "binary":
        return tuple(
            sorted(set(config.horizons) | set(np.linspace(0.0, config.horizons[-1], 65)[1:]))
        )
    return _bin_horizons(config)

def _layout(config: ClaimModelConfig) -> dict[str, Any]:
    if config.variant == "repair":
        return {"ongoing": 0, "future": (), "terminal": 1, "tail": None, "no_event": 2, "size": 3}
    start = int(config.variant != "merged")
    k = len(_bin_horizons(config))
    return {
        "ongoing": 0 if start else None,
        "future": tuple(range(start, start + k)),
        "terminal": start + k,
        "tail": start + k + 1,
        "no_event": start + k + 2,
        "size": start + k + 3,
    }

def _version_weights(trace: Trace, balance: bool) -> np.ndarray:
    weights = np.zeros(len(trace.observations), dtype=np.float32)
    start = 0
    while start < len(trace.observations):
        value = trace.observations[start].current_value
        end = start + 1
        while end < len(trace.observations) and trace.observations[end].current_value == value:
            end += 1
        indices = [
            i
            for i in range(start, end)
            if trace.observations[i].current_value
            and trace.observations[i].current_value.strip()
            and not trace.observations[i].is_eou
        ]
        if indices:
            weights[indices] = 1.0 / len(indices) if balance else 1.0
        start = end
    return weights

def _row_truth(trace: Trace, index: int) -> tuple[float | None, bool, float, bool]:
    """Return delay, terminal, observed followup, completed (all hidden truth)."""
    observation = trace.observations[index]
    if observation.event_label_version not in SUPPORTED_EVENT_LABEL_VERSIONS:
        raise ValueError(
            f"{trace.trace_id}: expected labels in {sorted(SUPPORTED_EVENT_LABEL_VERSIONS)}"
        )
    delay = observation.supersession_delay_s
    if delay is not None and (not math.isfinite(delay) or delay < 0):
        raise ValueError(f"{trace.trace_id}: invalid supersession delay")
    censored = bool(trace.metadata.get("right_censored", False))
    censor_time = float(trace.metadata.get("censor_time_s", trace.utterance_end_s))
    if not math.isfinite(censor_time) or censor_time < observation.time_s - 1e-8:
        raise ValueError(f"{trace.trace_id}: censor time precedes a labeled observation")
    followup = max(0.0, censor_time - observation.time_s)
    if censored and delay is not None and delay > followup + 1e-8:
        raise ValueError(f"{trace.trace_id}: event label extends beyond censor time")
    # A final missing parse does not erase the retained candidate's correctness.
    terminal = not censored and delay is None and observation.current_value != trace.final_value
    return delay, terminal, followup, not censored

def _compatible_outcomes(trace: Trace, index: int, config: ClaimModelConfig) -> np.ndarray:
    """Likelihood coefficients, including fractional survival of a censored bin."""
    layout = _layout(config)
    mass = np.zeros(layout["size"], dtype=np.float32)
    delay, terminal, followup, complete = _row_truth(trace, index)
    if config.variant == "repair":
        if delay == 0:
            mass[layout["ongoing"]] = 1.0
        elif terminal:
            mass[layout["terminal"]] = 1.0
        elif delay is not None or complete:
            mass[layout["no_event"]] = 1.0
        else:
            mass[layout["terminal"]] = mass[layout["no_event"]] = 1.0
        return mass
    horizons = _bin_horizons(config)
    if delay is not None:
        if delay == 0 and layout["ongoing"] is not None:
            category = layout["ongoing"]
        elif delay > horizons[-1]:
            category = layout["tail"]
        else:
            category = layout["future"][int(np.searchsorted(horizons, delay, side="left"))]
        mass[category] = 1.0
    elif complete:
        mass[layout["terminal"] if terminal else layout["no_event"]] = 1.0
    else:
        left = np.array((0.0, *horizons[:-1]))
        fractions = 1.0 - np.clip((followup - left) / (np.array(horizons) - left), 0.0, 1.0)
        if config.variant == "binary":
            # The query head learns timing via censor-masked binary targets.
            # Its base outcome head must not impose an extra uniform time law.
            fractions = np.ones_like(fractions) if followup < horizons[-1] else fractions
        mass[list(layout["future"])] = fractions
        mass[layout["terminal"]] = mass[layout["tail"]] = mass[layout["no_event"]] = 1.0
    return mass

def _cdf_truth(trace: Trace, index: int, horizons: tuple[float, ...]):
    delay, terminal, followup, complete = _row_truth(trace, index)
    h = np.asarray(horizons)
    known = np.full(len(h), delay is not None or complete, dtype=bool) | (h <= followup + 1e-8)
    future = np.zeros(len(h), dtype=np.float32)
    if delay is not None and delay > 0:
        future = (delay <= h + 1e-8).astype(np.float32)
    return float(delay == 0), future, float(terminal), known, delay is not None or complete

@dataclass
class _SequenceData:
    features: list[np.ndarray]
    compatible: list[np.ndarray]
    weights: list[np.ndarray]
    cdf_targets: list[np.ndarray]
    cdf_masks: list[np.ndarray]

    @property
    def total_weight(self) -> float:
        return float(sum(w.sum() for w in self.weights))

def _materialize(traces: list[Trace], config: ClaimModelConfig) -> _SequenceData:
    data = _SequenceData([], [], [], [], [])
    horizons = _prediction_horizons(config)
    for trace in traces:
        features = _feature_sequence(trace, config.text_features, config.semantic_features)
        weights = _version_weights(trace, config.version_balance)
        compatible = np.zeros((len(features), _layout(config)["size"]), dtype=np.float32)
        targets = np.zeros((len(features), len(horizons)), dtype=np.float32)
        masks = np.zeros_like(targets)
        for i in np.flatnonzero(weights):
            compatible[i] = _compatible_outcomes(trace, int(i), config)
            ongoing, future, _, known, _ = _cdf_truth(trace, int(i), horizons)
            targets[i] = ongoing + future
            masks[i] = known
        data.features.append(features)
        data.weights.append(weights)
        data.compatible.append(compatible)
        data.cdf_targets.append(targets)
        data.cdf_masks.append(masks)
    if data.total_weight <= 0:
        raise ValueError("no actionable non-EOU prefixes")
    return data

def _build_model(input_dim: int, config: ClaimModelConfig):
    torch = require_torch()
    layout = _layout(config)

    class CausalClaimGRU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(input_dim, config.hidden_dim, batch_first=True)
            # Factorized state order matches single: zero, future within H,
            # terminal, tail, no event. Timing redistributes only the future mass.
            outcome_size = 5 if config.variant == "factorized" else layout["size"]
            self.outcome = torch.nn.Linear(config.hidden_dim, outcome_size)
            if config.variant == "factorized":
                self.conditional_time = torch.nn.Linear(config.hidden_dim, len(config.horizons))
            if config.variant == "binary":
                self.query = torch.nn.Sequential(
                    torch.nn.Linear(config.hidden_dim + 1, config.hidden_dim),
                    torch.nn.Tanh(),
                    torch.nn.Linear(config.hidden_dim, 1),
                )

        def forward(self, features):
            hidden, _ = self.gru(features)
            logits = self.outcome(hidden)
            if config.variant == "factorized":
                state = torch.nn.functional.log_softmax(logits, dim=-1)
                timing = torch.nn.functional.log_softmax(self.conditional_time(hidden), dim=-1)
                # Joint log probabilities keep the existing categorical API and
                # its observed/censored likelihood unchanged.
                logits = torch.cat(
                    (state[..., :1], state[..., 1:2] + timing, state[..., 2:]), dim=-1
                )
            return logits, hidden

        def probabilities(self, logits, hidden, horizons):
            probabilities = torch.softmax(logits, dim=-1)
            zero = probabilities[..., 0] * 0.0
            ongoing = zero if layout["ongoing"] is None else probabilities[..., layout["ongoing"]]
            terminal = probabilities[..., layout["terminal"]]
            tail = zero if layout["tail"] is None else probabilities[..., layout["tail"]]
            no_event = probabilities[..., layout["no_event"]]
            if config.variant == "repair":
                future = zero.unsqueeze(-1).expand(*zero.shape, len(horizons))
            elif config.variant == "binary":
                h = hidden.unsqueeze(-2).expand(*hidden.shape[:-1], len(horizons), hidden.shape[-1])
                query = hidden.new_tensor(horizons) / config.horizons[-1]
                query = query.expand(*hidden.shape[:-1], len(horizons)).unsqueeze(-1)
                fraction = torch.sigmoid(self.query(torch.cat((h, query), dim=-1)).squeeze(-1))
                # Fixed endpoints retain normalization; the interior is the learned query head.
                fraction = torch.where(query.squeeze(-1) >= 1.0, 1.0, fraction)
                fraction = torch.where(query.squeeze(-1) <= 0.0, 0.0, fraction)
                future = probabilities[..., layout["future"][0]].unsqueeze(-1) * fraction
            else:
                future = probabilities[..., list(layout["future"])].cumsum(dim=-1)
            return ongoing, future, terminal, tail, no_event

    return CausalClaimGRU()

def _padded_batch(data: _SequenceData, indices: list[int]):
    torch = require_torch()
    max_length = max(len(data.features[i]) for i in indices)
    values = []
    for name in ("features", "compatible", "weights", "cdf_targets", "cdf_masks"):
        arrays = getattr(data, name)
        shape = (len(indices), max_length, *arrays[indices[0]].shape[1:])
        padded = np.zeros(shape, dtype=np.float32)
        for row, i in enumerate(indices):
            padded[row, : len(arrays[i])] = arrays[i]
        values.append(torch.from_numpy(padded))
    return values

def _loss_numerator(model, batch, config: ClaimModelConfig):
    torch = require_torch()
    features, compatible, weights, targets, masks = batch
    logits, hidden = model(features)
    # Mask padded rows before logsumexp; their arbitrary zero-loss targets are ignored.
    active = weights > 0
    log_mass = torch.nn.functional.log_softmax(logits[active], dim=-1)
    coefficient = compatible[active]
    log_coefficient = torch.where(coefficient > 0, coefficient.clamp_min(1e-30).log(), -torch.inf)
    nll = -torch.logsumexp(log_mass + log_coefficient, dim=-1)
    numerator = (nll * weights[active]).sum()
    if config.variant == "factorized" and config.conditional_time_weight > 0:
        future_coefficient = coefficient[..., list(_layout(config)["future"])]
        # Only observed positive events within H have one-hot future outcomes.
        # Unknown censored rows always also admit terminal, tail, and no event.
        observed_future = (future_coefficient.sum(-1) == 1) & (coefficient.sum(-1) == 1)
        timing = torch.nn.functional.log_softmax(
            model.conditional_time(hidden[active][observed_future]), dim=-1
        )
        time_nll = -(timing * future_coefficient[observed_future]).sum(-1)
        # Joint likelihood already includes one timing NLL; weight 3 adds three
        # more, using the same version weights and global normalization.
        numerator = numerator + config.conditional_time_weight * (
            time_nll * weights[active][observed_future]
        ).sum()
    if config.variant == "binary" or config.boundary_weight > 0:
        ongoing, future, _, _, _ = model.probabilities(logits, hidden, _prediction_horizons(config))
        cdf = (ongoing.unsqueeze(-1) + future).clamp(1e-6, 1.0 - 1e-6)
        loss = torch.nn.functional.binary_cross_entropy(cdf, targets, reduction="none")
        per_row = (loss * masks).sum(-1) / masks.sum(-1).clamp_min(1.0)
        multiplier = 1.0 if config.variant == "binary" else config.boundary_weight
        numerator = numerator + multiplier * (per_row * weights).sum()
    return numerator

def _evaluate_loss(model, data: _SequenceData, config: ClaimModelConfig) -> float:
    torch = require_torch()
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(data.features), config.batch_size):
            indices = list(range(start, min(len(data.features), start + config.batch_size)))
            total += float(_loss_numerator(model, _padded_batch(data, indices), config))
    return total / data.total_weight

def _provenance(train: list[Trace], dev: list[Trace]) -> dict[str, Any]:
    provenance = validate_training_provenance(train, dev)
    all_ids = [trace.trace_id for trace in train + dev]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("duplicate trace IDs within or across train/dev")
    group_fields = (
        "prosody_group_id",
        "prosody_group",
        "source_group_id",
        "source_group",
        "source_id",
    )
    provenance["group_overlap_checks"] = {}
    for field in group_fields:
        training_groups = {
            str(t.metadata[field]) for t in train if t.metadata.get(field) is not None
        }
        selection_groups = {
            str(t.metadata[field]) for t in dev if t.metadata.get(field) is not None
        }
        if training_groups & selection_groups:
            raise ValueError(f"train/dev {field} leakage detected")
        provenance["group_overlap_checks"][field] = {
            "train_group_count": len(training_groups),
            "dev_group_count": len(selection_groups),
            "overlap_count": 0,
        }
    validate_trace_sources(train + dev, purpose="claim-model fitting")
    for key, traces in (("train", train), ("model_selection", dev)):
        rows = sorted((trace.to_dict() for trace in traces), key=lambda row: row["trace_id"])
        serialized = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
        provenance[key]["content_sha256"] = hashlib.sha256(serialized.encode()).hexdigest()
        provenance[key]["trace_ids"] = sorted(trace.trace_id for trace in traces)
    provenance["model_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return provenance

def _predict_model(model, traces, config, mean, std) -> dict[str, Prediction]:
    torch = require_torch()
    model.eval()
    result = {}
    horizons = _prediction_horizons(config)
    with torch.no_grad():
        for start in range(0, len(traces), config.batch_size):
            group = traces[start : start + config.batch_size]
            sequences = [
                (_feature_sequence(t, config.text_features, config.semantic_features) - mean) / std
                for t in group
            ]
            padded = np.zeros((len(group), max(map(len, sequences)), len(mean)), dtype=np.float32)
            for i, sequence in enumerate(sequences):
                padded[i, : len(sequence)] = sequence
            logits, hidden = model(torch.from_numpy(padded))
            values = [value.numpy() for value in model.probabilities(logits, hidden, horizons)]
            for i, trace in enumerate(group):
                if trace.trace_id in result:
                    raise ValueError("duplicate prediction trace ID")
                ongoing, future, terminal, tail, no_event = [
                    v[i, : len(sequences[i])].copy() for v in values
                ]
                if config.variant == "binary":
                    future = np.maximum.accumulate(future, axis=-1)
                result[trace.trace_id] = Prediction(
                    np.array([o.time_s for o in trace.observations]),
                    ongoing,
                    future,
                    terminal,
                    horizons,
                    tail,
                    no_event,
                )
    return result

def _predictive_metrics(predictions: dict[str, Prediction], traces: list[Trace]) -> dict[str, Any]:
    errors: dict[str, list[float]] = {name: [] for name in ("ongoing", "future", "terminal", "cdf")}
    horizon_errors: dict[float, list[float]] = {}
    for trace in traces:
        prediction = predictions[trace.trace_id]
        for i, observation in enumerate(trace.observations):
            if (
                not observation.current_value
                or not observation.current_value.strip()
                or observation.is_eou
            ):
                continue
            ongoing, future, terminal, known, terminal_known = _cdf_truth(
                trace, i, prediction.horizons
            )
            errors["ongoing"].append(float((prediction.ongoing[i] - ongoing) ** 2))
            if terminal_known:
                errors["terminal"].append(float((prediction.terminal[i] - terminal) ** 2))
            errors["future"].extend(((prediction.future_cdf[i] - future) ** 2)[known].tolist())
            cdf_error = (prediction.ongoing[i] + prediction.future_cdf[i] - ongoing - future) ** 2
            errors["cdf"].extend(cdf_error[known].tolist())
            for j, horizon in enumerate(prediction.horizons):
                if known[j]:
                    horizon_errors.setdefault(horizon, []).append(float(cdf_error[j]))
    return {
        **{
            f"{name}_brier": float(np.mean(value)) if value else None
            for name, value in errors.items()
        },
        "observed_target_counts": {name: len(value) for name, value in errors.items()},
        "cdf_brier_by_horizon": {str(h): float(np.mean(e)) for h, e in horizon_errors.items()},
    }

def fit_claim_model(
    train: list[Trace], dev: list[Trace], config: ClaimModelConfig, checkpoint_path: str | Path
) -> dict[str, Any]:
    """Fit on train, select on dev only, and persist all normalization/provenance."""
    torch = require_torch()
    provenance = _provenance(train, dev)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    seed_everything(config.seed)
    train_data, dev_data = _materialize(train, config), _materialize(dev, config)
    training_features = np.concatenate(train_data.features, axis=0)
    mean = training_features.mean(axis=0).astype(np.float32)
    std = training_features.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    for dataset in (train_data, dev_data):
        dataset.features = [(features - mean) / std for features in dataset.features]
    model = _build_model(len(mean), config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    rng = np.random.default_rng(config.seed)
    history, best_state, best_epoch, best_loss, bad_epochs = [], None, 0, math.inf, 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(train)).tolist()
        batch_count = math.ceil(len(order) / config.batch_size)
        for start in range(0, len(order), config.batch_size):
            batch = _padded_batch(train_data, order[start : start + config.batch_size])
            optimizer.zero_grad(set_to_none=True)
            loss = _loss_numerator(model, batch, config) * batch_count / train_data.total_weight
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite claim-model training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        dev_loss = _evaluate_loss(model, dev_data, config)
        history.append({"epoch": epoch, "dev_loss": dev_loss})
        if dev_loss < best_loss - 1e-7:
            best_loss, best_epoch = dev_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                break
    if best_state is None:
        raise RuntimeError("no finite model-selection checkpoint")
    model.load_state_dict(best_state)
    predictions = _predict_model(model, dev, config, mean, std)
    report = {
        "model_version": MODEL_VERSION,
        "config": asdict(config),
        "device": "cpu",
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_dev_loss": best_loss,
        "history": history,
        "provenance": provenance,
        "train_prefix_count": int(sum(np.count_nonzero(w) for w in train_data.weights)),
        "dev_prefix_count": int(sum(np.count_nonzero(w) for w in dev_data.weights)),
        "train_loss_weight": train_data.total_weight,
        "input_dim": len(mean),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "dev_predictive": _predictive_metrics(predictions, dev),
        "censoring": "right_censored/censor_time_s; complete EOU identifies no-event",
        "binary_projection": "cumulative maximum at inference"
        if config.variant == "binary"
        else None,
        "scaler_fit": "training observation rows only, each row once",
    }
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_version": MODEL_VERSION,
        "config": asdict(config),
        "state_dict": best_state,
        "feature_mean": torch.from_numpy(mean),
        "feature_std": torch.from_numpy(std),
        "report": report,
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    report["checkpoint_path"] = str(path.resolve())
    report["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report

def predict_claim_model(checkpoint_path: str | Path, traces: list[Trace]) -> dict[str, Prediction]:
    """Predict every observation, without consuming event labels or gold metadata."""
    if not traces:
        return {}
    torch = require_torch()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_version") != MODEL_VERSION:
        raise ValueError("unsupported claim-model checkpoint")
    config = ClaimModelConfig(**checkpoint["config"])
    torch.set_num_threads(config.threads)
    mean, std = checkpoint["feature_mean"].numpy(), checkpoint["feature_std"].numpy()
    model = _build_model(len(mean), config)
    model.load_state_dict(checkpoint["state_dict"])
    return _predict_model(model, traces, config, mean, std)
