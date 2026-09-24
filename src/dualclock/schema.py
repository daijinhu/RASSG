from __future__ import annotations

from dataclasses import asdict, dataclass, field

from typing import Any

@dataclass(frozen=True)
class ActionProfile:
    """Runtime quantities for one action clock, in normalized utility units."""

    name: str
    tool_latency_s: float
    cancel_window_s: float
    c_cancel: float
    c_stale: float
    beta_delay: float = 1.0
    risk_class: str = "medium"

    def __post_init__(self) -> None:
        numeric = (
            self.tool_latency_s,
            self.cancel_window_s,
            self.c_cancel,
            self.c_stale,
            self.beta_delay,
        )
        if any(value < 0 for value in numeric):
            raise ValueError(f"ActionProfile values must be non-negative: {self}")

    def effective_error_cost(self, rho: float) -> float:
        rho_actionable = min(1.0, max(0.0, rho))
        return rho_actionable * self.c_cancel + (1.0 - rho_actionable) * self.c_stale

    def marginal_wait_cost(self, decision_interval_s: float) -> float:
        """Causal receding-horizon instantiation of D_a(t)."""
        if decision_interval_s < 0:
            raise ValueError("decision_interval_s must be non-negative")
        return self.beta_delay * min(self.tool_latency_s, decision_interval_s)

@dataclass
class PolicyObservation:
    """Strictly causal, label-free view exposed to a commitment policy."""

    time_s: float
    current_value: str | None
    q: float
    rho_cdf: dict[float, float] = field(default_factory=dict)
    stable_for_s: float = 0.0
    is_complete: bool = False
    is_eou: bool = False
    features: tuple[float, ...] = ()
    timing_features: tuple[float, ...] = ()
    nbest_features: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.time_s < 0 or self.stable_for_s < 0:
            raise ValueError("observation times must be non-negative")
        if not 0 <= self.q <= 1:
            raise ValueError("q must be in [0, 1]")
        if any(
            horizon < 0 or not 0 <= probability <= 1
            for horizon, probability in self.rho_cdf.items()
        ):
            raise ValueError("rho_cdf must map non-negative horizons to probabilities in [0, 1]")

    def rho_at(self, horizon_s: float) -> float:
        if horizon_s <= 0 or not self.rho_cdf:
            return 0.0
        points = sorted(self.rho_cdf.items())
        previous_h, previous_p = 0.0, 0.0
        for current_h, current_p in points:
            current_p = max(previous_p, current_p)
            if horizon_s <= current_h:
                if current_h == previous_h:
                    return current_p
                weight = (horizon_s - previous_h) / (current_h - previous_h)
                return previous_p + weight * (current_p - previous_p)
            previous_h, previous_p = current_h, current_p
        return previous_p

@dataclass
class Observation:
    """Causal state plus hidden labels used only by training/scoring code."""

    time_s: float
    current_value: str | None
    q: float
    rho_cdf: dict[float, float] = field(default_factory=dict)
    stable_for_s: float = 0.0
    is_complete: bool = False
    is_eou: bool = False
    features: list[float] = field(default_factory=list)
    timing_features: list[float] = field(default_factory=list)
    nbest_features: list[float] = field(default_factory=list)
    q_target: float | None = None
    correction_delay_s: float | None = None
    # Event-label v2 fields are hidden training/evaluation truth.  They must
    # never be copied into PolicyObservation.  ``correction_delay_s`` remains
    repair_onset_delay_s: float | None = None
    repair_resolution_delay_s: float | None = None
    supersession_delay_s: float | None = None
    terminal_wrong_without_revision: bool = False
    supersession_source: str | None = None
    event_label_version: str | None = None

    def __post_init__(self) -> None:
        PolicyObservation(
            time_s=self.time_s,
            current_value=self.current_value,
            q=self.q,
            rho_cdf=self.rho_cdf,
            stable_for_s=self.stable_for_s,
            is_complete=self.is_complete,
            is_eou=self.is_eou,
            features=tuple(self.features),
            timing_features=tuple(self.timing_features),
            nbest_features=tuple(self.nbest_features),
        )

    def policy_view(self) -> PolicyObservation:
        return PolicyObservation(
            time_s=self.time_s,
            current_value=self.current_value,
            q=self.q,
            rho_cdf=dict(self.rho_cdf),
            stable_for_s=self.stable_for_s,
            is_complete=self.is_complete,
            is_eou=self.is_eou,
            features=tuple(self.features),
            timing_features=tuple(self.timing_features),
            nbest_features=tuple(self.nbest_features),
        )

    def rho_at(self, horizon_s: float) -> float:
        return self.policy_view().rho_at(horizon_s)

@dataclass
class Trace:
    """A complete utterance trajectory with hidden evaluation truth."""

    trace_id: str
    final_value: str
    safe_time_s: float
    utterance_end_s: float
    observations: list[Observation]
    final_semantic_correct: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    trace_source: str = "unknown"

    def __post_init__(self) -> None:
        if self.safe_time_s < 0 or self.utterance_end_s < self.safe_time_s:
            raise ValueError("trace requires 0 <= safe_time <= utterance_end")
        if not self.observations:
            raise ValueError("trace must contain observations")
        times = [observation.time_s for observation in self.observations]
        if times != sorted(times):
            raise ValueError("observations must be sorted by time")
        if abs(times[-1] - self.utterance_end_s) > 1e-6:
            raise ValueError("last observation must be at utterance_end_s")
        if not self.observations[-1].is_eou:
            raise ValueError("last observation must be marked is_eou")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Trace:
        data = dict(payload)
        observations: list[Observation] = []
        for item in data["observations"]:
            observation = dict(item)
            observation["rho_cdf"] = {
                float(horizon): float(probability)
                for horizon, probability in observation.get("rho_cdf", {}).items()
            }
            observations.append(Observation(**observation))
        data["observations"] = observations
        return cls(**data)

SCIENTIFIC_TRACE_SOURCES = frozenset({"causal_asr", "causal_asr_parser"})

M0_TRACE_SOURCE = "label_derived_m0"

def validate_trace_sources(
    traces: list[Trace],
    *,
    purpose: str,
    allow_label_derived_m0: bool = False,
) -> None:
    sources = {trace.trace_source for trace in traces}
    allowed = set(SCIENTIFIC_TRACE_SOURCES)
    if allow_label_derived_m0:
        allowed.add(M0_TRACE_SOURCE)
    invalid = sorted(sources - allowed)
    if invalid:
        raise ValueError(
            f"{purpose} rejected trace_source={invalid}; allowed={sorted(allowed)}. "
            "Label-derived traces require the explicit M0-only override."
        )
