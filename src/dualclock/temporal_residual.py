from __future__ import annotations

import numpy as np

from .acoustics import TIMING_FEATURE_NAMES

from .schema import Trace

from .trace_builder import FEATURE_NAMES

def temporal_feature_sequence(trace: Trace) -> np.ndarray:
    rows: list[list[float]] = []
    previous_value: str | None = None
    previous_time = 0.0
    previous_q = 0.0
    for index, observation in enumerate(trace.observations):
        if len(observation.features) != len(FEATURE_NAMES):
            raise ValueError("T-BARC requires the frozen eight-dimensional base features")
        if len(observation.timing_features) != len(TIMING_FEATURE_NAMES):
            raise ValueError(
                "T-BARC requires eight causal acoustic timing features; rebuild ASR traces"
            )
        current = observation.current_value
        unchanged = float(index > 0 and current is not None and current == previous_value)
        changed = float(
            index > 0
            and current is not None
            and previous_value is not None
            and current != previous_value
        )
        disappeared = float(index > 0 and current is None and previous_value is not None)
        delta_time = 0.0 if index == 0 else min(1.0, observation.time_s - previous_time)
        delta_q = 0.0 if index == 0 else observation.q - previous_q
        rows.append(
            list(observation.features)
            + list(observation.timing_features)
            + [unchanged, changed, disappeared, delta_time, delta_q]
        )
        previous_value = current
        previous_time = observation.time_s
        previous_q = observation.q
    return np.asarray(rows, dtype=np.float32)
