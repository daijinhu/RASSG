from __future__ import annotations

import hashlib

import json

from typing import Any

import numpy as np

from .schema import Trace

from .survival_events import NBEST_FEATURE_NAMES

from .temporal_residual import temporal_feature_sequence

def _trace_provenance(traces: list[Trace]) -> dict[str, Any]:
    if not traces:
        raise ValueError("training provenance cannot be computed for an empty trace set")
    rows: list[dict[str, str]] = []
    pair_ids: set[str] = set()
    splits: set[str] = set()
    for trace in traces:
        pair_id = trace.metadata.get("pair_id")
        split = trace.metadata.get("split")
        if pair_id is None or split is None:
            raise ValueError(f"{trace.trace_id}: pair_id and split are required for provenance")
        pair_ids.add(str(pair_id))
        splits.add(str(split))
        rows.append({"trace_id": trace.trace_id, "pair_id": str(pair_id), "split": str(split)})
    rows.sort(key=lambda row: (row["trace_id"], row["pair_id"], row["split"]))
    serialized = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return {
        "trace_count": len(rows),
        "pair_count": len(pair_ids),
        "splits": sorted(splits),
        "trace_fingerprint": hashlib.sha256(serialized).hexdigest(),
        "pair_ids": sorted(pair_ids),
    }

def validate_training_provenance(
    train_traces: list[Trace], selection_traces: list[Trace]
) -> dict[str, Any]:
    """Freeze the train/dev boundary and reject pair leakage before fitting."""

    train = _trace_provenance(train_traces)
    selection = _trace_provenance(selection_traces)
    if train["splits"] != ["train"]:
        raise ValueError(f"RASSG fitting requires only split=train, got {train['splits']}")
    if selection["splits"] != ["dev"]:
        raise ValueError(
            f"RASSG model selection requires only split=dev, got {selection['splits']}"
        )
    overlap = sorted(set(train["pair_ids"]) & set(selection["pair_ids"]))
    if overlap:
        raise ValueError(f"train/dev pair leakage detected for {len(overlap)} pair IDs")
    return {
        "train": train,
        "model_selection": selection,
        "pair_overlap_count": 0,
    }

def _rassg_sequence(trace: Trace) -> np.ndarray:
    temporal = temporal_feature_sequence(trace)
    nbest: list[list[float]] = []
    for observation in trace.observations:
        if len(observation.nbest_features) != len(NBEST_FEATURE_NAMES):
            raise ValueError(
                f"{trace.trace_id}: expected {len(NBEST_FEATURE_NAMES)} N-best features; "
                "supply the six causal N-best features"
            )
        nbest.append(list(observation.nbest_features))
    return np.concatenate((temporal, np.asarray(nbest, dtype=np.float32)), axis=1)
