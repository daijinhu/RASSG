from __future__ import annotations

import math

from collections import defaultdict

from collections.abc import Iterable, Mapping

from numbers import Integral

from typing import Any

import numpy as np

Row = Mapping[str, Any]

RowKey = tuple[str, str, int]

METRICS = (
    "stale_pct",
    "completion_pct",
    "no_action_pct",
    "cost_all",
    "delay_cost_all",
    "cancel_cost_all",
    "stale_cost_all",
    "cancel_pct",
    "active_cancel_pct",
    "false_cancel_pct",
)

WEIGHTING = "uniform independent-cluster bootstrap; mean over all retained speech/action/seed rows"

def _cluster(row):
    return row.get("cluster_id", row["pair_id"])

def _key(row: Row) -> RowKey:
    return row["trace_id"], row["action_profile"], int(row["seed"])

def _validate(rows: Iterable[Row]) -> list[Row]:
    rows = list(rows)
    if not rows:
        raise ValueError("no rows: an empty experiment cannot be compared")
    seen = set()
    trace_metadata = {}
    cells: dict[tuple[str, str], set[int]] = defaultdict(set)
    for row in rows:
        for field in ("trace_id", "pair_id", "action_profile", "target_regime"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"missing or invalid {field}")
        if isinstance(row.get("seed"), bool) or not isinstance(row.get("seed"), Integral):
            raise ValueError("seed must be an integer")
        key = _key(row)
        if key in seen:
            raise ValueError(f"duplicate row key: {key}")
        seen.add(key)
        for field in ("success", "no_action", "corrected", "active_cancel", "false_cancel"):
            if not isinstance(row.get(field), (bool, np.bool_)):
                raise ValueError(f"{key}: {field} must be boolean")
        for field in ("stale_count", "cancel_count"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{key}: {field} must be a nonnegative integer")
        for field in ("total_loss", "delay_loss", "cancel_loss", "stale_loss"):
            value = row.get(field)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key}: {field} must be finite and nonnegative")
        if not math.isclose(
            row["total_loss"],
            sum(row[field] for field in ("delay_loss", "cancel_loss", "stale_loss")),
            rel_tol=1e-7,
            abs_tol=1e-9,
        ):
            raise ValueError(f"{key}: total_loss does not equal its cost components")
        delay = row.get("success_delay_s")
        if row["success"]:
            if row["no_action"] or not isinstance(delay, (int, float)):
                raise ValueError(f"{key}: successful row requires an action and finite delay")
            if not math.isfinite(delay) or delay < 0:
                raise ValueError(f"{key}: successful delay must be finite and nonnegative")
        elif delay is not None:
            raise ValueError(f"{key}: failed rows must have success_delay_s=None")
        metadata = (row["pair_id"], row["target_regime"], row["corrected"], _cluster(row))
        if key[0] in trace_metadata and trace_metadata[key[0]] != metadata:
            raise ValueError(f"inconsistent trace metadata across rows: {key[0]}")
        trace_metadata[key[0]] = metadata
        cells[key[:2]].add(key[2])
    actions = {row["action_profile"] for row in rows}
    seeds = {int(row["seed"]) for row in rows}
    if len(cells) != len(trace_metadata) * len(actions) or any(
        values != seeds for values in cells.values()
    ):
        raise ValueError("incomplete trace/action/seed grid; missing rows cannot be dropped")
    return sorted(rows, key=_key)

def _matrix(rows: list[Row]) -> np.ndarray:
    return np.asarray(
        [
            [
                100.0 * (r["stale_count"] > 0),
                100.0 * r["success"],
                100.0 * r["no_action"],
                r["total_loss"],
                r["delay_loss"],
                r["cancel_loss"],
                r["stale_loss"],
                100.0 * (r["cancel_count"] > 0),
                100.0 * r["active_cancel"],
                100.0 * r["false_cancel"],
            ]
            for r in rows
        ],
        dtype=float,
    )

def _means(rows: list[Row]) -> dict[str, float | None]:
    result = dict(zip(METRICS, _matrix(rows).mean(axis=0).tolist(), strict=True))
    delay = [r["success_delay_s"] for r in rows if r["success"]]
    result["success_delay_mean_s"] = float(np.mean(delay)) if delay else None
    result["success_delay_p50_s"] = float(np.quantile(delay, 0.5)) if delay else None
    result["success_delay_p90_s"] = float(np.quantile(delay, 0.9)) if delay else None
    return result

def _seed_ranges(per_seed: dict[str, dict]) -> dict:
    names = next(iter(per_seed.values())).keys()
    result = {}
    for name in names:
        values = [metrics[name] for metrics in per_seed.values() if metrics[name] is not None]
        result[name] = dict(
            mean=float(np.mean(values)) if values else None,
            range=[float(min(values)), float(max(values))] if values else None,
            finite_seeds=len(values),
        )
    return result

def summarize_claim_rows(rows: Iterable[Row]) -> dict:
    """Describe all rows and seed variability; failures remain in every risk/cost rate."""
    rows = _validate(rows)
    seeds = sorted({int(r["seed"]) for r in rows})
    per_seed = {str(seed): _means([r for r in rows if r["seed"] == seed]) for seed in seeds}
    return dict(
        n_rows=len(rows),
        n_traces=len({r["trace_id"] for r in rows}),
        n_pairs=len({r["pair_id"] for r in rows}),
        n_clusters=len({_cluster(r) for r in rows}),
        n_actions=len({r["action_profile"] for r in rows}),
        seeds=seeds,
        weighting=WEIGHTING,
        metrics=_means(rows),
        per_seed=per_seed,
        seed_summary=_seed_ranges(per_seed),
    )

def _align(left, right, deterministic_left, deterministic_right):
    left, right = _validate(left), _validate(right)
    provenance = {}
    for name, rows, other, deterministic in (
        ("left", left, right, deterministic_left),
        ("right", right, left, deterministic_right),
    ):
        seeds = sorted({int(r["seed"]) for r in rows})
        target = sorted({int(r["seed"]) for r in other}) if deterministic else seeds
        if deterministic and seeds != [0]:
            raise ValueError(f"deterministic_{name} requires exactly source seed 0")
        provenance[name] = dict(
            input_rows=len(rows),
            input_seeds=seeds,
            alignment_seeds=target,
            deterministic_expansion=bool(deterministic and target != seeds),
        )
    if deterministic_left and deterministic_right:
        # Both have one source seed; there is no model seed population to expand.
        pass
    elif deterministic_left:
        left = [dict(r, seed=s) for r in left for s in provenance["left"]["alignment_seeds"]]
    elif deterministic_right:
        right = [dict(r, seed=s) for r in right for s in provenance["right"]["alignment_seeds"]]
    a, b = {_key(r): r for r in left}, {_key(r): r for r in right}
    if a.keys() != b.keys():
        raise ValueError(
            "incomplete matching: "
            f"{len(a.keys() - b.keys())} left-only and {len(b.keys() - a.keys())} right-only keys"
        )
    keys = sorted(a)
    for key in keys:
        if _cluster(a[key]) != _cluster(b[key]):
            raise ValueError(f"matched row metadata mismatch for {key}: cluster_id")
        for field in ("pair_id", "target_regime", "corrected"):
            if a[key][field] != b[key][field]:
                raise ValueError(f"matched row metadata mismatch for {key}: {field}")
    return [a[k] for k in keys], [b[k] for k in keys], provenance

def _common_delay(left: list[Row], right: list[Row]) -> tuple[np.ndarray, np.ndarray]:
    common = np.asarray([a["success"] and b["success"] for a, b in zip(left, right, strict=True)])
    # Failure proxies never enter this latency contrast.
    delta = np.asarray(
        [
            a["success_delay_s"] - b["success_delay_s"] if valid else 0.0
            for a, b, valid in zip(left, right, common, strict=True)
        ]
    )
    return common, delta

def _compare_aligned(left, right, provenance, n_resamples, bootstrap_seed):
    pairs = sorted({_cluster(r) for r in left})
    pair_index = {pair: i for i, pair in enumerate(pairs)}
    indices = np.asarray([pair_index[_cluster(r)] for r in left])
    diff = _matrix(left) - _matrix(right)
    common, delay_delta = _common_delay(left, right)
    sums = np.zeros((len(pairs), len(METRICS) + 3))
    np.add.at(sums, indices, np.column_stack((diff, np.ones(len(left)), delay_delta, common)))
    rng = np.random.default_rng(bootstrap_seed)
    # Reuse identical paired draws for all metrics. Seeds/actions are never sampled.
    draws = rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), n_resamples)
    aggregate = draws @ sums
    sampled = aggregate[:, : len(METRICS)] / aggregate[:, len(METRICS), None]
    differences = {}
    for i, name in enumerate(METRICS):
        differences[name] = dict(
            difference=float(diff[:, i].mean()),
            ci95=np.quantile(sampled[:, i], [0.025, 0.975]).tolist(),
            finite_resamples=n_resamples,
            unit="percentage_points" if name.endswith("_pct") else "cost_units",
        )
    valid = aggregate[:, -1] > 0
    sampled_delay = aggregate[valid, -2] / aggregate[valid, -1]
    differences["common_success_delay_mean_s"] = dict(
        difference=float(delay_delta[common].mean()) if common.any() else None,
        ci95=np.quantile(sampled_delay, [0.025, 0.975]).tolist() if valid.any() else None,
        finite_resamples=int(valid.sum()),
        undefined_resamples=int((~valid).sum()),
        unit="seconds",
    )
    per_seed = {}
    for seed in sorted({r["seed"] for r in left}):
        mask = np.asarray([r["seed"] == seed for r in left])
        metrics = dict(zip(METRICS, diff[mask].mean(axis=0).tolist(), strict=True))
        eligible = mask & common
        metrics["common_success_delay_mean_s"] = (
            float(delay_delta[eligible].mean()) if eligible.any() else None
        )
        per_seed[str(seed)] = metrics
    left_summary, right_summary = summarize_claim_rows(left), summarize_claim_rows(right)
    for side, summary in (("left", left_summary), ("right", right_summary)):
        source = provenance[side]
        expansion = len(source["alignment_seeds"]) / len(source["input_seeds"])
        summary["provenance"] = {
            **source,
            "source_experiment_input_rows": source["input_rows"],
            "input_rows": int(summary["n_rows"] / expansion),
        }
    return dict(
        contrast="left_minus_right",
        weighting=WEIGHTING,
        cluster_key="cluster_id with pair_id fallback",
        n_pairs=len({r["pair_id"] for r in left}),
        n_clusters=len(pairs),
        n_matched_rows=len(left),
        n_common_success_rows=int(common.sum()),
        n_common_success_traces=len(
            {r["trace_id"] for r, ok in zip(left, common, strict=True) if ok}
        ),
        n_common_success_pairs=len(
            {r["pair_id"] for r, ok in zip(left, common, strict=True) if ok}
        ),
        bootstrap=dict(
            n_resamples=n_resamples,
            seed=bootstrap_seed,
            interval="paired cluster percentile 95%",
            independent_unit=("source/prosody cluster or speech pair; "
                              "training seeds are repeated outcomes"),
            common_delay_interval="conditional on resample having common successes",
        ),
        left=left_summary,
        right=right_summary,
        differences=differences,
        per_seed_differences=per_seed,
        seed_difference_summary=_seed_ranges(per_seed),
    )

def paired_claim_bootstrap(
    left_rows: Iterable[Row],
    right_rows: Iterable[Row],
    *,
    deterministic_left: bool = False,
    deterministic_right: bool = False,
    n_resamples: int = 2000,
    bootstrap_seed: int = 20260907,
) -> dict:
    """Compare complete matching rows, optionally expanding an explicitly deterministic side.

    Expansion requires that side to contain only seed 0 and copies each row to
    the other side's model seeds without altering pair IDs. It is never inferred
    from a policy name. Differences are left minus right; rate units are points.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    left, right, provenance = _align(left_rows, right_rows, deterministic_left, deterministic_right)
    return _compare_aligned(left, right, provenance, n_resamples, bootstrap_seed)


def stratified_claim_comparison(
    left_rows: Iterable[Row],
    right_rows: Iterable[Row],
    *,
    deterministic_left: bool = False,
    deterministic_right: bool = False,
    n_resamples: int = 2000,
    bootstrap_seed: int = 20260907,
    stratify_by: tuple[str, ...] = ("target_regime", "action_profile", "ordinary"),
) -> dict:
    """Return the full comparison and marginal regime/action/ordinary strata.

    ordinary means corrected=False, including uncorrected members of repair pairs.
    It is distinct from the generator's target_regime='ordinary' stratum. Validate
    full pairing before filtering so stratum selection cannot conceal missing rows.
    """
    allowed = {"target_regime", "action_profile", "ordinary"}
    if len(set(stratify_by)) != len(stratify_by) or set(stratify_by) - allowed:
        raise ValueError(f"stratify_by must contain unique members of {sorted(allowed)}")
    left_rows, right_rows = list(left_rows), list(right_rows)
    full = paired_claim_bootstrap(
        left_rows,
        right_rows,
        deterministic_left=deterministic_left,
        deterministic_right=deterministic_right,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    left, right, provenance = _align(left_rows, right_rows, deterministic_left, deterministic_right)
    strata = {}
    for field in stratify_by:
        groups = defaultdict(list)
        for index, row in enumerate(left):
            value = (
                ("ordinary" if not row["corrected"] else "corrected")
                if field == "ordinary"
                else row[field]
            )
            groups[value].append(index)
        strata[field] = {
            value: _compare_aligned(
                [left[i] for i in indices],
                [right[i] for i in indices],
                provenance,
                n_resamples,
                bootstrap_seed,
            )
            for value, indices in sorted(groups.items())
        }
    return dict(
        full=full,
        strata=strata,
        ordinary_definition="corrected == False",
        stratification="marginal strata; interval comparisons are not multiplicity-adjusted",
    )
