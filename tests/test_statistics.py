import copy
import json

import numpy as np
import pytest

from dualclock.claim_statistics import (
    paired_claim_bootstrap,
    stratified_claim_comparison,
    summarize_claim_rows,
)


def row(
    trace,
    pair,
    *,
    success=True,
    stale=0,
    delay=1.0,
    seed=0,
    action="calendar",
    corrected=True,
    regime="prospective_short",
    cancel=0,
    no_action=False,
):
    delay_cost = delay if success else 4.0
    return dict(
        trace_id=trace,
        pair_id=pair,
        seed=seed,
        action_profile=action,
        success=success,
        no_action=no_action,
        success_delay_s=delay if success else None,
        stale_count=stale,
        active_cancel=cancel > 0,
        false_cancel=False,
        cancel_count=cancel,
        total_loss=delay_cost + 0.1 * cancel + 2.0 * stale,
        delay_loss=delay_cost,
        cancel_loss=0.1 * cancel,
        stale_loss=2.0 * stale,
        corrected=corrected,
        target_regime=regime,
    )


def test_failures_remain_in_stale_completion_and_cost_denominators():
    left = [row("a", "p1", success=False, stale=2), row("b", "p2", success=False)]
    right = [row("a", "p1", success=False), row("b", "p2", success=False)]
    result = paired_claim_bootstrap(left, right, n_resamples=200)
    assert result["left"]["metrics"]["stale_pct"] == 50.0  # any stale, not count=100%
    assert result["left"]["metrics"]["completion_pct"] == 0
    assert result["differences"]["stale_pct"]["difference"] == 50.0
    assert result["differences"]["stale_cost_all"]["difference"] == 2.0
    delay = result["differences"]["common_success_delay_mean_s"]
    assert delay["difference"] is None and delay["ci95"] is None
    assert delay["finite_resamples"] == 0 and delay["undefined_resamples"] == 200
    json.dumps(result, allow_nan=False)


def test_related_prosody_pairs_remain_one_independent_cluster():
    left = [
        dict(row("a", "p1", stale=1), cluster_id="source"),
        dict(row("b", "p2", stale=0), cluster_id="source"),
    ]
    right = [dict(row("a", "p1"), cluster_id="source"), dict(row("b", "p2"), cluster_id="source")]
    result = paired_claim_bootstrap(left, right, n_resamples=100)
    assert result["n_pairs"] == 2
    assert result["n_clusters"] == result["left"]["n_clusters"] == 1
    assert result["differences"]["stale_pct"]["ci95"] == [50.0, 50.0]


def test_delay_contrast_uses_common_success_and_never_failure_proxies():
    left = [row("a", "p1", delay=1), row("b", "p2", delay=90)]
    right = [row("a", "p1", delay=3), row("b", "p2", success=False)]
    result = paired_claim_bootstrap(left, right, n_resamples=200)
    assert result["differences"]["completion_pct"]["difference"] == 50
    assert result["differences"]["common_success_delay_mean_s"]["difference"] == -2
    assert result["differences"]["common_success_delay_mean_s"]["ci95"] == [-2, -2]
    assert result["differences"]["common_success_delay_mean_s"]["undefined_resamples"] > 0
    assert result["n_common_success_pairs"] == 1


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda rows: rows + [rows[0]], "duplicate"),
        (lambda rows: rows[:-1], "incomplete matching"),
        (lambda rows: [dict(rows[0], pair_id="wrong"), *rows[1:]], "metadata mismatch"),
        (lambda rows: [dict(rows[0], target_regime="ordinary"), *rows[1:]], "metadata mismatch"),
    ],
)
def test_rejects_duplicate_unmatched_or_differently_clustered_rows(mutation, message):
    left = [row("a", "p1"), row("b", "p2")]
    with pytest.raises(ValueError, match=message):
        paired_claim_bootstrap(left, mutation(copy.deepcopy(left)))


def test_rejects_shared_incomplete_seed_grid_instead_of_silently_matching_subset():
    rows = [row("a", "p1", seed=0), row("a", "p1", seed=1), row("b", "p2", seed=0)]
    with pytest.raises(ValueError, match="incomplete trace/action/seed grid"):
        paired_claim_bootstrap(rows, rows)


def test_deterministic_seed_expansion_is_explicit_and_does_not_shrink_ci():
    left = [row(str(i), f"p{i // 2}", delay=1 + i % 5, stale=i % 2) for i in range(20)]
    hold = [row(str(i), f"p{i // 2}", delay=3, stale=0) for i in range(20)]
    base = paired_claim_bootstrap(left, hold)
    repeated = [dict(r, seed=seed) for seed in (0, 1, 2) for r in left]
    with pytest.raises(ValueError, match="incomplete matching"):
        paired_claim_bootstrap(repeated, hold)
    expanded = paired_claim_bootstrap(repeated, hold, deterministic_right=True)
    assert expanded["n_pairs"] == base["n_pairs"] == 10
    assert expanded["n_matched_rows"] == 3 * base["n_matched_rows"]
    assert expanded["right"]["provenance"]["input_seeds"] == [0]
    assert expanded["right"]["provenance"]["alignment_seeds"] == [0, 1, 2]
    for name in base["differences"]:
        assert expanded["differences"][name]["difference"] == pytest.approx(
            base["differences"][name]["difference"]
        )
        assert expanded["differences"][name]["ci95"] == pytest.approx(
            base["differences"][name]["ci95"]
        )


def test_seed_expansion_preserves_real_model_variability_and_only_accepts_seed_zero():
    model = [row("a", "p", seed=s, delay=1 + s) for s in (0, 1, 2)]
    hold = [row("a", "p", delay=2)]
    result = paired_claim_bootstrap(model, hold, deterministic_right=True)
    summary = result["seed_difference_summary"]["common_success_delay_mean_s"]
    assert summary == dict(mean=0, range=[-1, 1], finite_seeds=3)
    assert result["left"]["n_pairs"] == result["right"]["n_pairs"] == 1
    with pytest.raises(ValueError, match="exactly source seed 0"):
        paired_claim_bootstrap(model, [dict(hold[0], seed=9)], deterministic_right=True)


def test_cluster_draws_keep_members_actions_and_seeds_together():
    left, right = [], []
    for pair in range(6):
        for member in range(2):
            for action in ("calendar", "order"):
                for seed in (0, 1, 2):
                    left.append(
                        row(
                            f"t{pair}_{member}",
                            f"p{pair}",
                            action=action,
                            seed=seed,
                            delay=2 + pair + member,
                        )
                    )
                    right.append(
                        row(f"t{pair}_{member}", f"p{pair}", action=action, seed=seed, delay=2)
                    )
    result = paired_claim_bootstrap(left, right, n_resamples=500, bootstrap_seed=55)
    draws = np.random.default_rng(55).multinomial(6, np.full(6, 1 / 6), 500)
    expected = np.quantile(draws @ (np.arange(6) + 0.5) / 6, [0.025, 0.975])
    assert result["differences"]["common_success_delay_mean_s"]["ci95"] == pytest.approx(expected)
    assert result["n_pairs"] == 6 and result["n_matched_rows"] == 72
    # Matching is key-based, never positional.
    assert result == paired_claim_bootstrap(
        left[::-1], right[7:] + right[:7], n_resamples=500, bootstrap_seed=55
    )


def test_unequal_pairs_use_retained_row_means_not_equal_pair_means():
    left = [row("a", "small", stale=1)] + [row(str(i), "large") for i in range(3)]
    right = [row(r["trace_id"], r["pair_id"]) for r in left]
    result = paired_claim_bootstrap(left, right)
    assert result["differences"]["stale_pct"]["difference"] == 25
    assert result["n_pairs"] == 2
    assert "mean over all retained" in result["weighting"]


def test_strata_distinguish_uncorrected_members_from_ordinary_regime():
    rows = []
    for trace, pair, corrected, regime in [
        ("a", "p1", False, "prospective_short"),
        ("b", "p1", True, "prospective_short"),
        ("c", "p2", False, "ordinary"),
        ("d", "p2", False, "ordinary"),
    ]:
        rows.extend(
            row(trace, pair, corrected=corrected, regime=regime, action=action)
            for action in ("calendar", "order")
        )
    result = stratified_claim_comparison(rows, rows, n_resamples=100)
    strata = result["strata"]
    assert result["full"]["n_matched_rows"] == 8
    assert strata["ordinary"]["ordinary"]["n_matched_rows"] == 6
    assert strata["ordinary"]["ordinary"]["n_pairs"] == 2
    assert strata["target_regime"]["ordinary"]["n_matched_rows"] == 4
    assert strata["action_profile"]["calendar"]["n_matched_rows"] == 4
    assert result["ordinary_definition"] == "corrected == False"


@pytest.mark.parametrize(
    "patch",
    [
        {"success_delay_s": float("nan")},
        {"stale_count": -1},
        {"total_loss": 100},
        {"no_action": True},
        {"success": False},
    ],
)
def test_rejects_invalid_scoring_rows(patch):
    with pytest.raises(ValueError):
        summarize_claim_rows([dict(row("a", "p"), **patch)])
