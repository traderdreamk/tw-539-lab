"""Exact 575,757 C(39, 5) combinatorics enumeration vs historical Daily 539 distributions."""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

from common_539 import (
    EXACT_CONSEC_RATE,
    EXACT_ODD_32_23_RATE,
    EXACT_REPEAT_RATE,
    EXACT_SAME_TAIL_RATE,
    NUM_BALLS,
    PICK_SIZE,
    PRIMES_39,
    TOTAL_COMBOS,
)


def enumerate_all_combos() -> np.ndarray:
    """Return all 575,757 sorted 5-ball combinations as uint8 array of shape (575757, 5)."""
    arr = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(1, NUM_BALLS + 1), PICK_SIZE)),
        dtype=np.uint8,
        count=TOTAL_COMBOS * PICK_SIZE,
    ).reshape(TOTAL_COMBOS, PICK_SIZE)
    return arr


def _compute_metrics_matrix(combos: np.ndarray) -> Dict[str, np.ndarray]:
    """Vectorized structural metric computation for any (N, 5) sorted combo matrix."""
    c = combos.astype(np.int32)
    sums = c.sum(axis=1)
    spans = c[:, 4] - c[:, 0]
    odds = (c % 2 == 1).sum(axis=1)
    bigs = (c >= 20).sum(axis=1)

    prime_mask = np.zeros(NUM_BALLS + 1, dtype=np.int32)
    for p in PRIMES_39:
        prime_mask[p] = 1
    primes = prime_mask[c].sum(axis=1)

    # Consecutive pairs
    d1 = c[:, 1] - c[:, 0]
    d2 = c[:, 2] - c[:, 1]
    d3 = c[:, 3] - c[:, 2]
    d4 = c[:, 4] - c[:, 3]
    consec = (d1 == 1).astype(np.int32) + (d2 == 1) + (d3 == 1) + (d4 == 1)

    # Distinct tails via bitmask (10 bits)
    tails = c % 10
    tail_bits = np.zeros(c.shape[0], dtype=np.int32)
    for j in range(PICK_SIZE):
        tail_bits |= (1 << tails[:, j])
    distinct_tails = np.zeros(c.shape[0], dtype=np.int32)
    for bit in range(10):
        distinct_tails += (tail_bits >> bit) & 1

    # AC value: distinct pairwise differences (10 pairs) minus 4
    # Differences range from 1..38 (fits in int64 bitmask!)
    diff_bits = np.zeros(c.shape[0], dtype=np.int64)
    for i in range(PICK_SIZE):
        for j in range(i + 1, PICK_SIZE):
            diff_bits |= (np.int64(1) << (c[:, j] - c[:, i]).astype(np.int64))
    # Vectorized popcount for bits 1..38
    distinct_diffs = np.zeros(c.shape[0], dtype=np.int32)
    # Use byte lookup table for fast exact popcount
    lut = np.array([bin(x).count("1") for x in range(256)], dtype=np.int32)
    raw_bytes = diff_bits.view(np.uint8).reshape(-1, 8)
    distinct_diffs = lut[raw_bytes].sum(axis=1)
    ac_vals = distinct_diffs - 4

    # 4-zone counts: 01-10, 11-20, 21-30, 31-39
    z0 = (c <= 10).sum(axis=1)
    z1 = ((c >= 11) & (c <= 20)).sum(axis=1)
    z2 = ((c >= 21) & (c <= 30)).sum(axis=1)
    z3 = (c >= 31).sum(axis=1)
    empty_zones = (z0 == 0).astype(np.int32) + (z1 == 0) + (z2 == 0) + (z3 == 0)

    # Digit sums
    digit_sum = ((c // 10) + (c % 10)).sum(axis=1)

    return {
        "sum": sums,
        "span": spans,
        "odd_count": odds,
        "big_count": bigs,
        "prime_count": primes,
        "consec_pairs": consec,
        "distinct_tails": distinct_tails,
        "ac_value": ac_vals,
        "empty_zones": empty_zones,
        "digit_sum": digit_sum,
    }


def _chi2_compare(theo_probs: np.ndarray, obs_counts: np.ndarray) -> Tuple[float, float, int]:
    """Pearson chi-square goodness-of-fit merging ultra-rare expected bins (<5)."""
    n_obs = float(obs_counts.sum())
    if n_obs <= 0:
        return 0.0, 1.0, 0
    exp_counts = theo_probs * n_obs
    # Group bins with expected < 5 into merged tail buckets
    merged_o: List[float] = []
    merged_e: List[float] = []
    acc_o = 0.0
    acc_e = 0.0
    for o, e in zip(obs_counts.astype(float), exp_counts.astype(float)):
        if e <= 0:
            continue
        acc_o += o
        acc_e += e
        if acc_e >= 5.0:
            merged_o.append(acc_o)
            merged_e.append(acc_e)
            acc_o = 0.0
            acc_e = 0.0
    if acc_e > 0:
        if merged_e:
            merged_o[-1] += acc_o
            merged_e[-1] += acc_e
        else:
            merged_o.append(acc_o)
            merged_e.append(acc_e)
    k = len(merged_e)
    if k <= 1:
        return 0.0, 1.0, 0
    stat = sum((o - e) ** 2 / e for o, e in zip(merged_o, merged_e))
    dof = k - 1
    pval = float(stats.chi2.sf(stat, dof))
    return round(stat, 4), round(pval, 6), dof


def _binned_dist(
    theo_arr: np.ndarray,
    obs_arr: np.ndarray,
    bins: List[Tuple[str, int, int]],
) -> Dict[str, Any]:
    theo_counts = np.array([int(((theo_arr >= lo) & (theo_arr <= hi)).sum()) for _, lo, hi in bins], dtype=np.int64)
    obs_counts = np.array([int(((obs_arr >= lo) & (obs_arr <= hi)).sum()) for _, lo, hi in bins], dtype=np.int64)
    theo_probs = theo_counts / float(theo_arr.size)
    obs_probs = obs_counts / float(max(1, obs_arr.size))
    chi2_stat, pval, dof = _chi2_compare(theo_probs, obs_counts)
    return {
        "labels": [label for label, _, _ in bins],
        "theo_pct": [round(float(p) * 100.0, 4) for p in theo_probs],
        "obs_pct": [round(float(p) * 100.0, 4) for p in obs_probs],
        "theo_count": [int(x) for x in theo_counts],
        "obs_count": [int(x) for x in obs_counts],
        "chi2": chi2_stat,
        "p_value": pval,
        "dof": dof,
        "theo_mean": round(float(theo_arr.mean()), 4),
        "obs_mean": round(float(obs_arr.mean()), 4),
    }


def _discrete_dist(
    theo_arr: np.ndarray,
    obs_arr: np.ndarray,
    values: List[int],
    labels: List[str] | None = None,
) -> Dict[str, Any]:
    bins = [(labels[i] if labels else str(v), v, v) for i, v in enumerate(values)]
    return _binned_dist(theo_arr, obs_arr, bins)


def run_combinatorics_engine(draws: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact 575,757 distributions and compare against all historical draws."""
    all_combos = enumerate_all_combos()
    theo = _compute_metrics_matrix(all_combos)

    hist_matrix = np.array([sorted(d["numbers"]) for d in draws], dtype=np.uint8)
    obs = _compute_metrics_matrix(hist_matrix)

    # Exact repeat count from draw t-1 -> t
    rep_counts = np.zeros(6, dtype=np.int64)
    for i in range(1, len(draws)):
        ov = len(set(draws[i]["numbers"]) & set(draws[i - 1]["numbers"]))
        rep_counts[ov] += 1
    rep_theo = np.array(
        [math.comb(5, k) * math.comb(34, 5 - k) / TOTAL_COMBOS for k in range(6)],
        dtype=np.float64,
    )
    rep_chi2, rep_p, rep_dof = _chi2_compare(rep_theo, rep_counts)
    n_rep = max(1, int(rep_counts.sum()))

    # Sum bins: 15..185 (every 10 units)
    sum_bins = [
        ("15-49", 15, 49),
        ("50-59", 50, 59),
        ("60-69", 60, 69),
        ("70-79", 70, 79),
        ("80-89", 80, 89),
        ("90-99", 90, 99),
        ("100-109", 100, 109),
        ("110-119", 110, 119),
        ("120-129", 120, 129),
        ("130-139", 130, 139),
        ("140-149", 140, 149),
        ("150-185", 150, 185),
    ]
    span_bins = [
        ("4-14", 4, 14),
        ("15-19", 15, 19),
        ("20-23", 20, 23),
        ("24-27", 24, 27),
        ("28-31", 28, 31),
        ("32-35", 32, 35),
        ("36-38", 36, 38),
    ]

    # Exact verification scalars
    theo_odd_32_23 = float(((theo["odd_count"] == 3) | (theo["odd_count"] == 2)).mean())
    obs_odd_32_23 = float(((obs["odd_count"] == 3) | (obs["odd_count"] == 2)).mean())
    theo_consec_ge1 = float((theo["consec_pairs"] >= 1).mean())
    obs_consec_ge1 = float((obs["consec_pairs"] >= 1).mean())
    theo_same_tail = float((theo["distinct_tails"] < 5).mean())
    obs_same_tail = float((obs["distinct_tails"] < 5).mean())
    obs_repeat_rate = float(rep_counts[1:].sum() / n_rep)

    # Exact percentiles for healthy filter bands
    sum_pct = {f"p{p}": int(np.percentile(theo["sum"], p)) for p in (5, 10, 25, 50, 75, 90, 95)}
    span_pct = {f"p{p}": int(np.percentile(theo["span"], p)) for p in (5, 10, 25, 50, 75, 90, 95)}

    distributions = {
        "sum": _binned_dist(theo["sum"], obs["sum"], sum_bins),
        "span": _binned_dist(theo["span"], obs["span"], span_bins),
        "ac": _discrete_dist(theo["ac_value"], obs["ac_value"], list(range(7))),
        "odd_even": _discrete_dist(
            theo["odd_count"],
            obs["odd_count"],
            list(range(6)),
            labels=[f"{o}:{5 - o}" for o in range(6)],
        ),
        "big_small": _discrete_dist(
            theo["big_count"],
            obs["big_count"],
            list(range(6)),
            labels=[f"{b}:{5 - b}" for b in range(6)],
        ),
        "prime": _discrete_dist(theo["prime_count"], obs["prime_count"], list(range(6))),
        "consec": _discrete_dist(
            theo["consec_pairs"],
            obs["consec_pairs"],
            list(range(5)),
            labels=["0組", "1組", "2組", "3組", "4組"],
        ),
        "distinct_tails": _discrete_dist(
            theo["distinct_tails"],
            obs["distinct_tails"],
            [2, 3, 4, 5],
            labels=["2尾", "3尾", "4尾", "5尾(無同尾)"],
        ),
        "empty_zones": _discrete_dist(
            theo["empty_zones"],
            obs["empty_zones"],
            [0, 1, 2, 3],
            labels=["0斷區", "1斷區", "2斷區", "3斷區"],
        ),
        "repeat": {
            "labels": ["0碼", "1碼", "2碼", "3碼", "4碼", "5碼"],
            "theo_pct": [round(float(p) * 100.0, 4) for p in rep_theo],
            "obs_pct": [round(float(c) / n_rep * 100.0, 4) for c in rep_counts],
            "theo_count": [round(float(p) * n_rep, 2) for p in rep_theo],
            "obs_count": [int(c) for c in rep_counts],
            "chi2": rep_chi2,
            "p_value": rep_p,
            "dof": rep_dof,
            "theo_mean": round(5 * 5 / 39, 4),
            "obs_mean": round(float(sum(k * c for k, c in enumerate(rep_counts)) / n_rep), 4),
        },
    }

    # Exact verification table for the core theoretical anchors
    exact_checks = {
        "total_combos": TOTAL_COMBOS,
        "odd_32_23": {
            "formula_pct": round(EXACT_ODD_32_23_RATE * 100, 4),
            "enum_pct": round(theo_odd_32_23 * 100, 4),
            "obs_pct": round(obs_odd_32_23 * 100, 4),
        },
        "consec_ge1": {
            "formula_pct": round(EXACT_CONSEC_RATE * 100, 4),
            "enum_pct": round(theo_consec_ge1 * 100, 4),
            "obs_pct": round(obs_consec_ge1 * 100, 4),
        },
        "same_tail": {
            "formula_pct": round(EXACT_SAME_TAIL_RATE * 100, 4),
            "enum_pct": round(theo_same_tail * 100, 4),
            "obs_pct": round(obs_same_tail * 100, 4),
        },
        "repeat_ge1": {
            "formula_pct": round(EXACT_REPEAT_RATE * 100, 4),
            "obs_pct": round(obs_repeat_rate * 100, 4),
        },
        "sum_percentiles": sum_pct,
        "span_percentiles": span_pct,
    }

    return {
        "exact_checks": exact_checks,
        "distributions": distributions,
        "n_draws": len(draws),
        "healthy_filter_coverage_pct": round(
            float(
                (
                    (theo["sum"] >= 70)
                    & (theo["sum"] <= 130)
                    & (theo["odd_count"] >= 2)
                    & (theo["odd_count"] <= 3)
                    & (theo["ac_value"] >= 4)
                    & (theo["distinct_tails"] >= 4)
                    & (theo["span"] >= 16)
                    & (theo["span"] <= 36)
                ).mean()
            )
            * 100.0,
            2,
        ),
    }
