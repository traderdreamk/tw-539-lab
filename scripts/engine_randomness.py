"""Engine 1: Physical Randomness Audit for Taiwan Lottery Daily 539.

Implements:
- Hypergeometric-corrected 39-ball uniformity chi-square test across windows & eras
- Draw-order (positions 1..5) uniformity tests & 5x39 contingency test
- Wald-Wolfowitz runs tests (per ball & draw-sum median)
- Lag 1..5 autocorrelation tests (per ball & draw-level metrics)
- Benjamini-Hochberg FDR multiple-testing correction reporting false positives vs survivors
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

from common_539 import (
    NUM_BALLS,
    PICK_SIZE,
    SINGLE_BALL_PROB,
    benjamini_hochberg,
    wilson_ci,
)


def _binary_matrix(draws: List[Dict[str, Any]]) -> np.ndarray:
    n = len(draws)
    mat = np.zeros((n, NUM_BALLS), dtype=np.int8)
    for t, d in enumerate(draws):
        for b in d["numbers"]:
            mat[t, int(b) - 1] = 1
    return mat


def _omission_stats(col: np.ndarray) -> Tuple[int, int, float]:
    """Return (current_omission, max_omission, avg_omission) for binary column (oldest->newest)."""
    idx = np.flatnonzero(col)
    n = len(col)
    if len(idx) == 0:
        return n, n, float(n)
    current = int(n - 1 - idx[-1])
    gaps: List[int] = [int(idx[0])]
    if len(idx) > 1:
        gaps.extend((idx[1:] - idx[:-1] - 1).tolist())
    gaps_with_cur = gaps + [current]
    max_om = max(gaps_with_cur)
    avg_om = float(np.mean(gaps)) if gaps else float(current)
    return current, int(max_om), round(avg_om, 2)


def _runs_test_binary(seq: np.ndarray) -> Tuple[float, float]:
    """Wald-Wolfowitz runs test on binary 0/1 sequence. Returns (z_stat, two_sided_p)."""
    n1 = int(seq.sum())
    n0 = int(len(seq) - n1)
    if n1 < 5 or n0 < 5:
        return 0.0, 1.0
    runs = 1 + int(np.sum(seq[1:] != seq[:-1]))
    n = n0 + n1
    mu = 1.0 + (2.0 * n0 * n1) / n
    var = (2.0 * n0 * n1 * (2.0 * n0 * n1 - n)) / (n * n * (n - 1))
    if var <= 0:
        return 0.0, 1.0
    # Continuity correction
    diff = runs - mu
    z = (abs(diff) - 0.5) / math.sqrt(var) if abs(diff) > 0.5 else 0.0
    if diff < 0:
        z = -z
    p = float(2.0 * stats.norm.sf(abs(z)))
    return round(z, 4), round(p, 6)


def _autocorr_lag(seq: np.ndarray, lag: int) -> Tuple[float, float]:
    """Sample autocorrelation at lag k with large-sample z-test."""
    x = seq.astype(np.float64)
    n = len(x)
    if n <= lag + 10:
        return 0.0, 1.0
    x_c = x - x.mean()
    denom = float(np.dot(x_c, x_c))
    if denom <= 1e-12:
        return 0.0, 1.0
    r = float(np.dot(x_c[:-lag], x_c[lag:]) / denom)
    z = r * math.sqrt(n)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return round(r, 5), round(p, 6)


def audit_window(draws: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    """Run finite-population-corrected chi-square uniformity & per-ball stats on a draw window."""
    n = len(draws)
    if n == 0:
        return {"label": label, "n_draws": 0, "chi2_q": 0.0, "dof": 38, "p_value": 1.0, "balls": []}
    mat = _binary_matrix(draws)
    counts = mat.sum(axis=0).astype(np.int64)
    expected = n * SINGLE_BALL_PROB
    # Exact finite-population-corrected uniformity test (without replacement of k=5 from m=39):
    # Q = ((m - 1) / (m - k)) * sum((O_i - E)^2 / E) ~ chi2(m - 1)
    pearson_raw = float(np.sum((counts - expected) ** 2 / expected))
    fpc_factor = (NUM_BALLS - 1.0) / (NUM_BALLS - PICK_SIZE)  # 38/34
    q_stat = fpc_factor * pearson_raw
    dof = NUM_BALLS - 1
    p_chi2 = float(stats.chi2.sf(q_stat, dof))

    sd_single = math.sqrt(n * SINGLE_BALL_PROB * (1.0 - SINGLE_BALL_PROB))
    balls: List[Dict[str, Any]] = []
    for i in range(NUM_BALLS):
        cnt = int(counts[i])
        z = (cnt - expected) / sd_single if sd_single > 0 else 0.0
        p_ball = float(2.0 * stats.norm.sf(abs(z)))
        ci_lo, ci_hi = wilson_ci(cnt, n)
        cur_om, max_om, avg_om = _omission_stats(mat[:, i])
        balls.append({
            "ball": i + 1,
            "count": cnt,
            "expected": round(expected, 2),
            "freq_pct": round((cnt / n) * 100.0, 2),
            "z_score": round(z, 3),
            "p_value": round(p_ball, 6),
            "ci95_lo_pct": round(ci_lo * 100.0, 2),
            "ci95_hi_pct": round(ci_hi * 100.0, 2),
            "omission_cur": cur_om,
            "omission_max": max_om,
            "omission_avg": avg_om,
            "tail": (i + 1) % 10,
            "zone": 0 if i + 1 <= 10 else (1 if i + 1 <= 20 else (2 if i + 1 <= 30 else 3)),
        })

    q_vals, rej = benjamini_hochberg([b["p_value"] for b in balls], alpha=0.05)
    for b, qv, rj in zip(balls, q_vals, rej):
        b["q_value"] = round(qv, 6)
        b["fdr_sig"] = rj

    raw_lt_005 = sum(1 for b in balls if b["p_value"] < 0.05)
    fdr_surv = sum(1 for b in balls if b["fdr_sig"])

    return {
        "label": label,
        "n_draws": n,
        "start_date": draws[0]["date"],
        "end_date": draws[-1]["date"],
        "chi2_raw": round(pearson_raw, 4),
        "chi2_q": round(q_stat, 4),
        "fpc_factor": round(fpc_factor, 4),
        "dof": dof,
        "p_value": round(p_chi2, 6),
        "raw_p_lt_005": raw_lt_005,
        "fdr_survivors": fdr_surv,
        "balls": balls,
    }


def _audit_draw_order(draws: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Audit uniformity of each draw-order position (1..5) and 5x39 independence."""
    valid = [d["draw_order"] for d in draws if isinstance(d.get("draw_order"), list) and len(d["draw_order"]) == 5]
    n = len(valid)
    if n < 20:
        return {"n_draws": n, "positions": [], "contingency": {"chi2": 0.0, "dof": 152, "p_value": 1.0}}, []

    arr = np.array(valid, dtype=np.int32)
    table = np.zeros((PICK_SIZE, NUM_BALLS), dtype=np.int64)
    for pos in range(PICK_SIZE):
        cnts = np.bincount(arr[:, pos], minlength=NUM_BALLS + 1)[1 : NUM_BALLS + 1]
        table[pos] = cnts

    positions: List[Dict[str, Any]] = []
    cell_tests: List[Dict[str, Any]] = []
    p_cell = 1.0 / NUM_BALLS
    exp = n * p_cell
    sd_cell = math.sqrt(n * p_cell * (1.0 - p_cell))

    for pos in range(PICK_SIZE):
        cnts = table[pos]
        chi2_stat = float(np.sum((cnts - exp) ** 2 / exp))
        pval = float(stats.chi2.sf(chi2_stat, NUM_BALLS - 1))
        z_arr = (cnts - exp) / sd_cell
        max_idx = int(np.argmax(np.abs(z_arr)))
        positions.append({
            "position": pos + 1,
            "chi2": round(chi2_stat, 4),
            "dof": NUM_BALLS - 1,
            "p_value": round(pval, 6),
            "max_abs_ball": max_idx + 1,
            "max_abs_count": int(cnts[max_idx]),
            "max_abs_z": round(float(z_arr[max_idx]), 3),
            "counts": [int(c) for c in cnts],
        })
        for bi in range(NUM_BALLS):
            z = float(z_arr[bi])
            p_b = float(2.0 * stats.norm.sf(abs(z)))
            cell_tests.append({
                "family": "draw_order_pos",
                "name": f"落球第{pos + 1}支-{bi + 1:02d}",
                "stat": round(z, 3),
                "p_value": p_b,
            })

    cont_chi2, cont_p, cont_dof, _ = stats.chi2_contingency(table)
    return {
        "n_draws": n,
        "coverage_pct": round((n / max(1, len(draws))) * 100.0, 2),
        "positions": positions,
        "contingency": {
            "chi2": round(float(cont_chi2), 4),
            "dof": int(cont_dof),
            "p_value": round(float(cont_p), 6),
        },
    }, cell_tests


def run_randomness_engine(draws: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run full Engine 1 randomness audit suite with global Benjamini-Hochberg FDR control."""
    full_audit = audit_window(draws, "全期間")

    window_defs = [
        ("all", "全期間", draws),
        ("last_100", "近 100 期", draws[-100:]),
        ("last_300", "近 300 期", draws[-300:]),
        ("last_500", "近 500 期", draws[-500:]),
        ("last_1000", "近 1000 期", draws[-1000:]),
        ("era_3", "第 3 屆 (2007–2013)", [d for d in draws if d.get("era") == 3]),
        ("era_4", "第 4 屆 (2014–2023)", [d for d in draws if d.get("era") == 4]),
        ("era_5", "第 5 屆 (2024+)", [d for d in draws if d.get("era") == 5]),
    ]

    windows_summary: Dict[str, Dict[str, Any]] = {}
    windows_balls: Dict[str, List[Dict[str, Any]]] = {}
    for key, label, subset in window_defs:
        res = audit_window(subset, label)
        # Keep summary light; store compact ball table per window for frontend switcher
        windows_summary[key] = {k: v for k, v in res.items() if k != "balls"}
        windows_balls[key] = [
            [
                b["ball"],
                b["count"],
                b["expected"],
                b["z_score"],
                b["p_value"],
                b["omission_cur"],
                b["omission_max"],
                b["omission_avg"],
            ]
            for b in res["balls"]
        ]

    # Global FDR family across all full-period simultaneous tests:
    # 39 ball uniformity Z-tests + 195 draw-order pos×ball tests + 39 runs tests + 195 lag 1..5 autocorr tests = 468
    all_tests: List[Dict[str, Any]] = []
    for b in full_audit["balls"]:
        all_tests.append({
            "family": "ball_freq",
            "name": f"全期頻率-{b['ball']:02d}",
            "stat": b["z_score"],
            "p_value": b["p_value"],
        })

    draw_order_audit, order_tests = _audit_draw_order(draws)
    all_tests.extend(order_tests)

    mat = _binary_matrix(draws)
    runs_summary: List[Dict[str, Any]] = []
    for i in range(NUM_BALLS):
        z_r, p_r = _runs_test_binary(mat[:, i])
        runs_summary.append({"ball": i + 1, "z": z_r, "p_value": p_r})
        all_tests.append({
            "family": "runs",
            "name": f"游程-{i + 1:02d}",
            "stat": z_r,
            "p_value": p_r,
        })

    # Draw-sum median runs test
    sums = np.array([sum(d["numbers"]) for d in draws], dtype=np.float64)
    sum_med = float(np.median(sums))
    sum_runs_z, sum_runs_p = _runs_test_binary((sums >= sum_med).astype(np.int8))

    # Lag 1..5 autocorrelation per ball & aggregate series
    lag_agg: List[Dict[str, Any]] = []
    for lag in range(1, 6):
        rs = []
        sig_raw = 0
        for i in range(NUM_BALLS):
            r, p = _autocorr_lag(mat[:, i], lag)
            rs.append(abs(r))
            if p < 0.05:
                sig_raw += 1
            all_tests.append({
                "family": f"lag_{lag}",
                "name": f"Lag{lag}自相關-{i + 1:02d}",
                "stat": r,
                "p_value": p,
            })
        sum_r, sum_p = _autocorr_lag(sums, lag)
        span_arr = np.array([max(d["numbers"]) - min(d["numbers"]) for d in draws], dtype=np.float64)
        span_r, span_p = _autocorr_lag(span_arr, lag)
        odd_arr = np.array([sum(1 for x in d["numbers"] if x % 2 == 1) for d in draws], dtype=np.float64)
        odd_r, odd_p = _autocorr_lag(odd_arr, lag)
        lag_agg.append({
            "lag": lag,
            "mean_abs_ball_r": round(float(np.mean(rs)), 5),
            "max_abs_ball_r": round(float(np.max(rs)), 5),
            "raw_ball_p_lt_005": sig_raw,
            "sum_r": sum_r,
            "sum_p": sum_p,
            "span_r": span_r,
            "span_p": span_p,
            "odd_r": odd_r,
            "odd_p": odd_p,
        })

    q_vals, rej = benjamini_hochberg([t["p_value"] for t in all_tests], alpha=0.05)
    for t, qv, rj in zip(all_tests, q_vals, rej):
        t["q_value"] = round(qv, 6)
        t["fdr_sig"] = rj

    total_tests = len(all_tests)
    raw_fp = sum(1 for t in all_tests if t["p_value"] < 0.05)
    fdr_survivors = [t for t in all_tests if t["fdr_sig"]]
    by_family: Dict[str, Dict[str, int]] = {}
    for t in all_tests:
        fam = t["family"]
        if fam not in by_family:
            by_family[fam] = {"total": 0, "raw_lt_005": 0, "fdr_sig": 0}
        by_family[fam]["total"] += 1
        if t["p_value"] < 0.05:
            by_family[fam]["raw_lt_005"] += 1
        if t["fdr_sig"]:
            by_family[fam]["fdr_sig"] += 1

    top_extreme = sorted(all_tests, key=lambda t: t["p_value"])[:10]

    # Traffic-light verdict
    full_p = full_audit["p_value"]
    era5_p = windows_summary["era_5"]["p_value"]
    if len(fdr_survivors) == 0 and full_p >= 0.01 and era5_p >= 0.01:
        verdict = "PASS_RANDOM"
        verdict_zh = "高度符合公平隨機分布（綠燈）"
    elif len(fdr_survivors) <= 1 and full_p >= 0.001:
        verdict = "WATCH"
        verdict_zh = "大致隨機但有邊緣波動（黃燈觀察）"
    else:
        verdict = "ANOMALY"
        verdict_zh = "偵測到顯著偏誤訊號（紅燈複查）"

    return {
        "verdict": verdict,
        "verdict_zh": verdict_zh,
        "full_p_value": full_p,
        "full_chi2_q": full_audit["chi2_q"],
        "era_compare": {
            "era_3_p": windows_summary["era_3"]["p_value"],
            "era_4_p": windows_summary["era_4"]["p_value"],
            "era_5_p": windows_summary["era_5"]["p_value"],
        },
        "windows": windows_summary,
        "windows_balls": windows_balls,
        "draw_order": draw_order_audit,
        "sum_runs_test": {"median": sum_med, "z": sum_runs_z, "p_value": sum_runs_p},
        "lag_autocorr": lag_agg,
        "runs_raw_lt_005": sum(1 for r in runs_summary if r["p_value"] < 0.05),
        "fdr": {
            "alpha": 0.05,
            "total_tests": total_tests,
            "raw_p_lt_005": raw_fp,
            "expected_fp_under_null": round(total_tests * 0.05, 1),
            "fdr_survivors_count": len(fdr_survivors),
            "fdr_survivors": fdr_survivors[:10],
            "by_family": by_family,
            "top_extreme": top_extreme,
        },
    }
