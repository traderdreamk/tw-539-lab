"""Module kball: Single / 2-Pick / 3-Pick / 4-Pick Zero-Lookahead Blind Backtest & Wheel Breakeven Lab.

Strictly focused on official Taiwan Lottery rules (Daily 539 / 39M5) and pure mathematical
hypergeometric combinatorics. Zero underground/unofficial betting odds tables.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from common_539 import (
    BASE_PRIZES,
    EXACT_MATCH_PROBS,
    M39_COST,
    M39_PRIZES,
    NUM_BALLS,
    PICK_SIZE,
    SINGLE_BALL_PROB,
    TICKET_COST,
    TOTAL_COMBOS,
    benjamini_hochberg,
    calc_after_tax_prize,
)
from engine_models import MODEL_META, MODEL_ORDER

M8_KEY = "M8_PairTriple_Cooc"
R0_KEY = "R0_Random_Seed"
ALL_MODEL_KEYS = list(MODEL_ORDER) + [M8_KEY]
ALL_STRATEGY_KEYS = ALL_MODEL_KEYS + [R0_KEY]

KBALL_META: Dict[str, Dict[str, str]] = {
    **MODEL_META,
    M8_KEY: {"label": "M8 歷史共現配對專屬", "short": "M8 共現"},
    R0_KEY: {"label": "R0 同注數固定隨機對照", "short": "R0 隨機"},
}

# Precomputed index arrays for fast vectorized pair/triple co-occurrence tracking
_PAIRS_741: List[Tuple[int, int]] = list(itertools.combinations(range(NUM_BALLS), 2))
_PAIR_INDEX: Dict[Tuple[int, int], int] = {p: i for i, p in enumerate(_PAIRS_741)}
_TRIPLES_9139: List[Tuple[int, int, int]] = list(itertools.combinations(range(NUM_BALLS), 3))
_TRIP_INDEX: Dict[Tuple[int, int, int], int] = {t: i for i, t in enumerate(_TRIPLES_9139)}
_PAIR_IN_6: List[Tuple[int, int]] = list(itertools.combinations(range(6), 2))  # 15 pairs among top-6 balls
_PAIR_5: List[Tuple[int, int]] = list(itertools.combinations(range(5), 2))  # 10 pairs in 5 balls
_TRIP_5: List[Tuple[int, int, int]] = list(itertools.combinations(range(5), 3))  # 10 triples in 5 balls
_QUAD_5: List[Tuple[int, int, int, int]] = list(itertools.combinations(range(5), 4))  # 5 quads in 5 balls


def _build_kball_specs() -> Dict[int, Dict[str, Any]]:
    specs: Dict[int, Dict[str, Any]] = {}
    labels = {1: "單球（獨支／1 碼）", 2: "二合（2 碼／39樂合彩二合）", 3: "三合（3 碼／39樂合彩三合）", 4: "四合（4 碼／39樂合彩四合）"}
    short_labels = {1: "單球", 2: "二合", 3: "三合", 4: "四合"}
    for k in (1, 2, 3, 4):
        prob = math.comb(PICK_SIZE, k) / math.comb(NUM_BALLS, k)
        be_mult = 1.0 / prob
        if k in M39_PRIZES:
            gross = M39_PRIZES[k]
            net = calc_after_tax_prize(gross)
            gross_mult = gross / M39_COST
            net_mult = net / M39_COST
            ev_pre_pct = (prob * gross_mult - 1.0) * 100.0
            ev_aft_pct = (prob * net_mult - 1.0) * 100.0
            m39_cost = M39_COST
        else:
            gross = None
            net = None
            gross_mult = None
            net_mult = None
            ev_pre_pct = None
            ev_aft_pct = None
            m39_cost = None
        specs[k] = {
            "k": k,
            "key": f"k{k}",
            "label": labels[k],
            "short": short_labels[k],
            "num": math.comb(PICK_SIZE, k),
            "den": math.comb(NUM_BALLS, k),
            "prob": prob,
            "prob_pct": round(prob * 100.0, 6),
            "avg_gap_draws": round(be_mult, 2),
            "breakeven_mult": round(be_mult, 2),
            "m39_cost": m39_cost,
            "m39_gross": gross,
            "m39_net": net,
            "m39_gross_mult": round(gross_mult, 2) if gross_mult is not None else None,
            "m39_net_mult": round(net_mult, 2) if net_mult is not None else None,
            "m39_ev_pre_pct": round(ev_pre_pct, 2) if ev_pre_pct is not None else None,
            "m39_ev_aft_pct": round(ev_aft_pct, 2) if ev_aft_pct is not None else None,
        }
    return specs


KBALL_SPECS: Dict[int, Dict[str, Any]] = _build_kball_specs()

_D539_EV_PRE = sum(EXACT_MATCH_PROBS[k] * BASE_PRIZES[k] for k in (2, 3, 4, 5)) / TICKET_COST - 1.0
_D539_EV_AFT = sum(EXACT_MATCH_PROBS[k] * calc_after_tax_prize(BASE_PRIZES[k]) for k in (2, 3, 4, 5)) / TICKET_COST - 1.0
DAILY539_CONTROL: Dict[str, Any] = {
    "cost": TICKET_COST,
    "match_probs_pct": {
        "2": round(EXACT_MATCH_PROBS[2] * 100.0, 4),
        "3": round(EXACT_MATCH_PROBS[3] * 100.0, 4),
        "4": round(EXACT_MATCH_PROBS[4] * 100.0, 5),
        "5": round(EXACT_MATCH_PROBS[5] * 100.0, 6),
    },
    "any_prize_pct": round(sum(EXACT_MATCH_PROBS[k] for k in (2, 3, 4, 5)) * 100.0, 4),
    "ev_pre_pct": round(_D539_EV_PRE * 100.0, 2),
    "ev_aft_pct": round(_D539_EV_AFT * 100.0, 2),
}

# 10 evaluated tiers: (game_key, k, tier_key, tier_label, bets_per_draw, is_wheel5)
TIER_DEFS: List[Tuple[str, int, str, str, int, bool]] = [
    ("k1", 1, "top1", "Top-1（1注）", 1, False),
    ("k1", 1, "top3", "Top-3（3注）", 3, False),
    ("k1", 1, "top5", "Top-5（5注）", 5, False),
    ("k2", 2, "top1", "Top-1 組（1注）", 1, False),
    ("k2", 2, "top5", "Top-5 組（5注）", 5, False),
    ("k2", 2, "top10_w5", "Top-10 組／包5連碰（10注）", 10, True),
    ("k3", 3, "top1", "Top-1 組（1注）", 1, False),
    ("k3", 3, "top10_w5", "Top-10 組／包5連碰（10注）", 10, True),
    ("k4", 4, "top1", "Top-1 組（1注）", 1, False),
    ("k4", 4, "top5_w5", "Top-5 組／包5連碰（5注）", 5, True),
]


def wheel_hypergeom_pmf(k: int, m: int) -> Dict[int, float]:
    """Exact PMF of winning bets W = C(H, k) for H ~ Hypergeom(39, 5, m)."""
    if k < 1 or k > 4 or m < k or m > NUM_BALLS:
        return {0: 1.0}
    pmf: Dict[int, float] = {}
    h_max = min(PICK_SIZE, m)
    for h in range(h_max + 1):
        rem = PICK_SIZE - h
        if rem > NUM_BALLS - m:
            continue
        p_h = math.comb(m, h) * math.comb(NUM_BALLS - m, rem) / TOTAL_COMBOS
        if p_h <= 0.0:
            continue
        w = math.comb(h, k) if h >= k else 0
        pmf[w] = pmf.get(w, 0.0) + p_h
    return pmf


def compute_wheel_point(k: int, m: int) -> Dict[str, Any]:
    """Exact bet count, any-hit probability, and expected winning bets for wheeling m balls on k-pick."""
    if m < k:
        return {"m": m, "bets": 0, "any_hit_prob": 0.0, "any_hit_pct": 0.0, "exp_hits": 0.0}
    bets = math.comb(m, k)
    pmf = wheel_hypergeom_pmf(k, m)
    any_hit_prob = max(0.0, min(1.0, 1.0 - pmf.get(0, 0.0)))
    exp_hits = sum(w * p for w, p in pmf.items())
    return {
        "m": m,
        "bets": bets,
        "any_hit_prob": any_hit_prob,
        "any_hit_pct": round(any_hit_prob * 100.0, 4),
        "exp_hits": round(exp_hits, 5),
    }


def compute_wheel_curves() -> Dict[str, List[Dict[str, Any]]]:
    """Precompute exact m=1..20 wheeling curves for k=1..4."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for k in (1, 2, 3, 4):
        pts = []
        for m in range(1, 21):
            pt = compute_wheel_point(k, m)
            pts.append({
                "m": pt["m"],
                "b": pt["bets"],
                "p": pt["any_hit_pct"],
                "e": pt["exp_hits"],
            })
        out[f"k{k}"] = pts
    return out


def _max_losing_streak(hits_vec: np.ndarray) -> int:
    max_s = 0
    cur = 0
    for v in hits_vec:
        if v == 0:
            cur += 1
            if cur > max_s:
                max_s = cur
        else:
            cur = 0
    return max_s


def _bootstrap_rate_ci(hits_vec: np.ndarray, bets_per_draw: int, n_boot: int = 400, seed: int = 42) -> Tuple[float, float]:
    n = len(hits_vec)
    if n == 0 or bets_per_draw <= 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    rates = hits_vec.astype(np.float64) / float(bets_per_draw)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = rates[idx].mean()
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _eval_tier_metrics(
    hits_vec: np.ndarray,
    k: int,
    bets_per_draw: int,
) -> Dict[str, Any]:
    n_win = len(hits_vec)
    p_k = KBALL_SPECS[k]["prob"]
    total_bets = n_win * bets_per_draw
    total_hits = int(hits_vec.sum())
    hit_rate = total_hits / total_bets if total_bets > 0 else 0.0
    any_hit_draws = int((hits_vec > 0).sum())
    any_hit_rate = any_hit_draws / n_win if n_win > 0 else 0.0

    # Statistical significance: exact binomial for 1-bet or rare hits, else draw-level one-sided t-test
    if bets_per_draw == 1 or total_hits <= 5:
        pval = float(stats.binomtest(total_hits, total_bets, p_k, alternative="greater").pvalue)
    else:
        rates = hits_vec.astype(np.float64) / float(bets_per_draw)
        sd = float(rates.std(ddof=1))
        if sd <= 1e-12:
            pval = 0.5 if abs(hit_rate - p_k) <= 1e-12 else (0.0 if hit_rate > p_k else 1.0)
        else:
            t_stat = (hit_rate - p_k) / (sd / math.sqrt(n_win))
            pval = float(stats.t.sf(t_stat, df=n_win - 1))

    ci_lo, ci_hi = _bootstrap_rate_ci(hits_vec, bets_per_draw, n_boot=400, seed=42)
    max_streak = _max_losing_streak(hits_vec)
    be_mult = round(total_bets / total_hits, 2) if total_hits > 0 else None

    if k in M39_PRIZES:
        cost_twd = total_bets * M39_COST
        pre_win = total_hits * M39_PRIZES[k]
        aft_win = total_hits * calc_after_tax_prize(M39_PRIZES[k])
        pre_roi = round((pre_win - cost_twd) / cost_twd * 100.0, 2)
        aft_roi = round((aft_win - cost_twd) / cost_twd * 100.0, 2)
    else:
        cost_twd = None
        pre_win = None
        aft_win = None
        pre_roi = None
        aft_roi = None

    return {
        "n_draws": n_win,
        "bets": bets_per_draw,
        "total_bets": total_bets,
        "hits": total_hits,
        "rate_pct": round(hit_rate * 100.0, 4),
        "any_pct": round(any_hit_rate * 100.0, 4),
        "ci_pct": [round(ci_lo * 100.0, 4), round(ci_hi * 100.0, 4)],
        "p_value": round(pval, 5),
        "max_ls": max_streak,
        "be_mult": be_mult,
        "cost": cost_twd,
        "pre_win": pre_win,
        "aft_win": aft_win,
        "pre_roi": pre_roi,
        "aft_roi": aft_roi,
    }


def _update_top_quads(
    top_list: List[Tuple[int, Tuple[int, int, int, int]]],
    quad: Tuple[int, int, int, int],
    new_cnt: int,
    k_keep: int = 5,
) -> List[Tuple[int, Tuple[int, int, int, int]]]:
    """Maintain deterministic Top-K quads ranked by (count desc, tuple asc)."""
    filtered = [item for item in top_list if item[1] != quad]
    filtered.append((new_cnt, quad))
    filtered.sort(key=lambda x: (-x[0], x[1]))
    return filtered[:k_keep]


def compute_m8_causal_backtest(
    draws: List[Dict[str, Any]],
    eval_start: int,
) -> Dict[str, Any]:
    """Strictly causal M8 (cumulative co-occurrence) picks & hits with zero lookahead."""
    t_len = len(draws)
    n_eval = t_len - eval_start

    sing_cnt = np.zeros(NUM_BALLS, dtype=np.int32)
    pair_cnt = np.zeros(len(_PAIRS_741), dtype=np.int32)
    trip_cnt = np.zeros(len(_TRIPLES_9139), dtype=np.int32)
    quad_cnt: Dict[Tuple[int, int, int, int], int] = {}
    top5_quads: List[Tuple[int, Tuple[int, int, int, int]]] = []

    tie_39 = np.linspace(1e-6, 0.0, NUM_BALLS)
    tie_741 = np.linspace(1e-6, 0.0, len(_PAIRS_741))
    tie_9139 = np.linspace(1e-6, 0.0, len(_TRIPLES_9139))

    hits_map: Dict[str, np.ndarray] = {
        f"{gk}_{tk}": np.zeros(n_eval, dtype=np.int16)
        for gk, _k, tk, _tl, _b, _w in TIER_DEFS
    }
    # Store compact per-draw signature of M8 top-1 picks for zero-lookahead invariance tests
    top1_k2_picks = np.zeros((n_eval, 2), dtype=np.int8)
    top1_k3_picks = np.zeros((n_eval, 3), dtype=np.int8)
    top1_k4_picks = np.zeros((n_eval, 4), dtype=np.int8)

    for t in range(t_len):
        nums = sorted(int(x) - 1 for x in draws[t]["numbers"])
        num_set = set(nums)

        if t >= eval_start:
            ei = t - eval_start

            # k1: Top 1/3/5 single balls strictly from draws[0..t-1]
            s_order = np.argsort(-(sing_cnt.astype(np.float64) + tie_39))
            hits_map["k1_top1"][ei] = 1 if int(s_order[0]) in num_set else 0
            hits_map["k1_top3"][ei] = sum(1 for b in s_order[:3] if int(b) in num_set)
            hits_map["k1_top5"][ei] = sum(1 for b in s_order[:5] if int(b) in num_set)

            # k2: Top 1/5/10 historical co-occurring pairs strictly from draws[0..t-1]
            p_scores = pair_cnt.astype(np.float64) + tie_741
            p_top10_idx = np.argpartition(-p_scores, 10)[:10]
            p_top10_idx = p_top10_idx[np.argsort(-p_scores[p_top10_idx])]
            p_hits = [1 if (_PAIRS_741[idx][0] in num_set and _PAIRS_741[idx][1] in num_set) else 0 for idx in p_top10_idx]
            hits_map["k2_top1"][ei] = p_hits[0]
            hits_map["k2_top5"][ei] = sum(p_hits[:5])
            hits_map["k2_top10_w5"][ei] = sum(p_hits)
            top1_k2_picks[ei] = _PAIRS_741[p_top10_idx[0]]

            # k3: Top 1/10 historical co-occurring triples strictly from draws[0..t-1]
            tr_scores = trip_cnt.astype(np.float64) + tie_9139
            tr_top10_idx = np.argpartition(-tr_scores, 10)[:10]
            tr_top10_idx = tr_top10_idx[np.argsort(-tr_scores[tr_top10_idx])]
            tr_hits = [
                1 if (_TRIPLES_9139[idx][0] in num_set and _TRIPLES_9139[idx][1] in num_set and _TRIPLES_9139[idx][2] in num_set) else 0
                for idx in tr_top10_idx
            ]
            hits_map["k3_top1"][ei] = tr_hits[0]
            hits_map["k3_top10_w5"][ei] = sum(tr_hits)
            top1_k3_picks[ei] = _TRIPLES_9139[tr_top10_idx[0]]

            # k4: Top 1/5 historical co-occurring quads strictly from draws[0..t-1]
            if len(top5_quads) >= 5:
                q_cands = [q for _c, q in top5_quads]
            else:
                q_cands = [q for _c, q in top5_quads]
                seen_q = set(q_cands)
                for off in range(5):
                    fb = tuple(sorted((off, off + 1, off + 2, off + 3)))
                    if fb not in seen_q:
                        q_cands.append(fb)
                        seen_q.add(fb)
                    if len(q_cands) >= 5:
                        break
            q_hits = [1 if all(b in num_set for b in q) else 0 for q in q_cands[:5]]
            hits_map["k4_top1"][ei] = q_hits[0]
            hits_map["k4_top5_w5"][ei] = sum(q_hits)
            top1_k4_picks[ei] = q_cands[0]

        # Update causal cumulative counts ONLY AFTER scoring draw t
        for b in nums:
            sing_cnt[b] += 1
        for i, j in _PAIR_5:
            pair_cnt[_PAIR_INDEX[(nums[i], nums[j])]] += 1
        for i, j, l_idx in _TRIP_5:
            trip_cnt[_TRIP_INDEX[(nums[i], nums[j], nums[l_idx])]] += 1
        for i, j, l_idx, r_idx in _QUAD_5:
            q = (nums[i], nums[j], nums[l_idx], nums[r_idx])
            nc = quad_cnt.get(q, 0) + 1
            quad_cnt[q] = nc
            if len(top5_quads) < 5 or nc > top5_quads[-1][0] or (nc == top5_quads[-1][0] and q < top5_quads[-1][1]):
                top5_quads = _update_top_quads(top5_quads, q, nc, k_keep=5)

    return {
        "hits_map": hits_map,
        "final_sing_cnt": sing_cnt,
        "final_pair_cnt": pair_cnt,
        "final_trip_cnt": trip_cnt,
        "top1_k2_picks": top1_k2_picks,
        "top1_k3_picks": top1_k3_picks,
        "top1_k4_picks": top1_k4_picks,
    }


def _evaluate_model_matrix(
    pm: np.ndarray,
    y_eval: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Vectorized evaluation of one probability model M0..M7 across all 10 tiers."""
    n_eval = y_eval.shape[0]
    tie_eps = np.linspace(1e-12, 0.0, NUM_BALLS)[None, :]
    ranked = np.argsort(-(pm + tie_eps), axis=1)

    # Single-ball picks
    h1 = np.take_along_axis(y_eval, ranked[:, :1], axis=1).sum(axis=1).astype(np.int16)
    h3 = np.take_along_axis(y_eval, ranked[:, :3], axis=1).sum(axis=1).astype(np.int16)
    h5 = np.take_along_axis(y_eval, ranked[:, :5], axis=1).sum(axis=1).astype(np.int16)

    # k2/k3/k4 top-1 combo hits
    h_k2_1 = (np.take_along_axis(y_eval, ranked[:, :2], axis=1).sum(axis=1) == 2).astype(np.int16)
    h_k3_1 = (np.take_along_axis(y_eval, ranked[:, :3], axis=1).sum(axis=1) == 3).astype(np.int16)
    h_k4_1 = (np.take_along_axis(y_eval, ranked[:, :4], axis=1).sum(axis=1) == 4).astype(np.int16)

    # k2/k3/k4 5-ball wheel hits: exact C(H5, k)
    h_k2_w5 = np.where(h5 >= 2, h5 * (h5 - 1) // 2, 0).astype(np.int16)
    h_k3_w5 = np.where(h5 >= 3, h5 * (h5 - 1) * (h5 - 2) // 6, 0).astype(np.int16)
    h_k4_w5 = np.where(h5 >= 4, np.where(h5 == 5, 5, 1), 0).astype(np.int16)

    # k2 top-5 pairs by p_a * p_b among top-6 ranked balls (15 candidate pairs, exact vectorized)
    top6 = ranked[:, :6]
    p_top6 = np.take_along_axis(pm + tie_eps, top6, axis=1)
    y_top6 = np.take_along_axis(y_eval, top6, axis=1)
    pair_scores = np.empty((n_eval, 15), dtype=np.float64)
    pair_hit = np.empty((n_eval, 15), dtype=np.int16)
    for pi, (a, b) in enumerate(_PAIR_IN_6):
        pair_scores[:, pi] = p_top6[:, a] * p_top6[:, b]
        pair_hit[:, pi] = ((y_top6[:, a] + y_top6[:, b]) == 2).astype(np.int16)
    p5_idx = np.argsort(-pair_scores, axis=1)[:, :5]
    h_k2_5 = np.take_along_axis(pair_hit, p5_idx, axis=1).sum(axis=1).astype(np.int16)

    return {
        "k1_top1": h1,
        "k1_top3": h3,
        "k1_top5": h5,
        "k2_top1": h_k2_1,
        "k2_top5": h_k2_5,
        "k2_top10_w5": h_k2_w5,
        "k3_top1": h_k3_1,
        "k3_top10_w5": h_k3_w5,
        "k4_top1": h_k4_1,
        "k4_top5_w5": h_k4_w5,
    }


def _evaluate_random_control(y_eval: np.ndarray, seed: int = 20261231) -> Dict[str, np.ndarray]:
    """Fixed-seed equal-bet-count random control matching every tier's exact bet structure."""
    n_eval = y_eval.shape[0]
    rng = np.random.default_rng(seed)

    # Generate random permutations of 39 balls per draw cleanly for wheel/top-K selections
    out: Dict[str, np.ndarray] = {
        f"{gk}_{tk}": np.zeros(n_eval, dtype=np.int16)
        for gk, _k, tk, _tl, _b, _w in TIER_DEFS
    }
    p_idx_pool = np.arange(len(_PAIRS_741), dtype=np.int32)
    pair_arr = np.array(_PAIRS_741, dtype=np.int32)

    for i in range(n_eval):
        row = y_eval[i]
        perm = rng.permutation(NUM_BALLS)
        h5 = int(row[perm[:5]].sum())
        out["k1_top1"][i] = int(row[perm[0]])
        out["k1_top3"][i] = int(row[perm[:3]].sum())
        out["k1_top5"][i] = h5
        out["k2_top1"][i] = 1 if int(row[perm[:2]].sum()) == 2 else 0
        out["k2_top10_w5"][i] = (h5 * (h5 - 1)) // 2 if h5 >= 2 else 0
        out["k3_top1"][i] = 1 if int(row[perm[:3]].sum()) == 3 else 0
        out["k3_top10_w5"][i] = (h5 * (h5 - 1) * (h5 - 2)) // 6 if h5 >= 3 else 0
        out["k4_top1"][i] = 1 if int(row[perm[:4]].sum()) == 4 else 0
        out["k4_top5_w5"][i] = 5 if h5 == 5 else (1 if h5 == 4 else 0)

        # 5 distinct random pairs for k2_top5
        rp5 = rng.choice(p_idx_pool, size=5, replace=False)
        pa = pair_arr[rp5]
        out["k2_top5"][i] = int(((row[pa[:, 0]] + row[pa[:, 1]]) == 2).sum())

    return out


def _build_next_rankings(
    draws: List[Dict[str, Any]],
    p_m7_next: np.ndarray,
    om_next: np.ndarray,
    sing_cnt: np.ndarray,
    pair_cnt: np.ndarray,
    trip_cnt: np.ndarray,
    anchor_rates: Dict[str, float],
) -> Dict[str, Any]:
    """Build T+1 research-only Top-10 rankings (M7 prob product vs all-history co-occurrence)."""
    t_len = len(draws)
    cnt30 = np.zeros(NUM_BALLS, dtype=np.int32)
    for d in draws[-30:]:
        for b in d["numbers"]:
            cnt30[int(b) - 1] += 1

    # k1 Top-10 by M7 prob
    m7_order = np.argsort(-p_m7_next)
    k1_top10 = [
        {
            "ball": int(b + 1),
            "m7_pct": round(float(p_m7_next[b]) * 100.0, 2),
            "om": int(round(float(om_next[b]))),
            "c30": int(cnt30[b]),
            "hist_pct": round(float(sing_cnt[b]) / t_len * 100.0, 2),
        }
        for b in m7_order[:10]
    ]

    # k2 M7 product Top-10 (exact among top-12 M7 balls => 66 pairs)
    top12 = [int(b) for b in m7_order[:12]]
    p_exp_2 = KBALL_SPECS[2]["prob"]
    k2_m7_all = []
    for a_i, b_i in itertools.combinations(top12, 2):
        lo, hi = (a_i, b_i) if a_i < b_i else (b_i, a_i)
        cnt_p = int(pair_cnt[_PAIR_INDEX[(lo, hi)]])
        exp_p = t_len * p_exp_2
        k2_m7_all.append({
            "balls": [lo + 1, hi + 1],
            "score_pct": round(float(p_m7_next[lo] * p_m7_next[hi]) * 100.0, 3),
            "cnt": cnt_p,
            "lift": round(cnt_p / max(1e-9, exp_p), 2),
        })
    k2_m7_all.sort(key=lambda r: (-r["score_pct"], -r["cnt"], r["balls"]))
    k2_m7_top10 = k2_m7_all[:10]

    # k2 all-history co-occurrence Top-10
    p_top10_idx = np.argpartition(-pair_cnt, 10)[:10]
    p_top10_idx = p_top10_idx[np.argsort(-pair_cnt[p_top10_idx])]
    k2_cooc_top10 = []
    for idx in p_top10_idx:
        lo, hi = _PAIRS_741[int(idx)]
        cnt_p = int(pair_cnt[int(idx)])
        k2_cooc_top10.append({
            "balls": [lo + 1, hi + 1],
            "cnt": cnt_p,
            "rate_pct": round(cnt_p / t_len * 100.0, 2),
            "lift": round(cnt_p / max(1e-9, t_len * p_exp_2), 2),
        })

    # k3 M7 product Top-10 (exact among top-12 M7 balls => 220 triples)
    p_exp_3 = KBALL_SPECS[3]["prob"]
    k3_m7_all = []
    for a_i, b_i, c_i in itertools.combinations(top12, 3):
        t_s = tuple(sorted((a_i, b_i, c_i)))
        cnt_t = int(trip_cnt[_TRIP_INDEX[t_s]])
        k3_m7_all.append({
            "balls": [t_s[0] + 1, t_s[1] + 1, t_s[2] + 1],
            "score_pct": round(float(p_m7_next[t_s[0]] * p_m7_next[t_s[1]] * p_m7_next[t_s[2]]) * 100.0, 4),
            "cnt": cnt_t,
            "lift": round(cnt_t / max(1e-9, t_len * p_exp_3), 2),
        })
    k3_m7_all.sort(key=lambda r: (-r["score_pct"], -r["cnt"], r["balls"]))
    k3_m7_top10 = k3_m7_all[:10]

    # k3 all-history co-occurrence Top-10
    tr_top10_idx = np.argpartition(-trip_cnt, 10)[:10]
    tr_top10_idx = tr_top10_idx[np.argsort(-trip_cnt[tr_top10_idx])]
    k3_cooc_top10 = []
    for idx in tr_top10_idx:
        t_s = _TRIPLES_9139[int(idx)]
        cnt_t = int(trip_cnt[int(idx)])
        k3_cooc_top10.append({
            "balls": [t_s[0] + 1, t_s[1] + 1, t_s[2] + 1],
            "cnt": cnt_t,
            "rate_pct": round(cnt_t / t_len * 100.0, 3),
            "lift": round(cnt_t / max(1e-9, t_len * p_exp_3), 2),
        })

    return {
        "anchors": anchor_rates,
        "k1_top10": k1_top10,
        "k2_m7_top10": k2_m7_top10,
        "k2_cooc_top10": k2_cooc_top10,
        "k3_m7_top10": k3_m7_top10,
        "k3_cooc_top10": k3_cooc_top10,
    }


def run_kball_engine(
    draws: List[Dict[str, Any]],
    models_out: Dict[str, Any],
) -> Dict[str, Any]:
    """Run complete kball zero-lookahead evaluation, wheel curves, and T+1 rankings."""
    internal = models_out["_internal"]
    preds: Dict[str, np.ndarray] = internal["preds"]
    omission_eval: np.ndarray = internal["omission_eval"]
    eval_start: int = int(internal["eval_start"])
    y_eval: np.ndarray = internal["y_eval"]

    n_eval = y_eval.shape[0]
    eval_draws = draws[eval_start:]
    one_y_len = min(313, n_eval)
    one_y_cut = n_eval - one_y_len

    # 1. Evaluate M0..M7 vectorized
    strat_hits: Dict[str, Dict[str, np.ndarray]] = {}
    for mname in MODEL_ORDER:
        strat_hits[mname] = _evaluate_model_matrix(preds[mname][:n_eval], y_eval)

    # 2. Evaluate strictly causal M8 cumulative co-occurrence strategy
    m8_res = compute_m8_causal_backtest(draws, eval_start)
    strat_hits[M8_KEY] = m8_res["hits_map"]

    # 3. Evaluate fixed-seed equal-bet random control R0
    strat_hits[R0_KEY] = _evaluate_random_control(y_eval, seed=20261231)

    # 4. Build window results ('full' and '1y') + BH-FDR over 90 hypotheses (9 models × 10 tiers)
    windows_meta = {
        "full": {
            "label": f"全歷史 OOS（{n_eval:,} 期）",
            "n_draws": n_eval,
            "start_date": eval_draws[0]["date"],
            "end_date": eval_draws[-1]["date"],
            "slice": slice(0, n_eval),
        },
        "1y": {
            "label": f"近 1 年（{one_y_len} 期）",
            "n_draws": one_y_len,
            "start_date": eval_draws[one_y_cut]["date"],
            "end_date": eval_draws[-1]["date"],
            "slice": slice(one_y_cut, n_eval),
        },
    }

    backtest_out: Dict[str, Dict[str, Any]] = {}
    fdr_summary: Dict[str, Dict[str, Any]] = {}

    for wkey, winfo in windows_meta.items():
        sl = winfo["slice"]
        win_tiers: Dict[str, List[Dict[str, Any]]] = {}
        fdr_pvals: List[float] = []
        fdr_refs: List[Tuple[str, int]] = []  # (full_tier_key, row_index)

        for gk, k_val, tk, _tl, bets_pd, _iw5 in TIER_DEFS:
            ftk = f"{gk}_{tk}"
            rows: List[Dict[str, Any]] = []
            for sk in ALL_STRATEGY_KEYS:
                hv = strat_hits[sk][ftk][sl]
                met = _eval_tier_metrics(hv, k_val, bets_pd)
                met["m"] = sk
                met["q_value"] = None
                met["fdr_sig"] = False
                if sk in ALL_MODEL_KEYS:
                    fdr_pvals.append(met["p_value"])
                    fdr_refs.append((ftk, len(rows)))
                rows.append(met)
            win_tiers[ftk] = rows

        q_vals, rej = benjamini_hochberg(fdr_pvals, alpha=0.05)
        raw_sig = 0
        fdr_sig_cnt = 0
        for idx, (ftk, r_i) in enumerate(fdr_refs):
            win_tiers[ftk][r_i]["q_value"] = round(float(q_vals[idx]), 4)
            win_tiers[ftk][r_i]["fdr_sig"] = bool(rej[idx])
            if fdr_pvals[idx] < 0.05:
                raw_sig += 1
            if rej[idx]:
                fdr_sig_cnt += 1

        fdr_summary[wkey] = {
            "total_tests": len(fdr_pvals),
            "raw_p_lt_005": raw_sig,
            "expected_fp_null": round(len(fdr_pvals) * 0.05, 1),
            "fdr_survivors": fdr_sig_cnt,
        }
        backtest_out[wkey] = win_tiers

    # 5. Anchor OOS hit rates for Next-Draw ranking disclaimer
    def _find_rate(ftk: str, model_key: str) -> float:
        for row in backtest_out["full"][ftk]:
            if row["m"] == model_key:
                return float(row["rate_pct"])
        return 0.0

    anchors = {
        "m7_k1_top5_pct": _find_rate("k1_top5", "M7_Adaptive_Meta_Ensemble"),
        "m7_k1_top1_pct": _find_rate("k1_top1", "M7_Adaptive_Meta_Ensemble"),
        "m7_k2_top1_pct": _find_rate("k2_top1", "M7_Adaptive_Meta_Ensemble"),
        "m7_k2_w5_pct": _find_rate("k2_top10_w5", "M7_Adaptive_Meta_Ensemble"),
        "m8_k2_top10_pct": _find_rate("k2_top10_w5", M8_KEY),
        "m7_k3_top1_pct": _find_rate("k3_top1", "M7_Adaptive_Meta_Ensemble"),
        "m7_k3_w5_pct": _find_rate("k3_top10_w5", "M7_Adaptive_Meta_Ensemble"),
        "m8_k3_top10_pct": _find_rate("k3_top10_w5", M8_KEY),
    }

    # Note: omission_eval[n_eval] is strictly raw omission count (or scaled? check!)
    # engine_models stores raw omission_eval / 6.8? Check exact caller if needed; let's compute exact raw omission from draws!
    raw_om = np.zeros(NUM_BALLS, dtype=np.int32)
    for b in range(NUM_BALLS):
        target = b + 1
        gap = 0
        for d in reversed(draws):
            if target in d["numbers"]:
                break
            gap += 1
        raw_om[b] = gap

    next_rankings = _build_next_rankings(
        draws=draws,
        p_m7_next=preds["M7_Adaptive_Meta_Ensemble"][n_eval],
        om_next=raw_om,
        sing_cnt=m8_res["final_sing_cnt"],
        pair_cnt=m8_res["final_pair_cnt"],
        trip_cnt=m8_res["final_trip_cnt"],
        anchor_rates=anchors,
    )

    tiers_meta: Dict[str, List[Dict[str, Any]]] = {"k1": [], "k2": [], "k3": [], "k4": []}
    for gk, k_val, tk, t_label, bets_pd, is_w5 in TIER_DEFS:
        pt = compute_wheel_point(k_val, 5) if is_w5 else None
        theo_any = pt["any_hit_pct"] if pt else round((1.0 - (1.0 - KBALL_SPECS[k_val]["prob"]) ** bets_pd) * 100.0, 4)
        # Exact theoretical any-hit for k1 top-K and k2 top-5 distinct pairs
        if gk == "k1":
            theo_any = compute_wheel_point(1, bets_pd)["any_hit_pct"]
        elif gk == "k2" and tk == "top5":
            # Exact union bound approx not needed; note 1 - (1 - 10/741)^5 = 6.567% as independent ref
            theo_any = round((1.0 - (1.0 - KBALL_SPECS[2]["prob"]) ** bets_pd) * 100.0, 4)
        elif tk == "top1":
            theo_any = round(KBALL_SPECS[k_val]["prob"] * 100.0, 4)
        tiers_meta[gk].append({
            "key": f"{gk}_{tk}",
            "short_key": tk,
            "label": t_label,
            "bets": bets_pd,
            "theo_rate_pct": round(KBALL_SPECS[k_val]["prob"] * 100.0, 4),
            "theo_any_pct": theo_any,
        })

    return {
        "specs": {f"k{k}": KBALL_SPECS[k] for k in (1, 2, 3, 4)},
        "daily539_control": DAILY539_CONTROL,
        "strategies": [{"key": k, "label": KBALL_META[k]["label"], "short": KBALL_META[k]["short"]} for k in ALL_STRATEGY_KEYS],
        "tiers": tiers_meta,
        "windows": {
            k: {lk: lv for lk, lv in v.items() if lk != "slice"}
            for k, v in windows_meta.items()
        },
        "fdr_summary": fdr_summary,
        "backtest": backtest_out,
        "wheel_curves": compute_wheel_curves(),
        "next_rankings": next_rankings,
        "_note": "純統計數學與台灣彩券官方公開規則研究；不含任何非官方／地下賠率表。",
    }
