"""Engine 5: Daily 5-Ticket War Room Generator, Covering-Design Wheeling, and Full-History Blind Backtest.

Produces 5 distinct structurally healthy 5-ball tickets for the next draw (T+1):
1. meta_core (量化集成核心組): Top M7 Meta-Ensemble joint log-prob
2. folk_drag (民間版路＋拖牌共振組): Top M4 Folk Pattern + Drag resonance
3. omission_rebound (極端遺漏回歸組): 2-3 high-omission cold balls balanced with M2/M7
4. anti_crowd (反擁擠高 EV 孤狼組): Maximizes Engine 4 Anti-Crowd Score (lowest cap-split risk)
5. wheeling_complement (旋轉矩陣覆蓋補洞組): Covers remaining gaps in Top-15 core pool
   maximizing unique 2-pairs & 3-triples while minimizing overlap with Tickets 1-4.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from common_539 import (
    NUM_BALLS,
    PICK_SIZE,
    SINGLE_BALL_PROB,
    TICKET_COST,
    calc_tier_prize_for_draw,
    compute_ticket_features,
    infer_next_period,
    next_draw_date_tw,
    weekday_zh,
)

# Precomputed index templates for ultra-fast vectorized candidate evaluation
_TEMPL_12 = np.array(list(itertools.combinations(range(12), 5)), dtype=np.int32)  # (792, 5)
_TEMPL_14 = np.array(list(itertools.combinations(range(14), 5)), dtype=np.int32)  # (2002, 5)
_TEMPL_15 = np.array(list(itertools.combinations(range(15), 5)), dtype=np.int32)  # (3003, 5)
_PAIR_IDX = [(i, j) for i in range(5) for j in range(i + 1, 5)]  # 10 pairs
_TRIP_IDX = [(i, j, k) for i in range(5) for j in range(i + 1, 5) for k in range(j + 1, 5)]  # 10 triples

# Fast lookup for AC value on (M, 5) sorted arrays
_POPCOUNT_LUT = np.array([bin(x).count("1") for x in range(256)], dtype=np.int32)

STREAMS = [
    ("meta_core", "第 1 組｜量化集成核心組", "M7 Meta-Ensemble"),
    ("folk_drag", "第 2 組｜民間版路＋拖牌共振組", "M4 Folk & Drag"),
    ("omission_rebound", "第 3 組｜極端遺漏回歸組", "M2 Omission Rebound"),
    ("anti_crowd", "第 4 組｜反擁擠高 EV 孤狼組", "Anti-Crowd Optimizer"),
    ("wheeling_complement", "第 5 組｜旋轉矩陣覆蓋補洞組", "Covering Design Wheel"),
]


def _vec_healthy_mask(combos_sorted: np.ndarray, strict: bool = True) -> np.ndarray:
    """Vectorized healthy-structure filter on sorted (M, 5) balls in 1..39."""
    c = combos_sorted.astype(np.int32)
    s = c.sum(axis=1)
    span = c[:, 4] - c[:, 0]
    odd = (c % 2 == 1).sum(axis=1)

    tails = c % 10
    tb = np.zeros(c.shape[0], dtype=np.int32)
    for j in range(5):
        tb |= (1 << tails[:, j])
    dtails = _POPCOUNT_LUT[tb & 0xFF] + _POPCOUNT_LUT[(tb >> 8) & 0xFF]

    db = np.zeros(c.shape[0], dtype=np.int64)
    for i, j in _PAIR_IDX:
        db |= (np.int64(1) << (c[:, j] - c[:, i]).astype(np.int64))
    ac = _POPCOUNT_LUT[db.view(np.uint8).reshape(-1, 8)].sum(axis=1) - 4

    if strict:
        return (s >= 70) & (s <= 130) & (odd >= 2) & (odd <= 3) & (ac >= 4) & (dtails >= 4) & (span >= 16) & (span <= 36)
    return (s >= 60) & (s <= 140) & (odd >= 1) & (odd <= 4) & (ac >= 3) & (dtails >= 3) & (span >= 12) & (span <= 38)


def _vec_anti_crowd_scores(
    combos_sorted: np.ndarray,
    ac_model: Dict[str, Any],
    prev_set_mask: np.ndarray,
    clip: bool = True,
) -> np.ndarray:
    """Vectorized 0..100 Anti-Crowd Score matching Engine 4 feature order."""
    c = combos_sorted.astype(np.int32)
    bday_ratio = (c <= 31).sum(axis=1) / 5.0
    high_cnt = (c >= 32).sum(axis=1).astype(np.float64)
    consec = (
        (c[:, 1] - c[:, 0] == 1).astype(np.int32)
        + (c[:, 2] - c[:, 1] == 1)
        + (c[:, 3] - c[:, 2] == 1)
        + (c[:, 4] - c[:, 3] == 1)
    ).astype(np.float64)
    db = np.zeros(c.shape[0], dtype=np.int64)
    for i, j in _PAIR_IDX:
        db |= (np.int64(1) << (c[:, j] - c[:, i]).astype(np.int64))
    ac = _POPCOUNT_LUT[db.view(np.uint8).reshape(-1, 8)].sum(axis=1) - 4
    low_ac = (ac <= 3).astype(np.float64)
    tails = c % 10
    lucky78 = ((tails == 7) | (tails == 8)).sum(axis=1).astype(np.float64)
    rep = prev_set_mask[c].sum(axis=1).astype(np.float64)
    drag_heat = np.ones(c.shape[0], dtype=np.float64)
    sum_dev = np.abs(c.sum(axis=1) - 100.0) / 20.0

    coefs = ac_model["coefs_raw"]
    pred_log = (
        float(ac_model["intercept_raw"])
        + bday_ratio * coefs[0]
        + high_cnt * coefs[1]
        + consec * coefs[2]
        + low_ac * coefs[3]
        + lucky78 * coefs[4]
        + rep * coefs[5]
        + drag_heat * coefs[6]
        + sum_dev * coefs[7]
    )
    lo = float(ac_model["log_q05"])
    hi = float(ac_model["log_q95"])
    span = max(0.05, hi - lo)
    raw = (1.0 - (pred_log - lo) / span) * 100.0
    if clip:
        return np.clip(raw, 1.0, 99.0)
    return raw


def _pick_best_combo(
    pool_balls_1based: np.ndarray,
    templ: np.ndarray,
    scores_fn,
    exclude: Set[Tuple[int, ...]],
    extra_mask_fn=None,
) -> Tuple[int, ...]:
    """Select highest-scoring healthy unique combo from pool."""
    cands = np.sort(pool_balls_1based[templ], axis=1)
    mask = _vec_healthy_mask(cands, strict=True)
    if extra_mask_fn is not None:
        ext = extra_mask_fn(cands)
        if (mask & ext).any():
            mask = mask & ext
        elif ext.any():
            mask = ext
    if not mask.any():
        mask = _vec_healthy_mask(cands, strict=False)
        if not mask.any():
            mask = np.ones(cands.shape[0], dtype=bool)
    valid_idx = np.flatnonzero(mask)
    scores = scores_fn(cands[valid_idx])
    order = np.argsort(-scores)
    for oi in order:
        tup = tuple(int(x) for x in cands[valid_idx[oi]])
        if tup not in exclude:
            return tup
    # Extreme fallback
    return tuple(int(x) for x in cands[0])


def _pair_key(a: int, b: int) -> int:
    return (a << 6) | b


def _trip_key(a: int, b: int, c: int) -> int:
    return (a << 12) | (b << 6) | c


def generate_daily5_fast(
    p_m7: np.ndarray,
    p_m4: np.ndarray,
    p_m2: np.ndarray,
    om_ratio: np.ndarray,
    prev_nums: Sequence[int],
    ac_model: Dict[str, Any],
    use_compact_wheel: bool = False,
) -> List[Tuple[int, ...]]:
    """Fast deterministic generation of the 5 tickets for a single draw."""
    prev_mask = np.zeros(NUM_BALLS + 1, dtype=np.int32)
    for x in prev_nums:
        prev_mask[int(x)] = 1

    log_m7 = np.log(np.clip(p_m7, 1e-6, 0.99))
    log_m4 = np.log(np.clip(p_m4, 1e-6, 0.99))
    log_m2 = np.log(np.clip(p_m2, 1e-6, 0.99))
    tie = np.linspace(1e-8, 0.0, NUM_BALLS)

    chosen: Set[Tuple[int, ...]] = set()
    tickets: List[Tuple[int, ...]] = []

    # 1. Meta-Ensemble Core
    pool1 = np.argsort(-(p_m7 + tie))[:12] + 1
    t1 = _pick_best_combo(
        pool1,
        _TEMPL_12,
        lambda c: log_m7[c - 1].sum(axis=1),
        chosen,
    )
    chosen.add(t1)
    tickets.append(t1)

    # 2. Folk & Drag Resonance
    pool2 = np.argsort(-(p_m4 + tie))[:12] + 1
    t2 = _pick_best_combo(
        pool2,
        _TEMPL_12,
        lambda c: log_m4[c - 1].sum(axis=1),
        chosen,
    )
    chosen.add(t2)
    tickets.append(t2)

    # 3. Omission Rebound (include 2-3 of top-6 longest-omission balls)
    cold_top6 = np.argsort(-(om_ratio + tie))[:6] + 1
    cold_mask = np.zeros(NUM_BALLS + 1, dtype=np.int32)
    cold_mask[cold_top6] = 1
    # Merge cold_top6 with top remaining M7 balls to size 12
    m7_ranked = (np.argsort(-(p_m7 + tie)) + 1).tolist()
    pool3_list = [int(b) for b in cold_top6]
    for b in m7_ranked:
        if b not in pool3_list:
            pool3_list.append(b)
        if len(pool3_list) >= 12:
            break
    pool3 = np.array(pool3_list, dtype=np.int32)
    t3 = _pick_best_combo(
        pool3,
        _TEMPL_12,
        lambda c: (0.7 * log_m2[c - 1] + 0.3 * log_m7[c - 1]).sum(axis=1),
        chosen,
        extra_mask_fn=lambda c: (cold_mask[c].sum(axis=1) >= 2) & (cold_mask[c].sum(axis=1) <= 3),
    )
    chosen.add(t3)
    tickets.append(t3)

    # 4. Anti-Crowd Optimizer (blend M7 rank + anti-crowd high numbers bias to form pool of 12/14)
    high_bias = np.array([0.08 if (b + 1) >= 32 else (-0.01 if (b + 1) % 10 in (7, 8) else 0.0) for b in range(NUM_BALLS)])
    pool4 = np.argsort(-(p_m7 + high_bias * SINGLE_BALL_PROB + tie))[: (12 if use_compact_wheel else 14)] + 1
    templ4 = _TEMPL_12 if use_compact_wheel else _TEMPL_14
    prev13_mat = np.zeros((len(tickets), NUM_BALLS + 1), dtype=np.int32)
    for ti, tk in enumerate(tickets):
        for x in tk:
            prev13_mat[ti, x] = 1

    def _score_t4(c: np.ndarray) -> np.ndarray:
        raw_ac = _vec_anti_crowd_scores(c, ac_model, prev_mask, clip=False)
        ov_max_13 = np.zeros(c.shape[0], dtype=np.int32)
        for ti in range(prev13_mat.shape[0]):
            ov_max_13 = np.maximum(ov_max_13, prev13_mat[ti, c].sum(axis=1))
        div_pen = 12.0 * np.maximum(0, ov_max_13 - 2)
        return raw_ac + 3.0 * log_m7[c - 1].sum(axis=1) - div_pen

    t4 = _pick_best_combo(
        pool4,
        templ4,
        _score_t4,
        chosen,
    )
    chosen.add(t4)
    tickets.append(t4)

    # 5. Covering-Design Wheeling Complement over Top-15 core pool (union of top M7 & M4)
    pool5_list: List[int] = []
    m4_ranked = (np.argsort(-(p_m4 + tie)) + 1).tolist()
    for a, b in zip(m7_ranked, m4_ranked):
        if a not in pool5_list:
            pool5_list.append(a)
        if b not in pool5_list and len(pool5_list) < 15:
            pool5_list.append(b)
        if len(pool5_list) >= (14 if use_compact_wheel else 15):
            break
    pool5 = np.array(pool5_list, dtype=np.int32)
    templ5 = _TEMPL_14 if use_compact_wheel else _TEMPL_15

    # Fast exact coverage scoring against tickets 1..4
    cov_balls = np.zeros(NUM_BALLS + 1, dtype=np.int32)
    cov_pairs: Set[int] = set()
    cov_trips: Set[int] = set()
    prev_mat = np.zeros((4, NUM_BALLS + 1), dtype=np.int32)
    for ti, tk in enumerate(tickets):
        for x in tk:
            cov_balls[x] = 1
            prev_mat[ti, x] = 1
        for i, j in _PAIR_IDX:
            cov_pairs.add(_pair_key(tk[i], tk[j]))
        for i, j, k in _TRIP_IDX:
            cov_trips.add(_trip_key(tk[i], tk[j], tk[k]))

    cands5 = np.sort(pool5[templ5], axis=1)
    hmask = _vec_healthy_mask(cands5, strict=True)
    if not hmask.any():
        hmask = _vec_healthy_mask(cands5, strict=False)
    valid_idx = np.flatnonzero(hmask) if hmask.any() else np.arange(cands5.shape[0])
    cv = cands5[valid_idx]

    # Vectorized ball & overlap penalty first
    new_balls = (1 - cov_balls[cv]).sum(axis=1).astype(np.float64)
    ov_max = np.zeros(cv.shape[0], dtype=np.int32)
    for ti in range(4):
        ov_t = prev_mat[ti, cv].sum(axis=1)
        ov_max = np.maximum(ov_max, ov_t)
    base_score = new_balls * 15.0 - ov_max * 25.0 + 0.05 * _vec_anti_crowd_scores(cv, ac_model, prev_mask)

    # Exact pair/triple coverage bonus across top 250 pre-filtered candidates (or all in live mode!)
    if use_compact_wheel and cv.shape[0] > 180:
        cand_order = np.argsort(-base_score)[:180]
    else:
        cand_order = np.argsort(-base_score)

    best_score = -1e9
    best_t5 = None
    for ci in cand_order:
        row = cv[ci]
        tup = (int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4]))
        if tup in chosen:
            continue
        new_p = sum(1 for i, j in _PAIR_IDX if _pair_key(tup[i], tup[j]) not in cov_pairs)
        new_tr = sum(1 for i, j, k in _TRIP_IDX if _trip_key(tup[i], tup[j], tup[k]) not in cov_trips)
        sc = float(base_score[ci]) + new_p * 10.0 + new_tr * 2.0
        if sc > best_score:
            best_score = sc
            best_t5 = tup
    if best_t5 is None:
        best_t5 = tuple(int(x) for x in cv[0])
    tickets.append(best_t5)
    return tickets


def _portfolio_metrics(tickets: List[Tuple[int, ...]]) -> Dict[str, Any]:
    balls_seen = set()
    pairs_seen = set()
    trips_seen = set()
    for tk in tickets:
        s = sorted(tk)
        balls_seen.update(s)
        for i, j in _PAIR_IDX:
            pairs_seen.add((s[i], s[j]))
        for i, j, k in _TRIP_IDX:
            trips_seen.add((s[i], s[j], s[k]))
    ov_mat = [[len(set(tickets[i]) & set(tickets[j])) for j in range(5)] for i in range(5)]
    max_pair_ov = max(ov_mat[i][j] for i in range(5) for j in range(i + 1, 5))
    return {
        "distinct_balls": len(balls_seen),
        "total_slots": 25,
        "unique_pairs": len(pairs_seen),
        "max_pairs": 50,
        "unique_triples": len(trips_seen),
        "max_triples": 50,
        "max_pair_overlap": max_pair_ov,
        "overlap_matrix": ov_mat,
        "covered_balls": sorted(balls_seen),
    }


def _run_daily5_backtest(
    eval_draws: List[Dict[str, Any]],
    prev_draws_before_eval: List[Dict[str, Any]],
    preds: Dict[str, np.ndarray],
    omission_eval: np.ndarray,
    ac_model: Dict[str, Any],
) -> Dict[str, Any]:
    """Causal blind backtest of Daily 5 strategy vs seeded Random 5 quick-pick."""
    n_eval = len(eval_draws)
    cost_per_draw = 5 * TICKET_COST  # 250 TWD

    rng = np.random.default_rng(20261230)

    # Track per-draw results for strategy & random baseline
    s_pre = np.zeros(n_eval, dtype=np.float64)
    s_aft = np.zeros(n_eval, dtype=np.float64)
    r_pre = np.zeros(n_eval, dtype=np.float64)
    r_aft = np.zeros(n_eval, dtype=np.float64)

    s_hits_hist = {2: 0, 3: 0, 4: 0, 5: 0}
    r_hits_hist = {2: 0, 3: 0, 4: 0, 5: 0}
    r_hits_1y = {2: 0, 3: 0, 4: 0, 5: 0}
    s_any_win2 = np.zeros(n_eval, dtype=np.int8)
    r_any_win2 = np.zeros(n_eval, dtype=np.int8)
    s_distinct_balls = np.zeros(n_eval, dtype=np.float64)
    r_distinct_balls = np.zeros(n_eval, dtype=np.float64)
    s_unique_pairs = np.zeros(n_eval, dtype=np.float64)
    r_unique_pairs = np.zeros(n_eval, dtype=np.float64)

    # Per-stream tracking (Tickets 1..5)
    stream_stats = [
        {"key": k, "label": lbl, "hits": {2: 0, 3: 0, 4: 0, 5: 0}, "pre_win": 0, "aft_win": 0, "pre_1y": 0, "aft_1y": 0, "hits_1y": {2: 0, 3: 0, 4: 0, 5: 0}}
        for k, lbl, _ in STREAMS
    ]

    p_m7_all = preds["M7_Adaptive_Meta_Ensemble"]
    p_m4_all = preds["M4_Folk_Pattern_Composite"]
    p_m2_all = preds["M2_Omission_Reversion"]

    # Determine last 1 year index (313 draws or calendar 365 days)
    one_y_cut = max(0, n_eval - 313)

    for i in range(n_eval):
        draw = eval_draws[i]
        win_set = set(draw["numbers"])
        prev_nums = prev_draws_before_eval[-1]["numbers"] if i == 0 else eval_draws[i - 1]["numbers"]

        tks = generate_daily5_fast(
            p_m7_all[i],
            p_m4_all[i],
            p_m2_all[i],
            omission_eval[i],
            prev_nums,
            ac_model,
            use_compact_wheel=True,
        )

        # Random 5 distinct tickets
        rtks_set: Set[Tuple[int, ...]] = set()
        rtks: List[Tuple[int, ...]] = []
        while len(rtks) < 5:
            comb = tuple(sorted(int(x) for x in rng.choice(np.arange(1, 40), size=5, replace=False)))
            if comb not in rtks_set:
                rtks_set.add(comb)
                rtks.append(comb)

        # Score strategy tickets
        sp_g = 0
        sp_a = 0
        s_balls = set()
        s_pairs = set()
        for ti, tk in enumerate(tks):
            s_balls.update(tk)
            for a, b in _PAIR_IDX:
                s_pairs.add((tk[a], tk[b]))
            m = len(win_set.intersection(tk))
            if m >= 2:
                s_hits_hist[m] += 1
                s_any_win2[i] = 1
                stream_stats[ti]["hits"][m] += 1
                if i >= one_y_cut:
                    stream_stats[ti]["hits_1y"][m] += 1
            gp = calc_tier_prize_for_draw(m, draw, after_tax=False)
            ap = calc_tier_prize_for_draw(m, draw, after_tax=True)
            sp_g += gp
            sp_a += ap
            stream_stats[ti]["pre_win"] += gp
            stream_stats[ti]["aft_win"] += ap
            if i >= one_y_cut:
                stream_stats[ti]["pre_1y"] += gp
                stream_stats[ti]["aft_1y"] += ap

        s_pre[i] = sp_g - cost_per_draw
        s_aft[i] = sp_a - cost_per_draw
        s_distinct_balls[i] = len(s_balls)
        s_unique_pairs[i] = len(s_pairs)

        # Score random tickets
        rp_g = 0
        rp_a = 0
        r_balls = set()
        r_pairs = set()
        for tk in rtks:
            r_balls.update(tk)
            for a, b in _PAIR_IDX:
                r_pairs.add((tk[a], tk[b]))
            m = len(win_set.intersection(tk))
            if m >= 2:
                r_hits_hist[m] += 1
                if i >= one_y_cut:
                    r_hits_1y[m] += 1
                r_any_win2[i] = 1
            rp_g += calc_tier_prize_for_draw(m, draw, after_tax=False)
            rp_a += calc_tier_prize_for_draw(m, draw, after_tax=True)

        r_pre[i] = rp_g - cost_per_draw
        r_aft[i] = rp_a - cost_per_draw
        r_distinct_balls[i] = len(r_balls)
        r_unique_pairs[i] = len(r_pairs)

    def _summarize_slice(sl: slice) -> Dict[str, Any]:
        nd = len(eval_draws[sl])
        tot_cost = nd * cost_per_draw
        return {
            "n_draws": nd,
            "total_cost_twd": tot_cost,
            "strategy": {
                "pretax_net_twd": int(round(s_pre[sl].sum())),
                "aftertax_net_twd": int(round(s_aft[sl].sum())),
                "pretax_roi_pct": round(float(s_pre[sl].sum() / tot_cost * 100.0), 2),
                "aftertax_roi_pct": round(float(s_aft[sl].sum() / tot_cost * 100.0), 2),
                "any_win_draw_pct": round(float(s_any_win2[sl].mean() * 100.0), 2),
                "avg_distinct_balls": round(float(s_distinct_balls[sl].mean()), 2),
                "avg_unique_pairs": round(float(s_unique_pairs[sl].mean()), 2),
            },
            "random": {
                "pretax_net_twd": int(round(r_pre[sl].sum())),
                "aftertax_net_twd": int(round(r_aft[sl].sum())),
                "pretax_roi_pct": round(float(r_pre[sl].sum() / tot_cost * 100.0), 2),
                "aftertax_roi_pct": round(float(r_aft[sl].sum() / tot_cost * 100.0), 2),
                "any_win_draw_pct": round(float(r_any_win2[sl].mean() * 100.0), 2),
                "avg_distinct_balls": round(float(r_distinct_balls[sl].mean()), 2),
                "avg_unique_pairs": round(float(r_unique_pairs[sl].mean()), 2),
            },
            "coverage_lift_balls": round(float(s_distinct_balls[sl].mean() - r_distinct_balls[sl].mean()), 2),
            "coverage_lift_pairs": round(float(s_unique_pairs[sl].mean() - r_unique_pairs[sl].mean()), 2),
        }

    full_sum = _summarize_slice(slice(0, n_eval))
    full_sum["strategy"]["hit_counts"] = {str(k): v for k, v in s_hits_hist.items()}
    full_sum["random"]["hit_counts"] = {str(k): v for k, v in r_hits_hist.items()}
    full_sum["start_date"] = eval_draws[0]["date"]
    full_sum["end_date"] = eval_draws[-1]["date"]

    y1_sum = _summarize_slice(slice(one_y_cut, n_eval))
    y1_sum["start_date"] = eval_draws[one_y_cut]["date"]
    y1_sum["end_date"] = eval_draws[-1]["date"]
    # Exact 1Y hit counts from stream_stats for strategy and r_hits_1y for random
    y1_sum["strategy"]["hit_counts"] = {
        str(m): sum(st["hits_1y"][m] for st in stream_stats) for m in (2, 3, 4, 5)
    }
    y1_sum["random"]["hit_counts"] = {str(k): v for k, v in r_hits_1y.items()}

    # Downsampled cumulative curves (60 points for full, 52 points for 1Y)
    cum_sp = np.cumsum(s_pre)
    cum_sa = np.cumsum(s_aft)
    cum_rp = np.cumsum(r_pre)
    cum_ra = np.cumsum(r_aft)
    s_idx = np.linspace(0, n_eval - 1, min(60, n_eval), dtype=int)

    n_1y = n_eval - one_y_cut
    c1_sp = np.cumsum(s_pre[one_y_cut:])
    c1_rp = np.cumsum(r_pre[one_y_cut:])
    s1_idx = np.linspace(0, n_1y - 1, min(52, n_1y), dtype=int)

    # Finalize per-stream records
    cost_stream_full = n_eval * TICKET_COST
    cost_stream_1y = n_1y * TICKET_COST
    per_stream_out = {}
    for st in stream_stats:
        per_stream_out[st["key"]] = {
            "hits_full": {str(k): v for k, v in st["hits"].items()},
            "pretax_roi_full": round((st["pre_win"] - cost_stream_full) / cost_stream_full * 100.0, 2),
            "aftertax_roi_full": round((st["aft_win"] - cost_stream_full) / cost_stream_full * 100.0, 2),
            "hits_1y": {str(k): v for k, v in st["hits_1y"].items()},
            "pretax_roi_1y": round((st["pre_1y"] - cost_stream_1y) / cost_stream_1y * 100.0, 2),
            "aftertax_roi_1y": round((st["aft_1y"] - cost_stream_1y) / cost_stream_1y * 100.0, 2),
            "hit2_plus_rate_full_pct": round(sum(st["hits"].values()) / n_eval * 100.0, 2),
        }

    return {
        "full": full_sum,
        "last_1y": y1_sum,
        "curve_full": {
            "dates": [eval_draws[j]["date"] for j in s_idx],
            "strategy_pre": [int(round(cum_sp[j])) for j in s_idx],
            "strategy_aft": [int(round(cum_sa[j])) for j in s_idx],
            "random_pre": [int(round(cum_rp[j])) for j in s_idx],
            "random_aft": [int(round(cum_ra[j])) for j in s_idx],
        },
        "curve_1y": {
            "dates": [eval_draws[one_y_cut + j]["date"] for j in s1_idx],
            "strategy_pre": [int(round(c1_sp[j])) for j in s1_idx],
            "random_pre": [int(round(c1_rp[j])) for j in s1_idx],
        },
        "per_stream": per_stream_out,
    }


def run_daily5_engine(
    draws: List[Dict[str, Any]],
    models_out: Dict[str, Any],
    folk_out: Dict[str, Any],
    crowding_out: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate next-draw Daily 5 tickets + coverage matrix + full historical blind backtest."""
    internal = models_out["_internal"]
    preds = internal["preds"]
    omission_eval = internal["omission_eval"]
    eval_start = internal["eval_start"]
    n_eval = len(draws) - eval_start

    ac_model = crowding_out["anti_crowd_model"]
    latest = draws[-1]
    next_date, next_wd = next_draw_date_tw(latest["date"])
    next_period = infer_next_period(str(latest.get("period", "")), next_date)

    # Next-draw (T+1) tickets using full-pool precision (14/15 wheel!)
    p_m7 = preds["M7_Adaptive_Meta_Ensemble"][n_eval]
    p_m4 = preds["M4_Folk_Pattern_Composite"][n_eval]
    p_m2 = preds["M2_Omission_Reversion"][n_eval]
    om_next = omission_eval[n_eval]
    prev_nums = latest["numbers"]

    tickets_raw = generate_daily5_fast(
        p_m7, p_m4, p_m2, om_next, prev_nums, ac_model, use_compact_wheel=False
    )
    portfolio = _portfolio_metrics(tickets_raw)

    # Run full historical blind backtest
    backtest = _run_daily5_backtest(
        eval_draws=draws[eval_start:],
        prev_draws_before_eval=draws[:eval_start],
        preds=preds,
        omission_eval=omission_eval,
        ac_model=ac_model,
    )

    # Enrich each ticket with features, anti-crowd score, rationale, and historical record
    prev_mask = np.zeros(NUM_BALLS + 1, dtype=np.int32)
    for x in prev_nums:
        prev_mask[int(x)] = 1

    live_votes = {item["ball"]: item["votes"] for item in (folk_out.get("patterns", {}).get("next_vote_balls") or [])}
    cold_top6 = {int(x + 1) for x in np.argsort(-om_next)[:6]}
    nb_set = set((folk_out.get("neighbors") or {}).get("next_neighbors") or [])

    ticket_cards: List[Dict[str, Any]] = []
    ac_scores = []
    for i, (key, title, eng_tag) in enumerate(STREAMS):
        nums = list(tickets_raw[i])
        feats = compute_ticket_features(nums)
        ac_sc = float(_vec_anti_crowd_scores(np.array([nums], dtype=np.int32), ac_model, prev_mask)[0])
        ac_scores.append(round(ac_sc, 1))

        if key == "meta_core":
            rationale = f"自 M7 動態集成最高機率 Top-12 核心球池篩選，通過 575,757 健康區間（和值 {feats['sum']}、奇偶 {feats['odd_count']}:{feats['even_count']}、AC {feats['ac_value']}）。"
        elif key == "folk_drag":
            voted = [f"{b:02d}" for b in nums if b in live_votes]
            nbs = [f"{b:02d}" for b in nums if b in nb_set]
            rationale = (
                f"彙整 M4 活版路、落球拖牌與尾數熱度共振："
                f"{'命中活版路 ' + '、'.join(voted) if voted else '取最高拖牌條件機率'}；"
                f"{'含上期鄰號 ' + '、'.join(nbs) if nbs else '兼顧尾數分散'}。"
            )
        elif key == "omission_rebound":
            colds = [f"{b:02d}" for b in nums if b in cold_top6]
            rationale = f"納入高遺漏倍數冷球（{'、'.join(colds) if colds else '遺漏前段球'}），再以平衡號碼配平奇偶與和值，避免全冷極端結構。"
        elif key == "anti_crowd":
            prev_set = set(int(x) for x in prev_nums)
            rep_cnt = sum(1 for b in nums if b in prev_set)
            high_cnt = sum(1 for b in nums if b >= 32)
            lucky78_cnt = sum(1 for b in nums if (b % 10) in (7, 8))
            parts = []
            if rep_cnt > 0:
                parts.append(f"含上期連莊 {rep_cnt} 顆（反連莊 t=-9.29）")
            if high_cnt > 0:
                parts.append(f"32–39 高號 {high_cnt} 顆（t=-3.70）")
            if lucky78_cnt == 0:
                parts.append("零 7/8 幸運尾（t=+4.86）")
            else:
                parts.append(f"僅 {lucky78_cnt} 顆 7/8 尾")
            rationale = f"反擁擠評分達 {ac_sc:.1f}/100（473 期銷售正規化實證：{'、'.join(parts)}），降低頭獎 2,400 萬均分上限風險。"
        else:
            prev_covered = {b for tk in tickets_raw[:4] for b in tk}
            new_b = [f"{b:02d}" for b in nums if b not in prev_covered]
            rationale = f"針對前 4 組尚未覆蓋的核心候選球執行旋轉矩陣補洞（新增球：{'、'.join(new_b) if new_b else '補強 2 碼配對'}），最大化雙碼／三碼覆蓋率。"

        ticket_cards.append({
            "index": i + 1,
            "key": key,
            "title": title,
            "engine_tag": eng_tag,
            "numbers": nums,
            "features": {
                "sum": feats["sum"],
                "span": feats["span"],
                "odd_even": f"{feats['odd_count']}:{feats['even_count']}",
                "big_small": f"{feats['big_count']}:{feats['small_count']}",
                "ac_value": feats["ac_value"],
                "distinct_tails": feats["distinct_tails"],
                "consec_pairs": feats["consec_pairs"],
                "birthday_count": feats["birthday_count"],
                "empty_zones": feats["empty_zones"],
            },
            "anti_crowd_score": round(ac_sc, 1),
            "rationale": rationale,
            "hist_stats": backtest["per_stream"][key],
        })

    portfolio["avg_anti_crowd"] = round(float(np.mean(ac_scores)), 1)

    return {
        "next_draw": {
            "period": next_period,
            "date": next_date,
            "weekday": next_wd,
            "weekday_zh": weekday_zh(next_wd),
            "based_on_period": latest["period"],
            "based_on_date": latest["date"],
        },
        "tickets": ticket_cards,
        "portfolio": portfolio,
        "backtest": backtest,
    }
