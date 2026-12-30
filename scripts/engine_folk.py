"""Engine 2: Empirical deconstruction & strict out-of-sample debunking of 8 Taiwan 539 folk methods.

Covers:
1. Single & pair drag (Lag 1-3 + draw-order position Lag-1) with BH-FDR & 70/30 OOS decay
2. Fixed-lag arithmetic pattern scanner (定距加減版路, 975 causal rules) + streak debunking table
3. Tail & same-tail statistics (vs 60.78% exact theory)
4. Repeat (vs 51.67%), skip-1 rebound & +-1 neighbor analysis
5. Digit-sum groups & 4-zone empty-zone (斷區) analysis
6. Reverse kill-ball (不出牌) strict walk-forward backtest (M = 5, 10, 15 vs hypergeometric)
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
    TOTAL_COMBOS,
    benjamini_hochberg,
    wilson_ci,
)


def _binom_two_sided_p(hits: int, n: int, p0: float = SINGLE_BALL_PROB) -> float:
    if n <= 0:
        return 1.0
    if n > 2000:
        mu = n * p0
        sd = math.sqrt(n * p0 * (1.0 - p0))
        z = (hits - mu) / sd if sd > 0 else 0.0
        return float(2.0 * stats.norm.sf(abs(z)))
    return float(stats.binomtest(int(hits), int(n), p=p0).pvalue)


def _build_matrices(draws: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    t_len = len(draws)
    y = np.zeros((t_len, NUM_BALLS), dtype=np.int8)
    ord_mat = np.zeros((t_len, PICK_SIZE), dtype=np.int16)
    for t, d in enumerate(draws):
        nums = d["numbers"]
        for b in nums:
            y[t, int(b) - 1] = 1
        do = d.get("draw_order")
        if isinstance(do, list) and len(do) == 5:
            ord_mat[t] = [int(x) for x in do]
        else:
            ord_mat[t] = [int(x) for x in nums]
    return y, ord_mat


def _analyze_drag(draws: List[Dict[str, Any]], y: np.ndarray, ord_mat: np.ndarray) -> Dict[str, Any]:
    t_len = len(draws)
    lag_summaries: List[Dict[str, Any]] = []
    p1_matrix = None
    for lag in (1, 2, 3):
        x = y[:-lag].astype(np.float64)
        z = y[lag:].astype(np.float64)
        occ = x.sum(axis=0)  # (39,)
        co = x.T @ z  # (39, 39)
        probs = np.divide(co, occ[:, None], out=np.full_like(co, SINGLE_BALL_PROB), where=occ[:, None] > 0)
        pvals = []
        pairs_info = []
        for a in range(NUM_BALLS):
            n_a = int(occ[a])
            for b in range(NUM_BALLS):
                hits = int(co[a, b])
                p_b = _binom_two_sided_p(hits, n_a, SINGLE_BALL_PROB)
                pvals.append(p_b)
                pairs_info.append((a + 1, b + 1, hits, n_a, float(probs[a, b]), p_b))
        qvals, rej = benjamini_hochberg(pvals, alpha=0.05)
        raw_fp = sum(1 for p in pvals if p < 0.05)
        fdr_cnt = sum(1 for r in rej if r)
        top_idx = sorted(range(len(pairs_info)), key=lambda i: pairs_info[i][4], reverse=True)[:10]
        top_rules = [
            {
                "from_ball": pairs_info[i][0],
                "to_ball": pairs_info[i][1],
                "hits": pairs_info[i][2],
                "trials": pairs_info[i][3],
                "rate_pct": round(pairs_info[i][4] * 100.0, 2),
                "lift": round(pairs_info[i][4] / SINGLE_BALL_PROB, 3),
                "p_value": round(pairs_info[i][5], 5),
                "q_value": round(qvals[i], 5),
            }
            for i in top_idx
        ]
        lag_summaries.append({
            "lag": lag,
            "total_tests": len(pvals),
            "raw_p_lt_005": raw_fp,
            "expected_fp_null": round(len(pvals) * 0.05, 1),
            "fdr_survivors": fdr_cnt,
            "top_rules": top_rules,
        })
        if lag == 1:
            p1_matrix = probs

    # Strict 70/30 OOS decay test for single-ball Lag-1 & pair Lag-1
    split = int(t_len * 0.7)
    x_tr, z_tr = y[: split - 1].astype(np.float64), y[1:split].astype(np.float64)
    x_te, z_te = y[split - 1 : -1].astype(np.float64), y[split:].astype(np.float64)

    occ_tr = x_tr.sum(axis=0)
    co_tr = x_tr.T @ z_tr
    occ_te = x_te.sum(axis=0)
    co_te = x_te.T @ z_te

    single_cands = []
    for a in range(NUM_BALLS):
        if occ_tr[a] < 25:
            continue
        for b in range(NUM_BALLS):
            single_cands.append((co_tr[a, b] / occ_tr[a], a, b))
    single_cands.sort(reverse=True)
    top20_single = single_cands[:20]
    s_in_rate = float(np.mean([r for r, _, _ in top20_single]))
    s_te_hits = sum(int(co_te[a, b]) for _, a, b in top20_single)
    s_te_trials = sum(int(occ_te[a]) for _, a, b in top20_single)
    s_oos_rate = s_te_hits / max(1, s_te_trials)

    # Pair (a, b) -> c Lag-1 OOS decay
    # Precompute pair presence in train & test
    tr_pair_occ: Dict[Tuple[int, int], int] = {}
    tr_pair_co: Dict[Tuple[int, int], np.ndarray] = {}
    for t in range(split - 1):
        nums = sorted(int(b) - 1 for b in draws[t]["numbers"])
        nxt = z_tr[t]
        for i in range(5):
            for j in range(i + 1, 5):
                key = (nums[i], nums[j])
                tr_pair_occ[key] = tr_pair_occ.get(key, 0) + 1
                if key not in tr_pair_co:
                    tr_pair_co[key] = np.zeros(NUM_BALLS, dtype=np.int32)
                tr_pair_co[key] += nxt.astype(np.int32)

    pair_cands = []
    for key, cnt in tr_pair_occ.items():
        if cnt < 25:
            continue
        vec = tr_pair_co[key]
        best_c = int(np.argmax(vec))
        pair_cands.append((vec[best_c] / cnt, key, best_c))
    pair_cands.sort(reverse=True)
    top20_pair = pair_cands[:20]
    top_pair_keys = {key for _, key, _ in top20_pair}
    te_pair_occ = {key: 0 for key in top_pair_keys}
    te_pair_hits = {(key, c): 0 for _, key, c in top20_pair}
    for t in range(split - 1, t_len - 1):
        nums = sorted(int(b) - 1 for b in draws[t]["numbers"])
        nxt = y[t + 1]
        for i in range(5):
            for j in range(i + 1, 5):
                key = (nums[i], nums[j])
                if key in top_pair_keys:
                    te_pair_occ[key] += 1
                    for _, pk, pc in top20_pair:
                        if pk == key and nxt[pc]:
                            te_pair_hits[(pk, pc)] += 1

    p_in_rate = float(np.mean([r for r, _, _ in top20_pair])) if top20_pair else SINGLE_BALL_PROB
    p_te_hits = sum(te_pair_hits.values())
    p_te_trials = sum(te_pair_occ[pk] for _, pk, _ in top20_pair)
    p_oos_rate = p_te_hits / max(1, p_te_trials)

    # Draw-order position-1..5 Lag-1 drag FDR check (5*39*39 = 7,605 tests -> sample summary)
    pos_pvals = []
    for pos in range(PICK_SIZE):
        for ball_val in range(1, NUM_BALLS + 1):
            mask = ord_mat[:-1, pos] == ball_val
            occ_p = int(mask.sum())
            if occ_p < 5:
                continue
            hits_vec = y[1:][mask].sum(axis=0)
            for b in range(NUM_BALLS):
                pos_pvals.append(_binom_two_sided_p(int(hits_vec[b]), occ_p, SINGLE_BALL_PROB))
    _, pos_rej = benjamini_hochberg(pos_pvals, alpha=0.05)

    # Next-draw (T+1) single-ball drag rankings from latest draw T
    latest_balls = [int(b) - 1 for b in draws[-1]["numbers"]]
    drag_scores = np.zeros(NUM_BALLS, dtype=np.float64)
    if p1_matrix is not None:
        for a in latest_balls:
            drag_scores += p1_matrix[a]
        drag_scores /= float(len(latest_balls))
    order_next = np.argsort(-drag_scores)
    next_drag_top = [
        {
            "ball": int(idx + 1),
            "avg_cond_pct": round(float(drag_scores[idx]) * 100.0, 2),
            "lift": round(float(drag_scores[idx] / SINGLE_BALL_PROB), 3),
        }
        for idx in order_next[:15]
    ]

    # Compact Lag-1 39x39 heatmap (rate% rounded to 1 decimal, scaled relative to 12.82% baseline)
    # Only store lift rounded to 2 decimals to keep JSON compact (~6 KB)!
    assert p1_matrix is not None
    heatmap_lift = [[round(float(p1_matrix[a, b] / SINGLE_BALL_PROB), 2) for b in range(NUM_BALLS)] for a in range(NUM_BALLS)]

    return {
        "lags": lag_summaries,
        "draw_order_drag": {
            "total_tests": len(pos_pvals),
            "raw_p_lt_005": sum(1 for p in pos_pvals if p < 0.05),
            "expected_fp_null": round(len(pos_pvals) * 0.05, 1),
            "fdr_survivors": sum(1 for r in pos_rej if r),
        },
        "oos_decay": {
            "train_draws": split,
            "test_draws": t_len - split,
            "single_top20": {
                "in_sample_pct": round(s_in_rate * 100.0, 2),
                "oos_pct": round(s_oos_rate * 100.0, 2),
                "oos_hits": s_te_hits,
                "oos_trials": s_te_trials,
                "decay_pct_pts": round((s_oos_rate - s_in_rate) * 100.0, 2),
                "oos_p_vs_random": round(_binom_two_sided_p(s_te_hits, s_te_trials, SINGLE_BALL_PROB), 5),
            },
            "pair_top20": {
                "in_sample_pct": round(p_in_rate * 100.0, 2),
                "oos_pct": round(p_oos_rate * 100.0, 2),
                "oos_hits": p_te_hits,
                "oos_trials": p_te_trials,
                "decay_pct_pts": round((p_oos_rate - p_in_rate) * 100.0, 2),
                "oos_p_vs_random": round(_binom_two_sided_p(p_te_hits, p_te_trials, SINGLE_BALL_PROB), 5),
            },
        },
        "next_drag_top15": next_drag_top,
        "lag1_heatmap_lift": heatmap_lift,
    }


def _analyze_arithmetic_patterns(
    draws: List[Dict[str, Any]],
    y: np.ndarray,
    ord_mat: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Scan all 975 fixed-lag arithmetic rules (pos in 0..4, lag in 1..5, offset in -19..+19).

    Returns (summary_dict, causal_next_votes_by_ball[39]).
    """
    t_len = len(draws)
    # Build rule definitions: 5 * 5 * 39 = 975 rules
    rules: List[Tuple[int, int, int]] = []
    for pos in range(PICK_SIZE):
        for lag in range(1, 6):
            for offset in range(-19, 20):
                rules.append((pos, lag, offset))
    n_rules = len(rules)

    # Precompute prediction matrix for t=0..T (last column = T+1!)
    pos_arr = np.array([r[0] for r in rules], dtype=np.int32)
    lag_arr = np.array([r[1] for r in rules], dtype=np.int32)
    off_arr = np.array([r[2] for r in rules], dtype=np.int32)

    # Stats buckets for streak == s -> realized hit at t+1
    streak_trials = {2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
    streak_hits = {2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
    # Consensus votes (number of streak>=3 rules predicting ball b for t+1)
    vote_trials = {1: 0, 2: 0, 3: 0, 4: 0}
    vote_hits = {1: 0, 2: 0, 3: 0, 4: 0}

    cur_streak = np.zeros(n_rules, dtype=np.int32)
    start_eval = 15

    # Track per-draw causal live rule votes (used for debunking consensus!)
    for t in range(5, t_len):
        # Predictions made strictly from <= t-1 for draw t
        preds_t = ((ord_mat[t - lag_arr, pos_arr] - 1 + off_arr) % NUM_BALLS)  # 0..38
        hits_t = y[t, preds_t]  # 0 or 1 of shape (975,)

        if t >= start_eval:
            # Evaluate rules whose streak ending at t-1 was s
            for s in (2, 3, 4, 5):
                mask = cur_streak == s
                cnt = int(mask.sum())
                if cnt:
                    streak_trials[s] += cnt
                    streak_hits[s] += int(hits_t[mask].sum())
            mask6 = cur_streak >= 6
            cnt6 = int(mask6.sum())
            if cnt6:
                streak_trials[6] += cnt6
                streak_hits[6] += int(hits_t[mask6].sum())

            # Consensus ball votes among rules with streak >= 3 ending at t-1
            active_mask = cur_streak >= 3
            if active_mask.any():
                votes_t = np.bincount(preds_t[active_mask], minlength=NUM_BALLS)
                yt = y[t]
                for b in range(NUM_BALLS):
                    v = int(votes_t[b])
                    if v == 1:
                        vote_trials[1] += 1
                        vote_hits[1] += int(yt[b])
                    elif v == 2:
                        vote_trials[2] += 1
                        vote_hits[2] += int(yt[b])
                    elif v == 3:
                        vote_trials[3] += 1
                        vote_hits[3] += int(yt[b])
                    elif v >= 4:
                        vote_trials[4] += 1
                        vote_hits[4] += int(yt[b])

        # Update streaks with draw t outcome
        cur_streak = np.where(hits_t == 1, cur_streak + 1, 0)

    # Debunking table
    debunk_rows: List[Dict[str, Any]] = []
    for s, lbl in ((2, "連準 2 期"), (3, "連準 3 期"), (4, "連準 4 期"), (5, "連準 5 期"), (6, "連準 ≥6 期")):
        n_s = streak_trials[s]
        h_s = streak_hits[s]
        rate = h_s / max(1, n_s)
        lo, hi = wilson_ci(h_s, n_s)
        pval = _binom_two_sided_p(h_s, n_s, SINGLE_BALL_PROB)
        debunk_rows.append({
            "streak_key": s,
            "label": lbl,
            "samples": n_s,
            "hits": h_s,
            "hit_rate_pct": round(rate * 100.0, 2),
            "ci95_lo_pct": round(lo * 100.0, 2),
            "ci95_hi_pct": round(hi * 100.0, 2),
            "theory_pct": round(SINGLE_BALL_PROB * 100.0, 2),
            "delta_pct_pts": round((rate - SINGLE_BALL_PROB) * 100.0, 2),
            "p_value": round(pval, 5),
        })

    consensus_rows: List[Dict[str, Any]] = []
    for v_key, lbl in ((1, "1條活版路指向"), (2, "2條共振指向"), (3, "3條共振指向"), (4, "≥4條高度共振")):
        nv = vote_trials[v_key]
        hv = vote_hits[v_key]
        rate = hv / max(1, nv)
        lo, hi = wilson_ci(hv, nv)
        consensus_rows.append({
            "votes_key": v_key,
            "label": lbl,
            "samples": nv,
            "hits": hv,
            "hit_rate_pct": round(rate * 100.0, 2),
            "ci95_lo_pct": round(lo * 100.0, 2),
            "ci95_hi_pct": round(hi * 100.0, 2),
            "p_value": round(_binom_two_sided_p(hv, nv, SINGLE_BALL_PROB), 5),
        })

    # Live active patterns for next draw T+1 (t_next = t_len)
    preds_next = ((ord_mat[t_len - lag_arr, pos_arr] - 1 + off_arr) % NUM_BALLS)  # 0..38
    active_idx = np.flatnonzero(cur_streak >= 3)
    # Sort by streak desc, then smaller lag, then smaller |offset|
    active_sorted = sorted(
        active_idx.tolist(),
        key=lambda r: (-int(cur_streak[r]), rules[r][1], abs(rules[r][2]), rules[r][0]),
    )
    live_patterns: List[Dict[str, Any]] = []
    for r in active_sorted[:15]:
        pos, lag, offset = rules[r]
        st = int(cur_streak[r])
        src_ball = int(ord_mat[t_len - lag, pos])
        next_ball = int(preds_next[r] + 1)
        op_str = f"+{offset}" if offset > 0 else (f"{offset}" if offset < 0 else "+0")
        # Trace last up to 5 hit dates
        hit_dates = []
        for k in range(min(st, 5)):
            idx_hit = t_len - 1 - k
            hit_dates.append(draws[idx_hit]["date"])
        live_patterns.append({
            "formula": f"落球第{pos + 1}支 隔{lag}期 {op_str} (mod 39)",
            "pos": pos + 1,
            "lag": lag,
            "offset": offset,
            "streak": st,
            "source_date": draws[t_len - lag]["date"],
            "source_ball": src_ball,
            "pred_ball": next_ball,
            "hit_dates": list(reversed(hit_dates)),
        })

    votes_next = np.bincount(preds_next[active_idx], minlength=NUM_BALLS).astype(np.float64) if len(active_idx) else np.zeros(NUM_BALLS)
    ball_votes_list = [
        {"ball": int(b + 1), "votes": int(votes_next[b])}
        for b in np.argsort(-votes_next)
        if votes_next[b] > 0
    ][:12]

    # Headline debunk verdict
    s3 = next((d for d in debunk_rows if d["streak_key"] == 3), None)
    s4 = next((d for d in debunk_rows if d["streak_key"] == 4), None)
    debunk_verdict = (
        f"實證顯示連準 3 期版路下期命中率為 {s3['hit_rate_pct']:.2f}%（理論隨機 12.82%），"
        f"連準 4 期為 {s4['hit_rate_pct']:.2f}%：連準現象主要是 975 條規則多重搜尋後的倖存者偏差。"
        if (s3 and s4)
        else "樣本數不足。"
    )

    return {
        "n_rules_scanned": n_rules,
        "streak_debunk": debunk_rows,
        "consensus_debunk": consensus_rows,
        "active_count_ge3": int(len(active_idx)),
        "live_patterns": live_patterns,
        "next_vote_balls": ball_votes_list,
        "debunk_verdict": debunk_verdict,
    }, votes_next


def _analyze_tails_repeat_neighbors_zones(draws: List[Dict[str, Any]], y: np.ndarray) -> Dict[str, Any]:
    t_len = len(draws)
    # 1. Tails 0..9
    tail_stats = []
    tail_balls = {t: [b for b in range(1, NUM_BALLS + 1) if b % 10 == t] for t in range(10)}
    for t_val in range(10):
        idx = [b - 1 for b in tail_balls[t_val]]
        k_balls = len(idx)
        occ_all = int(y[:, idx].sum())
        exp_all = t_len * k_balls * SINGLE_BALL_PROB
        occ_30 = int(y[-30:, idx].sum())
        exp_30 = min(30, t_len) * k_balls * SINGLE_BALL_PROB
        # Draw appearance rate (at least 1 ball of this tail in draw)
        has_tail_draws = int((y[:, idx].sum(axis=1) >= 1).sum())
        theo_has = 1.0 - math.comb(NUM_BALLS - k_balls, PICK_SIZE) / TOTAL_COMBOS
        tail_stats.append({
            "tail": t_val,
            "balls_count": k_balls,
            "count_all": occ_all,
            "expected_all": round(exp_all, 1),
            "ratio_all": round(occ_all / max(1e-9, exp_all), 3),
            "count_30": occ_30,
            "expected_30": round(exp_30, 1),
            "draw_pct": round(has_tail_draws / t_len * 100.0, 2),
            "theo_draw_pct": round(theo_has * 100.0, 2),
        })

    # Same-tail rate
    same_tail_cnt = sum(1 for d in draws if len({x % 10 for x in d["numbers"]}) < 5)
    theo_same_tail = 1.0 - (math.comb(9, 5) * (4 ** 5) + math.comb(9, 4) * (4 ** 4) * 3) / TOTAL_COMBOS

    # 2. Repeat & Skip-1 rebound & Neighbor (+-1)
    rep_draws = 0
    skip1_trials = 0
    skip1_hits = 0
    neigh_trials = 0
    neigh_hits = 0
    neigh_draw_ge1 = 0
    neigh_hist = [0] * 6
    for t in range(1, t_len):
        prev_s = set(draws[t - 1]["numbers"])
        cur_s = set(draws[t]["numbers"])
        if prev_s & cur_s:
            rep_draws += 1
        nb = set()
        for x in prev_s:
            if x - 1 >= 1:
                nb.add(x - 1)
            if x + 1 <= NUM_BALLS:
                nb.add(x + 1)
        nb -= prev_s
        nh = len(nb & cur_s)
        neigh_trials += len(nb)
        neigh_hits += nh
        neigh_hist[min(5, nh)] += 1
        if nh >= 1:
            neigh_draw_ge1 += 1
        if t >= 2:
            prev2_s = set(draws[t - 2]["numbers"])
            skip1 = prev2_s - prev_s
            skip1_trials += len(skip1)
            skip1_hits += len(skip1 & cur_s)

    theo_rep = 1.0 - math.comb(34, 5) / TOTAL_COMBOS
    obs_rep = rep_draws / max(1, t_len - 1)
    obs_nb_rate = neigh_hits / max(1, neigh_trials)
    obs_skip1_rate = skip1_hits / max(1, skip1_trials)

    # Next draw neighbors
    last_set = set(draws[-1]["numbers"])
    next_neighbors = sorted({b for x in last_set for b in (x - 1, x + 1) if 1 <= b <= NUM_BALLS} - last_set)

    # 3. Digit-sum groups (1..12)
    ds_groups = []
    for ds in range(1, 13):
        balls_g = [b for b in range(1, NUM_BALLS + 1) if (b // 10) + (b % 10) == ds]
        idx = [b - 1 for b in balls_g]
        obs_c = int(y[:, idx].sum())
        exp_c = t_len * len(balls_g) * SINGLE_BALL_PROB
        ds_groups.append({
            "digit_sum": ds,
            "balls": balls_g,
            "count": obs_c,
            "expected": round(exp_c, 1),
            "ratio": round(obs_c / max(1e-9, exp_c), 3),
        })

    # 4. 4-zone empty-zone (斷區)
    zones_def = [
        ("01–10", 1, 10, 10),
        ("11–20", 11, 20, 10),
        ("21–30", 21, 30, 10),
        ("31–39", 31, 39, 9),
    ]
    zone_empty = []
    for lbl, lo, hi, sz in zones_def:
        cnt_empty = int((y[:, lo - 1 : hi].sum(axis=1) == 0).sum())
        theo_empty = math.comb(NUM_BALLS - sz, PICK_SIZE) / TOTAL_COMBOS
        zone_empty.append({
            "zone": lbl,
            "size": sz,
            "empty_draws": cnt_empty,
            "obs_pct": round(cnt_empty / t_len * 100.0, 2),
            "theo_pct": round(theo_empty * 100.0, 2),
            "p_value": round(_binom_two_sided_p(cnt_empty, t_len, theo_empty), 5),
        })

    return {
        "tails": tail_stats,
        "same_tail": {
            "obs_pct": round(same_tail_cnt / t_len * 100.0, 2),
            "theo_pct": round(theo_same_tail * 100.0, 2),
            "p_value": round(_binom_two_sided_p(same_tail_cnt, t_len, theo_same_tail), 5),
        },
        "repeat": {
            "obs_pct": round(obs_rep * 100.0, 2),
            "theo_pct": round(theo_rep * 100.0, 2),
            "p_value": round(_binom_two_sided_p(rep_draws, t_len - 1, theo_rep), 5),
        },
        "skip1_rebound": {
            "hits": skip1_hits,
            "trials": skip1_trials,
            "obs_pct": round(obs_skip1_rate * 100.0, 2),
            "theo_pct": round(SINGLE_BALL_PROB * 100.0, 2),
            "p_value": round(_binom_two_sided_p(skip1_hits, skip1_trials, SINGLE_BALL_PROB), 5),
        },
        "neighbors": {
            "hits": neigh_hits,
            "trials": neigh_trials,
            "obs_ball_pct": round(obs_nb_rate * 100.0, 2),
            "theo_ball_pct": round(SINGLE_BALL_PROB * 100.0, 2),
            "p_value": round(_binom_two_sided_p(neigh_hits, neigh_trials, SINGLE_BALL_PROB), 5),
            "draw_ge1_pct": round(neigh_draw_ge1 / max(1, t_len - 1) * 100.0, 2),
            "hist": neigh_hist,
            "next_neighbors": next_neighbors,
        },
        "digit_sum_groups": ds_groups,
        "zone_empty": zone_empty,
    }


def _analyze_kill_balls(draws: List[Dict[str, Any]], y: np.ndarray, votes_next: np.ndarray) -> Dict[str, Any]:
    """Strict walk-forward reverse kill-ball backtest for M in {5, 10, 15}."""
    t_len = len(draws)
    eval_start = 500
    n_eval = max(0, t_len - eval_start)
    kill_sizes = (5, 10, 15)
    rule_names = ["K1_Streak3", "K2_ExtremeCold", "K3_ExtremeHot", "K4_LowMarkov", "K5_FolkAnti"]
    rule_labels = {
        "K1_Streak3": "連莊追殺",
        "K2_ExtremeCold": "極端冷球殺",
        "K3_ExtremeHot": "極端熱球殺",
        "K4_LowMarkov": "低拖牌轉移殺",
        "K5_FolkAnti": "民間反向低分殺",
    }

    if n_eval < 50:
        return {"eval_draws": n_eval, "results": [], "next_kills": {}}

    # Incremental state strictly causal before draw t
    omission = np.zeros(NUM_BALLS, dtype=np.int32)
    consec_run = np.zeros(NUM_BALLS, dtype=np.int32)
    rolling30 = np.zeros(NUM_BALLS, dtype=np.float64)
    occ = np.zeros(NUM_BALLS, dtype=np.float64)
    co = np.zeros((NUM_BALLS, NUM_BALLS), dtype=np.float64)
    alpha = 20.0

    # Counters
    stats_acc = {
        rn: {m: {"miss_draws": 0, "killed_winners": 0} for m in kill_sizes}
        for rn in rule_names
    }

    # Initialize up to eval_start
    for t in range(eval_start):
        yt = y[t]
        if t >= 1:
            prev_idx = np.flatnonzero(y[t - 1])
            occ[prev_idx] += 1.0
            co[prev_idx] += yt
        omission = np.where(yt == 1, 0, omission + 1)
        consec_run = np.where(yt == 1, consec_run + 1, 0)
        rolling30 += yt
        if t >= 30:
            rolling30 -= y[t - 30]

    # Walk-forward evaluation
    last_rankings: Dict[str, List[int]] = {}
    for t in range(eval_start, t_len + 1):
        # Compute kill rankings from strictly <= t-1 data
        prev_idx = np.flatnonzero(y[t - 1])
        # Low Markov transition probability
        markov_p = np.zeros(NUM_BALLS, dtype=np.float64)
        for a in prev_idx:
            markov_p += (co[a] + alpha * SINGLE_BALL_PROB) / (occ[a] + alpha)
        markov_p /= float(len(prev_idx))

        # Neighbors of t-1
        nb_flag = np.zeros(NUM_BALLS, dtype=np.float64)
        for a in prev_idx:
            if a - 1 >= 0:
                nb_flag[a - 1] = 1.0
            if a + 1 < NUM_BALLS:
                nb_flag[a + 1] = 1.0

        # K1: highest consecutive run, tie-break by rolling30 desc
        k1_score = consec_run * 100.0 + rolling30 + np.linspace(0, 1e-4, NUM_BALLS)
        k1_order = np.argsort(-k1_score)
        # K2: longest omission (extreme cold)
        k2_order = np.argsort(-(omission + np.linspace(0, 1e-4, NUM_BALLS)))
        # K3: highest rolling30 (extreme hot)
        k3_order = np.argsort(-(rolling30 + np.linspace(0, 1e-4, NUM_BALLS)))
        # K4: lowest Markov drag probability
        k4_order = np.argsort(markov_p + np.linspace(0, 1e-6, NUM_BALLS))
        # K5: lowest combined folk score (markov + neighbor + slight recency)
        folk_s = (markov_p / SINGLE_BALL_PROB) + 0.08 * nb_flag - 0.02 * (consec_run >= 2)
        if t == t_len and votes_next is not None:
            folk_s = folk_s + 0.04 * votes_next
        k5_order = np.argsort(folk_s + np.linspace(0, 1e-6, NUM_BALLS))

        orders = {
            "K1_Streak3": k1_order,
            "K2_ExtremeCold": k2_order,
            "K3_ExtremeHot": k3_order,
            "K4_LowMarkov": k4_order,
            "K5_FolkAnti": k5_order,
        }

        if t == t_len:
            last_rankings = {rn: [int(x + 1) for x in ord_arr[:15]] for rn, ord_arr in orders.items()}
            break

        yt = y[t]
        for rn, ord_arr in orders.items():
            for m in kill_sizes:
                kw = int(yt[ord_arr[:m]].sum())
                stats_acc[rn][m]["killed_winners"] += kw
                if kw >= 1:
                    stats_acc[rn][m]["miss_draws"] += 1

        # Update causal state after observing draw t
        occ[prev_idx] += 1.0
        co[prev_idx] += yt
        omission = np.where(yt == 1, 0, omission + 1)
        consec_run = np.where(yt == 1, consec_run + 1, 0)
        rolling30 += yt
        rolling30 -= y[t - 30]

    theo_by_m = {
        m: {
            "miss_kill_pct": round((1.0 - math.comb(NUM_BALLS - m, PICK_SIZE) / TOTAL_COMBOS) * 100.0, 2),
            "avg_killed": round(PICK_SIZE * m / NUM_BALLS, 3),
        }
        for m in kill_sizes
    }

    rows: List[Dict[str, Any]] = []
    for rn in rule_names:
        for m in kill_sizes:
            md = stats_acc[rn][m]["miss_draws"]
            kw = stats_acc[rn][m]["killed_winners"]
            theo_miss = 1.0 - math.comb(NUM_BALLS - m, PICK_SIZE) / TOTAL_COMBOS
            obs_miss = md / n_eval
            rows.append({
                "rule": rn,
                "label": rule_labels[rn],
                "m": m,
                "miss_kill_pct": round(obs_miss * 100.0, 2),
                "theo_miss_pct": theo_by_m[m]["miss_kill_pct"],
                "delta_miss_pts": round((obs_miss - theo_miss) * 100.0, 2),
                "avg_killed": round(kw / n_eval, 3),
                "theo_avg_killed": theo_by_m[m]["avg_killed"],
                "p_value": round(_binom_two_sided_p(md, n_eval, theo_miss), 5),
            })

    return {
        "eval_draws": n_eval,
        "theory_by_m": {str(k): v for k, v in theo_by_m.items()},
        "results": rows,
        "next_kills": last_rankings,
    }


def run_folk_engine(draws: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run all 8 folk deconstruction & empirical debunking analyses."""
    y, ord_mat = _build_matrices(draws)
    drag = _analyze_drag(draws, y, ord_mat)
    patterns, votes_next = _analyze_arithmetic_patterns(draws, y, ord_mat)
    trnz = _analyze_tails_repeat_neighbors_zones(draws, y)
    kills = _analyze_kill_balls(draws, y, votes_next)

    return {
        "drag": drag,
        "patterns": patterns,
        "tails": trnz["tails"],
        "same_tail": trnz["same_tail"],
        "repeat": trnz["repeat"],
        "skip1_rebound": trnz["skip1_rebound"],
        "neighbors": trnz["neighbors"],
        "digit_sum_groups": trnz["digit_sum_groups"],
        "zone_empty": trnz["zone_empty"],
        "kill_balls": kills,
    }
