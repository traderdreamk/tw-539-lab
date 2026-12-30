"""Engine 3: 8-Model Strict Walk-Forward Arena (Zero Lookahead).

Evaluates 8 models strictly predicting draw t using ONLY draws 1..t-1 (starting at EVAL_START = 500):
- M0_Uniform_Baseline: Pure 5/39 hypergeometric uniform baseline
- M1_EWMA_Hot: Multi-half-life EWMA (hl=10, 30, 80) shrunk toward 5/39
- M2_Omission_Reversion: Causal omission-multiple mean-reversion model
- M3_Bayesian_Markov_Drag: Dirichlet-smoothed Lag-1 + Lag-2 transition model
- M4_Folk_Pattern_Composite: Live arithmetic patterns (streak>=3) + drag + hot tail + neighbors - kill penalty
- M5_Cooccurrence_PageRank: Rolling 200-draw 39x39 co-occurrence graph personalized PageRank
- M6_ML_WalkForward: Rolling 600-draw retrained LogisticRegression + HistGradientBoostingClassifier
  with explicit Train vs Test overfitting gap & feature importances
- M7_Adaptive_Meta_Ensemble: Online Hedge / exponential-weights aggregation over M0..M6
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common_539 import (
    BASE_PRIZES,
    M39_COST,
    M39_PRIZES,
    NUM_BALLS,
    PICK_SIZE,
    SINGLE_BALL_PROB,
    TICKET_COST,
    calc_after_tax_prize,
    calc_tier_prize_for_draw,
)

MODEL_ORDER = [
    "M0_Uniform_Baseline",
    "M1_EWMA_Hot",
    "M2_Omission_Reversion",
    "M3_Bayesian_Markov_Drag",
    "M4_Folk_Pattern_Composite",
    "M5_Cooccurrence_PageRank",
    "M6_ML_WalkForward",
    "M7_Adaptive_Meta_Ensemble",
]

MODEL_META = {
    "M0_Uniform_Baseline": {"label": "M0 理論隨機基準", "short": "M0 隨機"},
    "M1_EWMA_Hot": {"label": "M1 多半衰期追熱", "short": "M1 追熱"},
    "M2_Omission_Reversion": {"label": "M2 遺漏均值回歸", "short": "M2 回歸"},
    "M3_Bayesian_Markov_Drag": {"label": "M3 貝氏馬可夫拖牌", "short": "M3 馬可夫"},
    "M4_Folk_Pattern_Composite": {"label": "M4 民間版路集大成", "short": "M4 版路"},
    "M5_Cooccurrence_PageRank": {"label": "M5 共現圖論 PageRank", "short": "M5 圖論"},
    "M6_ML_WalkForward": {"label": "M6 滾動 ML (LR+GBDT)", "short": "M6 ML"},
    "M7_Adaptive_Meta_Ensemble": {"label": "M7 動態 LogLoss 集成", "short": "M7 集成"},
}


def _normalize_to_sum5(raw_p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(raw_p.astype(np.float64), eps, 1.0 - eps)
    # Scale odds softly so mean probability stays 5/39 without crushing above 1
    total = float(p.sum())
    if total <= 0:
        return np.full(NUM_BALLS, SINGLE_BALL_PROB, dtype=np.float64)
    scaled = p * (PICK_SIZE / total)
    if scaled.max() > 0.99:
        scaled = np.clip(scaled, eps, 0.99)
        scaled *= PICK_SIZE / float(scaled.sum())
    return scaled


def _binary_logloss_vec(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-draw mean binary log-loss across 39 balls."""
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean(axis=1)


def _brier_vec(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    return ((probs - y) ** 2).mean(axis=1)


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = vals[idx].mean()
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _one_sided_gt_p(vals: np.ndarray, mu0: float) -> float:
    n = len(vals)
    if n < 2:
        return 1.0
    sd = float(vals.std(ddof=1))
    if sd <= 1e-12:
        return 0.5 if float(vals.mean()) == mu0 else (0.0 if float(vals.mean()) > mu0 else 1.0)
    t_stat = (float(vals.mean()) - mu0) / (sd / math.sqrt(n))
    return float(stats.t.sf(t_stat, df=n - 1))


def _precompute_causal_patterns(y: np.ndarray, ord_mat: np.ndarray) -> np.ndarray:
    """Compute strictly causal active-pattern votes (streak >= 3) predicting draw t using <= t-1."""
    t_len = y.shape[0]
    rules = [(p, lag, off) for p in range(PICK_SIZE) for lag in range(1, 6) for off in range(-19, 20)]
    pos_arr = np.array([r[0] for r in rules], dtype=np.int32)
    lag_arr = np.array([r[1] for r in rules], dtype=np.int32)
    off_arr = np.array([r[2] for r in rules], dtype=np.int32)

    votes_all = np.zeros((t_len + 1, NUM_BALLS), dtype=np.float32)
    cur_streak = np.zeros(len(rules), dtype=np.int32)
    for t in range(5, t_len + 1):
        preds_t = (ord_mat[t - lag_arr, pos_arr] - 1 + off_arr) % NUM_BALLS
        active = cur_streak >= 3
        if active.any():
            votes_all[t] = np.bincount(preds_t[active], minlength=NUM_BALLS)
        if t < t_len:
            hits_t = y[t, preds_t]
            cur_streak = np.where(hits_t == 1, cur_streak + 1, 0)
    return votes_all


def _personalized_pagerank_from_cooc(co_win: np.ndarray, seed_vec: np.ndarray, damping: float = 0.85, iters: int = 8) -> np.ndarray:
    """Simple power-iteration personalized PageRank over 39x39 co-occurrence graph."""
    row_sums = co_win.sum(axis=1, keepdims=True)
    trans = np.divide(co_win, row_sums, out=np.full_like(co_win, 1.0 / NUM_BALLS), where=row_sums > 0)
    s = seed_vec.astype(np.float64)
    s_sum = float(s.sum())
    personal = s / s_sum if s_sum > 0 else np.full(NUM_BALLS, 1.0 / NUM_BALLS)
    r = personal.copy()
    for _ in range(iters):
        r = damping * (trans.T @ r) + (1.0 - damping) * personal
    return r * PICK_SIZE


def run_models_engine(
    draws: List[Dict[str, Any]],
    eval_start: int = 500,
    ml_retrain_every: int = 25,
    ml_train_window: int = 600,
) -> Dict[str, Any]:
    """Run all 8 walk-forward models strictly without lookahead and return metrics + T+1 probs."""
    t_len = len(draws)
    if t_len <= eval_start + 50:
        eval_start = max(120, t_len // 3)
    n_eval = t_len - eval_start

    y = np.zeros((t_len, NUM_BALLS), dtype=np.float64)
    ord_mat = np.zeros((t_len, PICK_SIZE), dtype=np.int16)
    for t, d in enumerate(draws):
        for b in d["numbers"]:
            y[t, int(b) - 1] = 1.0
        do = d.get("draw_order")
        ord_mat[t] = [int(x) for x in do] if (isinstance(do, list) and len(do) == 5) else [int(x) for x in d["numbers"]]

    # Precompute causal pattern votes for M4 and M6
    pat_votes = _precompute_causal_patterns(y.astype(np.int8), ord_mat)

    # Allocate predicted probability arrays (n_eval + 1, 39) where index n_eval is T+1!
    preds: Dict[str, np.ndarray] = {m: np.full((n_eval + 1, NUM_BALLS), SINGLE_BALL_PROB, dtype=np.float64) for m in MODEL_ORDER}

    # Incremental causal states (strictly updated AFTER predicting draw t)
    ewma_10 = np.full(NUM_BALLS, SINGLE_BALL_PROB, dtype=np.float64)
    ewma_30 = np.full(NUM_BALLS, SINGLE_BALL_PROB, dtype=np.float64)
    ewma_80 = np.full(NUM_BALLS, SINGLE_BALL_PROB, dtype=np.float64)
    d10 = math.exp(-math.log(2.0) / 10.0)
    d30 = math.exp(-math.log(2.0) / 30.0)
    d80 = math.exp(-math.log(2.0) / 80.0)

    omission = np.zeros(NUM_BALLS, dtype=np.float64)
    consec_run = np.zeros(NUM_BALLS, dtype=np.float64)
    rolling30 = np.zeros(NUM_BALLS, dtype=np.float64)
    rolling100 = np.zeros(NUM_BALLS, dtype=np.float64)

    occ1 = np.zeros(NUM_BALLS, dtype=np.float64)
    co1 = np.zeros((NUM_BALLS, NUM_BALLS), dtype=np.float64)
    occ2 = np.zeros(NUM_BALLS, dtype=np.float64)
    co2 = np.zeros((NUM_BALLS, NUM_BALLS), dtype=np.float64)

    # Rolling 200-draw co-occurrence matrix
    cooc_win = np.zeros((NUM_BALLS, NUM_BALLS), dtype=np.float64)
    cooc_queue: List[np.ndarray] = []

    # Cache compact causal ML feature rows for ALL draws t=0..T (shape: (t_len+1, 39, 9))
    # Features per (draw t, ball b) computed strictly from <= t-1:
    # 0: ewma_10, 1: ewma_30, 2: ewma_80, 3: omission_ratio, 4: markov_lag1,
    # 5: markov_lag2, 6: neighbor_flag, 7: pat_vote, 8: rolling30_tail_ratio
    feat_names = [
        "EWMA-10追熱",
        "EWMA-30中期",
        "EWMA-80長期",
        "遺漏倍數",
        "Lag1馬可夫",
        "Lag2馬可夫",
        "上期鄰號±1",
        "活版路票數",
        "近30期尾數熱度",
    ]
    n_feat = len(feat_names)
    feat_store = np.zeros((t_len + 1, NUM_BALLS, n_feat), dtype=np.float32)

    tail_ball_idx = [np.array([b for b in range(NUM_BALLS) if (b + 1) % 10 == tv], dtype=np.int32) for tv in range(10)]
    ball_to_tail = np.array([(b + 1) % 10 for b in range(NUM_BALLS)], dtype=np.int32)
    alpha_m = 25.0

    # Also track omission snapshots for Engine 5 (T+1 Ticket 3 & historical daily-5 backtest)
    omission_eval = np.zeros((n_eval + 1, NUM_BALLS), dtype=np.float32)

    for t in range(t_len + 1):
        if t >= 2:
            prev1 = np.flatnonzero(y[t - 1])
            prev2 = np.flatnonzero(y[t - 2])

            # M1: EWMA hot (shrunk strongly toward 5/39 so it's calibrated)
            hot_raw = 0.45 * ewma_10 + 0.35 * ewma_30 + 0.20 * ewma_80
            p_m1 = _normalize_to_sum5(0.85 * SINGLE_BALL_PROB + 0.15 * hot_raw)

            # M2: Omission reversion (ratio = om / 6.8)
            om_ratio = omission / 6.8
            p_m2 = _normalize_to_sum5(SINGLE_BALL_PROB * (1.0 + 0.03 * np.clip(om_ratio - 1.0, -1.0, 4.0)))

            # M3: Dirichlet-smoothed Lag-1 + Lag-2 Markov drag
            m1_vec = np.zeros(NUM_BALLS, dtype=np.float64)
            for a in prev1:
                m1_vec += (co1[a] + alpha_m * SINGLE_BALL_PROB) / (occ1[a] + alpha_m)
            m1_vec /= float(len(prev1))
            m2_vec = np.zeros(NUM_BALLS, dtype=np.float64)
            for a in prev2:
                m2_vec += (co2[a] + alpha_m * SINGLE_BALL_PROB) / (occ2[a] + alpha_m)
            m2_vec /= float(len(prev2))
            p_m3 = _normalize_to_sum5(0.65 * m1_vec + 0.35 * m2_vec)

            # Neighbor flags
            nb_flag = np.zeros(NUM_BALLS, dtype=np.float64)
            for a in prev1:
                if a > 0:
                    nb_flag[a - 1] = 1.0
                if a < NUM_BALLS - 1:
                    nb_flag[a + 1] = 1.0

            # Rolling 30 tail heat ratio
            win_n = float(min(30, t))
            tail_ratios = np.ones(10, dtype=np.float64)
            for tv in range(10):
                idx = tail_ball_idx[tv]
                exp_t = win_n * len(idx) * SINGLE_BALL_PROB
                tail_ratios[tv] = float(rolling30[idx].sum()) / max(1e-6, exp_t)
            ball_tail_ratio = tail_ratios[ball_to_tail]

            # Store causal feature row for ML
            feat_store[t, :, 0] = ewma_10
            feat_store[t, :, 1] = ewma_30
            feat_store[t, :, 2] = ewma_80
            feat_store[t, :, 3] = om_ratio
            feat_store[t, :, 4] = m1_vec
            feat_store[t, :, 5] = m2_vec
            feat_store[t, :, 6] = nb_flag
            feat_store[t, :, 7] = pat_votes[t]
            feat_store[t, :, 8] = ball_tail_ratio

            if t >= eval_start:
                ei = t - eval_start
                omission_eval[ei] = om_ratio.astype(np.float32)

                # M0: Uniform
                preds["M0_Uniform_Baseline"][ei] = SINGLE_BALL_PROB
                preds["M1_EWMA_Hot"][ei] = p_m1
                preds["M2_Omission_Reversion"][ei] = p_m2
                preds["M3_Bayesian_Markov_Drag"][ei] = p_m3

                # M4: Folk Pattern Composite
                votes_norm = np.clip(pat_votes[t], 0.0, 5.0)
                kill_pen = (consec_run >= 3).astype(np.float64)
                folk_raw = (
                    (m1_vec / SINGLE_BALL_PROB)
                    + 0.05 * votes_norm
                    + 0.04 * nb_flag
                    + 0.04 * np.clip(ball_tail_ratio - 1.0, -0.5, 0.5)
                    - 0.05 * kill_pen
                )
                preds["M4_Folk_Pattern_Composite"][ei] = _normalize_to_sum5(
                    SINGLE_BALL_PROB * np.clip(folk_raw, 0.5, 1.8)
                )

                # M5: Co-occurrence PageRank
                seed_vec = 0.7 * y[t - 1] + 0.3 * y[t - 2]
                pr = _personalized_pagerank_from_cooc(cooc_win, seed_vec, damping=0.80, iters=6)
                preds["M5_Cooccurrence_PageRank"][ei] = _normalize_to_sum5(0.75 * SINGLE_BALL_PROB + 0.25 * pr)

        # Update causal states AFTER draw t is observed
        if t < t_len:
            yt = y[t]
            if t >= 1:
                p1 = np.flatnonzero(y[t - 1])
                occ1[p1] += 1.0
                co1[p1] += yt
            if t >= 2:
                p2 = np.flatnonzero(y[t - 2])
                occ2[p2] += 1.0
                co2[p2] += yt

            ewma_10 = d10 * ewma_10 + (1.0 - d10) * yt
            ewma_30 = d30 * ewma_30 + (1.0 - d30) * yt
            ewma_80 = d80 * ewma_80 + (1.0 - d80) * yt
            omission = np.where(yt == 1.0, 0.0, omission + 1.0)
            consec_run = np.where(yt == 1.0, consec_run + 1.0, 0.0)
            rolling30 += yt
            if t >= 30:
                rolling30 -= y[t - 30]
            rolling100 += yt
            if t >= 100:
                rolling100 -= y[t - 100]

            # Update rolling 200-draw co-occurrence matrix
            outer = np.outer(yt, yt)
            np.fill_diagonal(outer, 0.0)
            cooc_win += outer
            cooc_queue.append(np.flatnonzero(yt))
            if len(cooc_queue) > 200:
                old_idx = cooc_queue.pop(0)
                for a in old_idx:
                    for b in old_idx:
                        if a != b:
                            cooc_win[a, b] -= 1.0

    # M6: Strict Walk-Forward ML (LogisticRegression + HistGradientBoostingClassifier)
    # Train strictly on [t - ml_train_window, t - 1], predict [t, t + ml_retrain_every - 1]
    # Also compute exact in-sample train metrics to expose overfitting gap!
    train_ll_list = []
    train_t5_list = []
    feat_imp_accum = np.zeros(n_feat, dtype=np.float64)
    n_retrains = 0
    lr_sub_ll = []
    gb_sub_ll = []

    # Use slightly wider eval step for ML speed while strictly remaining zero-lookahead
    # Note: 5,600 draws / 100 draws per block = 56 retrains (~25s total). Let's default retrain_every >= 50 if huge!
    step = max(ml_retrain_every, 100) if n_eval > 3000 else ml_retrain_every
    t_cur = eval_start
    while t_cur <= t_len:
        tr_lo = max(10, t_cur - ml_train_window)
        tr_hi = t_cur
        x_tr = feat_store[tr_lo:tr_hi].reshape(-1, n_feat)
        y_tr = y[tr_lo:tr_hi].reshape(-1)

        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)

        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", FutureWarning)
            lr = LogisticRegression(C=0.2, max_iter=200, solver="lbfgs")
            lr.fit(x_tr_s, y_tr)

        gb = HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=45,
            learning_rate=0.05,
            min_samples_leaf=80,
            l2_regularization=5.0,
            random_state=42,
        )
        gb.fit(x_tr, y_tr)

        # In-sample diagnostics (to demonstrate overfitting honestly!)
        tr_p_lr = lr.predict_proba(x_tr_s)[:, 1]
        tr_p_gb = gb.predict_proba(x_tr)[:, 1]
        tr_p = np.clip(0.5 * tr_p_lr + 0.5 * tr_p_gb, 1e-6, 1.0 - 1e-6)
        tr_p_mat = tr_p.reshape(tr_hi - tr_lo, NUM_BALLS)
        # Normalize rows to sum 5
        tr_p_mat = tr_p_mat * (PICK_SIZE / np.maximum(1e-9, tr_p_mat.sum(axis=1, keepdims=True)))
        tr_p_mat = np.clip(tr_p_mat, 1e-6, 1.0 - 1e-6)
        y_tr_mat = y[tr_lo:tr_hi]
        train_ll_list.append(float(_binary_logloss_vec(tr_p_mat, y_tr_mat).mean()))
        tr_top5_idx = np.argpartition(-tr_p_mat, 5, axis=1)[:, :5]
        tr_hits5 = np.take_along_axis(y_tr_mat, tr_top5_idx, axis=1).sum(axis=1).mean()
        train_t5_list.append(float(tr_hits5))

        # Standardized |coef| of LogisticRegression as stable interpretable importance
        coef_abs = np.abs(lr.coef_[0])
        if coef_abs.sum() > 0:
            feat_imp_accum += coef_abs / coef_abs.sum()
        n_retrains += 1

        # Predict strictly forward block [t_cur, min(t_len, t_cur + step - 1)] + T+1 when reaching end
        te_hi = min(t_len + 1, t_cur + step)
        x_te = feat_store[t_cur:te_hi].reshape(-1, n_feat)
        x_te_s = scaler.transform(x_te)
        te_p_lr = lr.predict_proba(x_te_s)[:, 1].reshape(te_hi - t_cur, NUM_BALLS)
        te_p_gb = gb.predict_proba(x_te)[:, 1].reshape(te_hi - t_cur, NUM_BALLS)
        for j, t_idx in enumerate(range(t_cur, te_hi)):
            ei = t_idx - eval_start
            blend = 0.55 * te_p_lr[j] + 0.45 * te_p_gb[j]
            preds["M6_ML_WalkForward"][ei] = _normalize_to_sum5(blend)
            if t_idx < t_len:
                yt_j = y[t_idx]
                p_lr_n = np.clip(_normalize_to_sum5(te_p_lr[j]), 1e-6, 1.0 - 1e-6)
                p_gb_n = np.clip(_normalize_to_sum5(te_p_gb[j]), 1e-6, 1.0 - 1e-6)
                lr_sub_ll.append(float(-(yt_j * np.log(p_lr_n) + (1.0 - yt_j) * np.log(1.0 - p_lr_n)).mean()))
                gb_sub_ll.append(float(-(yt_j * np.log(p_gb_n) + (1.0 - yt_j) * np.log(1.0 - p_gb_n)).mean()))

        t_cur += step

    # M7: Causal Online Hedge / Exponential Weights over M0..M6 based on rolling 100-draw OOS Log-Loss
    base_models = MODEL_ORDER[:-1]
    k_base = len(base_models)
    ll_hist = np.zeros((n_eval, k_base), dtype=np.float64)
    y_eval = y[eval_start:t_len]
    for mi, mname in enumerate(base_models):
        ll_hist[:, mi] = _binary_logloss_vec(preds[mname][:n_eval], y_eval)

    eta = 40.0  # sensitivity to log-loss differences
    last_weights = np.full(k_base, 1.0 / k_base, dtype=np.float64)
    for ei in range(n_eval + 1):
        if ei >= 20:
            win_lo = max(0, ei - 100)
            avg_ll = ll_hist[win_lo:ei].mean(axis=0)
            shifted = -(avg_ll - avg_ll.min()) * eta
            w = np.exp(np.clip(shifted, -30.0, 0.0))
            w /= w.sum()
        else:
            w = np.full(k_base, 1.0 / k_base, dtype=np.float64)
        p_mix = np.zeros(NUM_BALLS, dtype=np.float64)
        for mi, mname in enumerate(base_models):
            p_mix += w[mi] * preds[mname][ei]
        preds["M7_Adaptive_Meta_Ensemble"][ei] = _normalize_to_sum5(p_mix)
        if ei == n_eval:
            last_weights = w

    # Compute comprehensive metrics, ledgers, yearly stats & 39M5 benchmarks
    eval_draws = draws[eval_start:t_len]
    years = [int(d["date"][:4]) for d in eval_draws]
    unique_years = sorted(set(years))
    sample_idx = np.linspace(0, n_eval - 1, min(60, n_eval), dtype=int)

    leaderboard: List[Dict[str, Any]] = []
    equity_curves: Dict[str, Dict[str, List[float]]] = {}
    yearly_table: Dict[str, List[Dict[str, Any]]] = {}
    next_probs: Dict[str, List[float]] = {}

    for mname in MODEL_ORDER:
        pm = preds[mname][:n_eval]
        next_probs[mname] = [round(float(x), 6) for x in preds[mname][n_eval]]
        ll_vec = _binary_logloss_vec(pm, y_eval)
        br_vec = _brier_vec(pm, y_eval)

        # Top-K hits (deterministic tie-break using small ball-index offset when uniform)
        tie_eps = np.linspace(1e-12, 0.0, NUM_BALLS)[None, :]
        ranked = np.argsort(-(pm + tie_eps), axis=1)

        hits_k = {}
        for k in (5, 8, 10, 12):
            sel = ranked[:, :k]
            hits_k[k] = np.take_along_axis(y_eval, sel, axis=1).sum(axis=1)

        t5_ci_lo, t5_ci_hi = _bootstrap_ci(hits_k[5], n_boot=800, seed=42)
        t5_p = _one_sided_gt_p(hits_k[5], 5.0 * 5.0 / 39.0)
        t10_p = _one_sided_gt_p(hits_k[10], 5.0 * 10.0 / 39.0)

        # True TWD ledger for Top-5 ticket (50 TWD/draw, real prize when available)
        pretax_pnl = np.zeros(n_eval, dtype=np.float64)
        aftertax_pnl = np.zeros(n_eval, dtype=np.float64)
        hit_hist = {2: 0, 3: 0, 4: 0, 5: 0}
        # 39M5 ledger: 二合(Top-2), 三合(Top-3), 四合(Top-4)
        m39_hits = {2: 0, 3: 0, 4: 0}
        m39_pre = {2: 0, 3: 0, 4: 0}
        m39_aft = {2: 0, 3: 0, 4: 0}

        for i in range(n_eval):
            h5 = int(hits_k[5][i])
            if h5 >= 2:
                hit_hist[h5] += 1
            gp = calc_tier_prize_for_draw(h5, eval_draws[i], after_tax=False)
            ap = calc_tier_prize_for_draw(h5, eval_draws[i], after_tax=True)
            pretax_pnl[i] = gp - TICKET_COST
            aftertax_pnl[i] = ap - TICKET_COST

            # 39M5 checks
            for mk in (2, 3, 4):
                mh = int(y_eval[i, ranked[i, :mk]].sum())
                if mh == mk:
                    m39_hits[mk] += 1
                    pr_m = M39_PRIZES[mk]
                    m39_pre[mk] += pr_m
                    m39_aft[mk] += calc_after_tax_prize(pr_m)

        cum_pre = np.cumsum(pretax_pnl)
        cum_aft = np.cumsum(aftertax_pnl)
        total_cost = n_eval * TICKET_COST
        pre_roi = float(cum_pre[-1] / total_cost * 100.0)
        aft_roi = float(cum_aft[-1] / total_cost * 100.0)

        equity_curves[mname] = {
            "pretax": [int(round(cum_pre[j])) for j in sample_idx],
            "aftertax": [int(round(cum_aft[j])) for j in sample_idx],
        }

        # Yearly breakdown
        yr_rows = []
        for yr in unique_years:
            idxs = [i for i, yy in enumerate(years) if yy == yr]
            yr_t5 = float(hits_k[5][idxs].mean())
            yr_t10 = float(hits_k[10][idxs].mean())
            yr_ll = float(ll_vec[idxs].mean())
            yr_roi = float(pretax_pnl[idxs].sum() / (len(idxs) * TICKET_COST) * 100.0)
            yr_rows.append({
                "year": yr,
                "n": len(idxs),
                "top5": round(yr_t5, 4),
                "top10": round(yr_t10, 4),
                "log_loss": round(yr_ll, 6),
                "pretax_roi_pct": round(yr_roi, 2),
            })
        yearly_table[mname] = yr_rows

        m39_cost_tot = n_eval * M39_COST
        m39_bench = {
            str(mk): {
                "wins": m39_hits[mk],
                "rate_pct": round(m39_hits[mk] / n_eval * 100.0, 4),
                "theo_pct": round((math.comb(5, mk) / math.comb(39, mk)) * 100.0, 4),
                "pretax_roi_pct": round((m39_pre[mk] - m39_cost_tot) / m39_cost_tot * 100.0, 2),
                "aftertax_roi_pct": round((m39_aft[mk] - m39_cost_tot) / m39_cost_tot * 100.0, 2),
            }
            for mk in (2, 3, 4)
        }

        leaderboard.append({
            "model": mname,
            "label": MODEL_META[mname]["label"],
            "short": MODEL_META[mname]["short"],
            "log_loss": round(float(ll_vec.mean()), 6),
            "brier": round(float(br_vec.mean()), 6),
            "top5_avg": round(float(hits_k[5].mean()), 4),
            "top8_avg": round(float(hits_k[8].mean()), 4),
            "top10_avg": round(float(hits_k[10].mean()), 4),
            "top12_avg": round(float(hits_k[12].mean()), 4),
            "top5_p_value": round(t5_p, 5),
            "top10_p_value": round(t10_p, 5),
            "top5_ci95": [round(t5_ci_lo, 4), round(t5_ci_hi, 4)],
            "hit_counts": {str(k): v for k, v in hit_hist.items()},
            "pretax_net_twd": int(round(cum_pre[-1])),
            "aftertax_net_twd": int(round(cum_aft[-1])),
            "pretax_roi_pct": round(pre_roi, 2),
            "aftertax_roi_pct": round(aft_roi, 2),
            "m39": m39_bench,
        })

    # Rank by log_loss asc (proper scoring rule!)
    leaderboard.sort(key=lambda r: r["log_loss"])
    equity_dates = [eval_draws[j]["date"] for j in sample_idx]

    # ML overfitting diagnosis
    m6_row = next(r for r in leaderboard if r["model"] == "M6_ML_WalkForward")
    tr_ll_mean = float(np.mean(train_ll_list)) if train_ll_list else m6_row["log_loss"]
    tr_t5_mean = float(np.mean(train_t5_list)) if train_t5_list else m6_row["top5_avg"]
    imp_norm = (feat_imp_accum / max(1, n_retrains))
    feat_importance = [
        {"feature": feat_names[i], "weight_pct": round(float(imp_norm[i]) * 100.0, 2)}
        for i in np.argsort(-imp_norm)
    ]

    ml_diag = {
        "retrain_step": step,
        "train_window": ml_train_window,
        "n_retrains": n_retrains,
        "train_log_loss": round(tr_ll_mean, 6),
        "test_log_loss": m6_row["log_loss"],
        "log_loss_gap": round(m6_row["log_loss"] - tr_ll_mean, 6),
        "train_top5_avg": round(tr_t5_mean, 4),
        "test_top5_avg": m6_row["top5_avg"],
        "top5_gap": round(tr_t5_mean - m6_row["top5_avg"], 4),
        "lr_test_log_loss": round(float(np.mean(lr_sub_ll)), 6) if lr_sub_ll else m6_row["log_loss"],
        "gb_test_log_loss": round(float(np.mean(gb_sub_ll)), 6) if gb_sub_ll else m6_row["log_loss"],
        "feature_importance": feat_importance,
    }

    meta_weights = {
        base_models[i]: round(float(last_weights[i]) * 100.0, 2)
        for i in range(k_base)
    }

    # Internal payload includes full eval probability matrices for Engine 5 historical backtest!
    result_public = {
        "eval_start_idx": eval_start,
        "eval_draws": n_eval,
        "eval_start_date": eval_draws[0]["date"],
        "eval_end_date": eval_draws[-1]["date"],
        "theo_top_k": {
            "5": round(5 * 5 / 39, 4),
            "8": round(5 * 8 / 39, 4),
            "10": round(5 * 10 / 39, 4),
            "12": round(5 * 12 / 39, 4),
            "log_loss": round(-(SINGLE_BALL_PROB * math.log(SINGLE_BALL_PROB) + (1 - SINGLE_BALL_PROB) * math.log(1 - SINGLE_BALL_PROB)), 6),
            "brier": round(SINGLE_BALL_PROB * (1 - SINGLE_BALL_PROB), 6),
        },
        "leaderboard": leaderboard,
        "equity_dates": equity_dates,
        "equity_curves": equity_curves,
        "yearly_table": yearly_table,
        "ml_diagnosis": ml_diag,
        "meta_weights_pct": meta_weights,
        "next_probs": next_probs,
    }

    return {
        "public": result_public,
        "_internal": {
            "preds": preds,
            "omission_eval": omission_eval,
            "eval_start": eval_start,
            "y_eval": y_eval,
        },
    }
