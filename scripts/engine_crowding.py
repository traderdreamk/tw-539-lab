"""Engine 4: Public Crowding / Anti-Crowd Reverse Research Lab.

Uses real settled 2nd/3rd/4th prize winner counts (and exact sales volume where available)
to test whether human-picked patterns (birthdays 1-31, consecutive pairs, low AC, lucky 7/8 tails,
previous-draw repeats, and folk drag heat) cause statistically significant crowding excess.
Outputs a causal Anti-Crowd Score (0..100, 100 = least crowded) verified via temporal OOS R² & Spearman ρ.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from common_539 import (
    EXACT_MATCH_PROBS,
    NUM_BALLS,
    SINGLE_BALL_PROB,
    TICKET_COST,
    benjamini_hochberg,
    compute_ticket_features,
)

FEATURE_SPEC = [
    ("birthday_ratio", "1–31 生日號占比"),
    ("high_32_39_count", "32–39 高號顆數"),
    ("consec_pairs", "連號對數"),
    ("low_ac_flag", "低複雜度 (AC≤3)"),
    ("lucky_tail_78", "7/8 幸運尾顆數"),
    ("prev_repeat_count", "上期連莊顆數"),
    ("folk_drag_heat", "熱門拖牌擁擠度"),
    ("sum_dev_100", "和值偏離100距離"),
]


def _compute_causal_drag_matrix(draws: List[Dict[str, Any]]) -> np.ndarray:
    """Return causal Lag-1 conditional matrix prior to each draw t (shape: T, 39) average lift."""
    t_len = len(draws)
    heat = np.ones((t_len, NUM_BALLS), dtype=np.float64)
    occ = np.zeros(NUM_BALLS, dtype=np.float64)
    co = np.zeros((NUM_BALLS, NUM_BALLS), dtype=np.float64)
    alpha = 20.0
    for t in range(t_len):
        if t >= 20:
            prev_idx = [int(b) - 1 for b in draws[t - 1]["numbers"]]
            vec = np.zeros(NUM_BALLS, dtype=np.float64)
            for a in prev_idx:
                vec += (co[a] + alpha * SINGLE_BALL_PROB) / (occ[a] + alpha)
            vec /= len(prev_idx)
            heat[t] = vec / SINGLE_BALL_PROB
        if t >= 1:
            p1 = [int(b) - 1 for b in draws[t - 1]["numbers"]]
            cur_y = np.zeros(NUM_BALLS, dtype=np.float64)
            for b in draws[t]["numbers"]:
                cur_y[int(b) - 1] = 1.0
            for a in p1:
                occ[a] += 1.0
                co[a] += cur_y
    return heat


def _extract_crowding_features(
    nums: List[int],
    prev_nums: Optional[List[int]],
    drag_heat_vec: Optional[np.ndarray],
) -> List[float]:
    f = compute_ticket_features(nums)
    rep = len(set(nums) & set(prev_nums)) if prev_nums else 0
    if drag_heat_vec is not None:
        dh = float(np.mean([drag_heat_vec[int(b) - 1] for b in nums]))
    else:
        dh = 1.0
    return [
        float(f["birthday_ratio"]),
        float(f["high_32_39_count"]),
        float(f["consec_pairs"]),
        1.0 if f["ac_value"] <= 3 else 0.0,
        float(f["lucky_tail_78_count"]),
        float(rep),
        dh,
        abs(float(f["sum"]) - 100.0) / 20.0,
    ]


def _ols_summary(x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Exact OLS with intercept, coefficients, t-stats, two-sided p-values, and BH-FDR."""
    n, k = x.shape
    x_design = np.column_stack([np.ones(n), x])
    beta, _, _, _ = np.linalg.lstsq(x_design, y, rcond=None)
    y_hat = x_design @ beta
    resid = y - y_hat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    dof = max(1, n - k - 1)
    sigma2 = ss_res / dof
    cov = sigma2 * np.linalg.pinv(x_design.T @ x_design)
    se = np.sqrt(np.maximum(1e-18, np.diag(cov)))
    t_stats = beta / se
    p_vals = [float(2.0 * stats.t.sf(abs(ts), dof)) for ts in t_stats]
    # Apply BH-FDR across the k slope predictors (exclude intercept)
    q_slopes, rej_slopes = benjamini_hochberg(p_vals[1:], alpha=0.05)

    # Standardized beta (units of SD of y per 1 SD of x) for intuitive effect size
    sd_y = float(np.std(y, ddof=1)) or 1.0
    rows = []
    for i, (key, label) in enumerate(FEATURE_SPEC):
        sd_x = float(np.std(x[:, i], ddof=1)) or 1.0
        std_b = float(beta[i + 1] * sd_x / sd_y)
        rows.append({
            "feature": key,
            "label": label,
            "coef": round(float(beta[i + 1]), 5),
            "std_beta": round(std_b, 4),
            "se": round(float(se[i + 1]), 5),
            "t_stat": round(float(t_stats[i + 1]), 3),
            "p_value": round(p_vals[i + 1], 6),
            "q_value": round(q_slopes[i], 6),
            "fdr_sig": bool(rej_slopes[i]),
            "direction": "推升擁擠" if beta[i + 1] > 0 else "降低擁擠",
        })
    return {
        "intercept": round(float(beta[0]), 5),
        "r2": round(r2, 4),
        "dof": dof,
        "features": rows,
        "raw_coefs": [float(b) for b in beta[1:]],
        "raw_intercept": float(beta[0]),
    }


def score_ticket_anti_crowd(nums: List[int], model: Dict[str, Any], prev_nums: Optional[List[int]] = None) -> float:
    """Compute interpretable 0..100 Anti-Crowd Score (100 = least crowded / lowest cap-split risk)."""
    feats = _extract_crowding_features(nums, prev_nums, None)
    pred_log_crowd = float(model["intercept_raw"])
    for val, w in zip(feats, model["coefs_raw"]):
        pred_log_crowd += val * w
    # Map predicted log excess multiplier around baseline min/max into 0..100
    lo = float(model["log_q05"])
    hi = float(model["log_q95"])
    span = max(0.05, hi - lo)
    # Higher crowding => lower anti-crowd score
    norm = 1.0 - (pred_log_crowd - lo) / span
    return round(float(np.clip(norm * 100.0, 1.0, 99.0)), 1)


def run_crowding_engine(draws: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run empirical crowding analysis on all settled-prize draws."""
    drag_heat = _compute_causal_drag_matrix(draws)

    # Filter draws with settled 2nd/3rd/4th prize winner counts
    idx_list: List[int] = []
    for t, d in enumerate(draws):
        pr = d.get("prizes")
        if not pr or d.get("prizes_pending"):
            continue
        w2 = (pr.get("second") or {}).get("winners")
        w3 = (pr.get("third") or {}).get("winners")
        w4 = (pr.get("fourth") or {}).get("winners")
        if w2 is not None and w3 is not None and w4 is not None and w3 > 0 and w4 > 0:
            idx_list.append(t)

    n = len(idx_list)
    if n < 30:
        # Graceful fallback with uniform neutral model if insufficient settled prize draws
        neutral_model = {
            "intercept_raw": 0.0,
            "coefs_raw": [0.15, -0.15, 0.12, 0.10, 0.05, 0.06, 0.02, -0.02],
            "log_q05": -0.25,
            "log_q95": 0.35,
            "is_fallback": True,
        }
        return {
            "n_settled_draws": n,
            "sufficient_sample": False,
            "verdict_zh": "已結算獎金注數樣本不足（< 30 期），先啟用結構反擁擠先驗。",
            "anti_crowd_model": neutral_model,
            "score_fn_spec": FEATURE_SPEC,
        }

    # Build baseline trend matrix (linear time + Mon..Fri weekday dummies vs Sat + Jan-Feb seasonality)
    t_arr = np.array(idx_list, dtype=np.float64)
    t_norm = (t_arr - t_arr.mean()) / (t_arr.std() or 1.0)
    base_cols = [np.ones(n), t_norm]
    for wd in range(1, 6):
        base_cols.append(np.array([1.0 if draws[t].get("weekday") == wd else 0.0 for t in idx_list]))
    # Lunar New Year / Jan-Feb surge dummy
    base_cols.append(np.array([1.0 if int(draws[t]["date"][5:7]) in (1, 2) else 0.0 for t in idx_list]))
    x_base = np.column_stack(base_cols)

    # Extract actual winners & compute detrended excess multipliers for 2nd/3rd/4th tiers
    log_w2 = np.log(np.maximum(1.0, np.array([draws[t]["prizes"]["second"]["winners"] for t in idx_list], dtype=np.float64)))
    log_w3 = np.log(np.maximum(1.0, np.array([draws[t]["prizes"]["third"]["winners"] for t in idx_list], dtype=np.float64)))
    log_w4 = np.log(np.maximum(1.0, np.array([draws[t]["prizes"]["fourth"]["winners"] for t in idx_list], dtype=np.float64)))

    # Prefer sales-normalized exact crowding target where sell_amount is available!
    sales_idx = [i for i, t in enumerate(idx_list) if (draws[t].get("sell_amount") or 0) > 0]
    n_sales = len(sales_idx)

    # Detrended residuals (full settled sample)
    res_list = []
    for y_tier in (log_w2, log_w3, log_w4):
        b_tier, _, _, _ = np.linalg.lstsq(x_base, y_tier, rcond=None)
        res_list.append(y_tier - (x_base @ b_tier))
    # Composite log excess weighting highest-SNR tiers (3rd & 4th have thousands/tens-of-thousands of winners)
    y_detrend = 0.25 * res_list[0] + 0.40 * res_list[1] + 0.35 * res_list[2]
    excess_mult = np.exp(y_detrend)

    # Sales-normalized exact crowding ratio: actual / (tickets_sold * exact_hypergeom_prob)
    sales_series = []
    if n_sales >= 30:
        sn_ratios = np.zeros(n_sales, dtype=np.float64)
        for j, pos_i in enumerate(sales_idx):
            t = idx_list[pos_i]
            d = draws[t]
            tickets = float(d["sell_amount"]) / TICKET_COST
            r2 = d["prizes"]["second"]["winners"] / max(1e-9, tickets * EXACT_MATCH_PROBS[4])
            r3 = d["prizes"]["third"]["winners"] / max(1e-9, tickets * EXACT_MATCH_PROBS[3])
            r4 = d["prizes"]["fourth"]["winners"] / max(1e-9, tickets * EXACT_MATCH_PROBS[2])
            # Geometric mean of 2nd, 3rd, 4th exact winner ratios
            sn_ratios[j] = (max(0.05, r2) ** 0.25) * (max(0.05, r3) ** 0.40) * (max(0.05, r4) ** 0.35)
        y_sales_log = np.log(sn_ratios)
    else:
        sn_ratios = np.array([])
        y_sales_log = np.array([])

    # Build feature matrix for all settled draws
    x_feat = np.array(
        [
            _extract_crowding_features(
                draws[t]["numbers"],
                draws[t - 1]["numbers"] if t >= 1 else None,
                drag_heat[t],
            )
            for t in idx_list
        ],
        dtype=np.float64,
    )

    # Use sales-normalized log target when >= 100 draws available (eliminates volume noise completely!)
    if n_sales >= 100:
        target_name = "sales_normalized"
        target_label = "依當期銷售注數精確正規化（貳/參/肆獎幾何平均倍率）"
        x_reg = x_feat[sales_idx]
        y_reg = y_sales_log
        reg_dates = [draws[idx_list[i]]["date"] for i in sales_idx]
        reg_periods = [draws[idx_list[i]]["period"] for i in sales_idx]
        reg_nums = [draws[idx_list[i]]["numbers"] for i in sales_idx]
        reg_mult = sn_ratios
        reg_fw = [draws[idx_list[i]]["prizes"]["first"]["winners"] or 0 for i in sales_idx]
        reg_capped = [bool(draws[idx_list[i]].get("jackpot_capped")) for i in sales_idx]
    else:
        target_name = "detrended_winners"
        target_label = "時間與星期去趨勢後中獎注數超額倍率"
        x_reg = x_feat
        y_reg = y_detrend
        reg_dates = [draws[t]["date"] for t in idx_list]
        reg_periods = [draws[t]["period"] for t in idx_list]
        reg_nums = [draws[t]["numbers"] for t in idx_list]
        reg_mult = excess_mult
        reg_fw = [draws[t]["prizes"]["first"]["winners"] or 0 for t in idx_list]
        reg_capped = [bool(draws[t].get("jackpot_capped")) for t in idx_list]

    ols_res = _ols_summary(x_reg, y_reg)

    # Temporal 65% Train / 35% Strict OOS Validation using Ridge Regression
    split = int(len(y_reg) * 0.65)
    x_tr, y_tr = x_reg[:split], y_reg[:split]
    x_te, y_te = x_reg[split:], y_reg[split:]
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_te_s = scaler.transform(x_te)
    ridge = Ridge(alpha=10.0)
    ridge.fit(x_tr_s, y_tr)
    pred_tr = ridge.predict(x_tr_s)
    pred_te = ridge.predict(x_te_s)

    ss_res_te = float(np.sum((y_te - pred_te) ** 2))
    ss_tot_te = float(np.sum((y_te - y_te.mean()) ** 2))
    oos_r2 = 1.0 - ss_res_te / ss_tot_te if ss_tot_te > 1e-12 else 0.0
    sp_res = stats.spearmanr(y_te, pred_te)
    oos_spearman = float(sp_res.statistic) if not math.isnan(float(sp_res.statistic)) else 0.0
    oos_spearman_p = float(sp_res.pvalue) if not math.isnan(float(sp_res.pvalue)) else 1.0

    # Also compute exact anti-crowd calibration bounds over all fitted predictions
    full_pred = np.array(ols_res["raw_intercept"]) + x_reg @ np.array(ols_res["raw_coefs"])
    q05, q95 = float(np.percentile(full_pred, 5)), float(np.percentile(full_pred, 95))
    # For JS client-side live calculator (exclude folk_drag_heat index 6 or keep mean=1.0)
    anti_crowd_model = {
        "intercept_raw": round(float(ols_res["raw_intercept"]), 6),
        "coefs_raw": [round(float(c), 6) for c in ols_res["raw_coefs"]],
        "log_q05": round(q05, 6),
        "log_q95": round(q95, 6),
        "is_fallback": False,
    }

    # Showcase top 8 most crowded & 8 least crowded real historical draws
    order_crowd = np.argsort(-reg_mult)
    def _pack_example(i: int) -> Dict[str, Any]:
        f = compute_ticket_features(reg_nums[i])
        return {
            "date": reg_dates[i],
            "period": reg_periods[i],
            "numbers": reg_nums[i],
            "excess_mult": round(float(reg_mult[i]), 3),
            "first_winners": int(reg_fw[i]),
            "jackpot_capped": bool(reg_capped[i]),
            "birthday_count": f["birthday_count"],
            "consec_pairs": f["consec_pairs"],
            "ac_value": f["ac_value"],
            "lucky_tail_78": f["lucky_tail_78_count"],
        }

    most_crowded = [_pack_example(int(i)) for i in order_crowd[:8]]
    least_crowded = [_pack_example(int(i)) for i in order_crowd[-8:][::-1]]

    # Jackpot cap split stats across ALL settled draws
    all_fw = [draws[t]["prizes"]["first"]["winners"] or 0 for t in idx_list]
    cap_cnt = sum(1 for t in idx_list if draws[t].get("jackpot_capped"))
    fw_hist = {
        "0": sum(1 for w in all_fw if w == 0),
        "1": sum(1 for w in all_fw if w == 1),
        "2": sum(1 for w in all_fw if w == 2),
        "3": sum(1 for w in all_fw if w == 3),
        "4+": sum(1 for w in all_fw if w >= 4),
    }

    # Compact time-series (up to 90 evenly spaced points for Chart.js)
    step_ts = np.linspace(0, len(reg_mult) - 1, min(90, len(reg_mult)), dtype=int)
    series = {
        "dates": [reg_dates[j] for j in step_ts],
        "excess": [round(float(reg_mult[j]), 3) for j in step_ts],
        "pred": [round(float(math.exp(full_pred[j])), 3) for j in step_ts],
        "first_winners": [int(reg_fw[j]) for j in step_ts],
    }

    # Headline weekday crowding profile (average excess multiplier by Mon-Sat)
    wd_profile = []
    wd_names = {1: "週一", 2: "週二", 3: "週三", 4: "週四", 5: "週五", 6: "週六"}
    for wd in range(1, 7):
        idxs = [i for i, dstr in enumerate(reg_dates) if draws[idx_list[sales_idx[i]]]["weekday"] == wd] if target_name == "sales_normalized" else [i for i, t in enumerate(idx_list) if draws[t]["weekday"] == wd]
        if idxs:
            wd_profile.append({
                "weekday": wd,
                "label": wd_names[wd],
                "n": len(idxs),
                "avg_mult": round(float(np.mean(reg_mult[idxs])), 3),
                "avg_first_winners": round(float(np.mean([reg_fw[i] for i in idxs])), 2),
            })

    # Strong honest verdict
    sig_feats = [f["label"] for f in ols_res["features"] if f["fdr_sig"]]
    if oos_spearman_p < 0.001 and oos_spearman > 0.2:
        verdict_zh = f"強烈顯著真訊號！樣本外 Spearman ρ = {oos_spearman:.3f} (p < 0.001)，R² = {oos_r2:.3f}。公開注數證實彩迷選號具高度偏好（{'、'.join(sig_feats[:3]) or '結構偏好'}），反擁擠選號可顯著降低均分風險。"
    elif oos_spearman_p < 0.05 and oos_spearman > 0:
        verdict_zh = f"達統計顯著（p = {oos_spearman_p:.4f}），樣本外 Spearman ρ = {oos_spearman:.3f}、R² = {oos_r2:.3f}，人類選號擁擠特徵可被預測。"
    else:
        verdict_zh = f"目前樣本（{len(y_reg)} 期）下擁擠預測力有限（OOS Spearman ρ = {oos_spearman:.3f}, p = {oos_spearman_p:.3f}），建議持續累積每日官方派彩樣本。"

    return {
        "n_settled_draws": n,
        "n_sales_draws": n_sales,
        "date_range": [reg_dates[0], reg_dates[-1]],
        "sufficient_sample": True,
        "target_name": target_name,
        "target_label": target_label,
        "ols": {k: v for k, v in ols_res.items() if k not in ("raw_coefs", "raw_intercept")},
        "oos_validation": {
            "train_n": split,
            "test_n": len(y_reg) - split,
            "oos_r2": round(oos_r2, 4),
            "oos_spearman": round(oos_spearman, 4),
            "oos_spearman_p": round(oos_spearman_p, 8),
        },
        "jackpot_cap": {
            "capped_draws": cap_cnt,
            "capped_pct": round(cap_cnt / n * 100.0, 2),
            "winner_hist": fw_hist,
        },
        "weekday_profile": wd_profile,
        "most_crowded": most_crowded,
        "least_crowded": least_crowded,
        "series": series,
        "anti_crowd_model": anti_crowd_model,
        "verdict_zh": verdict_zh,
    }
