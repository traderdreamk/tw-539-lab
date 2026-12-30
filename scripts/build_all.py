"""Orchestrator: runs Engines 1-5 on real archived Daily 539 draws and builds frontend artifacts.

Outputs:
- data/summary_539.json (strictly < 400 KB raw, zero NaN/Infinity)
- data/draws_compact.json (compact 2007-2026 draw array for Sandbox full-history checker)
- assets/demo_bundle.js (offline fallback bundle containing summary + recent 400 compact draws)
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from common_539 import (
    COMPACT_PATH,
    DEMO_BUNDLE_PATH,
    HISTORY_DIR,
    SUMMARY_PATH,
    VERSION,
    _json_default,
    atomic_write_json,
    atomic_write_text,
    load_all_draws,
    weekday_zh,
)
from engine_combinatorics import run_combinatorics_engine
from engine_crowding import run_crowding_engine
from engine_daily5 import run_daily5_engine
from engine_folk import run_folk_engine
from engine_kball import run_kball_engine
from engine_models import run_models_engine
from engine_randomness import run_randomness_engine

MAX_SUMMARY_BYTES = 390 * 1024  # Strictly under 400 KB raw red line
TAIPEI_TZ = dt.timezone(dt.timedelta(hours=8))


def _compact_row(d: Dict[str, Any]) -> List[Any]:
    nums = [int(x) for x in d["numbers"]]
    order = [int(x) for x in d["draw_order"]] if (isinstance(d.get("draw_order"), list) and len(d["draw_order"]) == 5) else nums
    per = int(d["period"]) if str(d.get("period", "")).isdigit() else 0
    return [per, d["date"], *nums, *order]


def build_all(history_dir: Path = HISTORY_DIR, quick_test: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    draws = load_all_draws(history_dir)
    if len(draws) < 200:
        raise RuntimeError(f"Expected >= 200 draws in {history_dir}, got {len(draws)}")
    print(f"[Build] Loaded {len(draws)} real draws: {draws[0]['date']} .. {draws[-1]['date']}")

    t_c = time.time()
    comb_out = run_combinatorics_engine(draws)
    print(f"  [Combinatorics 575,757] done in {time.time() - t_c:.2f}s")

    t_1 = time.time()
    rand_out = run_randomness_engine(draws)
    print(f"  [Engine 1 Randomness] verdict={rand_out['verdict']} p={rand_out['full_p_value']} fdr={rand_out['fdr']['fdr_survivors_count']}/{rand_out['fdr']['total_tests']} ({time.time() - t_1:.2f}s)")

    t_2 = time.time()
    folk_out = run_folk_engine(draws)
    print(f"  [Engine 2 Folk] active_patterns={folk_out['patterns']['active_count_ge3']} ({time.time() - t_2:.2f}s)")

    t_3 = time.time()
    ml_step = 200 if quick_test else 100
    models_out = run_models_engine(draws, eval_start=500, ml_retrain_every=ml_step, ml_train_window=600)
    top_m = models_out["public"]["leaderboard"][0]
    print(f"  [Engine 3 Models] top={top_m['model']} ll={top_m['log_loss']} t5={top_m['top5_avg']} ({time.time() - t_3:.2f}s)")

    t_4 = time.time()
    crowd_out = run_crowding_engine(draws)
    print(f"  [Engine 4 Crowding] n_settled={crowd_out['n_settled_draws']} target={crowd_out.get('target_name')} ({time.time() - t_4:.2f}s)")

    t_5 = time.time()
    daily5_out = run_daily5_engine(draws, models_out, folk_out, crowd_out)
    print(f"  [Engine 5 Daily5] next={daily5_out['next_draw']['date']} distinct={daily5_out['portfolio']['distinct_balls']} pairs={daily5_out['portfolio']['unique_pairs']} ({time.time() - t_5:.2f}s)")

    t_k = time.time()
    kball_out = run_kball_engine(draws, models_out)
    kf = kball_out["fdr_summary"]["full"]
    print(f"  [Engine kball] fdr_full={kf['fdr_survivors']}/{kf['total_tests']} raw<0.05={kf['raw_p_lt_005']} ({time.time() - t_k:.2f}s)")

    # Latest draw summary (with prizes_pending transparency)
    latest = draws[-1]
    settled_count = sum(1 for d in draws if d.get("prizes") and not d.get("prizes_pending"))
    sales_count = sum(1 for d in draws if (d.get("sell_amount") or 0) > 0)
    order_count = sum(1 for d in draws if isinstance(d.get("draw_order"), list) and len(d["draw_order"]) == 5)
    pending_dates = [d["date"] for d in draws if d.get("prizes_pending")]

    # Latest 10 draws snapshot for quick display
    recent_10 = [
        {
            "period": d["period"],
            "date": d["date"],
            "weekday_zh": weekday_zh(d["weekday"]),
            "numbers": d["numbers"],
            "draw_order": d.get("draw_order"),
            "prizes_pending": bool(d.get("prizes_pending")),
            "first_winners": ((d.get("prizes") or {}).get("first") or {}).get("winners") if (d.get("prizes") and not d.get("prizes_pending")) else None,
            "jackpot_capped": bool(d.get("jackpot_capped")),
        }
        for d in reversed(draws[-10:])
    ]

    summary: Dict[str, Any] = {
        "schema_version": VERSION,
        "version": VERSION,
        "generated_at": dt.datetime.now(TAIPEI_TZ).isoformat(timespec="seconds"),
        "game": "daily539",
        "game_name": "今彩 539",
        "meta": {
            "total_draws": len(draws),
            "start_date": draws[0]["date"],
            "end_date": draws[-1]["date"],
            "with_draw_order": order_count,
            "settled_prizes": settled_count,
            "with_sales": sales_count,
            "prizes_pending_dates": pending_dates,
            "sources_note": "台彩官方 API（台灣IP優先）／中國信託商業銀行官方派彩頁／NFD 歷年落球順序檔案／官方 API 派彩快照／樂透彩幸運發財網獎金分配表交叉驗證",
        },
        "latest_draw": {
            "period": latest["period"],
            "date": latest["date"],
            "weekday": latest["weekday"],
            "weekday_zh": weekday_zh(latest["weekday"]),
            "era": latest["era"],
            "numbers": latest["numbers"],
            "draw_order": latest.get("draw_order"),
            "prizes_pending": bool(latest.get("prizes_pending")),
            "prizes": None if latest.get("prizes_pending") else latest.get("prizes"),
            "sell_amount": latest.get("sell_amount"),
            "total_prize_amount": latest.get("total_prize_amount"),
            "jackpot_capped": bool(latest.get("jackpot_capped")),
            "bonus_period": bool(latest.get("bonus_period")),
            "m39_prizes": latest.get("m39_prizes"),
            "sources": latest.get("sources", []),
        },
        "recent_draws": recent_10,
        "daily5": daily5_out,
        "randomness": rand_out,
        "combinatorics": comb_out,
        "folk": folk_out,
        "models": models_out["public"],
        "crowding": crowd_out,
        "kball_lab": kball_out,
    }

    # Check raw size & trim optional low-impact fields only if ever exceeding MAX_SUMMARY_BYTES
    summary_bytes = atomic_write_json(SUMMARY_PATH, summary, indent=None)
    if summary_bytes > MAX_SUMMARY_BYTES:
        # First compact lag1_heatmap_lift precision (1 decimal) if needed
        if "lag1_heatmap_lift" in summary["folk"]["drag"]:
            summary["folk"]["drag"]["lag1_heatmap_lift"] = [
                [round(v, 1) for v in row] for row in summary["folk"]["drag"]["lag1_heatmap_lift"]
            ]
        summary_bytes = atomic_write_json(SUMMARY_PATH, summary, indent=None)
    if summary_bytes > MAX_SUMMARY_BYTES:
        # Trim windows_balls redundant rounding if still big
        raise RuntimeError(f"summary_539.json exceeds red line ({summary_bytes} B > {MAX_SUMMARY_BYTES} B)")

    # Write compact full-history draw file for Sandbox checker
    compact_rows = [_compact_row(d) for d in draws]
    compact_payload = {
        "schema": 1,
        "version": VERSION,
        "count": len(compact_rows),
        "start_date": draws[0]["date"],
        "end_date": draws[-1]["date"],
        "cols": ["period", "date", "n1", "n2", "n3", "n4", "n5", "o1", "o2", "o3", "o4", "o5"],
        "draws": compact_rows,
    }
    compact_bytes = atomic_write_json(COMPACT_PATH, compact_payload, indent=None)

    # Write offline demo bundle (full summary + recent 400 compact draws)
    demo_payload = {
        "summary": summary,
        "compact_recent": {
            "schema": 1,
            "count": min(400, len(compact_rows)),
            "draws": compact_rows[-400:],
        },
    }
    demo_js = (
        f"/* tw-539-lab v{VERSION} offline fallback bundle — auto-generated by scripts/build_all.py */\n"
        f"window.__TW_539_DEMO__ = {json.dumps(demo_payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'), default=_json_default)};\n"
    )
    atomic_write_text(DEMO_BUNDLE_PATH, demo_js)
    demo_bytes = len(demo_js.encode("utf-8"))

    print(
        f"[Build Done] total={time.time() - t0:.2f}s | "
        f"summary_539.json={summary_bytes / 1024:.1f} KB (<400 KB) | "
        f"draws_compact.json={compact_bytes / 1024:.1f} KB | "
        f"demo_bundle.js={demo_bytes / 1024:.1f} KB"
    )
    return summary


if __name__ == "__main__":
    # Fix missing import
    from engine_randomness import run_randomness_engine  # noqa: F401
    build_all()
    sys.exit(0)
