"""Comprehensive unit tests for tw-539-lab data pipeline, exact combinatorics, and Engines 1-5."""

from __future__ import annotations

import gzip
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import numpy as np

from common_539 import (
    EXACT_CONSEC_RATE,
    EXACT_MATCH_PROBS,
    EXACT_M39_PROBS,
    EXACT_ODD_32_23_RATE,
    EXACT_REPEAT_RATE,
    EXACT_SAME_TAIL_RATE,
    HISTORY_DIR,
    SUMMARY_PATH,
    TOTAL_COMBOS,
    atomic_write_gzip_json,
    atomic_write_json,
    benjamini_hochberg,
    calc_after_tax_prize,
    calc_jackpot_per_ticket,
    calc_tier_prize_for_draw,
    compute_ac_value,
    compute_ticket_features,
    draw_era,
    infer_next_period,
    load_all_draws,
    next_draw_date_tw,
    validate_draw_numbers,
    wilson_ci,
)
from engine_combinatorics import enumerate_all_combos, run_combinatorics_engine
from engine_crowding import run_crowding_engine
from engine_daily5 import _portfolio_metrics, _vec_healthy_mask, generate_daily5_fast
from engine_randomness import _runs_test_binary, audit_window, run_randomness_engine
from fetch_539 import (
    detect_prizes_pending,
    merge_record,
    parse_ctbc_html,
    parse_nfd_html,
    parse_pilio_list_html,
    parse_pilio_prizes_html,
    parse_wingchan_xml,
)


class TestCommonAndRules(unittest.TestCase):
    def test_total_combos_exact(self):
        self.assertEqual(TOTAL_COMBOS, 575_757)

    def test_exact_match_probs_sum_to_one(self):
        s = sum(EXACT_MATCH_PROBS.values())
        self.assertAlmostEqual(s, 1.0, places=12)
        self.assertAlmostEqual(EXACT_REPEAT_RATE, 0.51671278, places=5)
        self.assertAlmostEqual(EXACT_SAME_TAIL_RATE, 0.60783455, places=5)
        self.assertAlmostEqual(EXACT_ODD_32_23_RATE, 0.65835065, places=5)
        self.assertAlmostEqual(EXACT_CONSEC_RATE, 0.4361649, places=5)

    def test_m39_exact_probs(self):
        self.assertAlmostEqual(EXACT_M39_PROBS[2], math.comb(5, 2) / math.comb(39, 2), places=12)
        self.assertAlmostEqual(EXACT_M39_PROBS[3], math.comb(5, 3) / math.comb(39, 3), places=12)
        self.assertAlmostEqual(EXACT_M39_PROBS[4], math.comb(5, 4) / math.comb(39, 4), places=12)

    def test_taiwan_tax_threshold_and_rates(self):
        self.assertEqual(calc_after_tax_prize(0), 0)
        self.assertEqual(calc_after_tax_prize(50), 50)
        self.assertEqual(calc_after_tax_prize(300), 300)
        self.assertEqual(calc_after_tax_prize(5000), 5000)  # <= 5,000 exempt
        self.assertEqual(calc_after_tax_prize(20000), 15920)  # 20% + 0.4% = 20.4%
        self.assertEqual(calc_after_tax_prize(8000000), 6368000)
        self.assertEqual(calc_after_tax_prize(6000000), 4776000)

    def test_jackpot_cap_split_rule(self):
        self.assertEqual(calc_jackpot_per_ticket(0), 8_000_000)
        self.assertEqual(calc_jackpot_per_ticket(1), 8_000_000)
        self.assertEqual(calc_jackpot_per_ticket(3), 8_000_000)
        self.assertEqual(calc_jackpot_per_ticket(4), 6_000_000)
        self.assertEqual(calc_jackpot_per_ticket(5), 4_800_000)
        self.assertEqual(calc_jackpot_per_ticket(7), 24_000_000 // 7)

    def test_calc_tier_prize_uses_actual_when_settled(self):
        draw_settled = {
            "prizes_pending": False,
            "prizes": {"first": {"winners": 4, "per_prize": 6_000_000}},
        }
        draw_pending = {
            "prizes_pending": True,
            "prizes": {"first": {"winners": 0, "per_prize": 0}},
        }
        self.assertEqual(calc_tier_prize_for_draw(5, draw_settled, after_tax=False), 6_000_000)
        self.assertEqual(calc_tier_prize_for_draw(5, draw_settled, after_tax=True), 4_776_000)
        self.assertEqual(calc_tier_prize_for_draw(5, draw_pending, after_tax=False), 8_000_000)
        self.assertEqual(calc_tier_prize_for_draw(1, draw_settled, after_tax=False), 0)

    def test_benjamini_hochberg_fdr(self):
        qs, rej = benjamini_hochberg([0.001, 0.01, 0.04, 0.50], alpha=0.05)
        self.assertEqual(rej, [True, True, False, False])
        self.assertAlmostEqual(qs[0], 0.004, places=6)
        self.assertAlmostEqual(qs[1], 0.02, places=6)
        self.assertLessEqual(qs[2], 1.0)
        self.assertEqual(benjamini_hochberg([]), ([], []))

    def test_wilson_ci_bounds(self):
        lo, hi = wilson_ci(0, 100)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)
        lo2, hi2 = wilson_ci(100, 100)
        self.assertLess(lo2, 1.0)
        self.assertEqual(hi2, 1.0)

    def test_validate_draw_numbers(self):
        self.assertTrue(validate_draw_numbers([1, 10, 20, 30, 39]))
        self.assertFalse(validate_draw_numbers([1, 1, 20, 30, 39]))
        self.assertFalse(validate_draw_numbers([0, 10, 20, 30, 39]))
        self.assertFalse(validate_draw_numbers([1, 10, 20, 30, 40]))
        self.assertFalse(validate_draw_numbers([1, 10, 20, 30]))
        self.assertFalse(validate_draw_numbers([True, 10, 20, 30, 39]))

    def test_ac_value_and_features(self):
        # Arithmetic progression [1,2,3,4,5]: diffs={1,2,3,4} => AC = 4-4 = 0
        self.assertEqual(compute_ac_value([1, 2, 3, 4, 5]), 0)
        # [1, 4, 11, 23, 39]: diffs={3,10,22,38,7,19,35,12,28,16} (10 distinct) => AC = 6
        self.assertEqual(compute_ac_value([1, 4, 11, 23, 39]), 6)
        f = compute_ticket_features([7, 18, 27, 32, 38])
        self.assertEqual(f["sum"], 122)
        self.assertEqual(f["span"], 31)
        self.assertEqual(f["odd_count"], 2)
        self.assertEqual(f["distinct_tails"], 3)
        self.assertEqual(f["lucky_tail_78_count"], 4)
        self.assertEqual(f["high_32_39_count"], 2)

    def test_era_and_next_draw_date(self):
        self.assertEqual(draw_era("2007-01-01"), 3)
        self.assertEqual(draw_era("2013-12-31"), 3)
        self.assertEqual(draw_era("2014-01-01"), 4)
        self.assertEqual(draw_era("2023-12-30"), 4)
        self.assertEqual(draw_era("2024-01-01"), 5)
        # Saturday -> Monday (skip Sunday!)
        d_next, wd = next_draw_date_tw("2026-12-26")
        self.assertEqual((d_next, wd), ("2026-12-28", 1))
        self.assertEqual(infer_next_period("115000314", "2026-12-30"), "115000315")
        self.assertEqual(infer_next_period("115000315", "2027-01-01"), "116000001")

    def test_atomic_gzip_mtime_zero_and_nan_forbidden(self):
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "test.json.gz"
            atomic_write_gzip_json(gp, {"ok": True, "vals": [1, 2, 3]})
            raw = gp.read_bytes()
            self.assertEqual(raw[:2], b"\x1f\x8b")
            self.assertEqual(struct.unpack("<I", raw[4:8])[0], 0)
            jp = Path(td) / "bad.json"
            with self.assertRaises(ValueError):
                atomic_write_json(jp, {"bad": float("nan")})


class TestFetcherGuardsAndParsers(unittest.TestCase):
    def test_prizes_pending_guard(self):
        all_zero = {
            "first": {"winners": 0, "per_prize": 0},
            "second": {"winners": 0, "per_prize": 0},
            "third": {"winners": 0, "per_prize": 0},
            "fourth": {"winners": 0, "per_prize": 0},
        }
        settled = {
            "first": {"winners": 0, "per_prize": 8000000},
            "second": {"winners": 145, "per_prize": 20000},
            "third": {"winners": 5711, "per_prize": 300},
            "fourth": {"winners": 66055, "per_prize": 50},
        }
        self.assertTrue(detect_prizes_pending(all_zero, "2026-12-30"))
        self.assertTrue(detect_prizes_pending(None, "2026-12-30"))
        self.assertFalse(detect_prizes_pending(settled, "2026-12-29"))

    def test_wingchan_xml_pending_and_settled(self):
        xml_pending = (
            '<?xml version="1.0" encoding="UTF-8"?><dws><dw id="0">'
            '<dd>115000315|2026-12-30</dd><b>12|17|21|23|26</b>'
            '<sb>23|21|26|12|17</sb><w>-|-|-|-</w><p>-|-|-|-</p><u>0</u></dw></dws>'
        )
        rows = parse_wingchan_xml(xml_pending)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["prizes_pending"])
        self.assertIsNone(rows[0]["prizes"])
        self.assertEqual(rows[0]["draw_order"], [23, 21, 26, 12, 17])

        xml_settled = (
            '<?xml version="1.0" encoding="UTF-8"?><dws><dw id="0">'
            '<dd>115000314|2026-12-29</dd><b>10|11|14|16|27</b>'
            '<sb>27|16|11|10|14</sb><w>0|145|5,711|66,055</w>'
            '<p>$8,000,000|$20,000|$300|$50</p><u>1</u></dw></dws>'
        )
        rows2 = parse_wingchan_xml(xml_settled)
        self.assertFalse(rows2[0]["prizes_pending"])
        self.assertEqual(rows2[0]["prizes"]["fourth"]["winners"], 66055)

    def test_merge_never_overwrites_settled_with_pending_and_flags_mismatch(self):
        settled = {
            "period": "115000314",
            "date": "2026-12-29",
            "numbers": [10, 11, 14, 16, 27],
            "draw_order": [27, 16, 11, 10, 14],
            "prizes_pending": False,
            "prizes": {
                "first": {"winners": 0, "per_prize": 8000000},
                "second": {"winners": 145, "per_prize": 20000},
                "third": {"winners": 5711, "per_prize": 300},
                "fourth": {"winners": 66055, "per_prize": 50},
            },
            "sources": ["ctbc_official"],
        }
        pending = dict(settled, prizes_pending=True, prizes=None, sources=["wingchan_live"])
        off_mm, comm_typos = [], []
        out = merge_record(settled, pending, off_mm, comm_typos)
        self.assertEqual(off_mm, [])
        self.assertFalse(out["prizes_pending"])
        self.assertEqual(out["prizes"]["second"]["winners"], 145)

        # Heal pending -> settled
        healed = merge_record(pending, settled, off_mm, comm_typos)
        self.assertFalse(healed["prizes_pending"])
        self.assertEqual(healed["prizes"]["third"]["winners"], 5711)

        # Official vs community ball typo -> keeps official, logs typo
        comm_typo = dict(settled, numbers=[1, 2, 3, 4, 5], draw_order=[1, 2, 3, 4, 5], sources=["nfd_order"])
        kept = merge_record(settled, comm_typo, off_mm, comm_typos)
        self.assertEqual(kept["numbers"], [10, 11, 14, 16, 27])
        self.assertEqual(len(off_mm), 0)
        self.assertEqual(len(comm_typos), 1)
        self.assertIn("IGNORED COMMUNITY BALL TYPO", comm_typos[0])

        # Community overwritten by official
        fixed = merge_record(comm_typo, settled, off_mm, comm_typos)
        self.assertEqual(fixed["numbers"], [10, 11, 14, 16, 27])
        self.assertIn("FIXED COMMUNITY BALL TYPO", comm_typos[-1])

        # Official vs official mismatch -> fatal list populated
        wrong_off = dict(settled, numbers=[1, 2, 3, 4, 5], sources=["official_api_snapshot"])
        merge_record(settled, wrong_off, off_mm, comm_typos)
        self.assertEqual(len(off_mm), 1)
        self.assertIn("OFFICIAL BALL MISMATCH", off_mm[0])

    def test_parse_nfd_html_sample(self):
        sample = """
        <table>
          <tr><td>2026</td><td>01/ 02</td><td>02</td><td>18</td><td>25</td><td>36</td><td>39</td><td>17</td></tr>
          <tr><td>2026</td><td>12/ 29</td><td>314</td><td>27</td><td>16</td><td>11</td><td>10</td><td>14</td></tr>
        </table>
        """
        rows = parse_nfd_html(sample, 2026)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["period"], "115000002")
        self.assertEqual(rows[0]["draw_order"], [18, 25, 36, 39, 17])
        self.assertEqual(rows[0]["numbers"], [17, 18, 25, 36, 39])
        self.assertEqual(rows[1]["period"], "115000314")

    def test_parse_ctbc_html_sample(self):
        sample = """
        <div id="Panel539">今彩539 期 別 第 115000314 期 開獎日期 民國 115 年 12 月 29 日
        依大小順序排列： 10 11 14 16 27 依開出順序排列： 27 16 11 10 14
        本期銷售總額 新臺幣 32,880,000 元整
        頭獎 5個 8,000,000 0 貳獎 任4個 20,000 145 參獎 任3個 300 5,711 肆獎 任2個 50 66,055
        </div><div id="Panel3D">3星彩</div>
        """
        rec = parse_ctbc_html(sample)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["date"], "2026-12-29")
        self.assertEqual(rec["sell_amount"], 32_880_000)
        self.assertEqual(rec["draw_order"], [27, 16, 11, 10, 14])
        self.assertFalse(rec["prizes_pending"])


class TestCombinatoricsAndEngines(unittest.TestCase):
    def test_enumerate_575757_exact_identities(self):
        combos = enumerate_all_combos()
        self.assertEqual(combos.shape, (575_757, 5))
        self.assertEqual(tuple(combos[0].tolist()), (1, 2, 3, 4, 5))
        self.assertEqual(tuple(combos[-1].tolist()), (35, 36, 37, 38, 39))

    def test_runs_test_behavior(self):
        alt = np.array([i % 2 for i in range(100)], dtype=np.int8)
        z, p = _runs_test_binary(alt)
        self.assertGreater(z, 5.0)
        self.assertLess(p, 1e-4)

    def test_daily5_generates_5_distinct_healthy_tickets(self):
        rng = np.random.default_rng(7)
        p7 = np.full(39, 5 / 39) + rng.normal(0, 0.004, 39)
        p7 = np.clip(p7, 0.01, 0.9)
        p4 = np.full(39, 5 / 39) + rng.normal(0, 0.006, 39)
        p4 = np.clip(p4, 0.01, 0.9)
        p2 = np.full(39, 5 / 39) + rng.normal(0, 0.005, 39)
        p2 = np.clip(p2, 0.01, 0.9)
        om = rng.uniform(0.1, 3.5, 39)
        ac_model = {
            "intercept_raw": 0.0,
            "coefs_raw": [0.2, -0.2, 0.15, 0.1, 0.05, 0.05, 0.0, -0.02],
            "log_q05": -0.3,
            "log_q95": 0.4,
        }
        tks = generate_daily5_fast(p7, p4, p2, om, [10, 11, 14, 16, 27], ac_model, use_compact_wheel=False)
        self.assertEqual(len(tks), 5)
        self.assertEqual(len(set(tks)), 5)
        for tk in tks:
            self.assertTrue(validate_draw_numbers(tk))
        arr = np.array(tks, dtype=np.int32)
        self.assertTrue(_vec_healthy_mask(arr, strict=True).all())
        pm = _portfolio_metrics(tks)
        self.assertGreaterEqual(pm["distinct_balls"], 10)
        self.assertGreaterEqual(pm["unique_pairs"], 30)

    def test_real_archive_integrity_if_present(self):
        gz_files = sorted(HISTORY_DIR.glob("*.json.gz"))
        if not gz_files:
            self.skipTest("Archive not yet built")
        for gp in gz_files:
            raw = gp.read_bytes()
            self.assertEqual(raw[:2], b"\x1f\x8b", f"Bad gzip magic: {gp}")
            self.assertEqual(struct.unpack("<I", raw[4:8])[0], 0, f"mtime != 0 on {gp}")
        draws = load_all_draws(HISTORY_DIR)
        self.assertGreaterEqual(len(draws), 5500)
        # Ensure zero duplicate dates and valid balls
        dates = [d["date"] for d in draws]
        self.assertEqual(len(dates), len(set(dates)))
        for d in draws:
            self.assertTrue(validate_draw_numbers(d["numbers"]))
            if d.get("draw_order"):
                self.assertEqual(sorted(d["draw_order"]), sorted(d["numbers"]))

    def test_summary_json_size_and_no_nan_if_present(self):
        if not SUMMARY_PATH.exists():
            self.skipTest("summary_539.json not yet built")
        sz = SUMMARY_PATH.stat().st_size
        self.assertLess(sz, 400 * 1024, f"summary_539.json too large: {sz} B")
        def _reject(x):
            raise ValueError(f"Forbidden JSON constant: {x}")
        with open(SUMMARY_PATH, encoding="utf-8") as fp:
            data = json.load(fp, parse_constant=_reject)
        self.assertEqual(data["combinatorics"]["exact_checks"]["total_combos"], 575_757)
        self.assertEqual(len(data["models"]["leaderboard"]), 8)
        self.assertEqual(len(data["daily5"]["tickets"]), 5)
        self.assertEqual(len(set(tuple(t["numbers"]) for t in data["daily5"]["tickets"])), 5)

    def test_finite_population_chi2_correction(self):
        rng = np.random.default_rng(123)
        draws = []
        for i in range(100):
            nums = sorted(int(x) for x in rng.choice(np.arange(1, 40), size=5, replace=False))
            draws.append({"date": f"2026-01-{i+1:02d}" if i < 31 else f"2026-02-{i-30:02d}", "period": str(i), "era": 5, "numbers": nums, "draw_order": nums})
        res = audit_window(draws, "test")
        self.assertAlmostEqual(res["fpc_factor"], 38.0 / 34.0, places=4)
        self.assertAlmostEqual(res["chi2_q"], res["chi2_raw"] * (38.0 / 34.0), places=2)

    def test_zero_lookahead_invariance(self):
        from engine_models import MODEL_ORDER, run_models_engine
        rng = np.random.default_rng(99)
        base_draws = []
        import datetime as _dt
        d0 = _dt.date(2024, 1, 1)
        for i in range(260):
            nums = sorted(int(x) for x in rng.choice(np.arange(1, 40), size=5, replace=False))
            base_draws.append({
                "date": (d0 + _dt.timedelta(days=i)).isoformat(),
                "period": f"113{i+1:06d}",
                "weekday": (d0 + _dt.timedelta(days=i)).isoweekday(),
                "era": 5,
                "numbers": nums,
                "draw_order": nums,
                "prizes_pending": False,
                "prizes": None,
            })
        alt_draws = [dict(d) for d in base_draws]
        # Dramatically mutate the VERY LAST draw (index 259)
        alt_draws[-1] = dict(alt_draws[-1], numbers=[1, 2, 3, 4, 5], draw_order=[5, 4, 3, 2, 1])

        out1 = run_models_engine(base_draws, eval_start=150, ml_retrain_every=50, ml_train_window=120)
        out2 = run_models_engine(alt_draws, eval_start=150, ml_retrain_every=50, ml_train_window=120)
        # Predictions for ALL draws strictly before mutated index (ei < 259-150 = 109) must match BIT-FOR-BIT!
        n_check = 259 - 150
        for m in MODEL_ORDER:
            np.testing.assert_allclose(
                out1["_internal"]["preds"][m][:n_check],
                out2["_internal"]["preds"][m][:n_check],
                atol=1e-12,
                rtol=0.0,
                err_msg=f"Lookahead leakage detected in {m}!",
            )

    def test_crowding_engine_on_real_archive(self):
        gz_files = sorted(HISTORY_DIR.glob("*.json.gz"))
        if not gz_files:
            self.skipTest("Archive not yet built")
        draws = load_all_draws(HISTORY_DIR)
        cr = run_crowding_engine(draws)
        self.assertTrue(cr["sufficient_sample"])
        self.assertGreaterEqual(cr["n_sales_draws"], 400)
        self.assertGreater(cr["oos_validation"]["oos_spearman"], 0.2)
        self.assertLess(cr["oos_validation"]["oos_spearman_p"], 0.001)

    def test_kball_exact_hypergeom_ceilings_and_breakeven(self):
        from engine_kball import DAILY539_CONTROL, KBALL_SPECS
        # Exact single-ball
        self.assertAlmostEqual(KBALL_SPECS[1]["prob"], 5.0 / 39.0, places=12)
        self.assertAlmostEqual(KBALL_SPECS[1]["prob_pct"], 12.8205, places=3)
        self.assertAlmostEqual(KBALL_SPECS[1]["breakeven_mult"], 7.80, places=2)
        # Exact 2-pick (39M5 official 1,125 / 25 = 45.0x)
        self.assertAlmostEqual(KBALL_SPECS[2]["prob"], 10.0 / 741.0, places=12)
        self.assertAlmostEqual(KBALL_SPECS[2]["prob_pct"], 1.3495, places=3)
        self.assertAlmostEqual(KBALL_SPECS[2]["breakeven_mult"], 74.10, places=2)
        self.assertAlmostEqual(KBALL_SPECS[2]["m39_gross_mult"], 45.0, places=2)
        self.assertAlmostEqual(KBALL_SPECS[2]["m39_net_mult"], 45.0, places=2)
        # Exact 3-pick (39M5 official 11,250 / 25 = 450x; after-tax 8,955 / 25 = 358.2x)
        self.assertAlmostEqual(KBALL_SPECS[3]["prob"], 10.0 / 9139.0, places=12)
        self.assertAlmostEqual(KBALL_SPECS[3]["prob_pct"], 0.1094, places=3)
        self.assertAlmostEqual(KBALL_SPECS[3]["breakeven_mult"], 913.90, places=2)
        self.assertAlmostEqual(KBALL_SPECS[3]["m39_gross_mult"], 450.0, places=2)
        self.assertEqual(KBALL_SPECS[3]["m39_net"], 8955)
        self.assertAlmostEqual(KBALL_SPECS[3]["m39_net_mult"], 358.2, places=2)
        # Exact 4-pick (39M5 official 212,500 / 25 = 8,500x; after-tax 169,150 / 25 = 6,766x)
        self.assertAlmostEqual(KBALL_SPECS[4]["prob"], 5.0 / 82251.0, places=12)
        self.assertAlmostEqual(KBALL_SPECS[4]["prob_pct"], 0.006079, places=5)
        self.assertAlmostEqual(KBALL_SPECS[4]["breakeven_mult"], 16450.20, places=2)
        self.assertAlmostEqual(KBALL_SPECS[4]["m39_gross_mult"], 8500.0, places=2)
        self.assertEqual(KBALL_SPECS[4]["m39_net"], 169150)
        self.assertAlmostEqual(KBALL_SPECS[4]["m39_net_mult"], 6766.0, places=2)
        # Control Daily 539
        self.assertAlmostEqual(DAILY539_CONTROL["match_probs_pct"]["2"], 10.39, places=2)
        self.assertAlmostEqual(DAILY539_CONTROL["match_probs_pct"]["3"], 0.97, places=2)
        self.assertAlmostEqual(DAILY539_CONTROL["match_probs_pct"]["4"], 0.030, places=3)
        self.assertAlmostEqual(DAILY539_CONTROL["match_probs_pct"]["5"], 0.00017, places=5)
        self.assertAlmostEqual(DAILY539_CONTROL["any_prize_pct"], 11.40, places=2)

    def test_kball_wheel_exact_probabilities_and_ev_invariance(self):
        from engine_kball import KBALL_SPECS, compute_wheel_point, wheel_hypergeom_pmf
        # Single-ball wheel exact anchors
        self.assertAlmostEqual(compute_wheel_point(1, 1)["any_hit_pct"], 12.82, places=2)
        self.assertAlmostEqual(compute_wheel_point(1, 5)["any_hit_pct"], 51.67, places=2)
        self.assertAlmostEqual(compute_wheel_point(1, 10)["any_hit_pct"], 79.37, places=2)
        self.assertAlmostEqual(compute_wheel_point(1, 20)["any_hit_pct"], 97.98, places=2)
        # Verify exact formulas & EV invariance across k=1..4 and m=5,10,15
        for k in (1, 2, 3, 4):
            p_k = KBALL_SPECS[k]["prob"]
            for m in (k, 5, 10, 15):
                pmf = wheel_hypergeom_pmf(k, m)
                self.assertAlmostEqual(sum(pmf.values()), 1.0, places=10)
                pt = compute_wheel_point(k, m)
                self.assertEqual(pt["bets"], math.comb(m, k))
                exp_w = sum(w * p for w, p in pmf.items())
                self.assertAlmostEqual(exp_w, math.comb(m, k) * p_k, places=10)
                # Explicit inclusion-exclusion cross-check for k=2,3
                if k == 2:
                    p_hit = 1.0 - (math.comb(39 - m, 5) + m * math.comb(39 - m, 4)) / TOTAL_COMBOS
                    self.assertAlmostEqual(pt["any_hit_prob"], p_hit, places=10)
                elif k == 3:
                    p_hit = 1.0 - (math.comb(39 - m, 5) + m * math.comb(39 - m, 4) + math.comb(m, 2) * math.comb(39 - m, 3)) / TOTAL_COMBOS
                    self.assertAlmostEqual(pt["any_hit_prob"], p_hit, places=10)

    def test_kball_zero_lookahead_and_m8_invariance(self):
        import datetime as _dt
        from engine_kball import compute_m8_causal_backtest, run_kball_engine
        from engine_models import run_models_engine
        rng = np.random.default_rng(77)
        d0 = _dt.date(2024, 1, 1)
        base_draws = []
        for i in range(240):
            nums = sorted(int(x) for x in rng.choice(np.arange(1, 40), size=5, replace=False))
            base_draws.append({
                "date": (d0 + _dt.timedelta(days=i)).isoformat(),
                "period": f"113{i+1:06d}",
                "weekday": (d0 + _dt.timedelta(days=i)).isoweekday(),
                "era": 5,
                "numbers": nums,
                "draw_order": nums,
                "prizes_pending": False,
                "prizes": None,
            })
        alt_draws = [dict(d) for d in base_draws]
        alt_draws[-1] = dict(alt_draws[-1], numbers=[1, 2, 3, 4, 5], draw_order=[5, 4, 3, 2, 1])

        m1 = run_models_engine(base_draws, eval_start=150, ml_retrain_every=50, ml_train_window=120)
        m2 = run_models_engine(alt_draws, eval_start=150, ml_retrain_every=50, ml_train_window=120)
        k1_m8 = compute_m8_causal_backtest(base_draws, eval_start=150)
        k2_m8 = compute_m8_causal_backtest(alt_draws, eval_start=150)

        # ALL picks and hits strictly before mutated draw (ei < 239 - 150 = 89) must match identically
        n_check = 239 - 150
        np.testing.assert_array_equal(k1_m8["top1_k2_picks"][:n_check], k2_m8["top1_k2_picks"][:n_check])
        np.testing.assert_array_equal(k1_m8["top1_k3_picks"][:n_check], k2_m8["top1_k3_picks"][:n_check])
        np.testing.assert_array_equal(k1_m8["top1_k4_picks"][:n_check], k2_m8["top1_k4_picks"][:n_check])
        for tk in k1_m8["hits_map"]:
            np.testing.assert_array_equal(k1_m8["hits_map"][tk][:n_check], k2_m8["hits_map"][tk][:n_check])
        # Full engine smoke check
        kb_out = run_kball_engine(base_draws, m1)
        self.assertEqual(kb_out["fdr_summary"]["full"]["total_tests"], 90)
        self.assertEqual(len(kb_out["backtest"]["full"]["k2_top10_w5"]), 10)
        self.assertEqual(len(kb_out["wheel_curves"]["k1"]), 20)
        # Ensure prior T+1 predictions didn't leak into eval window
        self.assertEqual(m1["_internal"]["preds"]["M7_Adaptive_Meta_Ensemble"].shape[0], m2["_internal"]["preds"]["M7_Adaptive_Meta_Ensemble"].shape[0])

    def test_summary_kball_lab_section_if_present(self):
        if not SUMMARY_PATH.exists():
            self.skipTest("summary_539.json not yet built")
        data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        self.assertIn("kball_lab", data)
        kb = data["kball_lab"]
        self.assertEqual(set(kb["specs"].keys()), {"k1", "k2", "k3", "k4"})
        self.assertEqual(kb["fdr_summary"]["full"]["total_tests"], 90)
        self.assertEqual(len(kb["strategies"]), 10)
        self.assertEqual(len(kb["backtest"]["full"]["k1_top1"]), 10)
        self.assertEqual(len(kb["backtest"]["full"]["k4_top5_w5"]), 10)
        self.assertEqual(len(kb["next_rankings"]["k1_top10"]), 10)
        self.assertEqual(len(kb["next_rankings"]["k2_cooc_top10"]), 10)
        self.assertEqual(len(kb["next_rankings"]["k3_cooc_top10"]), 10)


if __name__ == "__main__":
    unittest.main()
