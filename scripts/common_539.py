"""Shared constants, deterministic I/O, prize/tax rules, and statistical helpers for tw-539-lab."""

from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

VERSION = "1.5"
PROJECT_NAME = "tw-539-lab"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
HISTORY_DIR = DATA_DIR / "history"
ASSETS_DIR = ROOT_DIR / "assets"
SUMMARY_PATH = DATA_DIR / "summary_539.json"
COMPACT_PATH = DATA_DIR / "draws_compact.json"
DEMO_BUNDLE_PATH = ASSETS_DIR / "demo_bundle.js"

NUM_BALLS = 39
PICK_SIZE = 5
TOTAL_COMBOS = math.comb(NUM_BALLS, PICK_SIZE)  # 575,757
SINGLE_BALL_PROB = PICK_SIZE / NUM_BALLS  # 5/39 ≈ 0.1282051282

TICKET_COST = 50
CAP_TOTAL = 24_000_000
TAX_THRESHOLD = 5_000
INCOME_TAX_RATE = 0.20
STAMP_TAX_RATE = 0.004
TAX_NET_MULT = 1.0 - INCOME_TAX_RATE - STAMP_TAX_RATE  # 0.796

BASE_PRIZES: Dict[int, int] = {
    5: 8_000_000,
    4: 20_000,
    3: 300,
    2: 50,
    1: 0,
    0: 0,
}

M39_COST = 25  # 39樂合彩每注 25 元
M39_PRIZES: Dict[int, int] = {
    4: 212_500,
    3: 11_250,
    2: 1_125,
}

TIER_NAMES = {
    "first": 5,
    "second": 4,
    "third": 3,
    "fourth": 2,
}

PRIMES_39 = frozenset({2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37})
WEEKDAY_ZH = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "日"}

# Exact theoretical probabilities for C(39, 5)
EXACT_MATCH_PROBS: Dict[int, float] = {
    k: math.comb(PICK_SIZE, k) * math.comb(NUM_BALLS - PICK_SIZE, PICK_SIZE - k) / TOTAL_COMBOS
    for k in range(PICK_SIZE + 1)
}
EXACT_M39_PROBS: Dict[int, float] = {
    k: math.comb(PICK_SIZE, k) / math.comb(NUM_BALLS, k) for k in (2, 3, 4)
}
EXACT_REPEAT_RATE = 1.0 - EXACT_MATCH_PROBS[0]  # 0.51671278...
EXACT_CONSEC_RATE = 1.0 - math.comb(NUM_BALLS - PICK_SIZE + 1, PICK_SIZE) / TOTAL_COMBOS  # 0.4361649...
# Balls with distinct tails: choose 5 tails out of 10; tails 1..9 have 4 balls, tail 0 has 3 balls.
_DISTINCT_TAIL_WAYS = (
    math.comb(9, 5) * (4 ** 5) + math.comb(9, 4) * (4 ** 4) * 3
)
EXACT_SAME_TAIL_RATE = 1.0 - _DISTINCT_TAIL_WAYS / TOTAL_COMBOS  # 0.60783455...
EXACT_ODD_32_23_RATE = (
    math.comb(20, 3) * math.comb(19, 2) + math.comb(20, 2) * math.comb(19, 3)
) / TOTAL_COMBOS  # 0.65835065...


def _json_default(obj: Any) -> Any:
    """Convert numpy/Path/set values cleanly without masking invalid floats."""
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def atomic_write_text(path: Path | str, text: str) -> None:
    """Atomically write UTF-8 text via temp file in same directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_json(path: Path | str, obj: Any, indent: Optional[int] = None) -> int:
    """Atomically write strict JSON (forbids NaN/Infinity). Returns byte size."""
    separators = (",", ":") if indent is None else (",", ": ")
    payload = json.dumps(
        obj,
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
        separators=separators,
        default=_json_default,
    )
    atomic_write_text(path, payload + "\n")
    return len((payload + "\n").encode("utf-8"))


def atomic_write_gzip_json(path: Path | str, obj: Any) -> int:
    """Atomically write deterministic gzipped JSON with mtime=0 header."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(
        obj,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        gz.write(raw_json)
    gz_bytes = buf.getvalue()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(gz_bytes)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return len(gz_bytes)


def read_gzip_json(path: Path | str) -> Any:
    """Read UTF-8 JSON from a gzipped file."""
    with gzip.open(Path(path), "rt", encoding="utf-8") as fp:
        return json.load(fp)


def calc_after_tax_prize(gross_prize: int | float) -> int:
    """Taiwan lottery tax: if single-ticket prize > 5,000 TWD, deduct 20% income + 0.4% stamp tax."""
    val = int(round(gross_prize))
    if val <= 0:
        return 0
    if val > TAX_THRESHOLD:
        return int(round(val * TAX_NET_MULT))
    return val


def calc_jackpot_per_ticket(
    winner_count: Optional[int],
    base_prize: int = BASE_PRIZES[5],
    cap: int = CAP_TOTAL,
) -> int:
    """Apply Taiwan Lottery 24M TWD cap split rule when head-prize winners exceed cap."""
    if winner_count and winner_count > 0 and winner_count * base_prize > cap:
        return cap // int(winner_count)
    return int(base_prize)


def calc_tier_prize_for_draw(matches: int, draw: Optional[Dict[str, Any]] = None, after_tax: bool = False) -> int:
    """Return actual TWD prize for matching `matches` balls on `draw` (fallback to standard fixed prize)."""
    if matches < 2:
        return 0
    gross = BASE_PRIZES.get(matches, 0)
    if draw and isinstance(draw.get("prizes"), dict) and not draw.get("prizes_pending"):
        tier_key = {5: "first", 4: "second", 3: "third", 2: "fourth"}.get(matches)
        if tier_key and isinstance(draw["prizes"].get(tier_key), dict):
            per_p = draw["prizes"][tier_key].get("per_prize")
            if isinstance(per_p, (int, float)) and per_p > 0:
                gross = int(round(per_p))
    return calc_after_tax_prize(gross) if after_tax else int(gross)


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> Tuple[List[float], List[bool]]:
    """Benjamini-Hochberg FDR correction. Returns (q_values, rejected_flags)."""
    m = len(p_values)
    if m == 0:
        return [], []
    clean = [1.0 if (p is None or math.isnan(p)) else min(1.0, max(0.0, float(p))) for p in p_values]
    order = sorted(range(m), key=lambda i: clean[i])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        rank = rank_rev + 1
        idx = order[rank_rev]
        val = (clean[idx] * m) / rank
        if val < running_min:
            running_min = val
        q_sorted[rank_rev] = min(1.0, running_min)
    q_values = [0.0] * m
    rejected = [False] * m
    for rank_rev, idx in enumerate(order):
        q_values[idx] = round(q_sorted[rank_rev], 8)
        rejected[idx] = q_sorted[rank_rev] <= alpha
    return q_values, rejected


def wilson_ci(hits: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    phat = hits / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)
    lo = 0.0 if hits == 0 else max(0.0, center - half)
    hi = 1.0 if hits == n else min(1.0, center + half)
    return (lo, hi)


def draw_era(date_str: str) -> int:
    """Return Taiwan Lottery issuance era: 3 (2007-2013), 4 (2014-2023), 5 (2024+)."""
    year = int(date_str[:4])
    if year <= 2013:
        return 3
    if year <= 2023:
        return 4
    return 5


def weekday_tw(date_str: str) -> int:
    """Return ISO weekday 1=Mon .. 7=Sun."""
    return dt.date.fromisoformat(date_str[:10]).isoweekday()


def weekday_zh(weekday: int) -> str:
    return WEEKDAY_ZH.get(int(weekday), "")


def validate_draw_numbers(nums: Sequence[int]) -> bool:
    """Validate exactly 5 distinct integers in 1..39."""
    if not nums or len(nums) != PICK_SIZE:
        return False
    seen = set()
    for n in nums:
        if isinstance(n, bool) or not isinstance(n, int):
            return False
        if n < 1 or n > NUM_BALLS or n in seen:
            return False
        seen.add(n)
    return True


def compute_ac_value(nums: Sequence[int]) -> int:
    """Arithmetic Complexity (AC): distinct pairwise positive diffs minus (k - 1)."""
    s = sorted(nums)
    diffs = set()
    k = len(s)
    for i in range(k):
        for j in range(i + 1, k):
            diffs.add(s[j] - s[i])
    return len(diffs) - (k - 1)


def compute_zone_counts(nums: Sequence[int]) -> List[int]:
    """Counts in 4 zones: 01-10, 11-20, 21-30, 31-39."""
    z = [0, 0, 0, 0]
    for n in nums:
        if n <= 10:
            z[0] += 1
        elif n <= 20:
            z[1] += 1
        elif n <= 30:
            z[2] += 1
        else:
            z[3] += 1
    return z


def compute_ticket_features(nums: Sequence[int]) -> Dict[str, Any]:
    """Compute comprehensive structural & crowding features for a 5-ball ticket."""
    s = sorted(int(x) for x in nums)
    total = sum(s)
    span = s[-1] - s[0]
    odd_count = sum(1 for x in s if x % 2 == 1)
    big_count = sum(1 for x in s if x >= 20)
    prime_count = sum(1 for x in s if x in PRIMES_39)
    consec_pairs = sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)
    tails = [x % 10 for x in s]
    distinct_tails = len(set(tails))
    zones = compute_zone_counts(s)
    empty_zones = sum(1 for c in zones if c == 0)
    digit_sum_total = sum((x // 10) + (x % 10) for x in s)
    birthday_count = sum(1 for x in s if x <= 31)
    month_count = sum(1 for x in s if x <= 12)
    high_32_39_count = sum(1 for x in s if x >= 32)
    lucky_tail_78_count = sum(1 for t in tails if t in (7, 8))
    ac_value = compute_ac_value(s)
    return {
        "numbers": s,
        "sum": total,
        "span": span,
        "odd_count": odd_count,
        "even_count": len(s) - odd_count,
        "big_count": big_count,
        "small_count": len(s) - big_count,
        "prime_count": prime_count,
        "consec_pairs": consec_pairs,
        "has_consec": consec_pairs >= 1,
        "distinct_tails": distinct_tails,
        "has_same_tail": distinct_tails < len(s),
        "ac_value": ac_value,
        "zone_counts": zones,
        "empty_zones": empty_zones,
        "digit_sum_total": digit_sum_total,
        "birthday_count": birthday_count,
        "birthday_ratio": round(birthday_count / len(s), 4),
        "month_count": month_count,
        "high_32_39_count": high_32_39_count,
        "lucky_tail_78_count": lucky_tail_78_count,
    }


def load_all_draws(history_dir: Path | str = HISTORY_DIR) -> List[Dict[str, Any]]:
    """Load all YYYY.json.gz draw archives sorted ascending by (date, period)."""
    hdir = Path(history_dir)
    if not hdir.exists():
        return []
    by_date: Dict[str, Dict[str, Any]] = {}
    for p in sorted(hdir.glob("*.json.gz")):
        payload = read_gzip_json(p)
        rows = payload.get("draws", []) if isinstance(payload, dict) else payload
        for row in rows:
            if not isinstance(row, dict):
                continue
            nums = row.get("numbers") or []
            if not validate_draw_numbers(nums):
                continue
            dstr = str(row.get("date", ""))[:10]
            if len(dstr) != 10:
                continue
            by_date[dstr] = row
    return sorted(by_date.values(), key=lambda r: (r["date"], str(r.get("period", ""))))


def save_draws_by_year(draws: Iterable[Dict[str, Any]], history_dir: Path | str = HISTORY_DIR) -> List[Path]:
    """Partition draws by calendar year and write deterministic mtime=0 gzip archives."""
    hdir = Path(history_dir)
    hdir.mkdir(parents=True, exist_ok=True)
    grouped: Dict[int, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for d in draws:
        year = int(str(d["date"])[:4])
        grouped[year][str(d["date"])[:10]] = d
    written: List[Path] = []
    for year in sorted(grouped.keys()):
        rows = sorted(grouped[year].values(), key=lambda r: (r["date"], str(r.get("period", ""))))
        payload = {
            "schema": 1,
            "game": "daily539",
            "year": year,
            "count": len(rows),
            "draws": rows,
        }
        out_path = hdir / f"{year}.json.gz"
        atomic_write_gzip_json(out_path, payload)
        written.append(out_path)
    return written


def next_draw_date_tw(latest_date_str: str) -> Tuple[str, int]:
    """Predict next scheduled Mon-Sat draw date after latest_date_str."""
    cur = dt.date.fromisoformat(latest_date_str[:10]) + dt.timedelta(days=1)
    while cur.isoweekday() == 7:  # Sunday has no regular Daily 539 draw
        cur += dt.timedelta(days=1)
    return cur.isoformat(), cur.isoweekday()


def infer_next_period(latest_period: str, next_date_str: str) -> str:
    """Infer next ROC period string (e.g. 115000314 -> 115000315, resetting to 001 on new year)."""
    next_year = int(next_date_str[:4])
    roc = next_year - 1911
    if latest_period and len(latest_period) == 9 and latest_period.isdigit():
        last_roc = int(latest_period[:3])
        last_seq = int(latest_period[3:])
        if roc == last_roc:
            return f"{roc:03d}{last_seq + 1:06d}"
        return f"{roc:03d}000001"
    return f"{roc:03d}000001"


def round_or_none(val: Optional[float], ndigits: int = 6) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, ndigits)
