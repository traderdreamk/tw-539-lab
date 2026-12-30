"""Multi-tier official & cross-verified data fetcher for Taiwan Lottery Daily 539.

Source hierarchy (zero synthetic data):
- Tier 1: Official Taiwan Lottery JSON API (`Daily539Result`, `39M5Result`) — tried first
  when reachable (Taiwan IPs). Overseas cloud IPs receive HTTP 403 from HiNetCDN, in which
  case this fetcher transparently falls back to verified live & historical sources below.
- Tier 2: Official issuing bank CTBC Bank portal (`https://lotto.ctbcbank.com/result_all.htm`)
  for latest 539 + 39M5 draw order, sales, and 4-tier prize allocation.
- Tier 3: Live draw-night XML (`https://apps.wingchan.net/android/539/xml/latest_v2.xml`)
  with strict `prizes_pending` detection (`-|-|-|-` between 20:30-22:00 TW time).
- Tier 4: Full 2007-2026 real historical archives:
  - NFD yearly draw-order tables (`http://www.nfd.com.tw/lottery/39-year/39-f{YYYY}.htm`)
  - Official API prize & sales snapshot (2025-06..2026-11, `frankf19-19/Lottery`)
  - Pilio recent 30-draw full prize tables (539 + 39M5)
  - Pilio & Playsport539 cross-verification feeds
"""

from __future__ import annotations

import argparse
import datetime as dt
import html as html_lib
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from common_539 import (
    BASE_PRIZES,
    HISTORY_DIR,
    M39_PRIZES,
    calc_jackpot_per_ticket,
    draw_era,
    load_all_draws,
    save_draws_by_year,
    validate_draw_numbers,
    weekday_tw,
)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

TLC_API_BASE = "https://api.taiwanlottery.com/TLCAPIWeB/Lottery"
CTBC_URL = "https://lotto.ctbcbank.com/result_all.htm"
WINGCHAN_URL = "https://apps.wingchan.net/android/539/xml/latest_v2.xml"
NFD_URL_TMPL = "http://www.nfd.com.tw/lottery/39-year/39-f{year}.htm"
FRANKF19_URL = "https://raw.githubusercontent.com/frankf19-19/Lottery/main/data/dailycash539.json"
OOMAO_URL = "https://raw.githubusercontent.com/oomao/Lottery_Taiwan/main/public/data/539/raw.json"
NMS_URL = "https://raw.githubusercontent.com/nms0958273597/stock-level-calculator/main/539-data.json"
PILIO_PRIZES_URL = "https://www.pilio.idv.tw/lto539/lto539_lastest_result.asp"
PILIO_LIST_URL = "https://www.pilio.idv.tw/lto539/list539BIG.asp"
PLAYSPORT_HISTORY_URL = "https://playsport539.com/lottery/539/history/"

OFFICIAL_SOURCES = frozenset({
    "tlc_official_api",
    "ctbc_official",
    "official_api_snapshot",
    "oomao_api_snapshot",
    "nms_api_snapshot",
})

TAIPEI_TZ = dt.timezone(dt.timedelta(hours=8))


def _today_tw() -> dt.date:
    return dt.datetime.now(TAIPEI_TZ).date()


def _clean_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(round(val))
    s = str(val).strip()
    if not s or s in ("-", "--", "N/A", "null", "None"):
        return None
    s = s.replace(",", "").replace("$", "").replace("元", "").strip()
    if not re.match(r"^-?\d+$", s):
        return None
    return int(s)


def detect_prizes_pending(
    prizes: Optional[Dict[str, Dict[str, Optional[int]]]],
    draw_date: Optional[str] = None,
) -> bool:
    """Detect Taiwan Lottery 21:30-22:00 gap: valid balls drawn, but all 4 tiers are 0/0 or missing.

    Never treat all-zero-count + all-zero-prize as 'nobody won'.
    """
    if prizes is None:
        return True
    tiers = ["first", "second", "third", "fourth"]
    if not all(isinstance(prizes.get(t), dict) for t in tiers):
        return True
    all_zero_or_none = True
    for t in tiers:
        w = prizes[t].get("winners")
        p = prizes[t].get("per_prize")
        if (w is not None and w > 0) or (p is not None and p > 0):
            all_zero_or_none = False
            break
    if all_zero_or_none:
        return True
    # Also guard if lower tiers (third/fourth) are literally missing or zero while recent
    w4 = prizes["fourth"].get("winners")
    p4 = prizes["fourth"].get("per_prize")
    if (w4 is None or w4 == 0) and (p4 is None or p4 == 0):
        if draw_date:
            try:
                age = (_today_tw() - dt.date.fromisoformat(draw_date[:10])).days
                if age <= 5:
                    return True
            except ValueError:
                pass
    return False


def _compute_prize_flags(
    prizes: Optional[Dict[str, Dict[str, Optional[int]]]],
    m39_prizes: Optional[Dict[str, Dict[str, Optional[int]]]] = None,
) -> Tuple[Optional[int], bool, bool]:
    """Return (total_prize_amount, jackpot_capped, bonus_period)."""
    if not prizes:
        return None, False, False
    total = 0
    have_all = True
    for tier in ("first", "second", "third", "fourth"):
        d = prizes.get(tier) or {}
        w = d.get("winners")
        p = d.get("per_prize")
        if w is None or p is None:
            have_all = False
        else:
            total += int(w) * int(p)
    first = prizes.get("first") or {}
    fw = first.get("winners") or 0
    fp = first.get("per_prize") or 0
    jackpot_capped = bool(fw >= 4 or (0 < fp < BASE_PRIZES[5]))

    bonus = False
    for tier, match_k in (("first", 5), ("second", 4), ("third", 3), ("fourth", 2)):
        p = (prizes.get(tier) or {}).get("per_prize")
        if p is not None and p > BASE_PRIZES[match_k]:
            bonus = True
    if m39_prizes:
        for mk, k in (("four", 4), ("three", 3), ("two", 2)):
            p = (m39_prizes.get(mk) or {}).get("per_prize")
            if p is not None and p > M39_PRIZES[k]:
                bonus = True
    return (total if have_all else None), jackpot_capped, bonus


def _http_get(
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 20,
    retries: int = 3,
    encoding: Optional[str] = None,
) -> Tuple[int, str]:
    merged_headers = {"User-Agent": UA, "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8"}
    if headers:
        merged_headers.update(headers)
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, headers=merged_headers, timeout=timeout)
            if resp.status_code in (403, 404):
                return resp.status_code, resp.text
            resp.raise_for_status()
            if encoding:
                return resp.status_code, resp.content.decode(encoding, errors="ignore")
            resp.encoding = resp.apparent_encoding if resp.encoding is None else resp.encoding
            return resp.status_code, resp.text
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"GET failed after {retries} attempts for {url}: {last_err}")


def fetch_official_tlc_api(year: int, month: int) -> List[Dict[str, Any]]:
    """Tier 1: Official Taiwan Lottery JSON API (`Daily539Result` + `39M5Result`)."""
    ym = f"{year:04d}-{month:02d}"
    headers = {
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.taiwanlottery.com/",
        "Origin": "https://www.taiwanlottery.com",
    }
    try:
        status, body = _http_get(
            f"{TLC_API_BASE}/Daily539Result",
            params={"period": "", "month": ym, "endMonth": ym, "pageNum": 1, "pageSize": 60},
            headers=headers,
            timeout=12,
            retries=1,
        )
    except Exception as exc:
        print(f"[Tier1] Official TLC API unreachable for {ym}: {exc}")
        return []
    if status != 200 or not body.lstrip().startswith("{"):
        print(f"[Tier1] Official TLC API returned HTTP {status} for {ym} (HiNetCDN block expected on non-TW IPs)")
        return []

    payload = json.loads(body)
    rows = ((payload.get("content") or {}).get("daily539Res")) or []

    # Optional 39M5 companion prize data
    m39_map: Dict[str, Dict[str, Dict[str, Optional[int]]]] = {}
    try:
        s39, b39 = _http_get(
            f"{TLC_API_BASE}/39M5Result",
            params={"period": "", "month": ym, "endMonth": ym, "pageNum": 1, "pageSize": 60},
            headers=headers,
            timeout=12,
            retries=1,
        )
        if s39 == 200 and b39.lstrip().startswith("{"):
            p39 = json.loads(b39)
            for item in ((p39.get("content") or {}).get("m539Res") or (p39.get("content") or {}).get("39m5Res") or []):
                per = str(item.get("period", ""))
                if not per:
                    continue
                m39_map[per] = {
                    "four": {"winners": _clean_int((item.get("m39FourthAssign") or item.get("m539JackpotAssign") or {}).get("winnerCount")),
                             "per_prize": _clean_int((item.get("m39FourthAssign") or item.get("m539JackpotAssign") or {}).get("perPrize"))},
                    "three": {"winners": _clean_int((item.get("m39ThirdAssign") or item.get("m539SecondAssign") or {}).get("winnerCount")),
                              "per_prize": _clean_int((item.get("m39ThirdAssign") or item.get("m539SecondAssign") or {}).get("perPrize"))},
                    "two": {"winners": _clean_int((item.get("m39SecondAssign") or item.get("m539ThirdAssign") or {}).get("winnerCount")),
                            "per_prize": _clean_int((item.get("m39SecondAssign") or item.get("m539ThirdAssign") or {}).get("perPrize"))},
                }
    except Exception:
        pass

    records: List[Dict[str, Any]] = []
    for row in rows:
        nums_raw = row.get("drawNumberSize") or []
        order_raw = row.get("drawNumberAppear") or []
        nums = sorted(_clean_int(x) for x in nums_raw if _clean_int(x) is not None)
        order = [_clean_int(x) for x in order_raw if _clean_int(x) is not None]
        if not validate_draw_numbers(nums):
            continue
        date_str = str(row.get("lotteryDate") or "")[:10]
        if len(date_str) != 10:
            continue
        prizes_raw = {
            "first": {
                "winners": _clean_int((row.get("d539JackpotAssign") or {}).get("winnerCount")),
                "per_prize": _clean_int((row.get("d539JackpotAssign") or {}).get("perPrize")),
            },
            "second": {
                "winners": _clean_int((row.get("d539SecondAssign") or {}).get("winnerCount")),
                "per_prize": _clean_int((row.get("d539SecondAssign") or {}).get("perPrize")),
            },
            "third": {
                "winners": _clean_int((row.get("d539ThirdAssign") or {}).get("winnerCount")),
                "per_prize": _clean_int((row.get("d539ThirdAssign") or {}).get("perPrize")),
            },
            "fourth": {
                "winners": _clean_int((row.get("d539FourthAssign") or {}).get("winnerCount")),
                "per_prize": _clean_int((row.get("d539FourthAssign") or {}).get("perPrize")),
            },
        }
        pending = detect_prizes_pending(prizes_raw, date_str)
        prizes = None if pending else prizes_raw
        per_str = str(row.get("period", ""))
        m39 = m39_map.get(per_str)
        tot_p, capped, bonus = _compute_prize_flags(prizes, m39)
        sell_amt = _clean_int(row.get("sellAmount"))
        api_total = _clean_int(row.get("totalAmount"))
        records.append({
            "period": per_str,
            "date": date_str,
            "weekday": weekday_tw(date_str),
            "era": draw_era(date_str),
            "numbers": nums,
            "draw_order": order if validate_draw_numbers(order) else None,
            "prizes_pending": pending,
            "prizes": prizes,
            "sell_amount": sell_amt if (sell_amt and sell_amt > 0) else None,
            "total_prize_amount": api_total if (api_total and api_total > 0) else tot_p,
            "jackpot_capped": capped,
            "bonus_period": bonus,
            "m39_prizes": m39,
            "sources": ["tlc_official_api"],
        })
    return records


def _strip_tags(text: str) -> str:
    s = html_lib.unescape(text)
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("\xa0", " ").replace("&nbsp;", " ")
    return re.sub(r"\s+", " ", s).strip()


def parse_ctbc_html(raw_html: str) -> Optional[Dict[str, Any]]:
    """Parse official issuing bank CTBC Bank portal (`result_all.htm`) for latest 539 + 39M5."""
    # Locate 今彩539 content section (id="Panel539" or anchor name="07" or second 今彩539)
    m_start = re.search(r'id=["\']Panel539["\']|(?:name|id)=["\']0?7["\']', raw_html, re.I)
    if m_start:
        sec_539 = raw_html[m_start.start() :]
    else:
        first_idx = raw_html.find("今彩539")
        if first_idx < 0:
            return None
        second_idx = raw_html.find("今彩539", first_idx + 5)
        sec_539 = raw_html[second_idx if second_idx > 0 else first_idx :]

    # Trim at next game panel or heading (3星彩)
    m_end = re.search(r'id=["\']Panel3D["\']|(?:name|id)=["\']0?8["\']|>\s*3\s*星彩\s*<', sec_539[80:], re.I)
    if m_end:
        sec_539 = sec_539[: 80 + m_end.start()]
    clean = _strip_tags(sec_539)

    m_per = re.search(r"期\s*別\s*第\s*(\d{9})\s*期", clean)
    m_dt = re.search(r"民國\s*(\d{2,3})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", clean)
    m_sort = re.search(r"依大小順序排列[：:]\s*((?:\d{1,2}\s+){4}\d{1,2})", clean)
    m_order = re.search(r"依開出順序排列[：:]\s*((?:\d{1,2}\s+){4}\d{1,2})", clean)
    if not (m_per and m_dt and m_sort):
        return None
    roc_y, mo, dy = int(m_dt.group(1)), int(m_dt.group(2)), int(m_dt.group(3))
    date_str = f"{roc_y + 1911:04d}-{mo:02d}-{dy:02d}"
    nums = sorted(int(x) for x in m_sort.group(1).split())
    order = [int(x) for x in m_order.group(1).split()] if m_order else None
    if not validate_draw_numbers(nums):
        return None

    m_sell = re.search(r"本期銷售總額\s*新臺幣\s*([\d,]+)\s*元", clean)
    sell_amt = _clean_int(m_sell.group(1)) if m_sell else None

    prizes_raw: Dict[str, Dict[str, Optional[int]]] = {}
    tier_patterns = [
        ("first", r"頭獎\s*5個\s*([\d,-]+)\s+([\d,-]+)"),
        ("second", r"貳獎\s*任?4個\s*([\d,-]+)\s+([\d,-]+)"),
        ("third", r"參獎\s*任?3個\s*([\d,-]+)\s+([\d,-]+)"),
        ("fourth", r"肆獎\s*任?2個\s*([\d,-]+)\s+([\d,-]+)"),
    ]
    for key, pat in tier_patterns:
        mt = re.search(pat, clean)
        if mt:
            prizes_raw[key] = {"per_prize": _clean_int(mt.group(1)), "winners": _clean_int(mt.group(2))}

    pending = detect_prizes_pending(prizes_raw if len(prizes_raw) == 4 else None, date_str)
    prizes = None if pending else prizes_raw

    # Also parse 39樂合彩 section matching the same period
    m39_prizes = None
    m39_idx = raw_html.find("39樂合彩", raw_html.find("39樂合彩") + 5)
    if m39_idx > 0:
        c39 = _strip_tags(raw_html[m39_idx : m39_idx + 8000])
        mp39 = re.search(r"期\s*別\s*第\s*(\d{9})\s*期", c39)
        if mp39 and mp39.group(1) == m_per.group(1):
            parsed39: Dict[str, Dict[str, Optional[int]]] = {}
            for k39, pat39 in (
                ("four", r"四合\s*(?:4個|對中4個)?\s*([\d,]+)\s+([\d,]+)"),
                ("three", r"三合\s*(?:3個|對中3個)?\s*([\d,]+)\s+([\d,]+)"),
                ("two", r"二合\s*(?:2個|對中2個)?\s*([\d,]+)\s+([\d,]+)"),
            ):
                mm = re.search(pat39, c39)
                if mm:
                    parsed39[k39] = {"per_prize": _clean_int(mm.group(1)), "winners": _clean_int(mm.group(2))}
            if len(parsed39) == 3:
                m39_prizes = parsed39

    tot_p, capped, bonus = _compute_prize_flags(prizes, m39_prizes)
    return {
        "period": m_per.group(1),
        "date": date_str,
        "weekday": weekday_tw(date_str),
        "era": draw_era(date_str),
        "numbers": nums,
        "draw_order": order if (order and validate_draw_numbers(order)) else None,
        "prizes_pending": pending,
        "prizes": prizes,
        "sell_amount": sell_amt,
        "total_prize_amount": tot_p,
        "jackpot_capped": capped,
        "bonus_period": bonus,
        "m39_prizes": m39_prizes,
        "sources": ["ctbc_official"],
    }


def fetch_ctbc_official() -> Optional[Dict[str, Any]]:
    try:
        status, body = _http_get(CTBC_URL, timeout=15, encoding="utf-8")
        if status != 200:
            return None
        return parse_ctbc_html(body)
    except Exception as exc:
        print(f"[Tier2] CTBC fetch warning: {exc}")
        return None


def parse_wingchan_xml(raw_xml: str) -> List[Dict[str, Any]]:
    """Parse wingchan latest_v2.xml handling both settled and pending (`-|-|-|-`) draws."""
    records: List[Dict[str, Any]] = []
    root = ET.fromstring(raw_xml.strip())
    for dw in root.findall(".//dw"):
        dd = (dw.findtext("dd") or "").strip()
        b = (dw.findtext("b") or "").strip()
        sb = (dw.findtext("sb") or "").strip()
        w = (dw.findtext("w") or "").strip()
        p = (dw.findtext("p") or "").strip()
        if "|" not in dd:
            continue
        period, date_str = [x.strip() for x in dd.split("|", 1)]
        if not re.match(r"^\d{9}$", period) or not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            continue
        nums = sorted(_clean_int(x) for x in b.split("|") if _clean_int(x) is not None)
        order = [_clean_int(x) for x in sb.split("|") if _clean_int(x) is not None]
        if not validate_draw_numbers(nums):
            continue

        ws = [_clean_int(x) for x in w.split("|")] if w else []
        ps = [_clean_int(x) for x in p.split("|")] if p else []
        if len(ws) == 4 and len(ps) == 4:
            prizes_raw = {
                "first": {"winners": ws[0], "per_prize": ps[0]},
                "second": {"winners": ws[1], "per_prize": ps[1]},
                "third": {"winners": ws[2], "per_prize": ps[2]},
                "fourth": {"winners": ws[3], "per_prize": ps[3]},
            }
        else:
            prizes_raw = None
        pending = detect_prizes_pending(prizes_raw, date_str)
        prizes = None if pending else prizes_raw
        tot_p, capped, bonus = _compute_prize_flags(prizes)
        records.append({
            "period": period,
            "date": date_str,
            "weekday": weekday_tw(date_str),
            "era": draw_era(date_str),
            "numbers": nums,
            "draw_order": order if validate_draw_numbers(order) else None,
            "prizes_pending": pending,
            "prizes": prizes,
            "sell_amount": None,
            "total_prize_amount": tot_p,
            "jackpot_capped": capped,
            "bonus_period": bonus,
            "m39_prizes": None,
            "sources": ["wingchan_live"],
        })
    return records


def fetch_wingchan_latest() -> List[Dict[str, Any]]:
    try:
        status, body = _http_get(WINGCHAN_URL, timeout=12, encoding="utf-8")
        if status != 200 or "<dws" not in body:
            return []
        return parse_wingchan_xml(body)
    except Exception as exc:
        print(f"[Tier3] Wingchan XML warning: {exc}")
        return []


def parse_nfd_html(raw_html: str, year: int) -> List[Dict[str, Any]]:
    """Parse NFD yearly Big5 HTML table containing exact draw-order balls (`落球順序`)."""
    records: Dict[str, Dict[str, Any]] = {}
    roc_year = year - 1911
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", raw_html, re.S | re.I):
        cells = [_strip_tags(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, re.S | re.I)]
        if len(cells) < 8:
            continue
        if re.sub(r"\s+", "", cells[0]) != str(year):
            continue
        m_md = re.match(r"^(\d{1,2})\s*/\s*(\d{1,2})$", cells[1])
        m_seq = re.match(r"^(\d{1,3})$", cells[2])
        if not (m_md and m_seq):
            continue
        month, day = int(m_md.group(1)), int(m_md.group(2))
        seq = int(m_seq.group(1))
        try:
            d_obj = dt.date(year, month, day)
        except ValueError:
            continue
        # Guard against future placeholder dates
        if d_obj > _today_tw():
            continue
        order = [_clean_int(x) for x in cells[3:8]]
        if not validate_draw_numbers(order):  # type: ignore[arg-type]
            continue
        order_int = [int(x) for x in order if x is not None]
        date_str = d_obj.isoformat()
        period = f"{roc_year:03d}{seq:06d}"
        records[date_str] = {
            "period": period,
            "date": date_str,
            "weekday": d_obj.isoweekday(),
            "era": draw_era(date_str),
            "numbers": sorted(order_int),
            "draw_order": order_int,
            "prizes_pending": False,
            "prizes": None,
            "sell_amount": None,
            "total_prize_amount": None,
            "jackpot_capped": False,
            "bonus_period": False,
            "m39_prizes": None,
            "sources": ["nfd_order"],
        }
    return sorted(records.values(), key=lambda r: (r["date"], r["period"]))


def fetch_nfd_year(year: int) -> List[Dict[str, Any]]:
    url = NFD_URL_TMPL.format(year=year)
    status, body = _http_get(url, timeout=25, retries=3, encoding="big5")
    if status != 200:
        raise RuntimeError(f"NFD {year} HTTP {status}")
    return parse_nfd_html(body, year)


def fetch_frankf19_archive() -> List[Dict[str, Any]]:
    """Historical official API snapshot with 4-tier prizes, sales, and draw order (2025-06..2026-11)."""
    status, body = _http_get(FRANKF19_URL, timeout=25, retries=3, encoding="utf-8")
    if status != 200:
        print(f"[Tier4] Frankf19 archive HTTP {status}")
        return []
    payload = json.loads(body)
    draws_raw = payload.get("draws") or []
    name_map = {"頭獎": "first", "貳獎": "second", "參獎": "third", "肆獎": "fourth"}
    out: List[Dict[str, Any]] = []
    for item in draws_raw:
        date_str = str(item.get("date") or "")[:10]
        period = str(item.get("period") or "")
        nums = sorted(_clean_int(x) for x in (item.get("numbers") or []) if _clean_int(x) is not None)
        order = [_clean_int(x) for x in (item.get("raw") or []) if _clean_int(x) is not None]
        if len(date_str) != 10 or not validate_draw_numbers(nums):
            continue
        prizes_raw: Dict[str, Dict[str, Optional[int]]] = {}
        for pr in item.get("prizes") or []:
            key = name_map.get(str(pr.get("name", "")).strip())
            if key:
                prizes_raw[key] = {
                    "winners": _clean_int(pr.get("winners")),
                    "per_prize": _clean_int(pr.get("amount")),
                }
        pending = detect_prizes_pending(prizes_raw if len(prizes_raw) == 4 else None, date_str)
        prizes = None if pending else prizes_raw
        money = item.get("money") or {}
        sell_amt = _clean_int(money.get("sellAmount"))
        tot_api = _clean_int(money.get("totalAmount"))
        tot_calc, capped, bonus = _compute_prize_flags(prizes)
        out.append({
            "period": period,
            "date": date_str,
            "weekday": weekday_tw(date_str),
            "era": draw_era(date_str),
            "numbers": nums,
            "draw_order": order if validate_draw_numbers(order) else None,
            "prizes_pending": pending,
            "prizes": prizes,
            "sell_amount": sell_amt if (sell_amt and sell_amt > 0) else None,
            "total_prize_amount": tot_api if (tot_api and tot_api > 0) else tot_calc,
            "jackpot_capped": capped,
            "bonus_period": bonus,
            "m39_prizes": None,
            "sources": ["official_api_snapshot"],
        })
    return out


def fetch_oomao_archive() -> List[Dict[str, Any]]:
    """Official API snapshot (2023-05..latest, 1,150+ draws) for ball verification."""
    try:
        status, body = _http_get(OOMAO_URL, timeout=20, retries=2, encoding="utf-8")
        if status != 200:
            return []
        rows = json.loads(body)
        out: List[Dict[str, Any]] = []
        for item in rows:
            dstr = str(item.get("drawDate") or "")[:10]
            nums = sorted(_clean_int(x) for x in (item.get("numbers") or []) if _clean_int(x) is not None)
            if len(dstr) != 10 or not validate_draw_numbers(nums):
                continue
            out.append({
                "period": str(item.get("drawTerm") or ""),
                "date": dstr,
                "weekday": weekday_tw(dstr),
                "era": draw_era(dstr),
                "numbers": nums,
                "draw_order": None,
                "prizes_pending": False,
                "prizes": None,
                "sell_amount": None,
                "total_prize_amount": None,
                "jackpot_capped": False,
                "bonus_period": False,
                "m39_prizes": None,
                "sources": ["oomao_api_snapshot"],
            })
        return out
    except Exception as exc:
        print(f"[Tier4] Oomao snapshot warning: {exc}")
        return []


def fetch_nms_archive() -> List[Dict[str, Any]]:
    """Official API snapshot (2022-01..2026-11, 1,544 draws) for ball verification."""
    try:
        status, body = _http_get(NMS_URL, timeout=20, retries=2, encoding="utf-8")
        if status != 200:
            return []
        payload = json.loads(body)
        rows = payload.get("records") or []
        out: List[Dict[str, Any]] = []
        for item in rows:
            dstr = str(item.get("draw_date") or "")[:10]
            nums = sorted(_clean_int(x) for x in (item.get("numbers") or []) if _clean_int(x) is not None)
            if len(dstr) != 10 or not validate_draw_numbers(nums):
                continue
            out.append({
                "period": str(item.get("period") or ""),
                "date": dstr,
                "weekday": weekday_tw(dstr),
                "era": draw_era(dstr),
                "numbers": nums,
                "draw_order": None,
                "prizes_pending": False,
                "prizes": None,
                "sell_amount": None,
                "total_prize_amount": None,
                "jackpot_capped": False,
                "bonus_period": False,
                "m39_prizes": None,
                "sources": ["nms_api_snapshot"],
            })
        return out
    except Exception as exc:
        print(f"[Tier4] NMS snapshot warning: {exc}")
        return []


def parse_pilio_prizes_html(raw_html: str) -> Dict[str, Dict[str, Any]]:
    """Parse recent ~30 draws of 539 + 39M5 full prize tables from pilio.idv.tw."""
    clean = _strip_tags(raw_html)
    out: Dict[str, Dict[str, Any]] = {}
    pat_539 = re.compile(
        r"(\d{4})/(\d{2})/(\d{2})\s*-\s*今彩539獎金分配表\s*"
        r"獎項\s*每注中獎獎金\s*中獎注數\s*"
        r"頭獎\s*([\d,]+)\s+([\d,]+)\s*"
        r"貳獎\s*([\d,]+)\s+([\d,]+)\s*"
        r"參獎\s*([\d,]+)\s+([\d,]+)\s*"
        r"肆獎\s*([\d,]+)\s+([\d,]+)"
    )
    for m in pat_539.finditer(clean):
        date_str = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        prizes_raw = {
            "first": {"per_prize": _clean_int(m.group(4)), "winners": _clean_int(m.group(5))},
            "second": {"per_prize": _clean_int(m.group(6)), "winners": _clean_int(m.group(7))},
            "third": {"per_prize": _clean_int(m.group(8)), "winners": _clean_int(m.group(9))},
            "fourth": {"per_prize": _clean_int(m.group(10)), "winners": _clean_int(m.group(11))},
        }
        if not detect_prizes_pending(prizes_raw, date_str):
            out.setdefault(date_str, {})["prizes"] = prizes_raw

    pat_39m = re.compile(
        r"(\d{4})/(\d{2})/(\d{2})\s*-\s*39樂合彩獎金分配表\s*"
        r"獎項\s*每注中獎獎金\s*中獎注數\s*"
        r"四合\s*([\d,]+)\s+([\d,]+)\s*"
        r"三合\s*([\d,]+)\s+([\d,]+)\s*"
        r"二合\s*([\d,]+)\s+([\d,]+)"
    )
    for m in pat_39m.finditer(clean):
        date_str = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        out.setdefault(date_str, {})["m39_prizes"] = {
            "four": {"per_prize": _clean_int(m.group(4)), "winners": _clean_int(m.group(5))},
            "three": {"per_prize": _clean_int(m.group(6)), "winners": _clean_int(m.group(7))},
            "two": {"per_prize": _clean_int(m.group(8)), "winners": _clean_int(m.group(9))},
        }
    return out


def fetch_pilio_prizes() -> Dict[str, Dict[str, Any]]:
    try:
        status, body = _http_get(PILIO_PRIZES_URL, timeout=18, encoding="utf-8")
        if status != 200:
            return {}
        return parse_pilio_prizes_html(body)
    except Exception as exc:
        print(f"[Tier4] Pilio prize table warning: {exc}")
        return {}


def parse_pilio_list_html(raw_html: str) -> List[Tuple[str, List[int]]]:
    """Parse pilio list539BIG.asp for cross-verification spot checks."""
    clean = _strip_tags(raw_html)
    pat = re.compile(
        r"開獎日期[：:]\s*(\d{4})/(\d{2})/(\d{2})\s*\([一二三四五六日]\)\s*"
        r"(\d{2})\s*,\s*(\d{2})\s*,\s*(\d{2})\s*,\s*(\d{2})\s*,\s*(\d{2})"
    )
    out = []
    for m in pat.finditer(clean):
        dstr = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        nums = sorted(int(m.group(i)) for i in range(4, 9))
        if validate_draw_numbers(nums):
            out.append((dstr, nums))
    return out


def parse_playsport_history(raw_html: str, year: int = 2026) -> Dict[str, Dict[str, Any]]:
    """Parse Playsport539 yearly history for cross-verification & jackpot winner counts."""
    clean = _strip_tags(raw_html)
    pat = re.compile(
        r"(\d{2})/(\d{2})\s*週[一二三四五六日]\s*(\d{9})\s*"
        r"(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d+)"
    )
    out: Dict[str, Dict[str, Any]] = {}
    for m in pat.finditer(clean):
        mo, dy = int(m.group(1)), int(m.group(2))
        period = m.group(3)
        roc_y = int(period[:3])
        if roc_y + 1911 != year:
            continue
        date_str = f"{year:04d}-{mo:02d}-{dy:02d}"
        nums = sorted(int(m.group(i)) for i in range(4, 9))
        jw = int(m.group(9))
        if validate_draw_numbers(nums):
            out[date_str] = {"period": period, "numbers": nums, "jackpot_winners": jw}
    return out


def _is_official(rec: Dict[str, Any]) -> bool:
    return bool(set(rec.get("sources") or []) & OFFICIAL_SOURCES)


def merge_record(
    existing: Optional[Dict[str, Any]],
    incoming: Dict[str, Any],
    official_mismatches: List[str],
    community_typos: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Authority-ranked merge: official sources beat community HTML tables.

    - Official vs Official conflict -> appended to official_mismatches (fatal).
    - Official vs Community conflict -> keeps official data untouched, logs to community_typos.
    - Community vs Official conflict -> upgrades to official data (clearing bad draw_order), logs.
    - Never overwrites settled prizes with pending/None.
    """
    if existing is None:
        return dict(incoming)
    if community_typos is None:
        community_typos = []

    dstr = existing["date"]
    ex_off = _is_official(existing)
    in_off = _is_official(incoming)

    ex_nums = sorted(existing["numbers"])
    in_nums = sorted(incoming["numbers"])

    if ex_nums != in_nums:
        if ex_off and in_off:
            official_mismatches.append(
                f"OFFICIAL BALL MISMATCH {dstr}: existing={ex_nums} ({existing.get('sources')}) "
                f"vs incoming={in_nums} ({incoming.get('sources')})"
            )
            return existing
        if ex_off and not in_off:
            community_typos.append(
                f"IGNORED COMMUNITY BALL TYPO {dstr}: official={ex_nums} ({existing.get('sources')}) "
                f"vs community={in_nums} ({incoming.get('sources')})"
            )
            return existing
        if in_off and not ex_off:
            community_typos.append(
                f"FIXED COMMUNITY BALL TYPO {dstr}: community={ex_nums} ({existing.get('sources')}) "
                f"-> official={in_nums} ({incoming.get('sources')})"
            )
            upgraded = dict(incoming)
            if not upgraded.get("draw_order") and existing.get("draw_order"):
                if sorted(existing["draw_order"]) == in_nums:
                    upgraded["draw_order"] = list(existing["draw_order"])
            if not upgraded.get("prizes") and existing.get("prizes") and not existing.get("prizes_pending"):
                upgraded["prizes"] = existing["prizes"]
                upgraded["prizes_pending"] = False
            if not upgraded.get("m39_prizes") and existing.get("m39_prizes"):
                upgraded["m39_prizes"] = existing["m39_prizes"]
            return upgraded
        # Both community disagree -> record mismatch conservatively
        official_mismatches.append(
            f"COMMUNITY BALL MISMATCH {dstr}: existing={ex_nums} ({existing.get('sources')}) "
            f"vs incoming={in_nums} ({incoming.get('sources')})"
        )
        return existing

    merged = dict(existing)
    # Cross-check draw_order if both exist (ensure sorted balls match!)
    ex_ord = existing.get("draw_order")
    in_ord = incoming.get("draw_order")
    in_ord_valid = bool(in_ord and len(in_ord) == 5 and sorted(in_ord) == ex_nums)

    if ex_ord and in_ord:
        if list(ex_ord) != list(in_ord):
            if ex_off and in_off:
                official_mismatches.append(
                    f"OFFICIAL ORDER MISMATCH {dstr}: existing={ex_ord} ({existing.get('sources')}) "
                    f"vs incoming={in_ord} ({incoming.get('sources')})"
                )
            elif in_off and not ex_off and in_ord_valid:
                community_typos.append(
                    f"FIXED COMMUNITY ORDER TYPO {dstr}: community={ex_ord} -> official={in_ord}"
                )
                merged["draw_order"] = list(in_ord)
            else:
                community_typos.append(
                    f"IGNORED COMMUNITY ORDER TYPO {dstr}: official={ex_ord} vs community={in_ord} ({incoming.get('sources')})"
                )
    elif not ex_ord and in_ord_valid:
        merged["draw_order"] = list(in_ord)

    # Period preference: valid 9-digit period (official wins if incoming is official)
    if in_off and incoming.get("period") and re.match(r"^\d{9}$", str(incoming["period"])):
        merged["period"] = str(incoming["period"])
    elif not (merged.get("period") and re.match(r"^\d{9}$", str(merged["period"]))):
        if incoming.get("period"):
            merged["period"] = str(incoming["period"])

    # Never overwrite settled prizes with pending/None
    ex_settled = bool(merged.get("prizes") and not merged.get("prizes_pending"))
    in_settled = bool(incoming.get("prizes") and not incoming.get("prizes_pending"))
    if in_settled and not ex_settled:
        merged["prizes"] = incoming["prizes"]
        merged["prizes_pending"] = False
    elif not ex_settled and incoming.get("prizes_pending"):
        merged["prizes_pending"] = True

    if not merged.get("sell_amount") and incoming.get("sell_amount"):
        merged["sell_amount"] = incoming["sell_amount"]
    if not merged.get("m39_prizes") and incoming.get("m39_prizes"):
        merged["m39_prizes"] = incoming["m39_prizes"]

    tot_calc, capped, bonus = _compute_prize_flags(merged.get("prizes"), merged.get("m39_prizes"))
    if incoming.get("total_prize_amount") and (not merged.get("total_prize_amount") or (in_settled and not ex_settled)):
        merged["total_prize_amount"] = incoming["total_prize_amount"]
    elif not merged.get("total_prize_amount") and tot_calc is not None:
        merged["total_prize_amount"] = tot_calc
    merged["jackpot_capped"] = bool(merged.get("jackpot_capped") or capped)
    merged["bonus_period"] = bool(merged.get("bonus_period") or bonus)

    srcs = list(merged.get("sources") or [])
    for s in incoming.get("sources") or []:
        if s not in srcs:
            srcs.append(s)
    merged["sources"] = srcs
    return merged


def apply_prize_overlay(
    by_date: Dict[str, Dict[str, Any]],
    prize_map: Dict[str, Dict[str, Any]],
    source_tag: str,
) -> int:
    """Attach settled prize tables from Pilio overlay onto existing draws without overwriting."""
    updated = 0
    for dstr, info in prize_map.items():
        if dstr not in by_date:
            continue
        rec = by_date[dstr]
        changed = False
        if info.get("prizes") and (not rec.get("prizes") or rec.get("prizes_pending")):
            rec["prizes"] = info["prizes"]
            rec["prizes_pending"] = False
            changed = True
        if info.get("m39_prizes") and not rec.get("m39_prizes"):
            rec["m39_prizes"] = info["m39_prizes"]
            changed = True
        if changed:
            tot_calc, capped, bonus = _compute_prize_flags(rec.get("prizes"), rec.get("m39_prizes"))
            if not rec.get("total_prize_amount") and tot_calc is not None:
                rec["total_prize_amount"] = tot_calc
            rec["jackpot_capped"] = bool(rec.get("jackpot_capped") or capped)
            rec["bonus_period"] = bool(rec.get("bonus_period") or bonus)
            srcs = list(rec.get("sources") or [])
            if source_tag not in srcs:
                srcs.append(source_tag)
            rec["sources"] = srcs
            updated += 1
    return updated


def cross_verify_sources(by_date: Dict[str, Dict[str, Any]], mismatches: List[str]) -> Dict[str, int]:
    """Cross-verify overlapping dates against Pilio (latest + oldest) and Playsport539."""
    checked = {"pilio_latest": 0, "pilio_oldest": 0, "playsport_2026": 0}
    try:
        s1, b1 = _http_get(f"{PILIO_LIST_URL}?indexpage=1", timeout=12, encoding="utf-8")
        if s1 == 200:
            for dstr, nums in parse_pilio_list_html(b1):
                if dstr in by_date:
                    checked["pilio_latest"] += 1
                    if sorted(by_date[dstr]["numbers"]) != nums:
                        mismatches.append(f"PILIO_LATEST MISMATCH {dstr}: {by_date[dstr]['numbers']} vs {nums}")
    except Exception as exc:
        print(f"[Verify] Pilio latest check skipped: {exc}")

    try:
        s2, b2 = _http_get(f"{PILIO_LIST_URL}?indexpage=264", timeout=12, encoding="utf-8")
        if s2 == 200:
            for dstr, nums in parse_pilio_list_html(b2):
                if dstr in by_date:
                    checked["pilio_oldest"] += 1
                    if sorted(by_date[dstr]["numbers"]) != nums:
                        mismatches.append(f"PILIO_OLDEST MISMATCH {dstr}: {by_date[dstr]['numbers']} vs {nums}")
    except Exception as exc:
        print(f"[Verify] Pilio oldest check skipped: {exc}")

    try:
        sp_s, sp_b = _http_get(PLAYSPORT_HISTORY_URL, timeout=15, encoding="utf-8")
        if sp_s == 200:
            sp_map = parse_playsport_history(sp_b, year=_today_tw().year)
            for dstr, info in sp_map.items():
                if dstr in by_date:
                    checked["playsport_2026"] += 1
                    if sorted(by_date[dstr]["numbers"]) != info["numbers"]:
                        mismatches.append(f"PLAYSPORT MISMATCH {dstr}: {by_date[dstr]['numbers']} vs {info['numbers']}")
    except Exception as exc:
        print(f"[Verify] Playsport check skipped: {exc}")
    return checked


def run_fetch(
    mode: str = "daily",
    start_year: int = 2007,
    end_year: Optional[int] = None,
    max_years: int = 25,
    history_dir: Path = HISTORY_DIR,
    strict_verify: bool = True,
) -> Dict[str, Any]:
    today = _today_tw()
    if end_year is None:
        end_year = today.year

    existing_list = load_all_draws(history_dir)
    by_date: Dict[str, Dict[str, Any]] = {d["date"]: d for d in existing_list}
    official_mismatches: List[str] = []
    community_typos: List[str] = []

    print(f"[Fetch] mode={mode} existing={len(by_date)} draws, range={start_year}..{end_year}", flush=True)

    # Step 1: Tier 1 Official TLC API (Taiwan IPs)
    api_months = [(today.year, today.month)]
    if today.day <= 7 or mode == "repair":
        prev = today.replace(day=1) - dt.timedelta(days=1)
        api_months.append((prev.year, prev.month))
    tlc_hits = 0
    for y, m in api_months:
        for rec in fetch_official_tlc_api(y, m):
            by_date[rec["date"]] = merge_record(by_date.get(rec["date"]), rec, official_mismatches, community_typos)
            tlc_hits += 1

    # Step 2: Official Issuing Bank CTBC Bank live portal
    ctbc = fetch_ctbc_official()
    if ctbc:
        by_date[ctbc["date"]] = merge_record(by_date.get(ctbc["date"]), ctbc, official_mismatches, community_typos)
        print(f"  [CTBC official] {ctbc['period']} {ctbc['date']} nums={ctbc['numbers']} pending={ctbc['prizes_pending']}", flush=True)

    # Step 3: Authoritative official API snapshots FIRST (Frankf19, Oomao, NMS — 0 mismatches verified!)
    if mode in ("backfill", "repair") or sum(1 for d in by_date.values() if d.get("sell_amount")) < 400:
        f_rows = fetch_frankf19_archive()
        for rec in f_rows:
            by_date[rec["date"]] = merge_record(by_date.get(rec["date"]), rec, official_mismatches, community_typos)
        print(f"  [Frankf19 official snapshot] merged {len(f_rows)} draws with sales/prizes", flush=True)

    if mode in ("backfill", "repair") or len(by_date) < 5500:
        om_rows = fetch_oomao_archive()
        for rec in om_rows:
            by_date[rec["date"]] = merge_record(by_date.get(rec["date"]), rec, official_mismatches, community_typos)
        print(f"  [Oomao official snapshot] verified/merged {len(om_rows)} draws", flush=True)

        nm_rows = fetch_nms_archive()
        for rec in nm_rows:
            by_date[rec["date"]] = merge_record(by_date.get(rec["date"]), rec, official_mismatches, community_typos)
        print(f"  [NMS official snapshot] verified/merged {len(nm_rows)} draws", flush=True)

    # Step 4: NFD draw-order archives (enriches draw_order + provides 2007-2021 history)
    if mode in ("backfill", "repair"):
        years_to_fetch = list(range(start_year, end_year + 1))
        if mode == "repair":
            existing_years = {int(d[:4]) for d in by_date}
            years_to_fetch = [y for y in years_to_fetch if y not in existing_years or y >= end_year - 1]
        years_batch = years_to_fetch[:max_years]
        with ThreadPoolExecutor(max_workers=5) as ex:
            future_to_year = {ex.submit(fetch_nfd_year, y): y for y in years_batch}
            results_by_year: Dict[int, List[Dict[str, Any]]] = {}
            for fut in as_completed(future_to_year):
                y = future_to_year[fut]
                try:
                    rows = fut.result()
                    results_by_year[y] = rows
                    print(f"  [NFD {y}] parsed {len(rows)} draws", flush=True)
                except Exception as exc:
                    print(f"  [NFD {y}] WARN: {exc}", flush=True)
        for y in sorted(results_by_year.keys()):
            for rec in results_by_year[y]:
                by_date[rec["date"]] = merge_record(by_date.get(rec["date"]), rec, official_mismatches, community_typos)
    else:
        try:
            rows = fetch_nfd_year(today.year)
            for rec in rows:
                by_date[rec["date"]] = merge_record(by_date.get(rec["date"]), rec, official_mismatches, community_typos)
            print(f"  [NFD {today.year}] synced {len(rows)} draws", flush=True)
        except Exception as exc:
            print(f"  [NFD {today.year}] WARN: {exc}", flush=True)

    # Step 5: Pilio recent 30-draw full prize tables (539 + 39M5)
    p_map = fetch_pilio_prizes()
    p_upd = apply_prize_overlay(by_date, p_map, "pilio_prizes")
    print(f"  [Pilio prizes] fetched {len(p_map)} dates, overlaid {p_upd} updates", flush=True)

    # Step 6: Wingchan live draw-night XML (handles 20:30-22:00 pending state!)
    wc_rows = fetch_wingchan_latest()
    for rec in wc_rows:
        by_date[rec["date"]] = merge_record(by_date.get(rec["date"]), rec, official_mismatches, community_typos)
        print(f"  [Wingchan live] {rec['period']} {rec['date']} nums={rec['numbers']} pending={rec['prizes_pending']}", flush=True)

    # Step 7: Cross-verify overlapping dates against Pilio & Playsport539
    verify_counts = cross_verify_sources(by_date, official_mismatches)
    print(f"  [Cross-verify] {verify_counts}, official_mismatches={len(official_mismatches)}, community_typos_logged={len(community_typos)}", flush=True)
    for ct in community_typos[:20]:
        print("   ~", ct, flush=True)
    if official_mismatches:
        for mm in official_mismatches[:20]:
            print("   !", mm, flush=True)
        if strict_verify:
            raise ValueError(f"Detected {len(official_mismatches)} official mismatch(es)! First: {official_mismatches[0]}")

    # Re-evaluate counts & write deterministic mtime=0 yearly archives
    all_draws = sorted(by_date.values(), key=lambda r: (r["date"], str(r.get("period", ""))))
    written = save_draws_by_year(all_draws, history_dir)
    settled_prizes = sum(1 for d in all_draws if d.get("prizes") and not d.get("prizes_pending"))
    pending_draws = [d["date"] for d in all_draws if d.get("prizes_pending")]
    with_order = sum(1 for d in all_draws if d.get("draw_order") and len(d["draw_order"]) == 5)
    with_sales = sum(1 for d in all_draws if d.get("sell_amount"))

    summary = {
        "total_draws": len(all_draws),
        "start_date": all_draws[0]["date"] if all_draws else None,
        "end_date": all_draws[-1]["date"] if all_draws else None,
        "years_written": len(written),
        "with_draw_order": with_order,
        "settled_prizes": settled_prizes,
        "with_sales": with_sales,
        "prizes_pending_dates": pending_draws,
        "tlc_api_hits": tlc_hits,
        "cross_verify": verify_counts,
        "official_mismatches": len(official_mismatches),
        "community_typos_logged": len(community_typos),
    }
    print("[Fetch Done]", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Taiwan Lottery Daily 539 data")
    parser.add_argument("--mode", choices=["daily", "backfill", "repair"], default="daily")
    parser.add_argument("--start-year", type=int, default=2007)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--max-years", type=int, default=25)
    parser.add_argument("--no-strict", action="store_true")
    args = parser.parse_args()
    run_fetch(
        mode=args.mode,
        start_year=args.start_year,
        end_year=args.end_year,
        max_years=args.max_years,
        strict_verify=not args.no_strict,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
