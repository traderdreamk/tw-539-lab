/* 今彩 539 量化研究與每日 5 組戰情室 — 前端主程式 (v2.2) */
(function () {
  "use strict";

  const APP_VERSION = "2.2";
  const VALID_TABS = new Set(["overview", "folk", "universe", "arena", "kball", "crowding", "sandbox"]);
  const TAB_ORDER = ["overview", "folk", "universe", "arena", "kball", "crowding", "sandbox"];
  const TICKET_COST = 50;
  const M39_COST = 25;
  const BASE_PRIZES = { 5: 8000000, 4: 20000, 3: 300, 2: 50, 1: 0, 0: 0 };
  const M39_PRIZES = { 4: 212500, 3: 11250, 2: 1125 };
  const COMB_METRICS = [
    ["sum", "和值"],
    ["span", "跨度"],
    ["ac", "AC 複雜度"],
    ["odd_even", "奇偶比"],
    ["big_small", "大小比"],
    ["prime", "質合比"],
    ["consec", "連號對數"],
    ["distinct_tails", "異尾數"],
    ["empty_zones", "斷區數"],
    ["repeat", "連莊數"],
  ];

  const state = {
    summary: null,
    summarySource: "demo",
    compactDraws: null,
    compactSource: "none",
    activeTab: "overview",
    btRange: "1y",        // 1y | full
    eqTax: "pre",         // pre | post
    combMetric: "sum",
    universeWindow: "all",
    universeSort: { col: "ball", dir: 1 },
    yearlyModel: "M7_Adaptive_Meta_Ensemble",
    kbGame: "k1",         // k1 | k2 | k3 | k4
    kbTier: "k1_top1",
    kbWin: "full",        // full | 1y
    kbSimGame: 1,         // 1 | 2 | 3 | 4
    kbSimM: 5,
    kbSimStake: 25,
    kbSimMult: 7.8,
    kbSimDraws: 100,
    kbRankMode: "m7",     // m7 | cooc
    sbMust: new Set(),
    sbKill: new Set(),
    charts: {},
    toastTimer: null,
    renderedTabs: new Set(),
  };

  /* ---------------- Security & Storage Utilities ---------------- */
  function escHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeHttpUrl(raw) {
    try {
      const base = (typeof window !== "undefined" && window.location && window.location.href) ? window.location.href : "https://example.com";
      const u = new URL(String(raw || ""), base);
      return u.protocol === "http:" || u.protocol === "https:" ? u.href : "#";
    } catch (_e) {
      return "#";
    }
  }

  function safeGetStorage(key) {
    if (!String(key || "").startsWith("tw_539_")) return null;
    try {
      return typeof localStorage !== "undefined" ? localStorage.getItem(key) : null;
    } catch (_e) {
      return null;
    }
  }

  function safeSetStorage(key, val) {
    if (!String(key || "").startsWith("tw_539_")) return false;
    try {
      if (typeof localStorage === "undefined") return false;
      localStorage.setItem(key, String(val));
      return true;
    } catch (_e) {
      return false;
    }
  }

  function parseUrlTab(searchStr) {
    try {
      const params = new URLSearchParams(searchStr || "");
      const t = String(params.get("tab") || "").toLowerCase();
      return VALID_TABS.has(t) ? t : "overview";
    } catch (_e) {
      return "overview";
    }
  }

  /* ---------------- Math & Domain Helpers ---------------- */
  function pad2(n) {
    return String(Math.trunc(Number(n) || 0)).padStart(2, "0");
  }

  function fmtInt(n) {
    const v = Number(n);
    return Number.isFinite(v) ? Math.round(v).toLocaleString("zh-TW") : "--";
  }

  function fmtPct(n, digits = 2) {
    const v = Number(n);
    return Number.isFinite(v) ? `${v.toFixed(digits)}%` : "--";
  }

  function fmtTwd(n) {
    const v = Number(n);
    if (!Number.isFinite(v)) return "--";
    const r = Math.round(v);
    const sign = r > 0 ? "+" : r < 0 ? "-" : "";
    return `${sign}NT$${Math.abs(r).toLocaleString("zh-TW")}`;
  }

  function calcAfterTax(gross) {
    const val = Math.round(Number(gross) || 0);
    if (val <= 0) return 0;
    return val > 5000 ? Math.round(val * 0.796) : val;
  }

  function combJs(n, k) {
    if (k < 0 || k > n) return 0;
    if (k === 0 || k === n) return 1;
    const kk = Math.min(k, n - k);
    let res = 1;
    for (let i = 1; i <= kk; i++) {
      res = (res * (n - kk + i)) / i;
    }
    return Math.round(res);
  }

  function fmtProbPct(val, k = 2) {
    const v = Number(val);
    if (!Number.isFinite(v)) return "--";
    const digits = k === 4 ? 4 : k === 3 ? 3 : 2;
    return `${v.toFixed(digits)}%`;
  }

  const TOTAL_539_COMBOS = 575757;
  const KBALL_OFFICIAL_NET_MULT = { 1: 7.8, 2: 45.0, 3: 358.2, 4: 6766.0 };

  function wheelSingleDrawPmfJs(k, m) {
    const pmf = new Map();
    if (k < 1 || k > 4 || m < k || m > 39) {
      pmf.set(0, 1);
      return pmf;
    }
    const hMax = Math.min(5, m);
    for (let h = 0; h <= hMax; h++) {
      const rem = 5 - h;
      if (rem > 39 - m) continue;
      const pH = (combJs(m, h) * combJs(39 - m, rem)) / TOTAL_539_COMBOS;
      if (pH <= 0) continue;
      const w = h >= k ? combJs(h, k) : 0;
      pmf.set(w, (pmf.get(w) || 0) + pH);
    }
    return pmf;
  }

  function calcKballWheelMetricsJs(k, m, stake, netMult) {
    const kk = Math.max(1, Math.min(4, Math.trunc(Number(k) || 1)));
    const mm = Math.max(kk, Math.min(20, Math.trunc(Number(m) || kk)));
    const st = Math.max(1, Number(stake) || 25);
    const mult = Math.max(0, Number(netMult) || 0);
    const singleProb = combJs(5, kk) / combJs(39, kk);
    const breakevenMult = 1 / singleProb;
    const bets = combJs(mm, kk);
    const costPerDraw = bets * st;
    const pmf = wheelSingleDrawPmfJs(kk, mm);
    const pZero = pmf.get(0) || 0;
    const anyHitProb = Math.max(0, Math.min(1, 1 - pZero));
    let expHits = 0;
    for (const [w, p] of pmf.entries()) expHits += w * p;
    const evRatio = singleProb * mult - 1;
    const evPct = evRatio * 100;
    const lossPer100 = -evPct;
    const neededLift = mult > 0 ? breakevenMult / mult : Infinity;
    return {
      k: kk,
      m: mm,
      bets,
      stake: st,
      costPerDraw,
      singleProb,
      singleProbPct: singleProb * 100,
      anyHitProb,
      anyHitPct: anyHitProb * 100,
      expHits,
      breakevenMult,
      netMult: mult,
      evPct,
      lossPer100,
      neededLiftToBreakEven: neededLift,
      isNegativeEv: mult < breakevenMult - 1e-9,
    };
  }

  function calcMultiDrawDistJs(k, m, stake, netMult, nDraws = 100) {
    const kk = Math.max(1, Math.min(4, Math.trunc(Number(k) || 1)));
    const mm = Math.max(kk, Math.min(20, Math.trunc(Number(m) || kk)));
    const st = Math.max(1, Number(stake) || 25);
    const mult = Math.max(0, Number(netMult) || 0);
    const T = Math.max(1, Math.min(300, Math.trunc(Number(nDraws) || 100)));
    const bets = combJs(mm, kk);
    const singleCost = bets * st;
    const totalCost = singleCost * T;
    const pmf = wheelSingleDrawPmfJs(kk, mm);
    const entries = [...pmf.entries()];

    // Sparse discrete convolution over total winning bets S (prune ultra-tiny tail < 1e-13 for speed)
    let dist = new Map([[0, 1.0]]);
    const checkpoints = new Set();
    const step = Math.max(1, Math.floor(T / 12));
    for (let t = step; t < T; t += step) checkpoints.add(t);
    checkpoints.add(T);

    const summarize = (dMap, tCur) => {
      const tc = singleCost * tCur;
      const pairs = [...dMap.entries()].sort((a, b) => a[0] - b[0]);
      let cdf = 0;
      let q05 = 0, q50 = 0, q95 = 0;
      let got05 = false, got50 = false, got95 = false;
      let expS = 0;
      let probPos = 0;
      const winThreshold = tc / Math.max(1e-9, st * mult); // net > 0 iff s * st * mult > tc
      for (const [s, p] of pairs) {
        expS += s * p;
        if (mult > 0 && s * st * mult > tc + 1e-9) probPos += p;
        cdf += p;
        if (!got05 && cdf >= 0.05) { q05 = s; got05 = true; }
        if (!got50 && cdf >= 0.50) { q50 = s; got50 = true; }
        if (!got95 && cdf >= 0.95) { q95 = s; got95 = true; }
      }
      if (!got95 && pairs.length) q95 = pairs[pairs.length - 1][0];
      const expNet = expS * st * mult - tc;
      const q05Net = q05 * st * mult - tc;
      const q50Net = q50 * st * mult - tc;
      const q95Net = q95 * st * mult - tc;
      return {
        t: tCur,
        totalCost: tc,
        expNet,
        expRoiPct: (expNet / tc) * 100,
        q05Net,
        q50Net,
        q95Net,
        q05RoiPct: (q05Net / tc) * 100,
        q50RoiPct: (q50Net / tc) * 100,
        q95RoiPct: (q95Net / tc) * 100,
        probPositivePct: probPos * 100,
      };
    };

    const series = [];
    let finalSummary = null;
    for (let t = 1; t <= T; t++) {
      const next = new Map();
      for (const [s, p] of dist.entries()) {
        for (const [w, pw] of entries) {
          const np = p * pw;
          if (np < 1e-13) continue;
          const ns = s + w;
          next.set(ns, (next.get(ns) || 0) + np);
        }
      }
      // Cap extreme sparse support (e.g. large m on k=4) safely around center/mass if ever > 900 states
      if (next.size > 900) {
        const sorted = [...next.entries()].sort((a, b) => b[1] - a[1]).slice(0, 900);
        const tot = sorted.reduce((acc, x) => acc + x[1], 0);
        dist = new Map(sorted.map(([s, p]) => [s, p / tot]));
      } else {
        let tot = 0;
        for (const p of next.values()) tot += p;
        if (tot > 0 && Math.abs(tot - 1) > 1e-7) {
          for (const [s, p] of next.entries()) next.set(s, p / tot);
        }
        dist = next;
      }
      if (checkpoints.has(t)) {
        const snap = summarize(dist, t);
        series.push(snap);
        if (t === T) finalSummary = snap;
      }
    }
    return Object.assign({}, finalSummary, { nDraws: T, bets, totalCost, series });
  }

  function zoneClass(ball) {
    const b = Number(ball);
    if (b <= 10) return "ball-z0";
    if (b <= 20) return "ball-z1";
    if (b <= 30) return "ball-z2";
    return "ball-z3";
  }

  function ballPillHtml(ball, sm = false, orderStyle = false) {
    const cls = orderStyle ? "ball-order" : zoneClass(ball);
    return `<span class="ball-pill ${sm ? "ball-sm" : ""} ${cls}">${pad2(ball)}</span>`;
  }

  function parseBallsInput(raw, minLen = 2, maxLen = 5) {
    const tokens = String(raw || "")
      .trim()
      .split(/[\s,、;|/]+/)
      .filter(Boolean);
    if (tokens.length < minLen || tokens.length > maxLen) {
      return { ok: false, error: `請輸入 ${minLen}～${maxLen} 個以空白或逗號分隔的號碼（1–39）。` };
    }
    const nums = [];
    const seen = new Set();
    for (const tk of tokens) {
      if (!/^\d{1,2}$/.test(tk)) {
        return { ok: false, error: `無效格式：「${tk}」，僅接受 1–39 整數。` };
      }
      const v = Number(tk);
      if (v < 1 || v > 39) {
        return { ok: false, error: `號碼 ${v} 超出 1–39 範圍。` };
      }
      if (seen.has(v)) {
        return { ok: false, error: `號碼 ${pad2(v)} 重複了，請輸入不重複號碼。` };
      }
      seen.add(v);
      nums.push(v);
    }
    nums.sort((a, b) => a - b);
    return { ok: true, numbers: nums };
  }

  function computeAcValue(nums) {
    const s = [...nums].sort((a, b) => a - b);
    const diffs = new Set();
    for (let i = 0; i < s.length; i++) {
      for (let j = i + 1; j < s.length; j++) {
        diffs.add(s[j] - s[i]);
      }
    }
    return diffs.size - (s.length - 1);
  }

  function computeTicketFeaturesJs(nums) {
    const s = [...nums].sort((a, b) => a - b);
    let sum = 0;
    let odd = 0;
    let consec = 0;
    let bday = 0;
    let high32 = 0;
    let lucky78 = 0;
    const tailSet = new Set();
    for (let i = 0; i < s.length; i++) {
      const v = s[i];
      sum += v;
      if (v % 2 === 1) odd++;
      if (i > 0 && v - s[i - 1] === 1) consec++;
      if (v <= 31) bday++;
      if (v >= 32) high32++;
      const t = v % 10;
      tailSet.add(t);
      if (t === 7 || t === 8) lucky78++;
    }
    const ac = computeAcValue(s);
    return {
      numbers: s,
      sum,
      span: s[s.length - 1] - s[0],
      odd_count: odd,
      even_count: s.length - odd,
      consec_pairs: consec,
      distinct_tails: tailSet.size,
      ac_value: ac,
      birthday_count: bday,
      birthday_ratio: bday / s.length,
      high_32_39_count: high32,
      lucky_tail_78_count: lucky78,
    };
  }

  function calcAntiCrowdScoreJs(nums, model, prevNums = null) {
    if (!model || !Array.isArray(model.coefs_raw)) return 50.0;
    const f = computeTicketFeaturesJs(nums);
    let rep = 0;
    if (Array.isArray(prevNums)) {
      const ps = new Set(prevNums);
      rep = nums.filter((x) => ps.has(x)).length;
    }
    const feats = [
      f.birthday_ratio,
      f.high_32_39_count,
      f.consec_pairs,
      f.ac_value <= 3 ? 1.0 : 0.0,
      f.lucky_tail_78_count,
      rep,
      1.0, // neutral drag heat for live manual check
      Math.abs(f.sum - 100.0) / 20.0,
    ];
    let predLog = Number(model.intercept_raw || 0);
    for (let i = 0; i < feats.length; i++) {
      predLog += feats[i] * Number(model.coefs_raw[i] || 0);
    }
    const lo = Number(model.log_q05 ?? -0.25);
    const hi = Number(model.log_q95 ?? 0.35);
    const span = Math.max(0.05, hi - lo);
    const score = (1.0 - (predLog - lo) / span) * 100.0;
    return Math.round(Math.min(99.0, Math.max(1.0, score)) * 10) / 10;
  }

  // Exact fast combinatorial filter over C(39,5)=575,757 (zero object allocations in hot loop)
  function evaluateFilterSpace(opts) {
    const must = [...(opts.must || [])].sort((a, b) => a - b);
    const killSet = new Set(opts.kill || []);
    const sumMin = Number(opts.sumMin ?? 15);
    const sumMax = Number(opts.sumMax ?? 185);
    const oddAllowed = new Uint8Array(6);
    if (opts.oddAllowed === "all") {
      oddAllowed.fill(1);
    } else {
      String(opts.oddAllowed || "2,3").split(",").forEach((s) => {
        const v = Number(s);
        if (v >= 0 && v <= 5) oddAllowed[v] = 1;
      });
    }
    const acMin = Number(opts.acMin ?? 0);
    const tailMin = Number(opts.tailMin ?? 2);

    const pool = [];
    for (let b = 1; b <= 39; b++) {
      if (!killSet.has(b) && !must.includes(b)) pool.push(b);
    }
    const need = 5 - must.length;
    if (need < 0 || need > pool.length) {
      return { totalMatching: 0, samplePool: [], validCombosForWheel: [] };
    }

    const tailLut = new Int32Array(40);
    for (let b = 1; b <= 39; b++) tailLut[b] = 1 << (b % 10);

    function pop10(mask) {
      let c = 0;
      while (mask) {
        mask &= mask - 1;
        c++;
      }
      return c;
    }

    function fastAc5(a, b, c, d, e) {
      let loMask = 0;
      let hiMask = 0;
      const diffs = [b - a, c - a, d - a, e - a, c - b, d - b, e - b, d - c, e - c, e - d];
      for (let k = 0; k < 10; k++) {
        const df = diffs[k];
        if (df < 30) loMask |= 1 << df;
        else hiMask |= 1 << (df - 30);
      }
      return pop10(loMask) + pop10(hiMask) - 4;
    }

    function pass(a, b, c, d, e) {
      const s = a + b + c + d + e;
      if (s < sumMin || s > sumMax) return false;
      const o = (a & 1) + (b & 1) + (c & 1) + (d & 1) + (e & 1);
      if (!oddAllowed[o]) return false;
      if (tailMin > 2) {
        const tm = tailLut[a] | tailLut[b] | tailLut[c] | tailLut[d] | tailLut[e];
        if (pop10(tm) < tailMin) return false;
      }
      if (acMin > 0 && fastAc5(a, b, c, d, e) < acMin) return false;
      return true;
    }

    let count = 0;
    const reservoir = [];
    const MAX_CAP = opts.collectCap || 2000;
    const pLen = pool.length;

    const picked = new Int32Array(5);
    function checkTuple() {
      let a = picked[0], b = picked[1], c = picked[2], d = picked[3], e = picked[4];
      // insertion sort 5 ints
      let t;
      if (a > b) { t = a; a = b; b = t; }
      if (c > d) { t = c; c = d; d = t; }
      if (a > c) { t = a; a = c; c = t; }
      if (b > d) { t = b; b = d; d = t; }
      if (b > c) { t = b; b = c; c = t; }
      if (d > e) {
        t = d; d = e; e = t;
        if (c > d) {
          t = c; c = d; d = t;
          if (b > c) {
            t = b; b = c; c = t;
            if (a > b) { t = a; a = b; b = t; }
          }
        }
      }
      if (pass(a, b, c, d, e)) {
        count++;
        if (reservoir.length < MAX_CAP) {
          reservoir.push([a, b, c, d, e]);
        } else if (count % 29 === 0) {
          // deterministic spreading sample
          reservoir[(count * 7) % MAX_CAP] = [a, b, c, d, e];
        }
      }
    }

    for (let i = 0; i < must.length; i++) picked[i] = must[i];
    if (need === 0) {
      checkTuple();
    } else if (need === 1) {
      for (let i0 = 0; i0 < pLen; i0++) { picked[4] = pool[i0]; checkTuple(); }
    } else if (need === 2) {
      for (let i0 = 0; i0 < pLen - 1; i0++) {
        picked[3] = pool[i0];
        for (let i1 = i0 + 1; i1 < pLen; i1++) { picked[4] = pool[i1]; checkTuple(); }
      }
    } else if (need === 3) {
      for (let i0 = 0; i0 < pLen - 2; i0++) {
        picked[2] = pool[i0];
        for (let i1 = i0 + 1; i1 < pLen - 1; i1++) {
          picked[3] = pool[i1];
          for (let i2 = i1 + 1; i2 < pLen; i2++) { picked[4] = pool[i2]; checkTuple(); }
        }
      }
    } else if (need === 4) {
      for (let i0 = 0; i0 < pLen - 3; i0++) {
        picked[1] = pool[i0];
        for (let i1 = i0 + 1; i1 < pLen - 2; i1++) {
          picked[2] = pool[i1];
          for (let i2 = i1 + 1; i2 < pLen - 1; i2++) {
            picked[3] = pool[i2];
            for (let i3 = i2 + 1; i3 < pLen; i3++) { picked[4] = pool[i3]; checkTuple(); }
          }
        }
      }
    } else {
      for (let i0 = 0; i0 < pLen - 4; i0++) {
        picked[0] = pool[i0];
        for (let i1 = i0 + 1; i1 < pLen - 3; i1++) {
          picked[1] = pool[i1];
          for (let i2 = i1 + 1; i2 < pLen - 2; i2++) {
            picked[2] = pool[i2];
            for (let i3 = i2 + 1; i3 < pLen - 1; i3++) {
              picked[3] = pool[i3];
              for (let i4 = i3 + 1; i4 < pLen; i4++) { picked[4] = pool[i4]; checkTuple(); }
            }
          }
        }
      }
    }

    return {
      totalMatching: count,
      pctOfAll: (count / 575757) * 100.0,
      validCombosForWheel: reservoir,
    };
  }

  // Greedy covering-design selector producing k well-spaced complementary tickets
  function generateWheelTickets(candidates, k, model, prevNums) {
    if (!candidates || candidates.length === 0) return [];
    const target = Math.min(k, candidates.length);
    const chosen = [];
    const covBalls = new Set();
    const covPairs = new Set();
    const chosenKeys = new Set();

    // Score pool up to 600 evenly spaced for snappy UX
    const step = Math.max(1, Math.floor(candidates.length / 600));
    const pool = [];
    for (let i = 0; i < candidates.length; i += step) pool.push(candidates[i]);

    for (let t = 0; t < target; t++) {
      let best = null;
      let bestScore = -1e9;
      for (let idx = 0; idx < pool.length; idx++) {
        const c = pool[idx];
        const key = c.join("-");
        if (chosenKeys.has(key)) continue;
        let newBalls = 0;
        let newPairs = 0;
        let maxOv = 0;
        for (let i = 0; i < 5; i++) {
          if (!covBalls.has(c[i])) newBalls++;
          for (let j = i + 1; j < 5; j++) {
            if (!covPairs.has(c[i] * 64 + c[j])) newPairs++;
          }
        }
        for (const ch of chosen) {
          let ov = 0;
          for (const x of c) if (ch.includes(x)) ov++;
          if (ov > maxOv) maxOv = ov;
        }
        const acSc = calcAntiCrowdScoreJs(c, model, prevNums);
        const sc = newBalls * 18 + newPairs * 8 - maxOv * 24 + acSc * 0.08;
        if (sc > bestScore) {
          bestScore = sc;
          best = c;
        }
      }
      if (!best) break;
      chosen.push(best);
      chosenKeys.add(best.join("-"));
      for (let i = 0; i < 5; i++) {
        covBalls.add(best[i]);
        for (let j = i + 1; j < 5; j++) covPairs.add(best[i] * 64 + best[j]);
      }
    }
    return chosen;
  }

  function backtestNumbersAgainstCompact(nums, compactRows) {
    const k = nums.length;
    const isM39 = k < 5;
    const targetSet = new Set(nums);
    const totalDraws = compactRows.length;
    const costPerDraw = isM39 ? M39_COST : TICKET_COST;
    const totalCost = totalDraws * costPerDraw;

    const counts = isM39 ? { [k]: 0 } : { 2: 0, 3: 0, 4: 0, 5: 0 };
    let grossWin = 0;
    let afterTaxWin = 0;
    const highlights = [];

    for (let i = 0; i < totalDraws; i++) {
      const row = compactRows[i];
      // row: [period, date, n1, n2, n3, n4, n5, o1, o2, o3, o4, o5]
      let hits = 0;
      for (let j = 2; j <= 6; j++) {
        if (targetSet.has(row[j])) hits++;
      }
      if (isM39) {
        if (hits === k) {
          counts[k]++;
          const pr = M39_PRIZES[k] || 0;
          grossWin += pr;
          afterTaxWin += calcAfterTax(pr);
          highlights.push({ date: row[1], period: row[0], draw: row.slice(2, 7), hits, prize: pr });
        }
      } else if (hits >= 2) {
        counts[hits]++;
        const pr = BASE_PRIZES[hits] || 0;
        grossWin += pr;
        afterTaxWin += calcAfterTax(pr);
        if (hits >= 3) {
          highlights.push({ date: row[1], period: row[0], draw: row.slice(2, 7), hits, prize: pr });
        }
      }
    }
    highlights.sort((a, b) => b.hits - a.hits || (b.date > a.date ? 1 : -1));
    return {
      isM39,
      k,
      numbers: nums,
      totalDraws,
      costPerDraw,
      totalCost,
      counts,
      grossWin,
      afterTaxWin,
      pretaxNet: grossWin - totalCost,
      aftertaxNet: afterTaxWin - totalCost,
      pretaxRoiPct: totalCost > 0 ? ((grossWin - totalCost) / totalCost) * 100 : 0,
      aftertaxRoiPct: totalCost > 0 ? ((afterTaxWin - totalCost) / totalCost) * 100 : 0,
      highlights: highlights.slice(0, 15),
    };
  }

  /* ---------------- UI Helpers ---------------- */
  function showToast(msg) {
    const host = document.getElementById("toastRegion");
    if (!host) return;
    host.innerHTML = `<div class="px-4 py-2 rounded-xl bg-slate-900 dark:bg-sky-600 text-white text-xs font-bold shadow-lg">${escHtml(msg)}</div>`;
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      host.innerHTML = "";
    }, 2400);
  }

  function isDark() {
    return typeof document !== "undefined" && document.documentElement.classList.contains("dark");
  }

  function chartColors() {
    const dark = isDark();
    return {
      text: dark ? "#cbd5e1" : "#334155",
      grid: dark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)",
      sky: dark ? "#38bdf8" : "#0284c7",
      rose: dark ? "#fb7185" : "#e11d48",
      amber: dark ? "#fbbf24" : "#d97706",
      emerald: dark ? "#34d399" : "#059669",
      indigo: dark ? "#818cf8" : "#4f46e5",
      slate: dark ? "#94a3b8" : "#64748b",
    };
  }

  function destroyChart(id) {
    if (state.charts[id]) {
      try { state.charts[id].destroy(); } catch (_e) {}
      delete state.charts[id];
    }
  }

  function makeChart(canvasId, cfg) {
    if (typeof Chart === "undefined") return null;
    const el = document.getElementById(canvasId);
    if (!el || typeof el.getContext !== "function") return null;
    destroyChart(canvasId);
    const opts = Object.assign({}, cfg.options || {}, { animation: false });
    const finalCfg = Object.assign({}, cfg, { options: opts });
    const ch = new Chart(el.getContext("2d"), finalCfg);
    state.charts[canvasId] = ch;
    return ch;
  }

  function copyTextSafe(txt, msg = "已複製到剪貼簿") {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(txt).then(() => showToast(msg)).catch(() => showToast(`複製失敗，請手動選取：${txt}`));
    } else {
      showToast(msg);
    }
  }

  function applyTheme(mode) {
    const m = mode === "light" ? "light" : "dark";
    if (m === "light") document.documentElement.classList.remove("dark");
    else document.documentElement.classList.add("dark");
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) meta.setAttribute("content", m === "light" ? "light dark" : "dark light");
    safeSetStorage("tw_539_theme", m);
    // Re-render charts on visible tab so axis/grid contrast updates
    if (state.summary) {
      state.renderedTabs.clear();
      renderActiveTab();
    }
  }

  /* ---------------- Data Loading ---------------- */
  async function loadSummaryData() {
    try {
      const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
      const timer = ctrl ? setTimeout(() => ctrl.abort(), 5000) : null;
      const resp = await fetch("data/summary_539.json", { cache: "no-store", signal: ctrl?.signal });
      if (timer) clearTimeout(timer);
      if (resp && resp.ok) {
        const data = await resp.json();
        if (data && data.daily5 && data.randomness) {
          return { data, source: "live" };
        }
      }
    } catch (_e) {}
    if (typeof window !== "undefined" && window.__TW_539_DEMO__?.summary) {
      return { data: window.__TW_539_DEMO__.summary, source: "demo" };
    }
    return { data: null, source: "empty" };
  }

  async function ensureCompactDraws() {
    if (state.compactDraws) return state.compactDraws;
    try {
      const resp = await fetch("data/draws_compact.json", { cache: "no-store" });
      if (resp && resp.ok) {
        const obj = await resp.json();
        if (Array.isArray(obj?.draws) && obj.draws.length > 0) {
          state.compactDraws = obj.draws;
          state.compactSource = "live_full";
          return state.compactDraws;
        }
      }
    } catch (_e) {}
    if (typeof window !== "undefined" && Array.isArray(window.__TW_539_DEMO__?.compact_recent?.draws)) {
      state.compactDraws = window.__TW_539_DEMO__.compact_recent.draws;
      state.compactSource = "demo_recent";
      return state.compactDraws;
    }
    return [];
  }

  /* ---------------- Tab Rendering ---------------- */
  function renderHeader() {
    const s = state.summary;
    const vBadge = document.getElementById("appVersionBadge");
    if (vBadge) vBadge.textContent = `v${escHtml(s.version || APP_VERSION)}`;
    const meta = document.getElementById("headerMetaText");
    if (meta) {
      meta.textContent = `${s.meta.start_date} ～ ${s.meta.end_date}｜共 ${fmtInt(s.meta.total_draws)} 期真實開獎（落球 ${fmtInt(s.meta.with_draw_order)} 期・已結算獎金 ${fmtInt(s.meta.settled_prizes)} 期）`;
    }
    const footer = document.getElementById("footerInfo");
    if (footer) {
      footer.textContent = `今彩 539 量化研究與每日 5 組戰情室 v${escHtml(s.version || APP_VERSION)}｜資料更新：${escHtml(String(s.generated_at || "").slice(0, 16).replace("T", " "))}（台北）`;
    }
    const banner = document.getElementById("dataSourceBanner");
    if (banner) {
      if (state.summarySource === "demo") {
        banner.classList.remove("hidden");
        banner.textContent = "目前以離線備援資料包（demo_bundle.js）顯示；連線部署後自動讀取最新 data/summary_539.json。";
      } else if ((s.meta.prizes_pending_dates || []).length > 0) {
        banner.classList.remove("hidden");
        banner.textContent = `延遲提示：期別日期 ${s.meta.prizes_pending_dates.join("、")} 獎號已開出，獎金分配表尚未結算（prizes_pending），排程將自動自癒重抓，絕不誤判為無人中獎。`;
      } else {
        banner.classList.add("hidden");
      }
    }
  }

  function renderOverview() {
    const s = state.summary;
    const lat = s.latest_draw;

    // KPI 1: Latest Draw
    document.getElementById("kpiLatestMeta").textContent = `第 ${lat.period} 期｜${lat.date}（週${lat.weekday_zh}）`;
    const latBadge = document.getElementById("kpiLatestBadge");
    if (lat.prizes_pending) {
      latBadge.textContent = "獎金待公告";
      latBadge.className = "px-1.5 py-0.5 rounded text-[10px] font-bold badge-warn";
    } else if (lat.jackpot_capped) {
      latBadge.textContent = "觸發2400萬均分";
      latBadge.className = "px-1.5 py-0.5 rounded text-[10px] font-bold badge-bad";
    } else {
      latBadge.textContent = `頭獎 ${lat.prizes?.first?.winners ?? "--"} 注`;
      latBadge.className = "px-1.5 py-0.5 rounded text-[10px] font-bold badge-info";
    }
    document.getElementById("kpiLatestBalls").innerHTML = lat.numbers.map((b) => ballPillHtml(b, false)).join("");
    document.getElementById("kpiLatestOrder").textContent = lat.draw_order
      ? `落球序：${lat.draw_order.map(pad2).join(" → ")}`
      : "落球序：--";

    // KPI 2: Randomness
    const rn = s.randomness;
    const rBadge = document.getElementById("kpiRandBadge");
    rBadge.textContent = rn.verdict === "PASS_RANDOM" ? "綠燈隨機" : rn.verdict === "WATCH" ? "黃燈觀察" : "紅燈異常";
    rBadge.className = `px-1.5 py-0.5 rounded text-[10px] font-bold ${rn.verdict === "PASS_RANDOM" ? "badge-ok" : rn.verdict === "WATCH" ? "badge-warn" : "badge-bad"}`;
    document.getElementById("kpiRandMain").textContent = `χ² p = ${Number(rn.full_p_value).toFixed(4)}`;
    document.getElementById("kpiRandSub").textContent = `FDR 存活 ${rn.fdr.fdr_survivors_count} / ${rn.fdr.total_tests}（未校正假陽性 ${rn.fdr.raw_p_lt_005}，預期 ${rn.fdr.expected_fp_under_null}）`;

    // KPI 3: Arena Top-1
    const topM = s.models.leaderboard[0];
    const m0 = s.models.leaderboard.find((x) => x.model === "M0_Uniform_Baseline");
    document.getElementById("kpiArenaBadge").textContent = topM.top5_p_value < 0.05 ? "邊緣領先" : "無顯著Alpha";
    document.getElementById("kpiArenaBadge").className = `px-1.5 py-0.5 rounded text-[10px] font-bold ${topM.top5_p_value < 0.05 ? "badge-warn" : "badge-info"}`;
    document.getElementById("kpiArenaMain").textContent = topM.short;
    document.getElementById("kpiArenaSub").textContent = `LogLoss ${topM.log_loss.toFixed(5)} vs 基準 ${m0 ? m0.log_loss.toFixed(5) : "0.3830"}｜Top-5 命中 ${topM.top5_avg.toFixed(3)} 顆`;

    // KPI 4: Crowding
    const cr = s.crowding;
    if (cr.sufficient_sample) {
      const ov = cr.oos_validation;
      document.getElementById("kpiCrowdBadge").textContent = ov.oos_spearman_p < 0.001 ? "p<0.001顯著" : ov.oos_spearman_p < 0.05 ? "顯著" : "觀察中";
      document.getElementById("kpiCrowdBadge").className = `px-1.5 py-0.5 rounded text-[10px] font-bold ${ov.oos_spearman_p < 0.05 ? "badge-ok" : "badge-warn"}`;
      document.getElementById("kpiCrowdMain").textContent = `ρ = ${ov.oos_spearman.toFixed(3)}`;
      document.getElementById("kpiCrowdSub").textContent = `OOS R² = ${ov.oos_r2.toFixed(3)}（${cr.n_sales_draws || cr.n_settled_draws} 期派彩實證｜均分率 ${cr.jackpot_cap.capped_pct}%）`;
    } else {
      document.getElementById("kpiCrowdBadge").textContent = "先驗模式";
      document.getElementById("kpiCrowdMain").textContent = "樣本累積中";
      document.getElementById("kpiCrowdSub").textContent = cr.verdict_zh || "";
    }

    // Daily 5 War Cards
    const d5 = s.daily5;
    document.getElementById("nextDrawBadge").textContent = `第 ${d5.next_draw.period} 期｜${d5.next_draw.date}（週${d5.next_draw.weekday_zh}）`;
    document.getElementById("nextDrawSub").textContent = `依據第 ${d5.next_draw.based_on_period} 期（${d5.next_draw.based_on_date}）以前之全部歷史資料推導`;

    const cardsHtml = d5.tickets.map((tk) => {
      const hs = tk.hist_stats || {};
      const acBarW = Math.min(100, Math.max(5, tk.anti_crowd_score));
      const acCls = tk.anti_crowd_score >= 65 ? "bg-emerald-500" : tk.anti_crowd_score >= 40 ? "bg-amber-500" : "bg-rose-500";
      const f = tk.features;
      return `
        <article class="lab-subtle rounded-xl p-3 flex flex-col justify-between gap-2.5 border border-slate-200/80 dark:border-slate-700/70">
          <div class="space-y-2">
            <div class="flex items-start justify-between gap-1.5">
              <div>
                <div class="text-[11px] font-bold text-sky-600 dark:text-sky-400">${escHtml(tk.engine_tag)}</div>
                <h3 class="text-xs font-extrabold leading-snug">${escHtml(tk.title)}</h3>
              </div>
              <button type="button" data-copy-ticket="${escHtml(tk.numbers.map(pad2).join(" "))}" class="p-1.5 rounded-lg hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-500 dark:text-slate-300" aria-label="複製第 ${tk.index} 組號碼" title="複製本組">
                <i data-lucide="copy" class="w-3.5 h-3.5"></i>
              </button>
            </div>
            <div class="flex items-center justify-between gap-1 py-1">
              ${tk.numbers.map((b) => ballPillHtml(b, false)).join("")}
            </div>
            <div class="flex flex-wrap gap-1 text-[10px] font-mono">
              <span class="px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800">和 ${f.sum}</span>
              <span class="px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800">奇偶 ${escHtml(f.odd_even)}</span>
              <span class="px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800">AC ${f.ac_value}</span>
              <span class="px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800">${f.distinct_tails}尾</span>
              <span class="px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800">跨 ${f.span}</span>
            </div>
            <div class="space-y-1">
              <div class="flex justify-between text-[10px] text-slate-500 dark:text-slate-400">
                <span>反擁擠評分</span>
                <span class="font-mono font-bold">${tk.anti_crowd_score.toFixed(1)} / 100</span>
              </div>
              <div class="w-full h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div class="h-full ${acCls} rounded-full" style="width:${acBarW}%"></div>
              </div>
            </div>
            <p class="text-[11px] text-slate-600 dark:text-slate-300 leading-relaxed">${escHtml(tk.rationale)}</p>
          </div>
          <div class="pt-2 border-t border-slate-200/70 dark:border-slate-700/60 text-[10px] font-mono text-slate-500 dark:text-slate-400 flex items-center justify-between gap-1">
            <span>全史中2+: ${fmtPct(hs.hit2_plus_rate_full_pct, 1)}</span>
            <span>稅後ROI: ${fmtPct(hs.aftertax_roi_full, 1)}</span>
          </div>
        </article>`;
    }).join("");
    document.getElementById("daily5Cards").innerHTML = cardsHtml;

    // Portfolio Coverage Matrix
    const pf = d5.portfolio;
    document.getElementById("portfolioBadge").textContent = `覆蓋 ${pf.distinct_balls} 顆不重複球`;
    document.getElementById("portfolioKpis").innerHTML = `
      <div class="lab-subtle rounded-lg p-2"><div class="text-[10px] text-slate-500 dark:text-slate-400">涵蓋球數</div><div class="text-base font-extrabold tabular-nums">${pf.distinct_balls}/25</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-[10px] text-slate-500 dark:text-slate-400">異雙碼配對</div><div class="text-base font-extrabold tabular-nums">${pf.unique_pairs}/50</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-[10px] text-slate-500 dark:text-slate-400">平均反擁擠</div><div class="text-base font-extrabold tabular-nums">${pf.avg_anti_crowd}</div></div>
    `;
    let ovHtml = `<thead><tr><th class="sticky-col px-2 py-1.5 text-left">組別</th>${[1, 2, 3, 4, 5].map((i) => `<th class="px-2 py-1.5 text-center">#${i}</th>`).join("")}</tr></thead><tbody>`;
    pf.overlap_matrix.forEach((row, ri) => {
      ovHtml += `<tr><th class="sticky-col px-2 py-1.5 text-left font-bold">第 ${ri + 1} 組</th>`;
      row.forEach((v, ci) => {
        const cls = ri === ci
          ? "bg-sky-500/20 font-bold"
          : v >= 3 ? "bg-rose-500/20 text-rose-700 dark:text-rose-300 font-bold" : v === 0 ? "text-emerald-600 dark:text-emerald-400" : "";
        ovHtml += `<td class="px-2 py-1.5 text-center ${cls}">${v}</td>`;
      });
      ovHtml += `</tr>`;
    });
    ovHtml += `</tbody>`;
    document.getElementById("overlapMatrixTable").innerHTML = ovHtml;
    document.getElementById("coveredBallsStrip").innerHTML = pf.covered_balls.map((b) => ballPillHtml(b, true)).join("");

    renderDaily5Backtest();

    // Recent 10 draws table
    let r10Html = `<thead><tr>
      <th class="sticky-col px-2.5 py-2 text-left">期別</th>
      <th class="px-2.5 py-2 text-left">開獎日</th>
      <th class="px-2.5 py-2 text-left">大小順序</th>
      <th class="px-2.5 py-2 text-left">落球順序</th>
      <th class="px-2.5 py-2 text-right">頭獎狀態</th>
    </tr></thead><tbody>`;
    (s.recent_draws || []).forEach((d) => {
      const jpText = d.prizes_pending
        ? `<span class="px-1.5 py-0.5 rounded text-[10px] badge-warn">待公告</span>`
        : d.first_winners === null || d.first_winners === undefined
          ? `<span class="text-slate-400">--</span>`
          : d.jackpot_capped
            ? `<span class="px-1.5 py-0.5 rounded text-[10px] badge-bad">${d.first_winners}注(均分)</span>`
            : `${d.first_winners} 注`;
      r10Html += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
        <td class="sticky-col px-2.5 py-2 font-mono font-semibold">${escHtml(d.period)}</td>
        <td class="px-2.5 py-2 font-mono">${escHtml(d.date)} (${escHtml(d.weekday_zh)})</td>
        <td class="px-2.5 py-2"><div class="flex gap-1">${d.numbers.map((b) => ballPillHtml(b, true)).join("")}</div></td>
        <td class="px-2.5 py-2"><div class="flex gap-1">${(d.draw_order || []).map((b) => ballPillHtml(b, true, true)).join("") || "--"}</div></td>
        <td class="px-2.5 py-2 text-right">${jpText}</td>
      </tr>`;
    });
    r10Html += `</tbody>`;
    document.getElementById("recent10Table").innerHTML = r10Html;

    if (typeof lucide !== "undefined" && lucide.createIcons) lucide.createIcons();
  }

  function renderDaily5Backtest() {
    const bt = state.summary.daily5.backtest;
    const is1y = state.btRange === "1y";
    const info = is1y ? bt.last_1y : bt.full;
    const curve = is1y ? bt.curve_1y : bt.curve_full;
    document.getElementById("btRange1y").className = `px-2.5 py-1 rounded-md ${is1y ? "bg-sky-600 text-white" : "text-slate-600 dark:text-slate-300"}`;
    document.getElementById("btRangeFull").className = `px-2.5 py-1 rounded-md ${!is1y ? "bg-sky-600 text-white" : "text-slate-600 dark:text-slate-300"}`;

    document.getElementById("daily5BtStats").innerHTML = `
      <div class="lab-subtle rounded-lg p-2"><div class="text-[10px] text-slate-500 dark:text-slate-400">戰情 5 組稅前 ROI</div><div class="text-sm font-extrabold tabular-nums">${fmtPct(info.strategy.pretax_roi_pct)}</div><div class="text-[10px] text-slate-400">隨機 ${fmtPct(info.random.pretax_roi_pct)}</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-[10px] text-slate-500 dark:text-slate-400">當期 ≥1 組中2+ 率</div><div class="text-sm font-extrabold tabular-nums">${fmtPct(info.strategy.any_win_draw_pct)}</div><div class="text-[10px] text-slate-400">隨機 ${fmtPct(info.random.any_win_draw_pct)}</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-[10px] text-slate-500 dark:text-slate-400">異雙碼覆蓋 lift</div><div class="text-sm font-extrabold tabular-nums">${info.coverage_lift_pairs >= 0 ? "+" : ""}${info.coverage_lift_pairs}</div><div class="text-[10px] text-slate-400">${info.strategy.avg_unique_pairs} vs ${info.random.avg_unique_pairs}</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-[10px] text-slate-500 dark:text-slate-400">中 3/4/5 碼次數</div><div class="text-sm font-extrabold tabular-nums">${info.strategy.hit_counts["3"]}/${info.strategy.hit_counts["4"]}/${info.strategy.hit_counts["5"]}</div><div class="text-[10px] text-slate-400">共 ${fmtInt(info.n_draws)} 期</div></div>
    `;

    const c = chartColors();
    const datasets = [
      { label: "每日 5 組策略（稅前）", data: curve.strategy_pre, borderColor: c.sky, backgroundColor: "transparent", borderWidth: 2, pointRadius: 0, tension: 0.15 },
      { label: "隨機機選 5 組（稅前）", data: curve.random_pre, borderColor: c.slate, backgroundColor: "transparent", borderWidth: 1.8, borderDash: [5, 4], pointRadius: 0, tension: 0.15 },
    ];
    if (!is1y && curve.strategy_aft) {
      datasets.push({ label: "每日 5 組策略（稅後）", data: curve.strategy_aft, borderColor: c.rose, backgroundColor: "transparent", borderWidth: 1.6, pointRadius: 0, tension: 0.15 });
    }
    makeChart("daily5EquityChart", {
      type: "line",
      data: { labels: curve.dates, datasets },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { labels: { color: c.text, boxWidth: 12, font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: c.text, maxTicksLimit: 6, font: { size: 10 } }, grid: { display: false } },
          y: { ticks: { color: c.text, font: { size: 10 }, callback: (v) => `${Math.round(v / 1000)}k` }, grid: { color: c.grid } },
        },
      },
    });
  }

  function renderFolk() {
    const f = state.summary.folk;
    const pat = f.patterns;
    document.getElementById("folkDebunkVerdict").textContent = pat.debunk_verdict;

    // Streak debunk chart
    const c = chartColors();
    const sb = pat.streak_debunk;
    makeChart("streakDebunkChart", {
      type: "bar",
      data: {
        labels: sb.map((r) => r.label),
        datasets: [
          { label: "歷史實際下期命中率 %", data: sb.map((r) => r.hit_rate_pct), backgroundColor: sb.map((r) => (r.p_value < 0.05 && r.delta_pct_pts > 0 ? c.rose : c.sky)), borderRadius: 6 },
          { type: "line", label: "物理隨機理論值 12.82%", data: sb.map(() => 12.82), borderColor: c.amber, borderDash: [6, 4], borderWidth: 2, pointRadius: 0 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text, font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
          y: { min: 0, max: 22, ticks: { color: c.text, callback: (v) => `${v}%` }, grid: { color: c.grid } },
        },
      },
    });

    // Streak debunk table
    let sdHtml = `<thead><tr><th class="sticky-col px-2 py-1.5 text-left">狀態</th><th class="px-2 py-1.5 text-right">樣本數</th><th class="px-2 py-1.5 text-right">命中率</th><th class="px-2 py-1.5 text-right">95% CI</th><th class="px-2 py-1.5 text-right">p 值</th></tr></thead><tbody>`;
    sb.forEach((r) => {
      sdHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
        <td class="sticky-col px-2 py-1.5 font-bold">${escHtml(r.label)}</td>
        <td class="px-2 py-1.5 text-right">${fmtInt(r.samples)}</td>
        <td class="px-2 py-1.5 text-right font-bold">${fmtPct(r.hit_rate_pct)}</td>
        <td class="px-2 py-1.5 text-right text-slate-500 dark:text-slate-400">[${r.ci95_lo_pct}, ${r.ci95_hi_pct}]</td>
        <td class="px-2 py-1.5 text-right">${r.p_value.toFixed(4)}</td>
      </tr>`;
    });
    sdHtml += `</tbody>`;
    document.getElementById("streakDebunkTable").innerHTML = sdHtml;

    document.getElementById("consensusBox").innerHTML = (pat.consensus_debunk || []).map((r) => `
      <div class="lab-subtle rounded-lg p-2.5 text-xs">
        <div class="font-bold text-slate-500 dark:text-slate-400">${escHtml(r.label)}</div>
        <div class="text-base font-extrabold tabular-nums">${fmtPct(r.hit_rate_pct)}</div>
        <div class="text-[10px] text-slate-500 dark:text-slate-400">n=${fmtInt(r.samples)} / p=${r.p_value.toFixed(3)}</div>
      </div>`).join("");

    // Live active patterns
    document.getElementById("livePatternCountBadge").textContent = `共 ${pat.active_count_ge3} 條連準≥3期`;
    let lpHtml = `<thead><tr><th class="sticky-col px-2 py-1.5 text-left">版路公式</th><th class="px-2 py-1.5 text-center">連準</th><th class="px-2 py-1.5 text-center">參考球</th><th class="px-2 py-1.5 text-center">下期指向</th><th class="px-2 py-1.5 text-left">近期命中日</th></tr></thead><tbody>`;
    (pat.live_patterns || []).forEach((lp) => {
      lpHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
        <td class="sticky-col px-2 py-1.5 font-mono font-semibold">${escHtml(lp.formula)}</td>
        <td class="px-2 py-1.5 text-center"><span class="px-1.5 py-0.5 rounded text-[10px] font-bold badge-warn">${lp.streak} 期</span></td>
        <td class="px-2 py-1.5 text-center">${ballPillHtml(lp.source_ball, true, true)}</td>
        <td class="px-2 py-1.5 text-center">${ballPillHtml(lp.pred_ball, true)}</td>
        <td class="px-2 py-1.5 text-[11px] text-slate-500 dark:text-slate-400 font-mono">${escHtml((lp.hit_dates || []).slice(-3).join(", "))}</td>
      </tr>`;
    });
    lpHtml += `</tbody>`;
    document.getElementById("livePatternsTable").innerHTML = lpHtml;

    // Drag OOS decay
    const oos = f.drag.oos_decay;
    document.getElementById("dragOosBox").innerHTML = `
      <div class="lab-subtle rounded-lg p-2.5 flex justify-between items-center">
        <div><div class="font-bold">單星 Top-20 樣本內 → OOS</div><div class="text-[10px] text-slate-500">衰減 ${oos.single_top20.decay_pct_pts} 個百分點 / p=${oos.single_top20.oos_p_vs_random}</div></div>
        <div class="text-right font-mono font-bold">${oos.single_top20.in_sample_pct}% → ${oos.single_top20.oos_pct}%</div>
      </div>
      <div class="lab-subtle rounded-lg p-2.5 flex justify-between items-center">
        <div><div class="font-bold">雙星 Top-20 樣本內 → OOS</div><div class="text-[10px] text-slate-500">衰減 ${oos.pair_top20.decay_pct_pts} 個百分點 / p=${oos.pair_top20.oos_p_vs_random}</div></div>
        <div class="text-right font-mono font-bold">${oos.pair_top20.in_sample_pct}% → ${oos.pair_top20.oos_pct}%</div>
      </div>
      <div class="text-[11px] text-slate-500 dark:text-slate-400">落球順位 Lag-1 FDR 存活：<strong>${f.drag.draw_order_drag.fdr_survivors}</strong> / ${fmtInt(f.drag.draw_order_drag.total_tests)}（假陽性預期 ${f.drag.draw_order_drag.expected_fp_null}）</div>
    `;
    document.getElementById("nextDragStrip").innerHTML = (f.drag.next_drag_top15 || []).slice(0, 12).map((d) =>
      `<span class="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full lab-subtle text-[10px] font-mono">${ballPillHtml(d.ball, true)}<span>${d.lift.toFixed(2)}x</span></span>`
    ).join("");

    // Tails chart
    document.getElementById("sameTailBadge").textContent = `同尾實際開出率：${fmtPct(f.same_tail.obs_pct)} vs 精確理論 ${fmtPct(f.same_tail.theo_pct)}（p=${f.same_tail.p_value}）`;
    makeChart("tailBarChart", {
      type: "bar",
      data: {
        labels: f.tails.map((t) => `${t.tail}尾`),
        datasets: [
          { label: "全期間比值 (1.0=理論)", data: f.tails.map((t) => t.ratio_all), backgroundColor: c.sky, borderRadius: 5 },
          { label: "近 30 期比值", data: f.tails.map((t) => Number((t.count_30 / Math.max(0.1, t.expected_30)).toFixed(2))), backgroundColor: c.amber, borderRadius: 5 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text, font: { size: 10 } } } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
          y: { ticks: { color: c.text, font: { size: 10 } }, grid: { color: c.grid } },
        },
      },
    });

    // Repeat / skip1 / neighbors / zones
    document.getElementById("repeatNeighborStats").innerHTML = `
      <div class="flex justify-between lab-subtle rounded-lg px-2.5 py-1.5"><span>連莊率（理論 51.67%）</span><strong class="font-mono">${fmtPct(f.repeat.obs_pct)} (p=${f.repeat.p_value})</strong></div>
      <div class="flex justify-between lab-subtle rounded-lg px-2.5 py-1.5"><span>隔期回補率（理論 12.82%）</span><strong class="font-mono">${fmtPct(f.skip1_rebound.obs_pct)} (p=${f.skip1_rebound.p_value})</strong></div>
      <div class="flex justify-between lab-subtle rounded-lg px-2.5 py-1.5"><span>上期 ±1 鄰號單球命中率</span><strong class="font-mono">${fmtPct(f.neighbors.obs_ball_pct)} (p=${f.neighbors.p_value})</strong></div>
      <div class="pt-1 text-[11px] text-slate-500 dark:text-slate-400">下期鄰號：${(f.neighbors.next_neighbors || []).map(pad2).join(", ")}</div>
    `;
    document.getElementById("zoneEmptyTableBox").innerHTML = `<div class="grid grid-cols-2 gap-1.5">${f.zone_empty.map((z) => `
      <div class="lab-subtle rounded-lg p-2"><div class="font-bold">${escHtml(z.zone)}</div><div class="font-mono">${z.obs_pct}% <span class="text-slate-400">/ 理論 ${z.theo_pct}%</span></div></div>`).join("")}</div>`;

    // Top Lag-1 drag table
    const lag1 = f.drag.lags[0];
    let tdHtml = `<thead><tr><th class="sticky-col px-2 py-1.5 text-left">拖牌對</th><th class="px-2 py-1.5 text-right">命中</th><th class="px-2 py-1.5 text-right">機率</th><th class="px-2 py-1.5 text-right">Lift</th></tr></thead><tbody>`;
    (lag1.top_rules || []).forEach((r) => {
      tdHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
        <td class="sticky-col px-2 py-1 font-mono font-bold">${pad2(r.from_ball)} → ${pad2(r.to_ball)}</td>
        <td class="px-2 py-1 text-right">${r.hits}/${r.trials}</td>
        <td class="px-2 py-1 text-right">${r.rate_pct}%</td>
        <td class="px-2 py-1 text-right font-bold">${r.lift.toFixed(2)}x</td>
      </tr>`;
    });
    tdHtml += `</tbody>`;
    document.getElementById("topDragTable").innerHTML = tdHtml;
    document.getElementById("dragFdrNote").textContent = `Lag-1 全檢定 ${lag1.total_tests} 對：未校正 p<0.05 共 ${lag1.raw_p_lt_005} 對（預期 ${lag1.expected_fp_null}），FDR 校正後存活 ${lag1.fdr_survivors} 對。`;

    // Draw 39x39 heatmap on canvas
    drawDragHeatmap(f.drag.lag1_heatmap_lift);

    // Kill balls backtest
    const kb = f.kill_balls;
    document.getElementById("killEvalBadge").textContent = `盲測 ${fmtInt(kb.eval_draws)} 期（超幾何理論誤殺：5顆 51.7% / 10顆 79.4% / 15顆 92.6%）`;
    let kbHtml = `<thead><tr><th class="sticky-col px-2 py-1.5 text-left">殺牌流派</th><th class="px-2 py-1.5 text-center">殺球數 M</th><th class="px-2 py-1.5 text-right">實際誤殺率</th><th class="px-2 py-1.5 text-right">理論誤差率</th><th class="px-2 py-1.5 text-right">平均誤殺顆數</th><th class="px-2 py-1.5 text-right">p 值</th></tr></thead><tbody>`;
    (kb.results || []).forEach((r) => {
      kbHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
        <td class="sticky-col px-2 py-1.5 font-bold">${escHtml(r.label)}</td>
        <td class="px-2 py-1.5 text-center">${r.m}</td>
        <td class="px-2 py-1.5 text-right font-bold">${fmtPct(r.miss_kill_pct)}</td>
        <td class="px-2 py-1.5 text-right text-slate-500">${fmtPct(r.theo_miss_pct)}</td>
        <td class="px-2 py-1.5 text-right">${r.avg_killed} <span class="text-slate-400">/ ${r.theo_avg_killed}</span></td>
        <td class="px-2 py-1.5 text-right">${r.p_value.toFixed(4)}</td>
      </tr>`;
    });
    kbHtml += `</tbody>`;
    document.getElementById("killBallsTable").innerHTML = kbHtml;

    const nk = kb.next_kills || {};
    document.getElementById("nextKillStrip").innerHTML = `
      <div class="font-bold">下期各規則參考殺球名單（Top-5，僅供研究觀察，誤殺期望仍高）：</div>
      <div class="flex flex-wrap gap-3 font-mono text-[11px]">
        ${Object.entries(nk).map(([rn, list]) => `<span><strong>${escHtml(rn)}</strong>: ${(list || []).slice(0, 5).map(pad2).join(", ")}</span>`).join("")}
      </div>`;
  }

  function drawDragHeatmap(mat) {
    const canvas = document.getElementById("dragHeatmapCanvas");
    if (!canvas || !canvas.getContext || !Array.isArray(mat) || mat.length !== 39) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const dark = isDark();
    ctx.fillStyle = dark ? "#0c1324" : "#ffffff";
    ctx.fillRect(0, 0, w, h);

    const padL = 34, padT = 22, padR = 14, padB = 18;
    const cellW = (w - padL - padR) / 39;
    const cellH = (h - padT - padB) / 39;

    for (let a = 0; a < 39; a++) {
      for (let b = 0; b < 39; b++) {
        const lift = Number(mat[a][b] || 1.0);
        const diff = Math.max(-0.35, Math.min(0.35, lift - 1.0)) / 0.35;
        let r = 100, g = 116, bl = 139;
        if (diff >= 0) {
          r = Math.round(120 + diff * 124);
          g = Math.round(120 - diff * 57);
          bl = Math.round(135 - diff * 41);
        } else {
          const nd = -diff;
          r = Math.round(120 - nd * 106);
          g = Math.round(120 + nd * 45);
          bl = Math.round(135 + nd * 98);
        }
        ctx.fillStyle = `rgb(${r},${g},${bl})`;
        ctx.fillRect(padL + b * cellW, padT + a * cellH, cellW - 0.5, cellH - 0.5);
      }
    }
    ctx.fillStyle = dark ? "#cbd5e1" : "#334155";
    ctx.font = "10px monospace";
    ctx.textAlign = "center";
    for (let i = 0; i < 39; i += 5) {
      ctx.fillText(pad2(i + 1), padL + (i + 0.5) * cellW, padT - 6);
    }
    ctx.textAlign = "right";
    for (let i = 0; i < 39; i += 5) {
      ctx.fillText(pad2(i + 1), padL - 5, padT + (i + 0.7) * cellH);
    }
  }

  function renderUniverse() {
    const rn = state.summary.randomness;
    const fdr = rn.fdr;
    document.getElementById("fdrHeaderBadge").textContent = rn.verdict_zh;
    document.getElementById("fdrHeaderBadge").className = `text-xs font-bold px-2 py-0.5 rounded ${rn.verdict === "PASS_RANDOM" ? "badge-ok" : rn.verdict === "WATCH" ? "badge-warn" : "badge-bad"}`;

    document.getElementById("fdrCards").innerHTML = `
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500 dark:text-slate-400">總檢定假設數</div><div class="text-lg font-extrabold tabular-nums">${fmtInt(fdr.total_tests)}</div></div>
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500 dark:text-slate-400">未校正 p&lt;0.05</div><div class="text-lg font-extrabold tabular-nums">${fmtInt(fdr.raw_p_lt_005)}</div></div>
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500 dark:text-slate-400">純隨機預期假陽性</div><div class="text-lg font-extrabold tabular-nums">${fdr.expected_fp_under_null}</div></div>
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500 dark:text-slate-400">BH-FDR 真顯著存活</div><div class="text-lg font-extrabold tabular-nums ${fdr.fdr_survivors_count > 0 ? "text-rose-500" : "text-emerald-500"}">${fdr.fdr_survivors_count}</div></div>
    `;
    const famNames = { ball_freq: "39 球頻率", draw_order_pos: "落球順位(5×39)", runs: "游程檢定", lag_1: "Lag-1 自相關", lag_2: "Lag-2", lag_3: "Lag-3", lag_4: "Lag-4", lag_5: "Lag-5" };
    let fmHtml = `<table class="table-sticky text-xs tabular-nums"><thead><tr><th class="sticky-col px-2 py-1 text-left">檢定家族</th><th class="px-2 py-1 text-right">檢定數</th><th class="px-2 py-1 text-right">未校正 p&lt;0.05</th><th class="px-2 py-1 text-right">FDR 存活</th></tr></thead><tbody>`;
    Object.entries(fdr.by_family || {}).forEach(([k, v]) => {
      fmHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60"><td class="sticky-col px-2 py-1 font-semibold">${escHtml(famNames[k] || k)}</td><td class="px-2 py-1 text-right">${v.total}</td><td class="px-2 py-1 text-right">${v.raw_lt_005}</td><td class="px-2 py-1 text-right font-bold">${v.fdr_sig}</td></tr>`;
    });
    fmHtml += `</tbody></table>`;
    document.getElementById("fdrFamilyTableBox").innerHTML = fmHtml;

    // Draw order audit
    const doa = rn.draw_order;
    document.getElementById("drawOrderAuditBox").innerHTML = `
      <div class="text-slate-500 dark:text-slate-400">覆蓋率 ${doa.coverage_pct}%（${fmtInt(doa.n_draws)} 期），5×39 獨立性 χ²=${doa.contingency.chi2} / p=<strong>${doa.contingency.p_value}</strong></div>
      <div class="grid grid-cols-5 gap-1.5 text-center">${(doa.positions || []).map((p) => `
        <div class="lab-subtle rounded-lg p-1.5"><div class="font-bold">第${p.position}支</div><div class="font-mono text-[10px]">p=${p.p_value.toFixed(3)}</div><div class="text-[10px] text-slate-400">${pad2(p.max_abs_ball)}號 Z=${p.max_abs_z}</div></div>`).join("")}</div>
    `;

    // Lag autocorr chart
    const c = chartColors();
    makeChart("lagAutocorrChart", {
      type: "bar",
      data: {
        labels: rn.lag_autocorr.map((x) => `Lag ${x.lag}`),
        datasets: [
          { label: "和值自相關 r", data: rn.lag_autocorr.map((x) => x.sum_r), backgroundColor: c.sky, borderRadius: 4 },
          { label: "跨度自相關 r", data: rn.lag_autocorr.map((x) => x.span_r), backgroundColor: c.indigo, borderRadius: 4 },
          { label: "奇偶自相關 r", data: rn.lag_autocorr.map((x) => x.odd_r), backgroundColor: c.amber, borderRadius: 4 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text, font: { size: 10 } } } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
          y: { suggestedMin: -0.06, suggestedMax: 0.06, ticks: { color: c.text, font: { size: 10 } }, grid: { color: c.grid } },
        },
      },
    });

    // Combinatorics buttons
    const btnBox = document.getElementById("combMetricBtns");
    btnBox.innerHTML = COMB_METRICS.map(([k, lbl]) => {
      const active = state.combMetric === k;
      return `<button type="button" data-comb-metric="${k}" class="px-2 py-1 rounded-lg text-[11px] font-semibold ${active ? "bg-sky-600 text-white" : "lab-subtle text-slate-600 dark:text-slate-300"}">${escHtml(lbl)}</button>`;
    }).join("");
    renderCombinatoricsChart();
    renderUniverseWindow();
  }

  function renderCombinatoricsChart() {
    const comb = state.summary.combinatorics;
    const dist = comb.distributions[state.combMetric];
    if (!dist) return;
    document.getElementById("combChi2Text").textContent = `Pearson χ² = ${dist.chi2} (dof=${dist.dof})，p = ${dist.p_value}｜理論均值 ${dist.theo_mean} vs 實際均值 ${dist.obs_mean}`;

    const c = chartColors();
    makeChart("combDistChart", {
      type: "bar",
      data: {
        labels: dist.labels,
        datasets: [
          { label: "歷史實際佔比 %", data: dist.obs_pct, backgroundColor: c.sky, borderRadius: 5 },
          { type: "line", label: "575,757 精確理論 %", data: dist.theo_pct, borderColor: c.rose, backgroundColor: "transparent", borderWidth: 2.2, pointRadius: 3 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text, font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
          y: { ticks: { color: c.text, callback: (v) => `${v}%` }, grid: { color: c.grid } },
        },
      },
    });

    const ec = comb.exact_checks;
    document.getElementById("exactAnchorsStrip").innerHTML = `
      <div class="lab-subtle rounded-lg p-2"><div class="text-slate-500">奇偶 3:2 / 2:3</div><div class="font-mono font-bold">${ec.odd_32_23.obs_pct}% / 理論 ${ec.odd_32_23.formula_pct}%</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-slate-500">含連號 ≥1 組</div><div class="font-mono font-bold">${ec.consec_ge1.obs_pct}% / 理論 ${ec.consec_ge1.formula_pct}%</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-slate-500">含同尾號碼</div><div class="font-mono font-bold">${ec.same_tail.obs_pct}% / 理論 ${ec.same_tail.formula_pct}%</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-slate-500">連莊 ≥1 碼</div><div class="font-mono font-bold">${ec.repeat_ge1.obs_pct}% / 理論 ${ec.repeat_ge1.formula_pct}%</div></div>
    `;
  }

  function renderUniverseWindow() {
    const rn = state.summary.randomness;
    const key = state.universeWindow;
    const meta = rn.windows[key];
    const rowsRaw = rn.windows_balls[key] || [];
    // cols: [ball, count, expected, z_score, p_value, om_cur, om_max, om_avg]
    document.getElementById("windowAuditText").textContent = `${meta.label}（${meta.start_date} ～ ${meta.end_date}，${fmtInt(meta.n_draws)} 期）｜有限母體修正 χ² Q = ${meta.chi2_q}，p = ${meta.p_value}，FDR 存活 ${meta.fdr_survivors}/39`;

    const c = chartColors();
    makeChart("ballZscoreChart", {
      type: "bar",
      data: {
        labels: rowsRaw.map((r) => pad2(r[0])),
        datasets: [{
          label: "各球頻率 Z-score (±1.96 為 95% 信賴界線)",
          data: rowsRaw.map((r) => r[3]),
          backgroundColor: rowsRaw.map((r) => (Math.abs(r[3]) >= 1.96 ? c.rose : c.sky)),
          borderRadius: 3,
        }],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text, font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 9 } }, grid: { display: false } },
          y: { suggestedMin: -3, suggestedMax: 3, ticks: { color: c.text, font: { size: 10 } }, grid: { color: c.grid } },
        },
      },
    });

    const sortMap = { ball: 0, count: 1, z_score: 3, p_value: 4, om_cur: 5, om_max: 6, om_avg: 7 };
    const si = sortMap[state.universeSort.col] ?? 0;
    const sorted = [...rowsRaw].sort((a, b) => (a[si] - b[si]) * state.universeSort.dir);
    const cols = [["ball", "球號"], ["count", "次數"], ["expected", "預期"], ["z_score", "Z-score"], ["p_value", "p 值"], ["om_cur", "現遺漏"], ["om_max", "最大遺漏"], ["om_avg", "平均遺漏"]];
    let html = `<thead><tr>${cols.map(([ck, lbl], idx) => `<th class="${idx === 0 ? "sticky-col " : ""}px-2 py-1.5 ${idx === 0 ? "text-left" : "text-right"}">${sortMap[ck] !== undefined ? `<button type="button" data-usort="${ck}" class="font-bold hover:text-sky-500">${escHtml(lbl)}</button>` : escHtml(lbl)}</th>`).join("")}</tr></thead><tbody>`;
    sorted.forEach((r) => {
      const hotCls = r[3] >= 1.96 ? "text-rose-500 font-bold" : r[3] <= -1.96 ? "text-sky-500 font-bold" : "";
      html += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
        <td class="sticky-col px-2 py-1.5">${ballPillHtml(r[0], true)}</td>
        <td class="px-2 py-1.5 text-right font-semibold">${r[1]}</td>
        <td class="px-2 py-1.5 text-right text-slate-500">${r[2]}</td>
        <td class="px-2 py-1.5 text-right ${hotCls}">${r[3].toFixed(2)}</td>
        <td class="px-2 py-1.5 text-right">${r[4].toFixed(4)}</td>
        <td class="px-2 py-1.5 text-right font-bold">${r[5]}</td>
        <td class="px-2 py-1.5 text-right">${r[6]}</td>
        <td class="px-2 py-1.5 text-right">${r[7]}</td>
      </tr>`;
    });
    html += `</tbody>`;
    document.getElementById("ballUniverseTable").innerHTML = html;
  }

  function renderArena() {
    const md = state.summary.models;
    document.getElementById("arenaMetaText").textContent = `嚴格零偷看 Walk-Forward：${md.eval_start_date} ～ ${md.eval_end_date}（共 ${fmtInt(md.eval_draws)} 期樣本外盲測）｜理論基準 Top-5=${md.theo_top_k["5"]} / LogLoss=${md.theo_top_k.log_loss}`;
    const mw = md.meta_weights_pct || {};
    document.getElementById("metaWeightsPill").textContent = `M7 當前權重：` + Object.entries(mw).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, v]) => `${k.slice(0, 2)}:${v}%`).join(" / ");

    let lbHtml = `<thead><tr>
      <th class="sticky-col px-2 py-2 text-left">模型</th>
      <th class="px-2 py-2 text-right">LogLoss</th>
      <th class="px-2 py-2 text-right">Brier</th>
      <th class="px-2 py-2 text-right">Top-5</th>
      <th class="px-2 py-2 text-right">Top-10</th>
      <th class="px-2 py-2 text-right">Top-5 95%CI</th>
      <th class="px-2 py-2 text-right">p 值</th>
      <th class="px-2 py-2 text-right">稅前 ROI</th>
      <th class="px-2 py-2 text-right">稅後 ROI</th>
    </tr></thead><tbody>`;
    md.leaderboard.forEach((r, idx) => {
      lbHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60 ${idx === 0 ? "bg-sky-500/10" : ""}">
        <td class="sticky-col px-2 py-1.5 font-bold">${idx === 0 ? "★ " : ""}${escHtml(r.label)}</td>
        <td class="px-2 py-1.5 text-right font-mono">${r.log_loss.toFixed(6)}</td>
        <td class="px-2 py-1.5 text-right font-mono">${r.brier.toFixed(6)}</td>
        <td class="px-2 py-1.5 text-right font-bold">${r.top5_avg.toFixed(4)}</td>
        <td class="px-2 py-1.5 text-right">${r.top10_avg.toFixed(4)}</td>
        <td class="px-2 py-1.5 text-right text-slate-500">[${r.top5_ci95[0].toFixed(3)}, ${r.top5_ci95[1].toFixed(3)}]</td>
        <td class="px-2 py-1.5 text-right">${r.top5_p_value.toFixed(4)}</td>
        <td class="px-2 py-1.5 text-right">${fmtPct(r.pretax_roi_pct)}</td>
        <td class="px-2 py-1.5 text-right font-bold">${fmtPct(r.aftertax_roi_pct)}</td>
      </tr>`;
    });
    lbHtml += `</tbody>`;
    document.getElementById("arenaLeaderboardTable").innerHTML = lbHtml;

    // ML Diagnosis
    const diag = md.ml_diagnosis;
    document.getElementById("mlDiagStats").innerHTML = `
      <div class="lab-subtle rounded-lg p-2"><div class="text-slate-500">Train LogLoss</div><div class="font-mono font-bold">${diag.train_log_loss.toFixed(6)}</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-slate-500">Test (OOS) LogLoss</div><div class="font-mono font-bold">${diag.test_log_loss.toFixed(6)}</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-slate-500">過擬合落差 (Test-Train)</div><div class="font-mono font-bold text-rose-500">${diag.log_loss_gap >= 0 ? "+" : ""}${diag.log_loss_gap.toFixed(6)}</div></div>
      <div class="lab-subtle rounded-lg p-2"><div class="text-slate-500">Top-5 Train → Test</div><div class="font-mono font-bold">${diag.train_top5_avg.toFixed(3)} → ${diag.test_top5_avg.toFixed(3)}</div></div>
    `;
    const c = chartColors();
    makeChart("mlFeatImpChart", {
      type: "bar",
      data: {
        labels: diag.feature_importance.map((f) => f.feature),
        datasets: [{ label: "特徵權重佔比 %", data: diag.feature_importance.map((f) => f.weight_pct), backgroundColor: c.indigo, borderRadius: 4 }],
      },
      options: {
        indexAxis: "y",
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: c.text, callback: (v) => `${v}%`, font: { size: 10 } }, grid: { color: c.grid } },
          y: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
        },
      },
    });

    // Yearly selector
    const sel = document.getElementById("yearlyModelSelect");
    if (sel.options.length === 0) {
      sel.innerHTML = md.leaderboard.map((m) => `<option value="${escHtml(m.model)}" ${m.model === state.yearlyModel ? "selected" : ""}>${escHtml(m.label)}</option>`).join("");
    }
    renderArenaEquity();
    renderArenaYearly();

    // 39M5 benchmark table
    let m39Html = `<thead><tr><th class="sticky-col px-2 py-1.5 text-left">模型</th><th class="px-2 py-1.5 text-right">二合率</th><th class="px-2 py-1.5 text-right">二合ROI</th><th class="px-2 py-1.5 text-right">三合率</th><th class="px-2 py-1.5 text-right">四合中</th></tr></thead><tbody>`;
    md.leaderboard.forEach((r) => {
      m39Html += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
        <td class="sticky-col px-2 py-1.5 font-semibold">${escHtml(r.short)}</td>
        <td class="px-2 py-1.5 text-right">${r.m39["2"].rate_pct.toFixed(2)}%</td>
        <td class="px-2 py-1.5 text-right">${fmtPct(r.m39["2"].aftertax_roi_pct, 1)}</td>
        <td class="px-2 py-1.5 text-right">${r.m39["3"].rate_pct.toFixed(3)}%</td>
        <td class="px-2 py-1.5 text-right">${r.m39["4"].wins}</td>
      </tr>`;
    });
    m39Html += `</tbody>`;
    document.getElementById("m39BenchTable").innerHTML = m39Html;
  }

  function renderArenaEquity() {
    const md = state.summary.models;
    const isPre = state.eqTax === "pre";
    document.getElementById("eqTaxPre").className = `px-2.5 py-1 rounded-md ${isPre ? "bg-sky-600 text-white" : "text-slate-600 dark:text-slate-300"}`;
    document.getElementById("eqTaxPost").className = `px-2.5 py-1 rounded-md ${!isPre ? "bg-sky-600 text-white" : "text-slate-600 dark:text-slate-300"}`;
    const c = chartColors();
    const palette = [c.sky, c.rose, c.emerald, c.amber, c.indigo, c.slate];
    const showModels = ["M7_Adaptive_Meta_Ensemble", "M0_Uniform_Baseline", "M4_Folk_Pattern_Composite", "M6_ML_WalkForward", "M3_Bayesian_Markov_Drag", "M2_Omission_Reversion"];
    const datasets = showModels.map((mn, i) => {
      const mMeta = md.leaderboard.find((x) => x.model === mn);
      const curve = md.equity_curves[mn]?.[isPre ? "pretax" : "aftertax"] || [];
      return {
        label: mMeta ? mMeta.short : mn,
        data: curve,
        borderColor: palette[i % palette.length],
        backgroundColor: "transparent",
        borderWidth: mn === "M0_Uniform_Baseline" ? 2.2 : 1.7,
        borderDash: mn === "M0_Uniform_Baseline" ? [5, 4] : [],
        pointRadius: 0,
      };
    });
    makeChart("arenaEquityChart", {
      type: "line",
      data: { labels: md.equity_dates, datasets },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { labels: { color: c.text, boxWidth: 10, font: { size: 10 } } } },
        scales: {
          x: { ticks: { color: c.text, maxTicksLimit: 7, font: { size: 10 } }, grid: { display: false } },
          y: { ticks: { color: c.text, callback: (v) => `${Math.round(v / 1000)}k`, font: { size: 10 } }, grid: { color: c.grid } },
        },
      },
    });
  }

  function renderArenaYearly() {
    const rows = state.summary.models.yearly_table[state.yearlyModel] || [];
    let html = `<thead><tr><th class="sticky-col px-2 py-1.5 text-left">年份</th><th class="px-2 py-1.5 text-right">期數</th><th class="px-2 py-1.5 text-right">Top-5</th><th class="px-2 py-1.5 text-right">Top-10</th><th class="px-2 py-1.5 text-right">LogLoss</th><th class="px-2 py-1.5 text-right">稅前 ROI</th></tr></thead><tbody>`;
    rows.forEach((r) => {
      html += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
        <td class="sticky-col px-2 py-1 font-bold">${r.year}</td>
        <td class="px-2 py-1 text-right">${r.n}</td>
        <td class="px-2 py-1 text-right">${r.top5.toFixed(3)}</td>
        <td class="px-2 py-1 text-right">${r.top10.toFixed(3)}</td>
        <td class="px-2 py-1 text-right font-mono">${r.log_loss.toFixed(5)}</td>
        <td class="px-2 py-1 text-right">${fmtPct(r.pretax_roi_pct)}</td>
      </tr>`;
    });
    html += `</tbody>`;
    document.getElementById("yearlyStabilityTable").innerHTML = html;
  }

  function renderCrowding() {
    const cr = state.summary.crowding;
    document.getElementById("crowdVerdictText").textContent = cr.verdict_zh;
    if (!cr.sufficient_sample) {
      document.getElementById("crowdSampleBadge").textContent = `已結算 ${cr.n_settled_draws} 期`;
      return;
    }
    const ov = cr.oos_validation;
    document.getElementById("crowdSampleBadge").textContent = `${cr.date_range[0]} ～ ${cr.date_range[1]}（${cr.n_sales_draws || cr.n_settled_draws} 期）`;
    document.getElementById("crowdKpis").innerHTML = `
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500">樣本內 OLS R²</div><div class="text-base font-extrabold tabular-nums">${cr.ols.r2.toFixed(4)}</div></div>
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500">嚴格 OOS R²</div><div class="text-base font-extrabold tabular-nums">${ov.oos_r2.toFixed(4)}</div></div>
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500">OOS Spearman ρ</div><div class="text-base font-extrabold tabular-nums">${ov.oos_spearman.toFixed(3)}</div></div>
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500">Spearman p 值</div><div class="text-base font-extrabold tabular-nums">${ov.oos_spearman_p < 0.0001 ? "< 0.0001" : ov.oos_spearman_p.toFixed(4)}</div></div>
    `;

    const c = chartColors();
    makeChart("crowdSeriesChart", {
      type: "line",
      data: {
        labels: cr.series.dates,
        datasets: [
          { label: "實際擁擠超額倍率", data: cr.series.excess, borderColor: c.amber, backgroundColor: "transparent", borderWidth: 1.6, pointRadius: 1.5 },
          { label: "特徵模型預測倍率", data: cr.series.pred, borderColor: c.sky, backgroundColor: "transparent", borderWidth: 2, pointRadius: 0 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text, font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: c.text, maxTicksLimit: 7, font: { size: 10 } }, grid: { display: false } },
          y: { ticks: { color: c.text, font: { size: 10 } }, grid: { color: c.grid } },
        },
      },
    });

    const feats = cr.ols.features || [];
    makeChart("crowdCoefChart", {
      type: "bar",
      data: {
        labels: feats.map((f) => f.label),
        datasets: [{
          label: "標準化 β（紅=推升擁擠 / 綠=降低擁擠）",
          data: feats.map((f) => f.std_beta),
          backgroundColor: feats.map((f) => (f.std_beta >= 0 ? c.rose : c.emerald)),
          borderRadius: 4,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text, font: { size: 10 } } } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 10 } }, grid: { color: c.grid } },
          y: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
        },
      },
    });

    const buildExTable = (rows) => {
      let h = `<thead><tr><th class="sticky-col px-2 py-1.5 text-left">日期</th><th class="px-2 py-1.5 text-left">獎號</th><th class="px-2 py-1.5 text-right">倍率</th><th class="px-2 py-1.5 text-right">頭獎</th><th class="px-2 py-1.5 text-right">生日/AC</th></tr></thead><tbody>`;
      (rows || []).forEach((r) => {
        h += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
          <td class="sticky-col px-2 py-1 font-mono">${escHtml(r.date)}</td>
          <td class="px-2 py-1"><div class="flex gap-1">${r.numbers.map((b) => ballPillHtml(b, true)).join("")}</div></td>
          <td class="px-2 py-1 text-right font-bold">${r.excess_mult.toFixed(2)}x</td>
          <td class="px-2 py-1 text-right">${r.first_winners}${r.jackpot_capped ? "⚠" : ""}</td>
          <td class="px-2 py-1 text-right">${r.birthday_count}/AC${r.ac_value}</td>
        </tr>`;
      });
      return h + `</tbody>`;
    };
    document.getElementById("mostCrowdedTable").innerHTML = buildExTable(cr.most_crowded);
    document.getElementById("leastCrowdedTable").innerHTML = buildExTable(cr.least_crowded);

    const jc = cr.jackpot_cap;
    document.getElementById("jackpotCapBox").innerHTML = `
      <div class="lab-subtle rounded-lg p-2.5">觸發 2,400 萬均分上限（頭獎 ≥4 注）：<strong>${jc.capped_draws} 期（${fmtPct(jc.capped_pct)}）</strong></div>
      <div class="grid grid-cols-5 gap-1.5 text-center">
        ${Object.entries(jc.winner_hist).map(([k, v]) => `<div class="lab-subtle rounded-lg p-1.5"><div class="text-slate-500">${escHtml(k)}注</div><div class="font-bold tabular-nums">${v}</div></div>`).join("")}
      </div>
      <div class="grid grid-cols-3 sm:grid-cols-6 gap-1.5 text-center pt-1">
        ${(cr.weekday_profile || []).map((w) => `<div class="lab-subtle rounded-lg p-1.5"><div class="text-[10px] text-slate-500">${escHtml(w.label)}</div><div class="font-mono font-bold">${w.avg_mult.toFixed(2)}x</div></div>`).join("")}
      </div>
    `;
  }

  /* ---------------- Tab: kball (單球／二三四合盲測 & 包牌損益兩平) ---------------- */
  function renderKball() {
    const kb = state.summary?.kball_lab;
    if (!kb) return;
    const specs = kb.specs;
    const d539 = kb.daily539_control;
    const fdrFull = kb.fdr_summary.full;

    document.getElementById("kbVerdictBanner").innerHTML =
      `<strong>實證核心結論：</strong>在物理隨機審計 <code>PASS_RANDOM</code> 與嚴格零偷看 <strong>${fmtInt(kb.windows.full.n_draws)} 期</strong>盲測下，橫跨 <strong>${fdrFull.total_tests}</strong> 項假設（9 模型 × 10 口徑），未校正 <code>p&lt;0.05</code> 共 <strong>${fdrFull.raw_p_lt_005}</strong> 項、BH-FDR 校正後存活 <strong>${fdrFull.fdr_survivors}</strong> 項。任何模型的長期單注命中率皆緊貼四條超幾何天花板線上下波動；<strong>無非官方或地下賭盤賠率</strong>，下方自訂倍數僅供純數學損益兩平敏感度分析。`;

    document.getElementById("kbCeilingCards").innerHTML = ["k1", "k2", "k3", "k4"].map((gk) => {
      const sp = specs[gk];
      const offLine = sp.m39_net_mult !== null
        ? `官方39樂合彩稅後：${sp.m39_net_mult}x（EV ${sp.m39_ev_aft_pct}%）`
        : "無官方對應單球玩法（純理論基準）";
      return `
        <div class="lab-subtle rounded-xl p-3 space-y-1">
          <div class="flex items-center justify-between gap-1">
            <span class="text-xs font-bold text-slate-500 dark:text-slate-400">${escHtml(sp.short)}（${sp.k} 碼）</span>
            <span class="text-[10px] font-mono px-1.5 py-0.5 rounded badge-info">${sp.num}/${sp.den}</span>
          </div>
          <div class="text-xl font-extrabold tabular-nums">${fmtProbPct(sp.prob_pct, sp.k)}</div>
          <div class="text-[11px] font-mono text-slate-600 dark:text-slate-300">均 ${sp.avg_gap_draws} 期中 1 次｜兩平 <strong>${sp.breakeven_mult}x</strong></div>
          <div class="text-[10px] text-slate-500 dark:text-slate-400">${escHtml(offLine)}</div>
        </div>`;
    }).join("");

    let thHtml = `<thead><tr>
      <th class="sticky-col px-2 py-1.5 text-left">玩法 / 對照項</th>
      <th class="px-2 py-1.5 text-right">精確機率</th>
      <th class="px-2 py-1.5 text-right">平均間隔</th>
      <th class="px-2 py-1.5 text-right">兩平倍數</th>
      <th class="px-2 py-1.5 text-right">官方稅前 / 稅後</th>
      <th class="px-2 py-1.5 text-right">稅後 EV%</th>
    </tr></thead><tbody>`;
    ["k1", "k2", "k3", "k4"].forEach((gk) => {
      const sp = specs[gk];
      const offTxt = sp.m39_gross !== null
        ? `NT$${fmtInt(sp.m39_gross)} (${sp.m39_gross_mult}x) / NT$${fmtInt(sp.m39_net)} (${sp.m39_net_mult}x)`
        : "無官方單球彩種";
      const evTxt = sp.m39_ev_aft_pct !== null ? `${sp.m39_ev_aft_pct}%` : "--";
      thHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60">
        <td class="sticky-col px-2 py-1.5 font-bold">${escHtml(sp.label)}</td>
        <td class="px-2 py-1.5 text-right font-mono">${fmtProbPct(sp.prob_pct, sp.k)}</td>
        <td class="px-2 py-1.5 text-right font-mono">${sp.avg_gap_draws} 期</td>
        <td class="px-2 py-1.5 text-right font-mono font-bold text-amber-600 dark:text-amber-300">${sp.breakeven_mult}x</td>
        <td class="px-2 py-1.5 text-right font-mono">${escHtml(offTxt)}</td>
        <td class="px-2 py-1.5 text-right font-mono text-rose-600 dark:text-rose-400">${escHtml(evTxt)}</td>
      </tr>`;
    });
    thHtml += `<tr class="border-t-2 border-slate-300/70 dark:border-slate-700 bg-sky-500/5">
      <td class="sticky-col px-2 py-1.5 font-bold">對照｜今彩 539（NT$${d539.cost}）</td>
      <td class="px-2 py-1.5 text-right font-mono leading-tight"><span class="block">中2 ${d539.match_probs_pct["2"].toFixed(2)}%・中3 ${d539.match_probs_pct["3"].toFixed(2)}%</span><span class="block text-[10px] text-slate-400">中4 ${d539.match_probs_pct["4"].toFixed(3)}%・中5 ${d539.match_probs_pct["5"].toFixed(5)}%</span></td>
      <td class="px-2 py-1.5 text-right font-mono">任一獎 ${d539.any_prize_pct.toFixed(2)}%</td>
      <td class="px-2 py-1.5 text-right font-mono">--</td>
      <td class="px-2 py-1.5 text-right font-mono">固定獎（頭獎2,400萬均分）</td>
      <td class="px-2 py-1.5 text-right font-mono text-rose-600 dark:text-rose-400 leading-tight"><span class="block">${d539.ev_aft_pct}%</span><span class="block text-[10px] text-slate-400">稅前 ${d539.ev_pre_pct}%</span></td>
    </tr></tbody>`;
    document.getElementById("kbTheoryTable").innerHTML = thHtml;

    renderKballLeaderboard();
    renderKballSimulator();
    renderKballRankings();
  }

  function renderKballLeaderboard() {
    const kb = state.summary?.kball_lab;
    if (!kb) return;
    const isFull = state.kbWin === "full";
    document.getElementById("kbWinFull").className = `px-2.5 py-1 rounded-md ${isFull ? "bg-sky-600 text-white" : "text-slate-600 dark:text-slate-300"}`;
    document.getElementById("kbWin1y").className = `px-2.5 py-1 rounded-md ${!isFull ? "bg-sky-600 text-white" : "text-slate-600 dark:text-slate-300"}`;

    const gameNames = [["k1", "單球"], ["k2", "二合"], ["k3", "三合"], ["k4", "四合"]];
    document.getElementById("kbGameBtns").innerHTML = gameNames.map(([gk, lbl]) => {
      const active = state.kbGame === gk;
      return `<button type="button" data-kb-game="${gk}" class="px-2.5 py-1 rounded-lg text-xs font-semibold ${active ? "bg-sky-600 text-white" : "lab-subtle text-slate-600 dark:text-slate-300"}">${escHtml(lbl)}</button>`;
    }).join("");

    const tiers = kb.tiers[state.kbGame] || [];
    if (!tiers.some((t) => t.key === state.kbTier)) state.kbTier = tiers[0]?.key || "k1_top1";
    document.getElementById("kbTierBtns").innerHTML = tiers.map((t) => {
      const active = state.kbTier === t.key;
      return `<button type="button" data-kb-tier="${escHtml(t.key)}" class="px-2 py-1 rounded-lg text-[11px] font-semibold ${active ? "bg-indigo-600 text-white" : "lab-subtle text-slate-600 dark:text-slate-300"}">${escHtml(t.label)}</button>`;
    }).join("");

    const fdr = kb.fdr_summary[state.kbWin];
    document.getElementById("kbFdrBadge").textContent = `FDR 存活 ${fdr.fdr_survivors}/${fdr.total_tests}（未校正 ${fdr.raw_p_lt_005}，預期 ${fdr.expected_fp_null}）`;
    document.getElementById("kbFdrBadge").className = `text-xs font-mono px-2 py-0.5 rounded ${fdr.fdr_survivors > 0 ? "badge-bad" : "badge-ok"}`;

    const winMeta = kb.windows[state.kbWin];
    const sp = kb.specs[state.kbGame];
    const tierMeta = tiers.find((t) => t.key === state.kbTier) || tiers[0];
    document.getElementById("kbBenchMeta").textContent = `${winMeta.label}（${winMeta.start_date}～${winMeta.end_date}）｜${sp.short} ${tierMeta.label}｜理論單注 ${fmtProbPct(tierMeta.theo_rate_pct, sp.k)}｜理論有中期數 ${fmtProbPct(tierMeta.theo_any_pct, sp.k === 4 ? 3 : 2)}`;

    const stratMap = Object.fromEntries((kb.strategies || []).map((s) => [s.key, s]));
    const rows = (kb.backtest[state.kbWin][state.kbTier] || []).slice().sort((a, b) => b.rate_pct - a.rate_pct);
    const c = chartColors();
    const theo = tierMeta.theo_rate_pct;

    makeChart("kbBenchChart", {
      type: "bar",
      data: {
        labels: rows.map((r) => stratMap[r.m]?.short || r.m),
        datasets: [
          {
            label: "實測單注命中率 %",
            data: rows.map((r) => r.rate_pct),
            backgroundColor: rows.map((r) => r.m === "R0_Random_Seed" ? c.slate : r.m === "M8_PairTriple_Cooc" ? c.amber : r.fdr_sig ? c.rose : c.sky),
            borderRadius: 5,
          },
          {
            type: "line",
            label: `超幾何理論天花板 ${fmtProbPct(theo, sp.k)}`,
            data: rows.map(() => theo),
            borderColor: c.rose,
            borderDash: [6, 4],
            borderWidth: 2,
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: c.text, font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
          y: {
            beginAtZero: true,
            ticks: { color: c.text, font: { size: 10 }, callback: (v) => `${Number(v).toFixed(sp.k === 4 ? 3 : sp.k === 3 ? 2 : 1)}%` },
            grid: { color: c.grid },
          },
        },
      },
    });

    let tbl = `<thead><tr>
      <th class="sticky-col px-2 py-1.5 text-left">策略</th>
      <th class="px-2 py-1.5 text-right">單注命中率</th>
      <th class="px-2 py-1.5 text-right">命中/總注</th>
      <th class="px-2 py-1.5 text-right">95% CI</th>
      <th class="px-2 py-1.5 text-right">有中期數率</th>
      <th class="px-2 py-1.5 text-right">p / FDR</th>
      <th class="px-2 py-1.5 text-right">最長連槓</th>
      <th class="px-2 py-1.5 text-right">打平需倍數</th>
      <th class="px-2 py-1.5 text-right">官方稅後ROI</th>
    </tr></thead><tbody>`;
    rows.forEach((r) => {
      const sInfo = stratMap[r.m] || { label: r.m, short: r.m };
      const fullSuffix = sInfo.label.replace(/^M\d+\s+|^R\d+\s+/, "");
      const fdrTag = r.m === "R0_Random_Seed"
        ? `<span class="text-slate-400">基準對照</span>`
        : r.fdr_sig
          ? `<span class="px-1 py-0.5 rounded text-[10px] font-bold badge-bad">顯著</span>`
          : `<span class="text-slate-400">q=${r.q_value !== null ? r.q_value.toFixed(2) : "--"}</span>`;
      const beTxt = r.be_mult !== null ? `${r.be_mult.toLocaleString("zh-TW")}x` : "∞(0中)";
      const roiTxt = r.aft_roi !== null ? fmtPct(r.aft_roi) : "--";
      tbl += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60 ${r.m === "R0_Random_Seed" ? "bg-slate-500/5" : ""}">
        <td class="sticky-col px-2 py-1.5 font-semibold">${escHtml(sInfo.short)} <span class="hidden sm:inline text-[10px] text-slate-400 font-normal">${escHtml(fullSuffix)}</span></td>
        <td class="px-2 py-1.5 text-right font-mono font-bold">${fmtProbPct(r.rate_pct, sp.k)}</td>
        <td class="px-2 py-1.5 text-right font-mono">${fmtInt(r.hits)}/${fmtInt(r.total_bets)}</td>
        <td class="px-2 py-1.5 text-right font-mono text-slate-500">[${r.ci_pct[0].toFixed(sp.k === 4 ? 3 : 2)}, ${r.ci_pct[1].toFixed(sp.k === 4 ? 3 : 2)}]</td>
        <td class="px-2 py-1.5 text-right font-mono">${fmtProbPct(r.any_pct, sp.k === 4 ? 3 : 2)}</td>
        <td class="px-2 py-1.5 text-right font-mono">${r.p_value.toFixed(4)} / ${fdrTag}</td>
        <td class="px-2 py-1.5 text-right font-mono">${fmtInt(r.max_ls)} 期</td>
        <td class="px-2 py-1.5 text-right font-mono">${beTxt}</td>
        <td class="px-2 py-1.5 text-right font-mono ${r.aft_roi !== null && r.aft_roi < 0 ? "text-rose-500" : ""}">${roiTxt}</td>
      </tr>`;
    });
    tbl += `</tbody>`;
    document.getElementById("kbLeaderboardTable").innerHTML = tbl;
  }

  function renderKballSimulator() {
    const kb = state.summary?.kball_lab;
    if (!kb) return;
    const k = state.kbSimGame;
    const sp = kb.specs[`k${k}`];

    document.getElementById("kbSimGameBtns").innerHTML = [[1, "單球"], [2, "二合"], [3, "三合"], [4, "四合"]].map(([kv, lbl]) => {
      const active = k === kv;
      return `<button type="button" data-kb-sim-game="${kv}" class="px-2.5 py-1 rounded-lg text-xs font-semibold ${active ? "bg-sky-600 text-white" : "lab-subtle text-slate-600 dark:text-slate-300"}">${escHtml(lbl)}</button>`;
    }).join("");

    const slider = document.getElementById("kbSimMSlider");
    slider.min = String(k);
    if (state.kbSimM < k) state.kbSimM = k;
    slider.value = String(state.kbSimM);
    document.getElementById("kbSimMLabel").textContent = `m = ${state.kbSimM}（${fmtInt(combJs(state.kbSimM, k))} 注）`;

    const stakeInput = document.getElementById("kbSimStakeInput");
    if (document.activeElement !== stakeInput) stakeInput.value = String(state.kbSimStake);
    const multInput = document.getElementById("kbSimMultInput");
    if (document.activeElement !== multInput) multInput.value = String(state.kbSimMult);
    const drawsInput = document.getElementById("kbSimDrawsInput");
    if (document.activeElement !== drawsInput) drawsInput.value = String(state.kbSimDraws);

    const wMet = calcKballWheelMetricsJs(k, state.kbSimM, state.kbSimStake, state.kbSimMult);
    const d1 = calcMultiDrawDistJs(k, k, state.kbSimStake, state.kbSimMult, state.kbSimDraws);
    // Guard sparse convolution cap for extreme k=4 large m by capping horizon math neatly when bets > 1500
    const dM = wMet.bets <= 1500
      ? calcMultiDrawDistJs(k, state.kbSimM, state.kbSimStake, state.kbSimMult, state.kbSimDraws)
      : null;

    const banner = document.getElementById("kbBreakevenBanner");
    if (wMet.isNegativeEv) {
      const liftTxt = Number.isFinite(wMet.neededLiftToBreakEven) ? `${wMet.neededLiftToBreakEven.toFixed(2)} 倍` : "無法打平";
      banner.className = "rounded-xl p-3 text-xs sm:text-sm font-medium border border-rose-500/40 bg-rose-500/10 text-rose-800 dark:text-rose-200";
      banner.innerHTML = `<strong>紅燈（負期望值）：</strong>實拿淨倍數 <code>${wMet.netMult}x</code> 低於數學損益兩平門檻 <code>${sp.breakeven_mult}x</code>。<strong>EV = ${wMet.evPct.toFixed(2)}%</strong>（每投入 NT$100 理論損耗 <strong>NT$${wMet.lossPer100.toFixed(2)}</strong>），需比物理隨機準 <strong>${liftTxt}</strong> 才能打平；<strong>且包牌球數 m 無論怎麼調整，EV% 恆定不變！</strong>`;
    } else if (Math.abs(wMet.evPct) < 0.05) {
      banner.className = "rounded-xl p-3 text-xs sm:text-sm font-medium border border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-200";
      banner.innerHTML = `<strong>黃燈（損益兩平邊緣）：</strong>實拿淨倍數 <code>${wMet.netMult}x</code> 幾乎等於理論門檻 <code>${sp.breakeven_mult}x</code>（EV = ${wMet.evPct.toFixed(2)}%），長期期望損益為 0。`;
    } else {
      banner.className = "rounded-xl p-3 text-xs sm:text-sm font-medium border border-emerald-500/40 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200";
      banner.innerHTML = `<strong>綠燈（敏感度測試為正 EV）：</strong>實拿淨倍數 <code>${wMet.netMult}x</code> 高於理論門檻 <code>${sp.breakeven_mult}x</code>（EV = +${wMet.evPct.toFixed(2)}%），僅作純數學假設展示，現實官方獎金均低於門檻。`;
    }

    const pos1 = `${d1.probPositivePct.toFixed(2)}%`;
    const posM = dM ? `${dM.probPositivePct.toFixed(2)}%` : "注數過大";
    document.getElementById("kbSimKpis").innerHTML = `
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500 dark:text-slate-400">單期成本（m=${wMet.m}）</div><div class="text-base font-extrabold tabular-nums">NT$${fmtInt(wMet.costPerDraw)}</div><div class="text-[10px] text-slate-400">${fmtInt(wMet.bets)} 注 × NT$${fmtInt(wMet.stake)}</div></div>
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500 dark:text-slate-400">當期至少中 1 注率</div><div class="text-base font-extrabold tabular-nums">${fmtProbPct(wMet.anyHitPct, k === 4 && wMet.m < 8 ? 3 : 2)}</div><div class="text-[10px] text-slate-400">期望中獎 ${wMet.expHits.toFixed(4)} 注</div></div>
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500 dark:text-slate-400">${state.kbSimDraws} 期正報酬機率（1注 vs m球）</div><div class="text-base font-extrabold tabular-nums">${pos1} <span class="text-slate-400 text-xs">→</span> <span class="${dM && dM.probPositivePct < d1.probPositivePct ? "text-rose-500" : ""}">${posM}</span></div><div class="text-[10px] text-slate-400">包越多波動越小，負 EV 更穩定縮水</div></div>
      <div class="lab-subtle rounded-lg p-2.5"><div class="text-slate-500 dark:text-slate-400">${state.kbSimDraws} 期預期淨損益</div><div class="text-base font-extrabold tabular-nums">${dM ? fmtTwd(dM.expNet) : fmtTwd(d1.expNet * wMet.bets)}</div><div class="text-[10px] text-slate-400">總投入 NT$${fmtInt(wMet.costPerDraw * state.kbSimDraws)}</div></div>
    `;

    // Chart 1: Dual-axis Hit% vs Cost Multiple (m=1..20)
    const c = chartColors();
    const curve = kb.wheel_curves[`k${k}`] || [];
    const keyM = new Set([1, 5, 10, 20, state.kbSimM]);
    makeChart("kbWheelDualChart", {
      type: "line",
      data: {
        labels: curve.map((pt) => `${pt.m}`),
        datasets: [
          {
            label: "當期至少中 1 注機率 %",
            data: curve.map((pt) => pt.p),
            borderColor: c.sky,
            backgroundColor: "transparent",
            borderWidth: 2.2,
            yAxisID: "y",
            pointRadius: curve.map((pt) => (pt.m === state.kbSimM ? 6 : keyM.has(pt.m) ? 3.5 : 1.5)),
            pointBackgroundColor: curve.map((pt) => (pt.m === state.kbSimM ? c.amber : c.sky)),
          },
          {
            label: "單期成本倍數（注數）",
            data: curve.map((pt) => pt.b),
            borderColor: c.rose,
            backgroundColor: "transparent",
            borderDash: [5, 4],
            borderWidth: 2,
            yAxisID: "y1",
            pointRadius: curve.map((pt) => (pt.m === state.kbSimM ? 6 : keyM.has(pt.m) ? 3.5 : 1.5)),
            pointBackgroundColor: curve.map((pt) => (pt.m === state.kbSimM ? c.amber : c.rose)),
          },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { labels: { color: c.text, font: { size: 10 } } } },
        scales: {
          x: { title: { display: true, text: "包球數 m", color: c.text, font: { size: 10 } }, ticks: { color: c.text, font: { size: 10 } }, grid: { display: false } },
          y: { type: "linear", position: "left", beginAtZero: true, max: 100, ticks: { color: c.sky, font: { size: 10 }, callback: (v) => `${v}%` }, grid: { color: c.grid } },
          y1: { type: k >= 3 ? "logarithmic" : "linear", position: "right", min: k >= 3 ? 1 : 0, ticks: { color: c.rose, font: { size: 10 }, callback: (v) => `${v}注` }, grid: { drawOnChartArea: false } },
        },
      },
    });

    // Chart 2: T-draw ROI% expected line + 5%..95% band (1-bet vs wheel-m)
    const labels2 = d1.series.map((x) => `${x.t}期`);
    const ds2 = [
      { label: "期望 ROI%（恆定不變）", data: d1.series.map((x) => Number(x.expRoiPct.toFixed(1))), borderColor: c.amber, borderWidth: 2, pointRadius: 0 },
      { label: "單買1注 95%分位", data: d1.series.map((x) => Number(x.q95RoiPct.toFixed(1))), borderColor: c.slate, borderDash: [4, 3], borderWidth: 1.4, pointRadius: 0 },
      { label: "單買1注 5%分位", data: d1.series.map((x) => Number(x.q05RoiPct.toFixed(1))), borderColor: c.slate, borderDash: [4, 3], borderWidth: 1.4, pointRadius: 0 },
    ];
    if (dM) {
      ds2.push(
        { label: `包m=${state.kbSimM} 95%分位`, data: dM.series.map((x) => Number(x.q95RoiPct.toFixed(1))), borderColor: c.sky, borderWidth: 1.8, pointRadius: 0 },
        { label: `包m=${state.kbSimM} 5%分位`, data: dM.series.map((x) => Number(x.q05RoiPct.toFixed(1))), borderColor: c.sky, borderWidth: 1.8, pointRadius: 0 }
      );
    }
    makeChart("kbHorizonBandChart", {
      type: "line",
      data: { labels: labels2, datasets: ds2 },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { labels: { color: c.text, boxWidth: 10, font: { size: 9.5 } } } },
        scales: {
          x: { ticks: { color: c.text, font: { size: 10 }, maxTicksLimit: 6 }, grid: { display: false } },
          y: { ticks: { color: c.text, font: { size: 10 }, callback: (v) => `${v}%` }, grid: { color: c.grid } },
        },
      },
    });
  }

  function renderKballRankings() {
    const kb = state.summary?.kball_lab;
    if (!kb) return;
    const nr = kb.next_rankings;
    const isM7 = state.kbRankMode === "m7";
    document.getElementById("kbRankM7").className = `px-2.5 py-1 rounded-md ${isM7 ? "bg-sky-600 text-white" : "text-slate-600 dark:text-slate-300"}`;
    document.getElementById("kbRankCooc").className = `px-2.5 py-1 rounded-md ${!isM7 ? "bg-sky-600 text-white" : "text-slate-600 dark:text-slate-300"}`;
    const a = nr.anchors;
    document.getElementById("kbRankNote").textContent =
      `僅供歷史分佈觀察｜盲測實績：M7 單球 Top-1 ${a.m7_k1_top1_pct}%（理論 12.82%）、二合 M7 ${a.m7_k2_w5_pct}% / M8 共現 ${a.m8_k2_top10_pct}%（理論 1.35%）、三合 M7 ${a.m7_k3_w5_pct}% / M8 共現 ${a.m8_k3_top10_pct}%（理論 0.11%）。`;

    // Single ball Top-10
    let sHtml = `<table class="table-sticky text-xs tabular-nums"><thead><tr><th class="sticky-col px-2 py-1 text-left">球號</th><th class="px-2 py-1 text-right">M7分</th><th class="px-2 py-1 text-right">遺漏</th><th class="px-2 py-1 text-right">近30期</th><th class="px-2 py-1 text-right">全史%</th></tr></thead><tbody>`;
    (nr.k1_top10 || []).forEach((r) => {
      sHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60"><td class="sticky-col px-2 py-1">${ballPillHtml(r.ball, true)}</td><td class="px-2 py-1 text-right font-mono font-bold">${r.m7_pct}%</td><td class="px-2 py-1 text-right font-mono">${r.om}期</td><td class="px-2 py-1 text-right font-mono">${r.c30}</td><td class="px-2 py-1 text-right font-mono text-slate-500">${r.hist_pct}%</td></tr>`;
    });
    sHtml += `</tbody></table>`;
    document.getElementById("kbRankSingleBox").innerHTML = sHtml;

    // Pair Top-10
    const pairs = isM7 ? nr.k2_m7_top10 : nr.k2_cooc_top10;
    let pHtml = `<table class="table-sticky text-xs tabular-nums"><thead><tr><th class="sticky-col px-2 py-1 text-left">配對</th><th class="px-2 py-1 text-right">${isM7 ? "乘積" : "同開"}</th><th class="px-2 py-1 text-right">Lift</th><th class="px-2 py-1 text-right">沙盒</th></tr></thead><tbody>`;
    (pairs || []).forEach((r) => {
      const fill = r.balls.map(pad2).join(" ");
      pHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60"><td class="sticky-col px-2 py-1"><div class="flex gap-1">${r.balls.map((b) => ballPillHtml(b, true)).join("")}</div></td><td class="px-2 py-1 text-right font-mono">${isM7 ? `${r.score_pct}%` : `${r.cnt}次`}</td><td class="px-2 py-1 text-right font-mono">${r.lift}x</td><td class="px-2 py-1 text-right"><button type="button" data-kball-sandbox="${escHtml(fill)}" class="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 border border-sky-500/30 text-[10px] font-bold">對獎</button></td></tr>`;
    });
    pHtml += `</tbody></table>`;
    document.getElementById("kbRankPairBox").innerHTML = pHtml;

    // Triple Top-10
    const trips = isM7 ? nr.k3_m7_top10 : nr.k3_cooc_top10;
    let tHtml = `<table class="table-sticky text-xs tabular-nums"><thead><tr><th class="sticky-col px-2 py-1 text-left">三碼</th><th class="px-2 py-1 text-right">${isM7 ? "乘積" : "同開"}</th><th class="px-2 py-1 text-right">Lift</th><th class="px-2 py-1 text-right">沙盒</th></tr></thead><tbody>`;
    (trips || []).forEach((r) => {
      const fill = r.balls.map(pad2).join(" ");
      tHtml += `<tr class="border-t border-slate-200/60 dark:border-slate-800/60"><td class="sticky-col px-2 py-1"><div class="flex gap-1">${r.balls.map((b) => ballPillHtml(b, true)).join("")}</div></td><td class="px-2 py-1 text-right font-mono">${isM7 ? `${r.score_pct}%` : `${r.cnt}次`}</td><td class="px-2 py-1 text-right font-mono">${r.lift}x</td><td class="px-2 py-1 text-right"><button type="button" data-kball-sandbox="${escHtml(fill)}" class="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-700 dark:text-sky-300 border border-sky-500/30 text-[10px] font-bold">對獎</button></td></tr>`;
    });
    tHtml += `</tbody></table>`;
    document.getElementById("kbRankTripleBox").innerHTML = tHtml;
  }

  function renderSandboxGrid() {
    const grid = document.getElementById("sbFilterGrid");
    let html = "";
    for (let b = 1; b <= 39; b++) {
      const cls = state.sbMust.has(b) ? "state-must" : state.sbKill.has(b) ? "state-kill" : "";
      html += `<button type="button" data-sb-ball="${b}" class="pick-ball ${cls}" aria-label="號碼 ${pad2(b)}">${pad2(b)}</button>`;
    }
    grid.innerHTML = html;
  }

  function renderSandboxQuickButtons() {
    const qBox = document.getElementById("hcQuickLoad");
    const tks = state.summary?.daily5?.tickets || [];
    qBox.innerHTML = tks.map((tk) => `<button type="button" data-hc-fill="${escHtml(tk.numbers.map(pad2).join(" "))}" class="px-2 py-1 rounded-lg lab-subtle hover:border-sky-500 font-mono text-[11px]">載入第 ${tk.index} 組</button>`).join("");
  }

  function renderActiveTab() {
    const t = state.activeTab;
    TAB_ORDER.forEach((name) => {
      const btn = document.getElementById(`tab-${name}`);
      const panel = document.getElementById(`panel-${name}`);
      const sel = name === t;
      if (btn) btn.setAttribute("aria-selected", sel ? "true" : "false");
      if (panel) panel.hidden = !sel;
    });
    if (!state.summary) return;
    if (state.renderedTabs.has(t)) return;
    state.renderedTabs.add(t);
    if (t === "overview") renderOverview();
    else if (t === "folk") renderFolk();
    else if (t === "universe") renderUniverse();
    else if (t === "arena") renderArena();
    else if (t === "kball") renderKball();
    else if (t === "crowding") renderCrowding();
    else if (t === "sandbox") { renderSandboxGrid(); renderSandboxQuickButtons(); }
  }

  function switchTab(tabName) {
    if (!VALID_TABS.has(tabName)) return;
    state.activeTab = tabName;
    if (typeof window !== "undefined" && window.history?.replaceState) {
      const url = new URL(window.location.href);
      url.searchParams.set("tab", tabName);
      window.history.replaceState({}, "", url.toString());
    }
    renderActiveTab();
  }

  /* ---------------- Event Binding ---------------- */
  function bindControls() {
    document.getElementById("themeToggleBtn")?.addEventListener("click", () => {
      applyTheme(isDark() ? "light" : "dark");
    });

    const dlg = document.getElementById("methodDialog");
    document.getElementById("methodBtn")?.addEventListener("click", () => {
      if (dlg && typeof dlg.showModal === "function") dlg.showModal();
    });
    // Light-dismiss fallback for browsers without closedby
    if (dlg && typeof HTMLDialogElement !== "undefined" && !("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (ev) => {
        const r = dlg.getBoundingClientRect();
        return ev.clientX < r.left || ev.clientX > r.right || ev.clientY < r.top || ev.clientY > r.bottom;
      };
      let pressedOut = false;
      dlg.addEventListener("pointerdown", (ev) => { pressedOut = outside(ev); });
      dlg.addEventListener("pointerup", (ev) => { if (pressedOut && outside(ev)) dlg.close(); });
    }

    // Tab buttons
    document.getElementById("mainTablist")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-tab]");
      if (btn) switchTab(btn.getAttribute("data-tab"));
    });

    // Overview copy all & copy individual
    document.getElementById("copyAll5Btn")?.addEventListener("click", () => {
      const d5 = state.summary?.daily5;
      if (!d5) return;
      const text = [`今彩 539 第 ${d5.next_draw.period} 期（${d5.next_draw.date}）研究參考 5 組`]
        .concat(d5.tickets.map((t) => `${t.index}. ${t.numbers.map(pad2).join(" ")} — ${t.engine_tag}`))
        .join("\n");
      copyTextSafe(text, "已複製全部 5 組選號");
    });

    document.getElementById("daily5Cards")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-copy-ticket]");
      if (btn) copyTextSafe(btn.getAttribute("data-copy-ticket"), `已複製：${btn.getAttribute("data-copy-ticket")}`);
    });

    document.getElementById("btRange1y")?.addEventListener("click", () => { state.btRange = "1y"; renderDaily5Backtest(); });
    document.getElementById("btRangeFull")?.addEventListener("click", () => { state.btRange = "full"; renderDaily5Backtest(); });

    // Universe interactions
    document.getElementById("combMetricBtns")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-comb-metric]");
      if (btn) {
        state.combMetric = btn.getAttribute("data-comb-metric");
        renderUniverse();
      }
    });
    document.getElementById("universeWindowSelect")?.addEventListener("change", (ev) => {
      state.universeWindow = ev.target.value;
      renderUniverseWindow();
    });
    document.getElementById("ballUniverseTable")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-usort]");
      if (btn) {
        const col = btn.getAttribute("data-usort");
        if (state.universeSort.col === col) state.universeSort.dir *= -1;
        else { state.universeSort.col = col; state.universeSort.dir = col === "ball" ? 1 : -1; }
        renderUniverseWindow();
      }
    });

    // Arena interactions
    document.getElementById("eqTaxPre")?.addEventListener("click", () => { state.eqTax = "pre"; renderArenaEquity(); });
    document.getElementById("eqTaxPost")?.addEventListener("click", () => { state.eqTax = "post"; renderArenaEquity(); });
    document.getElementById("yearlyModelSelect")?.addEventListener("change", (ev) => {
      state.yearlyModel = ev.target.value;
      renderArenaYearly();
    });

    // kball interactions
    document.getElementById("kbWinFull")?.addEventListener("click", () => { state.kbWin = "full"; renderKballLeaderboard(); });
    document.getElementById("kbWin1y")?.addEventListener("click", () => { state.kbWin = "1y"; renderKballLeaderboard(); });
    document.getElementById("kbGameBtns")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-kb-game]");
      if (btn) {
        state.kbGame = btn.getAttribute("data-kb-game");
        const firstTier = state.summary?.kball_lab?.tiers?.[state.kbGame]?.[0]?.key;
        if (firstTier) state.kbTier = firstTier;
        renderKballLeaderboard();
      }
    });
    document.getElementById("kbTierBtns")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-kb-tier]");
      if (btn) {
        state.kbTier = btn.getAttribute("data-kb-tier");
        renderKballLeaderboard();
      }
    });
    document.getElementById("kbSimGameBtns")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-kb-sim-game]");
      if (btn) {
        const kv = Number(btn.getAttribute("data-kb-sim-game")) || 1;
        state.kbSimGame = kv;
        if (state.kbSimM < kv) state.kbSimM = kv;
        state.kbSimMult = KBALL_OFFICIAL_NET_MULT[kv] || 7.8;
        renderKballSimulator();
      }
    });
    document.getElementById("kbSimMSlider")?.addEventListener("input", (ev) => {
      state.kbSimM = Number(ev.target.value) || state.kbSimGame;
      renderKballSimulator();
    });
    document.getElementById("kbSimQuickM")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-kb-quick-m]");
      if (btn) {
        state.kbSimM = Math.max(state.kbSimGame, Number(btn.getAttribute("data-kb-quick-m")) || 1);
        renderKballSimulator();
      }
    });
    document.getElementById("kbSimStakeInput")?.addEventListener("input", (ev) => {
      const v = Number(ev.target.value);
      if (Number.isFinite(v) && v >= 1) { state.kbSimStake = Math.min(10000, v); renderKballSimulator(); }
    });
    document.getElementById("kbSimMultInput")?.addEventListener("input", (ev) => {
      const v = Number(ev.target.value);
      if (Number.isFinite(v) && v >= 0) { state.kbSimMult = Math.min(50000, v); renderKballSimulator(); }
    });
    document.getElementById("kbSimDrawsInput")?.addEventListener("input", (ev) => {
      const v = Number(ev.target.value);
      if (Number.isFinite(v) && v >= 10) { state.kbSimDraws = Math.min(300, Math.round(v)); renderKballSimulator(); }
    });
    document.getElementById("kbPresetOfficialBtn")?.addEventListener("click", () => {
      const k = state.kbSimGame;
      const sp = state.summary?.kball_lab?.specs?.[`k${k}`];
      state.kbSimMult = sp?.m39_net_mult ?? KBALL_OFFICIAL_NET_MULT[k];
      state.kbSimStake = 25;
      if (k === 1) showToast("單球無官方彩種，已套用理論基準 7.8x");
      renderKballSimulator();
    });
    document.getElementById("kbPresetBreakevenBtn")?.addEventListener("click", () => {
      const k = state.kbSimGame;
      const sp = state.summary?.kball_lab?.specs?.[`k${k}`];
      state.kbSimMult = sp ? sp.breakeven_mult : (1 / (combJs(5, k) / combJs(39, k)));
      renderKballSimulator();
    });
    document.getElementById("kbRankM7")?.addEventListener("click", () => { state.kbRankMode = "m7"; renderKballRankings(); });
    document.getElementById("kbRankCooc")?.addEventListener("click", () => { state.kbRankMode = "cooc"; renderKballRankings(); });
    document.getElementById("panel-kball")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-kball-sandbox]");
      if (!btn) return;
      const ballsStr = btn.getAttribute("data-kball-sandbox") || "";
      const hcInput = document.getElementById("hcInput");
      if (hcInput) hcInput.value = ballsStr;
      switchTab("sandbox");
      document.getElementById("hcRunBtn")?.click();
    });

    // Crowding live calculator
    document.getElementById("crowdCalcBtn")?.addEventListener("click", () => {
      const raw = document.getElementById("crowdCalcInput").value;
      const parsed = parseBallsInput(raw, 5, 5);
      const out = document.getElementById("crowdCalcResult");
      if (!parsed.ok) {
        out.innerHTML = `<span class="text-rose-500 font-bold">${escHtml(parsed.error)}</span>`;
        return;
      }
      const f = computeTicketFeaturesJs(parsed.numbers);
      const sc = calcAntiCrowdScoreJs(parsed.numbers, state.summary?.crowding?.anti_crowd_model, state.summary?.latest_draw?.numbers);
      const tag = sc >= 65 ? "反擁擠孤狼（均分風險低）" : sc >= 40 ? "大眾中性區" : "高度擁擠（易撞生日/連號）";
      out.innerHTML = `
        <div class="flex items-center gap-2 flex-wrap">${parsed.numbers.map((b) => ballPillHtml(b, true)).join("")}<span class="font-extrabold text-base ml-1">${sc.toFixed(1)} / 100</span><span class="px-2 py-0.5 rounded text-[11px] font-bold ${sc >= 65 ? "badge-ok" : sc >= 40 ? "badge-warn" : "badge-bad"}">${tag}</span></div>
        <div class="text-slate-500 dark:text-slate-400 font-mono">生日號 ${f.birthday_count}/5｜32–39 高號 ${f.high_32_39_count}｜連號 ${f.consec_pairs}｜AC ${f.ac_value}｜7/8幸運尾 ${f.lucky_tail_78_count}｜和值 ${f.sum}</div>
      `;
    });

    // Sandbox filter grid
    document.getElementById("sbFilterGrid")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-sb-ball]");
      if (!btn) return;
      const b = Number(btn.getAttribute("data-sb-ball"));
      if (state.sbMust.has(b)) {
        state.sbMust.delete(b);
        state.sbKill.add(b);
      } else if (state.sbKill.has(b)) {
        state.sbKill.delete(b);
      } else if (state.sbMust.size < 5) {
        state.sbMust.add(b);
      } else {
        state.sbKill.add(b);
      }
      renderSandboxGrid();
    });

    document.getElementById("sbResetBtn")?.addEventListener("click", () => {
      state.sbMust.clear();
      state.sbKill.clear();
      document.getElementById("sbSumMin").value = "70";
      document.getElementById("sbSumMax").value = "130";
      document.getElementById("sbOddSel").value = "2,3";
      document.getElementById("sbAcMin").value = "4";
      document.getElementById("sbTailMin").value = "4";
      document.getElementById("sbFilterStatus").textContent = "已重設條件。";
      document.getElementById("sbWheelResults").innerHTML = "";
      renderSandboxGrid();
    });

    function runFilterCalc(genWheel = false) {
      const opts = {
        must: [...state.sbMust],
        kill: [...state.sbKill],
        sumMin: Number(document.getElementById("sbSumMin").value),
        sumMax: Number(document.getElementById("sbSumMax").value),
        oddAllowed: document.getElementById("sbOddSel").value,
        acMin: Number(document.getElementById("sbAcMin").value),
        tailMin: Number(document.getElementById("sbTailMin").value),
        collectCap: genWheel ? 1500 : 10,
      };
      const t0 = performance.now ? performance.now() : Date.now();
      const res = evaluateFilterSpace(opts);
      const ms = Math.round((performance.now ? performance.now() : Date.now()) - t0);
      document.getElementById("sbFilterStatus").textContent = `剩餘 ${fmtInt(res.totalMatching)} / 575,757 組（${res.pctOfAll.toFixed(2)}%，耗時 ${ms}ms）`;
      if (genWheel) {
        const k = Number(document.getElementById("sbWheelCount").value) || 5;
        const tks = generateWheelTickets(res.validCombosForWheel, k, state.summary?.crowding?.anti_crowd_model, state.summary?.latest_draw?.numbers);
        document.getElementById("sbWheelResults").innerHTML = tks.length
          ? tks.map((tk, i) => {
              const f = computeTicketFeaturesJs(tk);
              const acSc = calcAntiCrowdScoreJs(tk, state.summary?.crowding?.anti_crowd_model, state.summary?.latest_draw?.numbers);
              return `<div class="lab-subtle rounded-xl p-2.5 space-y-1.5"><div class="flex justify-between text-[11px] font-bold"><span>互補組 #${i + 1}</span><span class="font-mono text-emerald-500">反擁擠 ${acSc}</span></div><div class="flex gap-1">${tk.map((b) => ballPillHtml(b, true)).join("")}</div><div class="text-[10px] font-mono text-slate-500">和${f.sum} 奇偶${f.odd_count}:${f.even_count} AC${f.ac_value} ${f.distinct_tails}尾</div></div>`;
            }).join("")
          : `<div class="text-xs text-rose-500 font-bold">目前條件過嚴，無符合組合可產生。</div>`;
      }
    }

    document.getElementById("sbCalcBtn")?.addEventListener("click", () => runFilterCalc(false));
    document.getElementById("sbGenWheelBtn")?.addEventListener("click", () => runFilterCalc(true));

    // Full-history prize checker
    document.getElementById("hcQuickLoad")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-hc-fill]");
      if (btn) document.getElementById("hcInput").value = btn.getAttribute("data-hc-fill");
    });

    document.getElementById("hcRunBtn")?.addEventListener("click", async () => {
      const parsed = parseBallsInput(document.getElementById("hcInput").value, 2, 5);
      const out = document.getElementById("hcResultBox");
      if (!parsed.ok) {
        out.innerHTML = `<span class="text-rose-500 font-bold">${escHtml(parsed.error)}</span>`;
        return;
      }
      out.textContent = "載入全歷史開獎資料並對獎中...";
      const rows = await ensureCompactDraws();
      if (!rows.length) {
        out.innerHTML = `<span class="text-rose-500 font-bold">無法取得歷史開獎檔案。</span>`;
        return;
      }
      const bt = backtestNumbersAgainstCompact(parsed.numbers, rows);
      const srcNote = state.compactSource === "live_full" ? "全歷史完整庫" : "離線備援近 400 期";
      const tierBadges = bt.isM39
        ? `<span class="px-2 py-1 rounded lab-card font-mono">${bt.k}合命中：<strong>${bt.counts[bt.k]}</strong> 次</span>`
        : `<span class="px-2 py-1 rounded lab-card font-mono">頭獎 ${bt.counts[5]}</span><span class="px-2 py-1 rounded lab-card font-mono">貳獎 ${bt.counts[4]}</span><span class="px-2 py-1 rounded lab-card font-mono">參獎 ${bt.counts[3]}</span><span class="px-2 py-1 rounded lab-card font-mono">肆獎 ${bt.counts[2]}</span>`;
      const hlRows = bt.highlights.map((h) => `<li class="flex items-center justify-between gap-2 font-mono text-[11px] border-t border-slate-200/50 dark:border-slate-800/50 py-1"><span>${escHtml(h.date)} (#${h.period})</span><span>${h.draw.map(pad2).join(" ")}</span><span class="font-bold text-amber-500">中${h.hits}碼 (NT$${fmtInt(h.prize)})</span></li>`).join("");
      out.innerHTML = `
        <div class="space-y-2.5">
          <div class="flex items-center gap-2 flex-wrap">${parsed.numbers.map((b) => ballPillHtml(b, true)).join("")}<span class="text-xs text-slate-500">${bt.isM39 ? "39 樂合彩基準" : "今彩 539"}｜${srcNote}共 ${fmtInt(bt.totalDraws)} 期</span></div>
          <div class="flex flex-wrap gap-2 text-xs">${tierBadges}</div>
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
            <div class="lab-card rounded-lg p-2"><div class="text-slate-500">總投入成本</div><div class="font-bold">NT$${fmtInt(bt.totalCost)}</div></div>
            <div class="lab-card rounded-lg p-2"><div class="text-slate-500">稅前淨損益</div><div class="font-bold">${fmtTwd(bt.pretaxNet)}</div></div>
            <div class="lab-card rounded-lg p-2"><div class="text-slate-500">稅後淨損益</div><div class="font-bold">${fmtTwd(bt.aftertaxNet)}</div></div>
            <div class="lab-card rounded-lg p-2"><div class="text-slate-500">稅後 ROI</div><div class="font-bold">${fmtPct(bt.aftertaxRoiPct)}</div></div>
          </div>
          ${hlRows ? `<div><div class="font-bold text-xs mb-1">最高命中紀錄（最多 15 筆）：</div><ul>${hlRows}</ul></div>` : `<div class="text-xs text-slate-500">無中 3 碼以上（或樂合彩全中）紀錄。</div>`}
        </div>`;
    });
  }

  async function init() {
    const savedTheme = safeGetStorage("tw_539_theme");
    if (savedTheme === "light" || savedTheme === "dark") {
      if (savedTheme === "light") document.documentElement.classList.remove("dark");
      else document.documentElement.classList.add("dark");
    }
    bindControls();
    const loaded = await loadSummaryData();
    state.summary = loaded.data;
    state.summarySource = loaded.source;
    if (!state.summary) {
      document.getElementById("headerMetaText").textContent = "載入資料失敗，請確認 data/summary_539.json";
      return;
    }
    state.activeTab = parseUrlTab(typeof window !== "undefined" ? window.location.search : "");
    renderHeader();
    renderActiveTab();
  }

  if (typeof document !== "undefined" && document.addEventListener) {
    document.addEventListener("DOMContentLoaded", init);
  }

  globalThis.__TW_539_TEST_API__ = {
    APP_VERSION,
    VALID_TABS: [...VALID_TABS],
    escHtml,
    safeHttpUrl,
    safeGetStorage,
    safeSetStorage,
    parseUrlTab,
    pad2,
    fmtTwd,
    fmtProbPct,
    combJs,
    calcAfterTax,
    calcKballWheelMetricsJs,
    calcMultiDrawDistJs,
    parseBallsInput,
    computeAcValue,
    computeTicketFeaturesJs,
    calcAntiCrowdScoreJs,
    evaluateFilterSpace,
    generateWheelTickets,
    backtestNumbersAgainstCompact,
    loadSummaryData,
    _getState: () => state,
  };
})();
