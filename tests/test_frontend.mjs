import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const indexHtml = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
const appJs = fs.readFileSync(path.join(ROOT, "assets/app.js"), "utf8");
const robotsTxt = fs.readFileSync(path.join(ROOT, "robots.txt"), "utf8");
const manifestJson = JSON.parse(fs.readFileSync(path.join(ROOT, "manifest.json"), "utf8"));
const agentsMd = fs.readFileSync(path.join(ROOT, "AGENTS.md"), "utf8");

function loadAppSandbox(storageSeed = {}) {
  const store = new Map(Object.entries(storageSeed));
  const writes = [];
  const noop = () => {};
  const makeEl = () => ({
    className: "",
    textContent: "",
    innerHTML: "",
    value: "",
    checked: false,
    style: {},
    open: false,
    options: [],
    classList: { add: noop, remove: noop, toggle: noop, contains: () => true },
    addEventListener: noop,
    querySelectorAll: () => [],
    getAttribute: () => "",
    setAttribute: noop,
    getContext: () => null,
  });
  const doc = {
    documentElement: { classList: { add: noop, remove: noop, contains: () => true } },
    getElementById: () => makeEl(),
    querySelector: () => makeEl(),
    querySelectorAll: () => [],
    addEventListener: noop,
    createElement: () => makeEl(),
  };
  const sandbox = {
    console, Math, Date, Number, String, Boolean, Array, Object, Set, Map, Uint8Array, Int32Array,
    URL, URLSearchParams, JSON, performance: { now: () => 0 }, setTimeout, clearTimeout,
    AbortController: class { constructor() { this.signal = {}; } abort() {} },
    window: {},
    document: doc,
    localStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => { writes.push([k, v]); store.set(k, v); },
    },
    fetch: async () => ({ ok: false }),
    Chart: undefined,
    lucide: undefined,
  };
  sandbox.globalThis = sandbox;
  sandbox.window = sandbox;
  const demoPath = path.join(ROOT, "assets/demo_bundle.js");
  if (fs.existsSync(demoPath)) {
    vm.runInNewContext(fs.readFileSync(demoPath, "utf8"), sandbox, { filename: "assets/demo_bundle.js" });
  }
  vm.runInNewContext(appJs, sandbox, { filename: "assets/app.js" });
  return { api: sandbox.__TW_539_TEST_API__, store, writes, win: sandbox };
}

test("index.html has zero duplicate element IDs", () => {
  const ids = [...indexHtml.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
  assert.ok(ids.length >= 60, `Expected >=60 IDs, got ${ids.length}`);
  const counts = new Map();
  for (const id of ids) counts.set(id, (counts.get(id) || 0) + 1);
  const dups = [...counts.entries()].filter(([, c]) => c > 1);
  assert.deepEqual(dups, [], `Duplicate IDs: ${JSON.stringify(dups)}`);
});

test("all getElementById targets in assets/app.js exist in index.html", () => {
  const htmlIds = new Set([...indexHtml.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
  const jsIds = [...new Set([...appJs.matchAll(/getElementById\(\s*["']([^"']+)["']\s*\)/g)].map((m) => m[1]))];
  assert.ok(jsIds.length >= 40, `Expected >=40 getElementById refs, got ${jsIds.length}`);
  const missing = jsIds.filter((id) => !htmlIds.has(id));
  assert.deepEqual(missing, [], `Missing HTML IDs: ${JSON.stringify(missing)}`);
});

test("privacy meta tags and robots.txt disallow crawlers", () => {
  assert.match(indexHtml, /name="robots"\s+content="noindex,\s*nofollow,\s*noarchive,\s*nosnippet"/i);
  assert.match(indexHtml, /name="googlebot"\s+content="noindex,\s*nofollow,\s*noarchive,\s*nosnippet"/i);
  assert.match(indexHtml, /name="referrer"\s+content="no-referrer"/i);
  assert.match(indexHtml, /name="color-scheme"\s+content="dark light"/i);
  assert.match(robotsTxt, /User-agent:\s*\*/i);
  assert.match(robotsTxt, /Disallow:\s*\//i);
});

test("strict isolation: no references to stock sister repos in UI", () => {
  for (const forbidden of ["tw-stock-screener", "tw-backtest-lab", "tw-macro-pulse", "tw-fundamental-lab"]) {
    assert.ok(!indexHtml.includes(forbidden), `Forbidden sister site ref in index.html: ${forbidden}`);
    assert.ok(!appJs.includes(forbidden), `Forbidden sister site ref in app.js: ${forbidden}`);
  }
});

test("no alert/confirm/prompt dialogs, inline onclick, or github.com links", () => {
  const stripped = appJs.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
  assert.deepEqual([...stripped.matchAll(/(?<![\w.])(alert|confirm|prompt)\s*\(/g)].map((m) => m[0]), []);
  assert.doesNotMatch(indexHtml, /\bonclick\s*=/i);
  assert.doesNotMatch(appJs, /\bonclick\s*=/i);
  assert.doesNotMatch(indexHtml, /https?:\/\/github\.com\//i);
  assert.doesNotMatch(appJs, /https?:\/\/github\.com\//i);
});

test("manifest.json is valid standalone zh-Hant PWA", () => {
  assert.equal(manifestJson.lang, "zh-Hant");
  assert.equal(manifestJson.display, "standalone");
  assert.ok(manifestJson.icons.length >= 1);
});

test("accessible 7-tab bar uses role=tablist and aria-selected", () => {
  assert.match(indexHtml, /role="tablist"/);
  const tabBtns = [...indexHtml.matchAll(/role="tab"/g)];
  assert.equal(tabBtns.length, 7);
  const panels = [...indexHtml.matchAll(/role="tabpanel"/g)];
  assert.equal(panels.length, 7);
});

test("localStorage only allows tw_539_* prefix", () => {
  const { api, writes } = loadAppSandbox();
  assert.equal(api.safeSetStorage("tw_v25_theme", "light"), false);
  assert.equal(api.safeSetStorage("random_key", "123"), false);
  assert.equal(api.safeSetStorage("tw_539_theme", "light"), true);
  assert.equal(api.safeGetStorage("tw_v25_theme"), null);
  assert.equal(api.safeGetStorage("tw_539_theme"), "light");
  assert.deepEqual(writes, [["tw_539_theme", "light"]]);
});

test("escHtml and safeHttpUrl defend against XSS payloads", () => {
  const { api } = loadAppSandbox();
  assert.equal(api.escHtml(`<img src=x onerror="alert(1)">'`), "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&#39;");
  assert.equal(api.safeHttpUrl("javascript:alert(1)"), "#");
  assert.equal(api.safeHttpUrl("data:text/html,<script>alert(1)</script>"), "#");
  assert.equal(api.safeHttpUrl("https://www.taiwanlottery.com/"), "https://www.taiwanlottery.com/");
});

test("parseUrlTab enforces whitelist including kball", () => {
  const { api } = loadAppSandbox();
  assert.equal(api.parseUrlTab("?tab=arena"), "arena");
  assert.equal(api.parseUrlTab("?tab=kball"), "kball");
  assert.equal(api.parseUrlTab("?tab=KBALL"), "kball");
  assert.equal(api.parseUrlTab("?tab=SANDBOX"), "sandbox");
  assert.equal(api.parseUrlTab("?tab=<script>"), "overview");
  assert.equal(api.parseUrlTab("?tab=unknown"), "overview");
  assert.equal(api.parseUrlTab(""), "overview");
});

test("calcAfterTax enforces Taiwan 5,000 TWD threshold & 20.4% tax", () => {
  const { api } = loadAppSandbox();
  assert.equal(api.calcAfterTax(0), 0);
  assert.equal(api.calcAfterTax(50), 50);
  assert.equal(api.calcAfterTax(300), 300);
  assert.equal(api.calcAfterTax(5000), 5000);
  assert.equal(api.calcAfterTax(20000), 15920);
  assert.equal(api.calcAfterTax(8000000), 6368000);
});

test("parseBallsInput validates range, duplicates, and format", () => {
  const { api } = loadAppSandbox();
  assert.deepEqual(JSON.parse(JSON.stringify(api.parseBallsInput("14, 02 39 07 21", 5, 5))), { ok: true, numbers: [2, 7, 14, 21, 39] });
  assert.equal(api.parseBallsInput("01 01 02 03 04", 5, 5).ok, false);
  assert.equal(api.parseBallsInput("00 02 03 04 05", 5, 5).ok, false);
  assert.equal(api.parseBallsInput("01 02 03 04 40", 5, 5).ok, false);
  assert.equal(api.parseBallsInput("03.8 14 23 28", 2, 5).ok, false);
  assert.deepEqual(JSON.parse(JSON.stringify(api.parseBallsInput("07、18", 2, 5))), { ok: true, numbers: [7, 18] });
});

test("calcAntiCrowdScoreJs scores high-number spread higher than birthday consecutive ticket", () => {
  const { api } = loadAppSandbox();
  const model = { intercept_raw: 0, coefs_raw: [0.3, -0.3, 0.2, 0.15, 0.08, 0.05, 0, 0], log_q05: -0.6, log_q95: 0.6 };
  const crowded = api.calcAntiCrowdScoreJs([1, 2, 7, 8, 17], model, [7]);
  const lonely = api.calcAntiCrowdScoreJs([14, 23, 32, 35, 39], model, [1]);
  assert.ok(lonely > crowded, `Expected lonely (${lonely}) > crowded (${crowded})`);
  assert.ok(crowded >= 1 && crowded <= 99 && lonely >= 1 && lonely <= 99);
});

test("dual GitHub Actions workflows share tw-539-data-lock concurrency group", () => {
  const dailyYml = fs.readFileSync(path.join(ROOT, ".github/workflows/daily_539.yml"), "utf8");
  const backYml = fs.readFileSync(path.join(ROOT, ".github/workflows/backfill_539.yml"), "utf8");
  assert.match(dailyYml, /group:\s*tw-539-data-lock/);
  assert.match(backYml, /group:\s*tw-539-data-lock/);
  assert.match(dailyYml, /cron:\s*'20 14 \* \* 1-6'/);
  assert.match(dailyYml, /pull --rebase --autostash/);
  assert.match(backYml, /Auto-brake:/);
});

test("computeAcValue and ticket features match Python math", () => {
  const { api } = loadAppSandbox();
  assert.equal(api.computeAcValue([1, 2, 3, 4, 5]), 0);
  assert.equal(api.computeAcValue([1, 4, 11, 23, 39]), 6);
  const f = api.computeTicketFeaturesJs([7, 18, 27, 32, 38]);
  assert.equal(f.sum, 122);
  assert.equal(f.span, 31);
  assert.equal(f.odd_count, 2);
  assert.equal(f.distinct_tails, 3);
  assert.equal(f.lucky_tail_78_count, 4);
  assert.equal(f.high_32_39_count, 2);
});

test("evaluateFilterSpace returns exact counts with must-include and kill", () => {
  const { api } = loadAppSandbox();
  // Must include 4 balls, kill 0 balls => 35 remaining combos!
  const res = api.evaluateFilterSpace({ must: [1, 2, 3, 4], kill: [], sumMin: 15, sumMax: 185, oddAllowed: "all", acMin: 0, tailMin: 2 });
  assert.equal(res.totalMatching, 35);
  // Must include 5 balls => 1 combo
  const res1 = api.evaluateFilterSpace({ must: [2, 7, 14, 21, 39], kill: [], sumMin: 15, sumMax: 185, oddAllowed: "all", acMin: 0, tailMin: 2 });
  assert.equal(res1.totalMatching, 1);
  // Kill 35 balls leaving 4 => 0 combos
  const res0 = api.evaluateFilterSpace({ must: [], kill: Array.from({ length: 35 }, (_, i) => i + 1), sumMin: 15, sumMax: 185, oddAllowed: "all", acMin: 0, tailMin: 2 });
  assert.equal(res0.totalMatching, 0);
});

test("generateWheelTickets produces requested distinct complementary tickets", () => {
  const { api } = loadAppSandbox();
  const cands = api.evaluateFilterSpace({ must: [3, 14], kill: [], sumMin: 70, sumMax: 130, oddAllowed: "2,3", acMin: 4, tailMin: 4, collectCap: 400 }).validCombosForWheel;
  const model = { intercept_raw: 0, coefs_raw: [0.2, -0.2, 0.15, 0.1, 0.05, 0.05, 0, -0.02], log_q05: -0.3, log_q95: 0.4 };
  const tks = api.generateWheelTickets(cands, 5, model, [10, 11, 14, 16, 27]);
  assert.equal(tks.length, 5);
  assert.equal(new Set(tks.map((t) => t.join("-"))).size, 5);
});

test("backtestNumbersAgainstCompact checks both 539 and 39M5 prizes accurately", () => {
  const { api } = loadAppSandbox();
  const rows = [
    [115000310, "2026-12-24", 1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
    [115000311, "2026-12-25", 1, 2, 3, 4, 9, 1, 2, 3, 4, 9],
    [115000312, "2026-12-26", 1, 2, 3, 8, 9, 1, 2, 3, 8, 9],
    [115000313, "2026-12-28", 1, 2, 7, 8, 9, 1, 2, 7, 8, 9],
    [115000314, "2026-12-29", 10, 11, 12, 13, 14, 10, 11, 12, 13, 14],
  ];
  const bt5 = api.backtestNumbersAgainstCompact([1, 2, 3, 4, 5], rows);
  assert.equal(bt5.counts[5], 1);
  assert.equal(bt5.counts[4], 1);
  assert.equal(bt5.counts[3], 1);
  assert.equal(bt5.counts[2], 1);
  assert.equal(bt5.grossWin, 8000000 + 20000 + 300 + 50);
  assert.equal(bt5.afterTaxWin, 6368000 + 15920 + 300 + 50);

  const bt2 = api.backtestNumbersAgainstCompact([1, 2], rows);
  assert.equal(bt2.isM39, true);
  assert.equal(bt2.counts[2], 4);
  assert.equal(bt2.grossWin, 4 * 1125);
});

test("fmtTwd formats positive, zero, and negative amounts cleanly", () => {
  const { api } = loadAppSandbox();
  assert.equal(api.fmtTwd(1000), "+NT$1,000");
  assert.equal(api.fmtTwd(0), "NT$0");
  assert.equal(api.fmtTwd(-72650), "-NT$72,650");
  assert.equal(api.fmtTwd(-88715), "-NT$88,715");
});

test("fmtProbPct handles tiny k=4 probabilities and invalid values", () => {
  const { api } = loadAppSandbox();
  assert.equal(api.fmtProbPct(12.8205, 1), "12.82%");
  assert.equal(api.fmtProbPct(0.1094, 3), "0.109%");
  assert.equal(api.fmtProbPct(0.006079, 4), "0.0061%");
  assert.equal(api.fmtProbPct(NaN, 2), "--");
  assert.equal(api.fmtProbPct(Infinity, 4), "--");
});

test("calcKballWheelMetricsJs matches exact anchors and proves EV invariance", () => {
  const { api } = loadAppSandbox();
  assert.equal(api.calcKballWheelMetricsJs(1, 1, 25, 7.8).anyHitPct.toFixed(2), "12.82");
  assert.equal(api.calcKballWheelMetricsJs(1, 5, 25, 7.8).anyHitPct.toFixed(2), "51.67");
  assert.equal(api.calcKballWheelMetricsJs(1, 10, 25, 7.8).anyHitPct.toFixed(2), "79.37");
  assert.equal(api.calcKballWheelMetricsJs(1, 20, 25, 7.8).anyHitPct.toFixed(2), "97.98");
  const w2 = api.calcKballWheelMetricsJs(2, 2, 25, 45.0);
  const w12 = api.calcKballWheelMetricsJs(2, 12, 25, 45.0);
  assert.equal(w2.bets, 1);
  assert.equal(w12.bets, 66);
  assert.ok(Math.abs(w2.evPct - w12.evPct) < 1e-9, `EV should be invariant: ${w2.evPct} vs ${w12.evPct}`);
  assert.ok(w12.isNegativeEv && w12.evPct < -35);
});

test("calcMultiDrawDistJs shows negative-EV wheeling lowers probability of positive return", () => {
  const { api } = loadAppSandbox();
  const d1 = api.calcMultiDrawDistJs(1, 1, 25, 6.0, 100);
  const d10 = api.calcMultiDrawDistJs(1, 10, 25, 6.0, 100);
  assert.ok(Math.abs(d1.expRoiPct - d10.expRoiPct) < 0.05);
  assert.ok(
    d10.probPositivePct < d1.probPositivePct,
    `Expected m=10 probPos (${d10.probPositivePct}) < m=1 probPos (${d1.probPositivePct})`
  );
  assert.ok(d1.series.length >= 5 && d10.series.length >= 5);
});

test("AGENTS.md documents tw_539_* prefix and isolation red line", () => {
  assert.match(agentsMd, /tw_539_\*/);
  assert.match(agentsMd, /400 KB/);
  assert.match(agentsMd, /mtime=0/);
});
