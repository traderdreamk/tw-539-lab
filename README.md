# tw-539-lab — 台灣彩券今彩 539 量化統計研究與每日 5 組戰情室

> **科學研究免責聲明**：本專案純屬個人好奇與統計科學研究用途（非盈利、不含任何下注或金流功能）。100% 專注於台灣彩券「今彩 539」（`C(39, 5) = 575,757`）單一彩種。每次開獎為物理獨立事件，長期期望值為負；本站以嚴格零偷看（Walk-Forward）與 Benjamini-Hochberg FDR 多重檢定校正檢驗所有說法，**不保證中獎**。

## 核心五大研究引擎

1. **引擎 1｜物理隨機性審計（Randomness Audit）**：有限母體修正卡方均勻度檢定（全期間／近 100・300・500・1000 期／第 3・4・5 屆）、落球第 1～5 順位獨立均勻度、游程檢定、Lag 1–5 自相關，並以 **Benjamini-Hochberg FDR** 區分未校正假陽性與真顯著訊號。
2. **引擎 2｜民間 8 大算牌流派自動化打假**：單雙星拖牌（含 70/30 OOS 衰減）、**975 條定距加減版路自動掃描器＋連準第 N 期下期命中率打假報告**、尾數與同尾（vs `60.78%`）、連莊（vs `51.67%`）與鄰號、合數群組／四區段斷區、反向殺牌引擎（`M=5/10/15` vs 超幾何理論誤殺率），以及 **575,757 全組合精確窮舉對照**。
3. **引擎 3｜8 大模型 Walk-Forward 競技場**：嚴格只用 `1 .. t-1` 預測第 `t` 期（含 `M0` 理論隨機、`M1` 多半衰期追熱、`M2` 遺漏回歸、`M3` 貝氏馬可夫、`M4` 民間版路集成、`M5` 共現圖論 PageRank、`M6` 滾動 ML LR+HistGradientBoosting 過擬合診斷、`M7` 動態 LogLoss 集成），附上台灣稅後帳本（單注 `> NT$5,000` 扣 20% 所得稅＋0.4% 印花稅）與 **39 樂合彩基準**。
4. **引擎 4｜大眾擁擠度逆向研究**：以真實貳／參／肆獎中獎注數（依銷售總額精確正規化／去趨勢）驗證生日號、連號、低 AC 值、7/8 幸運尾、上期連莊與熱門拖牌對擁擠度的真實影響，輸出經時間切分驗證（OOS $R^2$ / Spearman $\rho$）之 **Anti-Crowd Score**。
5. **引擎 5｜每日 5 組預測戰情卡 & 旋轉矩陣**：每日自動產出 5 組不同流派且通過健康結構濾網的選號組（`M7` 集成核心／民間版路共振／極端遺漏回歸／反擁擠孤狼／旋轉矩陣覆蓋補洞組），並附過去 1 年與全歷史盲測 vs 隨機機選 5 組真實損益成績單。

## 資料管線與延遲防呆

- 採分層真實公開來源：優先嘗試台彩官方 JSON API（`Daily539Result` / `39M5Result`，台灣 IP 可直連）；若雲端 runner 受 HiNetCDN 阻擋（HTTP 403），自動無縫銜接中國信託商業銀行官方派彩頁、NFD 歷年落球順序表（2007–2026）、官方 API 派彩快照、樂透彩幸運發財網獎金分配表與 Playsport539 交叉比對。
- 若遇 21:30–22:00 獎金未公告期別，自動標記 `prizes_pending: true` 並保持 `prizes: null`，排入每日排程自癒重抓，絕不誤判為無人中獎。
- 歷史按年度壓縮歸檔至 `data/history/YYYY.json.gz`（確定性 `mtime=0`）；首頁核心 `data/summary_539.json` 嚴格 `< 400 KB` raw，並同步生成離線備援 `assets/demo_bundle.js`。

## 驗證指令

```bash
python3 -m py_compile scripts/*.py tests/*.py
python3 -m unittest discover -s tests -v
node --check assets/app.js
node --check assets/demo_bundle.js
node --test tests/test_frontend.mjs
```

## 架構

- `0 元/月` 純靜態架構：Python 研究引擎 + 雙 GitHub Actions 排程（`daily_539.yml`、`backfill_539.yml`，共用防併發鎖 `tw-539-data-lock`）+ GitHub Pages（`main` 根目錄 `/`）。
- 嚴格隱私與隔離：`noindex, nofollow, noarchive, nosnippet`、`robots.txt`、`localStorage` 僅使用 `tw_539_*` 前綴。
