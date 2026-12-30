# AGENTS.md — tw-539-lab 最高開發守則

本文件為 `traderdreamk/tw-539-lab` 的永久開發規範。所有開發與自動化任務均須嚴格遵守以下紅線。

## 1. 專案定位與絕對隔離
- **專案目標**：100% 專注於台灣彩券「今彩 539」（`C(39, 5) = 575,757`）單一彩種的公開統計研究、民間版路解構、嚴格 Walk-Forward 多模型推論、大眾擁擠度逆向分析與每日 5 組覆蓋選號戰情室。
- **非盈利研究聲明**：純屬個人好奇與科學研究用途，不提供投注、不保證中獎；必須如實揭露負期望值與盲測真實結果。**嚴禁納入或宣傳任何非官方／地下賭盤賠率表**；所有自訂賠率倍數僅作為純數學「損益兩平敏感度分析」參數。
- **絕對隔離紅線**：嚴禁修改或推送既有台股四站（`tw-stock-screener`、`tw-backtest-lab`、`tw-macro-pulse`、`tw-fundamental-lab`）的任何檔案；本站前端介面**不可**置入台股站連結。
- **`localStorage` 前綴**：本站僅允許讀寫 `tw_539_*` 前綴鍵，且必以 `try/catch` 隔離。
- **架構**：維持 0 元/月純靜態架構（Python 研究引擎＋`kball_lab` 模組 + GitHub Actions 自動排程 + GitHub Pages `main` 根目錄 `/`），前端採 7 分頁深淺色 PWA（`overview`、`folk`、`universe`、`arena`、`kball`、`crowding`、`sandbox`）。

## 2. 真實資料與防延遲規範
- **絕不造假**：所有歷史與最新開獎紀錄必須來自真實公開資料源（台彩官方 API / 中國信託官方派彩頁 / 經交叉比對的公開開獎資料庫），缺失獎金表欄位維持 `null`，不可偽造為 `0`。
- **延遲防呆（`prizes_pending`）**：若抓到有效 5 碼獎號但四獎項皆為 0 注 0 元或 `-`，必須標記 `prizes_pending: true` 並將 `prizes` 設為 `null`，排入自癒重抓，不可誤判為無人中獎。
- **無未來函數鐵律**：所有回測、民間版路連準統計、殺牌測試、`kball_lab` 單球／二三四合（含 `M8` 共現配對）與 8 大模型推論，預測第 `t` 期時嚴格僅使用 `1 .. t-1` 期資料。
- **檔案體積與確定性 gzip 紅線**：
  - `data/history/YYYY.json.gz`：強制 `mtime=0`（header bytes 4..8 均為 `0x00`），增量合併不流失既有完整獎金與落球資料。
  - `data/summary_539.json`：嚴格 `< 400 KB` raw，禁含 `NaN` / `Infinity`。
  - `assets/demo_bundle.js`：同步生成離線備援。

## 3. 資安與隱私規範
- 保留 `noindex, nofollow, noarchive, nosnippet`、`googlebot`、`referrer="no-referrer"` 與 `robots.txt`。
- 所有動態文字必經 `escHtml()`、外部連結必經 `safeHttpUrl()`，且 `target="_blank"` 必帶 `rel="noopener noreferrer"`。
- 嚴禁 `alert()`、`confirm()`、`prompt()`、行內 `onclick=` 與在前端暴露 `github.com` / Actions 按鈕。
- 預設深色量化研究主題（`html.dark`），支援淺色切換。
- URL 深連結（`?tab=`）必經白名單驗證（含 `?tab=kball`）。

## 4. 改版必跑驗證清單
1. `python3 -m py_compile scripts/*.py tests/*.py`
2. `python3 -m unittest discover -s tests -v`
3. `node --check assets/app.js && node --check assets/demo_bundle.js`
4. `node --test tests/test_frontend.mjs`
5. Playwright 雙視口（`1280×800` 與 `375×620`）真實幾何、無溢位與 0 console/page error 驗收。
