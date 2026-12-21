# 0050 AI Forecast

以 GitHub Actions 執行每日資料更新、樣本外回測與下一交易日方向研究；GitHub Pages 提供靜態預測儀表板，不需要 Streamlit 常駐服務。

## 架構
- `data.py`：下載研究用市場價格資料（Yahoo Finance，非官方來源）。
- `features.py`：產生1/2/3交易日預測標籤、跨市場報酬、MA60、RSI、MACD、布林通道、ATR、量能等特徵。
- `model.py`：正式模型僅使用 12 個核心特徵（`CORE_FEATURES`：0050 前日/5日報酬、20日波動、MA20 乖離、SOX 前日/5日報酬、NASDAQ、台積電 ADR、VIX、美元兌台幣、加權指數、EWT 前日報酬）；其餘已計算的 `f_*` 因子（成分股、技術指標、法人、夜盤等）保留供顯示與研究，不入模。核心特徵缺失時程式會報錯，不會默默以子集訓練。以 purged 時間序列切分進行 sigmoid 機率校準、expanding-window walk-forward 回測、Balanced Accuracy、Brier Score/skill、log loss、ECE 校準分箱與多數類別基準比較；正式模型以 prequential 方式選出（每一折只用更早折選模），避免用同一樣本外窗口選模又報告贏家績效。預測機率限制在1%至99%。
- `run_daily.py`：由 GitHub Actions 呼叫，輸出 `site/data/latest.json`。
- `news.py`：讀取 Google News RSS，整理國際市場、台灣市場與半導體產業新聞標題，提供來源連結及初步關鍵字情緒。
- `market_context.py`：抓取 TWSE BFI82U 全市場三大法人買賣金額，以及 T86 0050 個別ETF法人買賣超股數；回填目標250個交易日，並整理前一個已完成美股交易時段的市場表現。
- `taifex_night.py`：擷取 TAIFEX TX 台指期日盤／盤後日報，將夜盤資料依期交所交易日歸屬規則對齊隔日台股交易日，累積至 `site/data/taifex_futures_history.json`。
- `site/index.html`：不依賴 Streamlit 的靜態儀表板，顯示三種預測期限、前一美股觀測日、全市場與0050個別法人籌碼、重大事件、K線/均線/布林通道/成交量、RSI、MACD、模型比較及指標教學。
- `.github/workflows/daily.yml`：排程執行並部署 GitHub Pages。

## 啟用方式
1. 在 GitHub Repository 的 **Settings → Actions → General → Workflow permissions** 確認工作流程允許必要的讀寫權限。
2. 在 **Settings → Pages** 將 **Build and deployment → Source** 設為 **GitHub Actions**。
3. 前往 **Actions → 0050 AI Daily Forecast → Run workflow**，手動執行第一次流程。
4. 成功後從 **Settings → Pages** 查看網站網址。排程包含台灣時間週一至週五 05:45（夜盤收盤後，UTC 21:45、週日到週四）、06:15（美股前一交易日常規時段收盤後，UTC 22:15、週日到週四）、08:30（美股資料補充更新，UTC 00:30、週一到週五）及 14:17（日盤收盤後，UTC 06:17、週一到週五）；GitHub 排程可能延遲，且不是交易日曆。
5. 若工作流程失敗，開啟 **Actions** 查看失敗步驟與錯誤紀錄。

## 研究限制
- Yahoo Finance 是非官方資料來源，行情完整性需自行交叉驗證；TWSE、TAIFEX、FRED、CBOE及元大投信連結目前提供查證入口，並非全部已自動接入模型。TAIFEX TX 夜盤日報已透過官方 DailyMarketReportFut 公開資料接入並持續累積。
- 目前以 Logistic Regression、Random Forest、Extra Trees 進行時間序列校準；正式模型以 prequential 選模（每折只看更早折），候選模型完整報告。不保證準確率或獲利；請同時看 Balanced Accuracy、Brier skill、校準與可交易評估，避免只看 Accuracy。
- 標籤與報酬特徵使用配息/分割調整後（total-return）價格；原始價格僅供顯示與官方收盤校驗。官方最新 bar 以 Yahoo 調整因子換算，Yahoo 未公布當日 Adj Close 時該 bar 調整值為近似。
- 可交易評估：盤前訊號以開盤進場、收盤出場（open-to-close），計入每單位換手成本敏感度（0/5/10/20/30 bps；一日來回為2單位），並與買入持有、永遠持有 open-to-close 及 SOX 符號規則比較。close-to-close 與開盤跳空準確率含無法取得的隔夜跳空，不等於可交易報酬。
- 即時預測列有 as-of 守門：只使用已完成 bar（台股以官方日期/14:00 台北、美股以紐約 16:15、其他市場保守排除當日 bar），輸出 forecast vintage 與各 ticker 資料日期。
- 法人資料 coverage gate（至少250個有效交易日且近250日覆蓋率達80%）僅作歷史完整度稽核；正式模型改用12核心特徵後，法人因子不入模，僅顯示與累積研究資料。2026-12-11 消融（同一樣本外窗口 2022-11-22～2026-12-10、n=981）：核心12特徵 target_1d 準確率 68.9%、Brier 0.194，勝過77特徵的 62.1%、0.226；開盤跳空目標亦較佳，但 open-to-close 兩者皆約50%且扣成本為負。切換決策使用同一窗口，仍有選模偏誤，須以之後即時前瞻窗口再驗證，不保證未來表現。
- 資料來源僅使用免費來源（Yahoo Finance、TWSE、TAIFEX、新聞 RSS）；付費資料須先與使用者討論核准。
- 美股主要指數、半導體及大型科技股特徵，依台灣交易日 D 的前一個日曆日作為美股資料截止日，對齊台灣 09:00 開盤前已完成的最近美股交易時段；其他海外市場仍需持續驗證各自時區與交易日曆。
- 新聞目前以 RSS 標題關鍵字作初步分類，不代表全文語意分析或事件查證；不會直接改動模型機率，也尚未納入歷史回測。
- TWSE BFI82U 為全市場法人買賣金額；T86 為0050個別ETF法人買賣超股數。兩者單位及統計範圍不同，不可混為一談。回填目標250個交易日，未達 coverage gate 前不入模；且須以交易所公告時間確認資料已公開後，才可用於下一交易日模型。
- 美股前夜觀測依紐約時間最後完成的常規交易時段標示日期；週末、休市與資料延遲時，以實際資料日期為準。美股表現與台股反應是關聯觀察，不等於因果證明。
- 新增 Logistic Regression、Random Forest、Extra Trees 的相同 expanding-window 樣本外比較；目前正式預測會依相同 expanding-window 樣本外測試的平衡準確率與 Brier Score guardrails 自動選擇；候選模型均採時間序列 sigmoid 校準，若沒有模型通過門檻則退回 Logistic Regression。
- 2日、3日預測為相對最新收盤價的累積方向分類，不是逐日價格路徑；各期限分開訓練及回測，並在回測切分時排除可能重疊的未來標籤。
- K線顯示原始日線價格；模型標籤與報酬特徵使用配息/分割調整後價格。兩者口徑不同，不等同即時報價。
- TAIFEX 夜盤交易日依官方規則歸屬隔日交易日；夜盤特徵包含夜盤漲跌幅、夜盤最後成交價相對前一日盤結算價差、開盤至最後成交報酬、夜盤高低區間、收盤位置及成交量。官方 OpenAPI 為最新日報資料流，程式以 GitHub 儲存的 JSON 累積歷史；至少累積120個有效夜盤交易日後才把特徵納入模型，之前只顯示行情、不調整預測機率。模型訓練及回測只使用各交易日開盤前已完成的夜盤資料。
- 另設下一交易日開盤相對前一收盤的獨立方向模型；開盤跳空與收盤方向不可混用。市場恐慌警示以 SOX、NASDAQ、台積電 ADR 的透明門檻規則獨立顯示，不直接改寫模型機率。可信度分別呈現特徵資料完整度、模型方向一致性與歷史樣本外表現。\n- 法人說明會與財報事件可能透過財測、訂單、資本支出及產業展望影響個股與供應鏈；但事件本身沒有固定漲跌方向，須有歷史可回溯公告資料及公布時間，才能無前視偏誤地納入模型。\n- 回測方向準確率不等同扣除交易成本後的策略報酬。
- 請勿把模型結果當作個人化投資建議。

## 舊版 Streamlit
舊的 `app.py` 保留作為參考，不會由新的 GitHub Actions 流程執行。


## 新增技術指標與學習資料
- MA5 / MA20 / MA60：短中期趨勢參考。
- RSI(14)：價格動能指標；70/30僅為常見觀察區間，不是買賣指令。
- MACD(12,26,9)：趨勢動能與訊號線交叉。
- Bollinger Bands(20,2)：以均線與標準差觀察波動區間。
- ATR(14)：平均真實波幅，用來理解波動風險，不判斷方向。
- Volume ratio(20)：當日成交量相對20日均量。
- 以上技術特徵在訓練資料中至少落後一個台灣交易日；最新預測列會用最近可得行情重新計算。

## 研究參考入口
- TWSE：<https://www.twse.com.tw/>
- TAIFEX：<https://www.taifex.com.tw/>
- FRED：<https://fred.stlouisfed.org/>
- CBOE VIX：<https://www.cboe.com/tradable_products/vix/>
- 元大0050：<https://www.yuantaetfs.com/product/detail/0050/Basic_information>
- Yahoo Finance 0050：<https://finance.yahoo.com/quote/0050.TW/>

這些連結有助於查核資料與學習；未標示為已接入者，不會被宣稱已作為模型輸入。


## 前一觀測日事件面板
- 台灣全市場法人籌碼：TWSE BFI82U，顯示外資、投信、自營商及合計買賣金額，單位新台幣億元。
- 0050個別ETF籌碼：TWSE T86，顯示外資、投信、自營商及合計買賣超股數，單位股。
- 美股前夜：依紐約時間最後完成的常規交易時段，顯示 S&P 500、NASDAQ、SOX、台積電 ADR、NVIDIA、AMD、美光及 ASML。
- 重大事件：顯示前一觀測日美股較大漲跌、法人籌碼及近48小時新聞標題，並保留資料日期與原始來源連結。
- 以上事件解讀是輔助閱讀，不是因果推論；新聞標題不會直接調整預測機率。

官方資料：
- TWSE BFI82U：<https://www.twse.com.tw/zh/fund/BFI82U>
- TWSE T86：<https://www.twse.com.tw/zh/trading/foreign/t86.html>
- TWSE OpenAPI：<https://openapi.twse.com.tw/>
- TAIFEX：<https://www.taifex.com.tw/>
