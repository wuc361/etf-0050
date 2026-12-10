from datetime import datetime, timedelta, timezone
import yfinance as yf
import pandas as pd

# 首版使用 Yahoo Finance 作為研究資料來源；正式環境應加入 TWSE/TAIFEX 官方資料校驗。
# 僅使用免費資料來源；任何付費資料須先與使用者討論核准。
TICKERS = [
    "0050.TW","2330.TW","2454.TW","2317.TW","2308.TW","3711.TW",
    "2383.TW","3037.TW","2303.TW","2382.TW","2881.TW",
    "TSM","NVDA","AMD","MU","ASML","^SOX","^IXIC","^GSPC","^DJI",
    "^VIX","^TNX","^FVX","DX-Y.NYB","GC=F","CL=F","TWD=X","^TWII","^N225","^HSI","000001.SS","EWT"
]

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _with_adjusted_prices(df):
    """Keep raw OHLC for display/official checks and add total-return prices.

    Yahoo's ``Adj Close`` adjusts for splits and cash dividends.  Applying the
    same daily factor (Adj Close / Close) to OHLC gives an internally
    consistent adjusted series for labels and return features, so an ex-
    dividend mechanical price drop is not learned as a market loss.  When Adj
    Close is unavailable the adjusted columns fall back to raw prices and
    ``price_basis`` records that limitation instead of silently pretending.
    """
    out = df.copy()
    if "Adj Close" in out and out["Adj Close"].notna().any():
        factor = (out["Adj Close"] / out["Close"]).replace(
            [float("inf"), float("-inf")], pd.NA)
        factor = factor.ffill().bfill()
        for col in ("Open", "High", "Low", "Close"):
            out[f"Adj{col}"] = out[col] * factor
        out["AdjClose"] = out["Adj Close"]
        out.attrs["price_basis"] = "yahoo_adj_close_total_return"
    else:
        for col in ("Open", "High", "Low", "Close"):
            out[f"Adj{col}"] = out[col]
        out.attrs["price_basis"] = "raw_close_adj_unavailable"
    return out


def load_market_data(years=5):
    """Batch-download all tickers in one free Yahoo request.

    The previous one-ticker-at-a-time loop could take minutes and then fail
    outright (observed 2026-12-10: 5m50s, ending with no 0050 data), while a
    single batched request returned every ticker in seconds.  Missing tickers
    are recorded on the 0050 frame attrs rather than silently changing the
    feature schema without a trace.
    """
    end = datetime.now(timezone.utc).date() + timedelta(days=1)
    start = end - timedelta(days=365 * years + 30)
    downloaded = yf.download(
        TICKERS, start=start.isoformat(), end=end.isoformat(),
        auto_adjust=False, progress=False, threads=True, group_by="ticker",
    )
    result = {}
    missing = []
    if downloaded is not None and not downloaded.empty:
        for ticker in TICKERS:
            try:
                if isinstance(downloaded.columns, pd.MultiIndex):
                    frame = downloaded[ticker]
                else:
                    frame = downloaded
                frame = frame.dropna(how="all")
                if frame.empty or "Close" not in frame:
                    missing.append(ticker)
                    continue
                keep = [c for c in PRICE_COLUMNS + ["Adj Close"] if c in frame]
                result[ticker] = _with_adjusted_prices(frame[keep].copy())
            except Exception:
                missing.append(ticker)
    else:
        missing = list(TICKERS)
    if "0050.TW" not in result:
        raise RuntimeError("無法取得 0050.TW 歷史資料。請稍後重試或更換資料供應商。")
    result["0050.TW"].attrs["missing_tickers"] = missing
    result["0050.TW"].attrs["downloaded_tickers"] = sorted(result)
    return result
