"""
NeuroFX - Data Acquisition & Preprocessing
Prashant Kumar, Swansea University (2249164)

End-to-end pipeline that assembles the multimodal dataset for each
currency pair.  The pipeline has seven stages:

    1. Download daily OHLCV from Yahoo Finance
    2. Compute daily technical indicators (RSI, MACD, ATR, …)
    3. Derive weekly / monthly indicators for multi-timeframe context
    4. Compute price-action features (candle patterns, S/R, swings)
    5. Fetch macroeconomic fundamentals from FRED (or fall back to synthetic)
    6. Fetch COT / sentiment data from CFTC  (or fall back to synthetic)
    7. Merge everything, create volatility-adjusted labels, and cache to CSV

Data sources
    Yahoo Finance    - free OHLCV via the `yfinance` package
    FRED             - Federal Reserve Economic Data (requires free API key)
    CFTC             - Commitment of Traders weekly reports (public ZIP files)
"""

import os
import io
import zipfile
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from config import (
    PAIR_CURRENCY_MAP, FRED_SERIES, COT_CODES,
    DATA_START_DATE, DATA_END_DATE,
)

# For FRED API access; replace with your own key for real data fetching
FRED_API_KEY = "eb9e1a5c7d60af95e157c77fc37c8957"


#  Stage 1 - Price data

def fetch_price_data(pair="EURUSD", start=DATA_START_DATE, end=DATA_END_DATE,
                     data_dir="data/raw", interval="1d"):
    """Download OHLCV candles from Yahoo Finance, with local CSV caching."""
    tag = "" if interval == "1d" else f"_{interval}"
    cache_path = os.path.join(data_dir, f"{pair}{tag}.csv")

    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, parse_dates=["date"], index_col="date")

    import yfinance as yf

    # yfinance accepts several ticker formats for FX pairs;
    # try the two most common ones in case one is temporarily down
    tickers_to_try = [
        f"{pair[:3]}{pair[3:]}=X",   # EURUSD=X
        f"{pair[:3]}/{pair[3:]}",     # EUR/USD
    ]

    raw = pd.DataFrame()
    for ticker in tickers_to_try:
        if interval in ("1h", "60m"):
            raw = yf.download(ticker, period="730d", interval="1h", progress=False)
        elif interval in ("4h", "240m"):
            return _build_4h_candles(pair, data_dir)
        else:
            raw = yf.download(ticker, start=start, end=end, interval="1d", progress=False)

        if not raw.empty:
            break

    if raw.empty:
        raise RuntimeError(
            f"Could not download {pair} from Yahoo Finance. "
            f"Check your internet connection and try again. "
            f"If the problem persists, place a CSV file manually at {cache_path}"
        )

    # yfinance occasionally returns a MultiIndex flatten it
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    df = pd.DataFrame({
        "open":   raw["Open"],
        "high":   raw["High"],
        "low":    raw["Low"],
        "close":  raw["Close"],
        "volume": raw["Volume"].fillna(0).astype(int),
    })
    df.index.name = "date"
    df = df.loc[df["close"] > 0].dropna(subset=["close"])

    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(cache_path)
    return df


def _build_4h_candles(pair, data_dir):
    """Resample 1-hour candles into 4-hour candles."""
    hourly = fetch_price_data(pair, interval="1h", data_dir=data_dir)
    if hourly.empty:
        return pd.DataFrame()

    cache_path = os.path.join(data_dir, f"{pair}_4h.csv")
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, parse_dates=["date"], index_col="date")

    four_h = hourly.resample("4h").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna()
    four_h.to_csv(cache_path)
    return four_h


# Alias kept for backward compatibility with other modules
load_or_generate_price_data = lambda pair="EURUSD", data_dir="data/raw": \
    fetch_price_data(pair=pair, data_dir=data_dir, interval="1d")


#  Stage 2 - Technical indicators

def _ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def _rsi(close, period=14):
    delta = close.diff()
    gains = delta.where(delta > 0, 0.0).rolling(period).mean()
    losses = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gains / (losses + 1e-10)
    return 100.0 - (100.0 / (1.0 + rs))

def _macd(close, fast=12, slow=26, signal=9):
    macd_line = close.ewm(span=fast).mean() - close.ewm(span=slow).mean()
    signal_line = macd_line.ewm(span=signal).mean()
    return macd_line, signal_line, macd_line - signal_line

def _atr(high, low, close, period=14):
    ranges = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1)
    return ranges.max(axis=1).rolling(period).mean()

def _adx(high, low, close, period=14):
    plus_dm  = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm  = plus_dm.where(plus_dm > minus_dm, 0.0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0.0)

    atr_vals = _atr(high, low, close, period)
    plus_di  = 100.0 * plus_dm.rolling(period).mean() / (atr_vals + 1e-10)
    minus_di = 100.0 * minus_dm.rolling(period).mean() / (atr_vals + 1e-10)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    return dx.rolling(period).mean()

def _stochastic(high, low, close, k_period=14, d_period=3):
    lowest  = low.rolling(k_period).min()
    highest = high.rolling(k_period).max()
    pct_k = 100.0 * (close - lowest) / (highest - lowest + 1e-10)
    return pct_k, pct_k.rolling(d_period).mean()

def _obv(close, volume):
    return (np.sign(close.diff()) * volume).cumsum()

def _bollinger(close, period=20, width=2):
    mid = close.rolling(period).mean()
    sd  = close.rolling(period).std()
    return mid + width * sd, mid, mid - width * sd


def compute_indicators(df, prefix=""):
    """Attach the full indicator suite to an OHLCV DataFrame.

    The optional `prefix` (e.g. "w_") namespaces columns when the
    same function is called on weekly or monthly resampled data.
    """
    p = prefix
    df = df.copy()

    df[f"{p}EMA_10"] = _ema(df["close"], 10)
    df[f"{p}EMA_20"] = _ema(df["close"], 20)
    df[f"{p}EMA_50"] = _ema(df["close"], 50)
    df[f"{p}RSI_14"] = _rsi(df["close"])
    df[f"{p}MACD"], df[f"{p}MACD_signal"], df[f"{p}MACD_hist"] = _macd(df["close"])
    df[f"{p}BB_upper"], df[f"{p}BB_middle"], df[f"{p}BB_lower"] = _bollinger(df["close"])
    df[f"{p}ATR_14"]  = _atr(df["high"], df["low"], df["close"])
    df[f"{p}ADX_14"]  = _adx(df["high"], df["low"], df["close"])
    df[f"{p}STOCH_K"], df[f"{p}STOCH_D"] = _stochastic(df["high"], df["low"], df["close"])
    df[f"{p}OBV"]     = _obv(df["close"], df["volume"])

    df[f"{p}returns"]       = df["close"].pct_change()
    df[f"{p}log_returns"]   = np.log(df["close"] / df["close"].shift(1))
    df[f"{p}volatility_20"] = df[f"{p}returns"].rolling(20).std()
    return df


#  Stage 3 - Multi-timeframe features

def _resample_and_compute(df, rule, prefix):
    """Resample OHLCV to a coarser frequency, compute indicators, and
    forward-fill back to the original daily index."""
    agg_map = {"open": "first", "high": "max", "low": "min",
               "close": "last", "volume": "sum"}
    coarse = df[list(agg_map)].resample(rule).agg(agg_map).dropna()
    coarse = compute_indicators(coarse, prefix=prefix)
    keep = [c for c in coarse.columns if c.startswith(prefix)]
    return coarse[keep].reindex(df.index, method="ffill")


def add_multi_timeframe_features(df):
    """Merge weekly and monthly indicator views into the daily frame."""
    weekly_feats  = _resample_and_compute(df, "W",  "w_")
    monthly_feats = _resample_and_compute(df, "ME", "m_")

    # Cross-timeframe signals
    df["ema_10_50_cross"]       = df["close"].ewm(10).mean() - df["close"].ewm(50).mean()
    df["ema_20_200_cross"]      = df["close"].ewm(20).mean() - df["close"].ewm(200).mean()
    df["rsi_weekly_daily_diff"] = _rsi(df["close"], 14) - _rsi(df["close"], 70)

    df = df.join(weekly_feats,  how="left")
    df = df.join(monthly_feats, how="left")
    return df


def _add_temporal_encoding(df):
    """Encode day-of-week and month-of-year as sine/cosine pairs so
    that Monday↔Friday and December↔January are numerically close."""
    df["day_of_week_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 5)
    df["day_of_week_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 5)
    df["month_sin"]       = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"]       = np.cos(2 * np.pi * df.index.month / 12)
    return df


#  Stage 5 - Macroeconomic fundamentals (FRED)

def fetch_fundamentals(pair="EURUSD", start=DATA_START_DATE, end=DATA_END_DATE,
                       data_dir="data/raw"):
    """Pull macro data from FRED; fall back to synthetic if unavailable."""
    cache = os.path.join(data_dir, f"{pair}_fundamentals.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["date"], index_col="date")

    base_ccy, quote_ccy = PAIR_CURRENCY_MAP.get(pair, ("USD", "USD"))

    if FRED_API_KEY == "YOUR_FRED_API_KEY_HERE":
        return _synthetic_fundamentals(start, end, pair)

    try:
        from fredapi import Fred
        fred = Fred(api_key=FRED_API_KEY)

        bdays = pd.bdate_range(start=start, end=end)
        frame = pd.DataFrame(index=bdays)

        for side, ccy in [("domestic", base_ccy), ("foreign", quote_ccy)]:
            mapping = FRED_SERIES.get(ccy, FRED_SERIES["USD"])
            for feat_name, series_id in mapping.items():
                col = f"{feat_name}_{side}"
                try:
                    raw = fred.get_series(series_id,
                                          observation_start=start,
                                          observation_end=end)
                    frame[col] = raw.reindex(bdays, method="ffill")
                except Exception:
                    frame[col] = np.nan

        # Derived differential features
        frame["interest_rate_diff"] = (
            frame.get("interest_rate_domestic", 0)
            - frame.get("interest_rate_foreign", 0)
        )
        frame["inflation_diff"] = (
            frame.get("inflation_domestic", 0)
            - frame.get("inflation_foreign", 0)
        )
        frame = frame.ffill().bfill()

        os.makedirs(data_dir, exist_ok=True)
        frame.index.name = "date"
        frame.to_csv(cache)
        return frame

    except Exception:
        return _synthetic_fundamentals(start, end, pair)


def _synthetic_fundamentals(start, end, pair, seed=42):
    """Generate plausible macro data when FRED is unreachable."""
    rng = np.random.RandomState(seed + hash(pair) % 1000)
    bdays = pd.bdate_range(start=start, end=end)
    quarters = pd.date_range(start=start, end=end, freq="QS")
    nq = len(quarters)

    def _walk(initial, n, drift=0.0, vol=0.1):
        path = [initial]
        for _ in range(n - 1):
            path.append(path[-1] + drift + vol * rng.randn())
        return np.array(path)

    qdf = pd.DataFrame({
        "gdp_growth_domestic":    np.clip(_walk(2.0, nq, 0, 0.3), -5, 8),
        "gdp_growth_foreign":     np.clip(_walk(1.5, nq, 0, 0.4), -6, 7),
        "interest_rate_domestic":  np.clip(_walk(0.5, nq, 0.02, 0.15), -0.5, 6),
        "interest_rate_foreign":   np.clip(_walk(1.0, nq, 0.01, 0.12), -0.5, 5),
        "inflation_domestic":      np.clip(_walk(2.0, nq, 0, 0.2), -1, 10),
        "inflation_foreign":       np.clip(_walk(1.8, nq, 0, 0.25), -1, 9),
        "unemployment_domestic":   np.clip(_walk(5.0, nq, 0, 0.3), 2, 15),
        "unemployment_foreign":    np.clip(_walk(7.0, nq, 0, 0.35), 3, 14),
        "trade_balance_domestic":  _walk(-40, nq, 0, 5),
        "trade_balance_foreign":   _walk(20, nq, 0, 4),
    }, index=quarters)

    daily = qdf.reindex(bdays, method="ffill")
    daily["interest_rate_diff"] = daily["interest_rate_domestic"] - daily["interest_rate_foreign"]
    daily["inflation_diff"]     = daily["inflation_domestic"] - daily["inflation_foreign"]
    return daily

# Keep old name accessible for the API module
generate_fundamental_data = _synthetic_fundamentals


#  Stage 6 - COT & sentiment

def fetch_sentiment(pair="EURUSD", start=DATA_START_DATE, end=DATA_END_DATE,
                    data_dir="data/raw"):
    """Download CFTC COT data + synthetic retail sentiment."""
    cache = os.path.join(data_dir, f"{pair}_sentiment.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["date"], index_col="date")

    base_ccy = PAIR_CURRENCY_MAP.get(pair, ("USD", "USD"))[0]
    contract = COT_CODES.get(base_ccy)
    if contract is None:
        return _synthetic_sentiment(start, end, pair)

    try:
        import requests
        bdays = pd.bdate_range(start=start, end=end)
        chunks = []

        for year in range(int(start[:4]), int(end[:4]) + 1):
            for slug in (f"deacmelf{year}", f"deacmef{year}"):
                url = f"https://www.cftc.gov/files/dea/history/{slug}.zip"
                resp = requests.get(url, timeout=30)
                if resp.status_code != 200:
                    continue
                zf = zipfile.ZipFile(io.BytesIO(resp.content))
                raw = pd.read_csv(zf.open(zf.namelist()[0]), low_memory=False)
                subset = raw[raw["CFTC_Contract_Market_Code"].astype(str) == contract]
                if not subset.empty:
                    chunks.append(subset)
                break   # first successful format is enough

        if not chunks:
            return _synthetic_sentiment(start, end, pair)

        combined = pd.concat(chunks, ignore_index=True)
        combined["date"] = pd.to_datetime(combined["Report_Date_as_MM_DD_YYYY"])
        combined.sort_values("date", inplace=True)

        frame = pd.DataFrame(index=combined["date"])
        frame["cot_net_long_commercial"] = (
            combined["Comm_Positions_Long_All"].values
            - combined["Comm_Positions_Short_All"].values
        )
        frame["cot_net_long_noncommercial"] = (
            combined["NonComm_Positions_Long_All"].values
            - combined["NonComm_Positions_Short_All"].values
        )
        frame["cot_oi_total"] = combined["Open_Interest_All"].values
        frame["cot_change_commercial"]    = frame["cot_net_long_commercial"].diff().fillna(0)
        frame["cot_change_noncommercial"] = frame["cot_net_long_noncommercial"].diff().fillna(0)
        frame = frame.reindex(bdays, method="ffill")

        # Simulated retail sentiment (MyFxBook has no public API) and cannot scrap due to ethical issues
        rng = np.random.RandomState(hash(pair) % 10000)
        retail_long = np.clip(50 + np.cumsum(rng.randn(len(frame)) * 0.5), 20, 80)
        frame["retail_long_pct"]        = retail_long
        frame["retail_short_pct"]       = 100.0 - retail_long
        frame["retail_sentiment_ratio"] = retail_long / (100.0 - retail_long + 1e-10)

        frame = frame.ffill().bfill()
        os.makedirs(data_dir, exist_ok=True)
        frame.index.name = "date"
        frame.to_csv(cache)
        return frame

    except Exception:
        return _synthetic_sentiment(start, end, pair)


def _synthetic_sentiment(start, end, pair, seed=42):
    """Generate plausible COT + retail positioning data."""
    rng = np.random.RandomState(seed + hash(pair) % 500 + 1)
    bdays = pd.bdate_range(start=start, end=end)
    n = len(bdays)

    retail_long = np.clip(50 + np.cumsum(rng.randn(n) * 0.5), 20, 80)

    weekly_dates = pd.date_range(start=start, end=end, freq="W-TUE")
    nw = len(weekly_dates)

    def _bounded_walk(init, length, vol, lo, hi):
        path = [init]
        for _ in range(length - 1):
            path.append(np.clip(path[-1] + vol * rng.randn(), lo, hi))
        return np.array(path)

    weekly = pd.DataFrame({
        "cot_net_long_commercial":    _bounded_walk(5000,   nw, 2000,  -50000, 50000),
        "cot_net_long_noncommercial": _bounded_walk(-3000,  nw, 3000,  -80000, 80000),
        "cot_oi_total":               _bounded_walk(500000, nw, 20000, 200000, 900000),
    }, index=weekly_dates)
    weekly["cot_change_commercial"]    = weekly["cot_net_long_commercial"].diff().fillna(0)
    weekly["cot_change_noncommercial"] = weekly["cot_net_long_noncommercial"].diff().fillna(0)

    daily = weekly.reindex(bdays, method="ffill")
    frame = pd.DataFrame(index=bdays)
    frame["retail_long_pct"]        = retail_long
    frame["retail_short_pct"]       = 100.0 - retail_long
    frame["retail_sentiment_ratio"] = retail_long / (100.0 - retail_long + 1e-10)
    frame = frame.join(daily)
    return frame

# Keep old name accessible for the API module
generate_sentiment_data = _synthetic_sentiment


#  Stage 7 - Label creation

def _assign_directional_labels(df, tau=0.3, horizon=1):
    """Three-class labelling with a volatility-adaptive threshold.

    A return above  +τ × ATR/price  is labelled  Up  (+1).
    A return below  −τ × ATR/price  is labelled  Down (−1).
    Everything in between is  Neutral (0).

    This avoids labelling noise as signal during low-volatility periods.
    """
    df = df.copy()
    df["future_return"] = df["close"].shift(-horizon) / df["close"] - 1

    if "ATR_14" in df.columns:
        df["threshold"] = tau * df["ATR_14"] / df["close"]
    else:
        df["threshold"] = df["close"].pct_change().rolling(20).std() * tau

    df["label"] = np.select(
        [df["future_return"] > df["threshold"],
         df["future_return"] < -df["threshold"]],
        [1, -1],
        default=0,
    )
    return df


def _assign_binary_labels(df, horizon=1):
    """Simple Up (1) / Down (0) labelling - positive return = Up."""
    df = df.copy()
    if "future_return" not in df.columns:
        df["future_return"] = df["close"].shift(-horizon) / df["close"] - 1
    df["label_binary"] = np.where(df["future_return"] > 0, 1, 0)
    return df

#  Full pipeline

def build_complete_dataset(pair="EURUSD", save=True, data_dir="data"):
    """Execute stages 1→7 and return the merged DataFrame."""

    raw_dir  = os.path.join(data_dir, "raw")
    proc_dir = os.path.join(data_dir, "processed")
    cache    = os.path.join(proc_dir, f"{pair}_complete.csv")

    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["date"], index_col="date")

    # 1 - price data
    price = fetch_price_data(pair=pair, data_dir=raw_dir, interval="1d")

    # 2 - daily indicators
    tech = compute_indicators(price)

    # 3 - multi-timeframe & temporal encoding
    tech = add_multi_timeframe_features(tech)
    tech = _add_temporal_encoding(tech)

    # 4 - price-action features
    from price_action import add_price_action_features
    tech = add_price_action_features(tech)

    date_range = (str(price.index[0].date()), str(price.index[-1].date()))

    # 5 - fundamentals
    fund = fetch_fundamentals(pair=pair, start=date_range[0],
                              end=date_range[1], data_dir=raw_dir)

    # 6 - sentiment / COT
    sent = fetch_sentiment(pair=pair, start=date_range[0],
                           end=date_range[1], data_dir=raw_dir)

    # 7 - merge & label
    merged = tech.join(fund, how="inner", rsuffix="_fund")
    merged = merged.join(sent, how="inner", rsuffix="_sent")

    merged = _assign_directional_labels(merged, tau=0.3)
    merged = _assign_binary_labels(merged)

    # Fill gaps from missing FRED series, then drop indicator warm-up rows
    merged = merged.ffill().bfill()
    essentials = [c for c in ("close", "ATR_14", "RSI_14", "label", "future_return")
                  if c in merged.columns]
    merged.dropna(subset=essentials, inplace=True)

    if save:
        os.makedirs(proc_dir, exist_ok=True)
        merged.to_csv(cache)
    return merged


#  Feature-group definitions
def get_feature_groups():
    """Return three lists mapping columns to their sub-model."""
    technical = [
        # Daily
        "RSI_14", "MACD", "MACD_hist", "ATR_14", "ADX_14",
        "STOCH_K", "STOCH_D", "returns", "log_returns", "volatility_20",
        "day_of_week_sin", "day_of_week_cos", "month_sin", "month_cos",
        # Cross-timeframe
        "ema_10_50_cross", "ema_20_200_cross", "rsi_weekly_daily_diff",
        # Weekly
        "w_RSI_14", "w_MACD", "w_MACD_hist", "w_ATR_14", "w_ADX_14",
        "w_returns", "w_volatility_20",
        # Monthly
        "m_RSI_14", "m_MACD", "m_MACD_hist", "m_ATR_14",
        "m_returns", "m_volatility_20",
        # Price action
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio",
        "pattern_doji", "pattern_hammer", "pattern_shooting_star",
        "pattern_bull_engulf", "pattern_bear_engulf",
        "consecutive_bullish", "consecutive_bearish",
        "price_position_10", "price_position_20",
        "dist_to_resistance_10", "dist_to_support_10",
        "dist_to_resistance_20", "dist_to_support_20",
        "bars_since_swing_high", "bars_since_swing_low",
        "price_vs_ma20", "price_vs_ma50", "price_vs_ma100", "price_vs_ma200",
        "trend_score_5",
        "roc_3", "roc_5", "roc_10", "roc_20",
        "momentum_accel", "bb_zscore", "gap",
    ]

    fundamental = [
        "gdp_growth_domestic", "gdp_growth_foreign",
        "interest_rate_domestic", "interest_rate_foreign", "interest_rate_diff",
        "inflation_domestic", "inflation_foreign", "inflation_diff",
        "unemployment_domestic", "unemployment_foreign",
        "trade_balance_domestic", "trade_balance_foreign",
    ]

    sentiment = [
        "retail_long_pct", "retail_short_pct", "retail_sentiment_ratio",
        "cot_net_long_commercial", "cot_net_long_noncommercial",
        "cot_change_commercial", "cot_change_noncommercial", "cot_oi_total",
    ]

    return technical, fundamental, sentiment


# Backward-compatible aliases used by older modules
add_technical_indicators   = compute_indicators
add_multi_timeframe_features = add_multi_timeframe_features  # no-op but explicit


#  CLI entry point

if __name__ == "__main__":
    from config import CURRENCY_PAIRS
    for p in CURRENCY_PAIRS:
        frame = build_complete_dataset(pair=p)
        print(f"  {p}: {frame.shape}")