"""
NeuroFX - Price-Action Feature Engineering
Prashant Kumar, Swansea University (2249164)

Derives trading-oriented features from raw OHLCV candles:

    * Candlestick anatomy  - body/wick ratios, pattern flags
    * Structure             rolling support/resistance, swing points
    * Trend                - higher-high/higher-low scoring, MA positioning
    * Momentum             - multi-horizon rate-of-change, acceleration
    * Volume               - relative volume, up-day vs down-day volume
    * Mean reversion       - Bollinger z-score, gap analysis

These features encode the kind of chart reading a discretionary trader
does visually, making them available to the ML pipeline as numeric inputs.
"""

import numpy as np
import pandas as pd


def add_price_action_features(df):
    """Append ~40 price-action columns to an OHLCV DataFrame (in-place copy)."""
    df = df.copy()

    body      = df["close"] - df["open"]
    body_abs  = body.abs()
    full_range = df["high"] - df["low"]
    upper_wick = df["high"] - df[["open", "close"]].max(axis=1)
    lower_wick = df[["open", "close"]].min(axis=1) - df["low"]

    # Candle anatomy
    df["candle_body_ratio"]  = body_abs / (full_range + 1e-10)
    df["upper_wick_ratio"]   = upper_wick / (full_range + 1e-10)
    df["lower_wick_ratio"]   = lower_wick / (full_range + 1e-10)
    df["is_bullish"]         = (body > 0).astype(float)

    # Classic single- and two-bar patterns
    df["pattern_doji"] = (body_abs / (full_range + 1e-10) < 0.1).astype(float)

    df["pattern_hammer"] = (
        (lower_wick > 2 * body_abs) &
        (upper_wick < body_abs * 0.5) &
        (body > 0)
    ).astype(float)

    df["pattern_shooting_star"] = (
        (upper_wick > 2 * body_abs) &
        (lower_wick < body_abs * 0.5) &
        (body < 0)
    ).astype(float)

    prev_body = body.shift(1)
    df["pattern_bull_engulf"] = (
        (body > 0) & (prev_body < 0) &
        (df["close"] > df["open"].shift(1)) &
        (df["open"]  < df["close"].shift(1))
    ).astype(float)

    df["pattern_bear_engulf"] = (
        (body < 0) & (prev_body > 0) &
        (df["open"]  > df["close"].shift(1)) &
        (df["close"] < df["open"].shift(1))
    ).astype(float)

    # Run-length of same-direction candles
    df["consecutive_bullish"] = _run_length(df["is_bullish"], target=1.0)
    df["consecutive_bearish"] = _run_length(df["is_bullish"], target=0.0)

    # Rolling support & resistance
    for window in (10, 20):
        hi = df["high"].rolling(window).max()
        lo = df["low"].rolling(window).min()
        span = hi - lo
        df[f"price_position_{window}"]      = (df["close"] - lo) / (span + 1e-10)
        df[f"dist_to_resistance_{window}"]  = (hi - df["close"]) / df["close"]
        df[f"dist_to_support_{window}"]     = (df["close"] - lo) / df["close"]
        # keep raw levels for potential charting use
        df[f"resistance_{window}"] = hi
        df[f"support_{window}"]    = lo

    # Swing detection
    df["swing_high"] = _find_swing_highs(df["high"], radius=5)
    df["swing_low"]  = _find_swing_lows(df["low"],   radius=5)
    df["bars_since_swing_high"] = _bars_since_event(df["swing_high"])
    df["bars_since_swing_low"]  = _bars_since_event(df["swing_low"])

    # Distance from key moving averages (normalised by MA value)
    for period in (20, 50, 100, 200):
        ma = df["close"].rolling(period).mean()
        df[f"price_vs_ma{period}"] = (df["close"] - ma) / (ma + 1e-10)

    # Trend-strength score: fraction of recent bars making HH / HL
    df["higher_high"] = (df["high"] > df["high"].shift(1)).astype(float)
    df["higher_low"]  = (df["low"]  > df["low"].shift(1)).astype(float)
    df["trend_score_5"] = (
        df["higher_high"].rolling(5).mean()
        + df["higher_low"].rolling(5).mean()
        - 1.0
    )

    # Multi-horizon rate of change
    for n in (3, 5, 10, 20):
        df[f"roc_{n}"] = df["close"].pct_change(n)

    # Momentum acceleration (second derivative of price)
    roc5 = df["close"].pct_change(5)
    df["momentum_accel"] = roc5 - roc5.shift(5)

    # Volume analysis 
    if "volume" in df.columns and df["volume"].sum() > 0:
        vol_ma = df["volume"].rolling(20).mean()
        df["volume_ratio"] = df["volume"] / (vol_ma + 1e-10)
        up_vol = (df["volume"] * df["is_bullish"]).rolling(10).mean()
        dn_vol = (df["volume"] * (1 - df["is_bullish"])).rolling(10).mean().clip(lower=1)
        df["volume_up_ratio"] = up_vol / dn_vol

    # Gap analysis
    prev_close = df["close"].shift(1)
    df["gap"] = (df["open"] - prev_close) / prev_close
    df["gap_filled"] = (
        ((df["gap"] > 0) & (df["low"]  <= prev_close)) |
        ((df["gap"] < 0) & (df["high"] >= prev_close))
    ).astype(float)

    # Bollinger z-score (how far price is from the 20-day mean in σ units)
    mu    = df["close"].rolling(20).mean()
    sigma = df["close"].rolling(20).std()
    df["bb_zscore"] = (df["close"] - mu) / (sigma + 1e-10)

    return df


# internal helpers

def _run_length(series, target):
    """Count consecutive bars where `series == target`."""
    groups = (series != target).cumsum()
    return series.groupby(groups).cumsum()


def _find_swing_highs(highs, radius=5):
    """Flag bars that are the highest within ±radius bars."""
    flags = pd.Series(0.0, index=highs.index)
    for i in range(radius, len(highs) - radius):
        window = highs.iloc[i - radius : i + radius + 1]
        if highs.iloc[i] == window.max():
            flags.iloc[i] = 1.0
    return flags


def _find_swing_lows(lows, radius=5):
    """Flag bars that are the lowest within ±radius bars."""
    flags = pd.Series(0.0, index=lows.index)
    for i in range(radius, len(lows) - radius):
        window = lows.iloc[i - radius : i + radius + 1]
        if lows.iloc[i] == window.min():
            flags.iloc[i] = 1.0
    return flags


def _bars_since_event(event_flags):
    """Count bars elapsed since the last 1.0 in `event_flags`."""
    result = pd.Series(0.0, index=event_flags.index)
    counter = 0
    for i in range(len(event_flags)):
        counter = 0 if event_flags.iloc[i] == 1.0 else counter + 1
        result.iloc[i] = min(counter, 100)   # cap at 100 to avoid outliers
    return result
