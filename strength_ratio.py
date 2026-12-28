"""Relative-strength analysis: dividend low-vol ETF vs S&P 500 ETF.

The strength ratio is the ratio of cumulative return factors over the display
window::

    RS(t) = (P_DIV(t) / P_DIV(t0)) / (P_SP(t) / P_SP(t0))

It starts at 1.0. A value above 1 means the dividend low-vol ETF's cumulative
return is higher than the S&P 500 ETF's since ``t0``; a rising ratio means the
dividend low-vol leg is strengthening. Rolling bands, z-scores, range
positions, and relative volatility are computed on the full common history
first (for warm-up) and then rebased to ``t0`` for display.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from settings import DEFAULT_SETTINGS, Settings

SP_CODE = "513650"
DIV_CODE = "515450"


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _strength_state(ratio: float, ma_short: float, ma_long: float) -> str:
    if not np.isfinite(ma_short) or not np.isfinite(ma_long):
        return "数据不足"
    if ratio > ma_short > ma_long:
        return "红利低波相对强势"
    if ratio < ma_short < ma_long:
        return "标普500相对强势"
    if ratio >= ma_long:
        return "强弱交错（比值在中期均线上方）"
    return "强弱交错（比值在中期均线下方）"


def _range_state(position_pct: float | None) -> str:
    if position_pct is None or not np.isfinite(position_pct):
        return "数据不足"
    if position_pct >= 80.0:
        return "接近一年区间上沿"
    if position_pct <= 20.0:
        return "接近一年区间下沿"
    return "一年区间中部"


def compute_ratio_analysis(
    prices: pd.DataFrame,
    settings: Settings | None = None,
    *,
    div_code: str | None = None,
) -> dict[str, Any]:
    """Build the recent strength curve, bands, and summary readings.

    ``div_code`` defaults to 515450 for backward compatibility; pass 512890
    to compute the backup candidate's relative-strength curve.
    """

    settings = settings or DEFAULT_SETTINGS
    div_code = div_code or DIV_CODE
    missing = [code for code in (SP_CODE, div_code) if code not in prices.columns]
    if missing:
        raise ValueError(f"prices missing ratio columns: {missing}")

    panel = prices.loc[:, [SP_CODE, div_code]].sort_index(kind="mergesort").astype(float).dropna()
    if len(panel) < 20:
        raise ValueError("not enough common trading days for relative-strength analysis")
    if (panel.to_numpy() <= 0).any():
        raise ValueError("prices must be strictly positive")

    sp = panel[SP_CODE]
    div = panel[div_code]
    sp_nav = sp / sp.iloc[0]
    div_nav = div / div.iloc[0]
    # Dividend / S&P 500: rising ratio means dividend low-vol is outperforming.
    ratio = div_nav / sp_nav

    ma_short, ma_long = settings.ma_windows
    ratio_ma_window = int(settings.ratio_ma_window)
    vol_short, vol_long = settings.vol_windows
    band_window = min(settings.band_window, len(panel))

    df = pd.DataFrame(index=panel.index)
    df["sp_close"] = sp
    df["div_close"] = div
    df["sp_nav"] = sp_nav
    df["div_nav"] = div_nav
    df["ratio"] = ratio

    for window in dict.fromkeys((ma_short, ma_long, ratio_ma_window)):
        df[f"ma{window}"] = ratio.rolling(window, min_periods=window).mean()

    band_mean = ratio.rolling(band_window, min_periods=band_window).mean()
    band_std = ratio.rolling(band_window, min_periods=band_window).std(ddof=1)
    df["band_mean"] = band_mean
    df["band_upper"] = band_mean + band_std
    df["band_lower"] = band_mean - band_std
    df["band_2sigma_upper"] = band_mean + 2.0 * band_std
    df["band_2sigma_lower"] = band_mean - 2.0 * band_std
    df["zscore"] = (ratio - band_mean) / band_std.where(band_std > 0)

    range_high = ratio.rolling(band_window, min_periods=band_window).max()
    range_low = ratio.rolling(band_window, min_periods=band_window).min()
    span = range_high - range_low
    df["range_high"] = range_high
    df["range_low"] = range_low
    df["range_pos_pct"] = ((ratio - range_low) / span.where(span > 0)) * 100.0

    log_ratio = np.log(ratio)
    log_change = log_ratio.diff()
    for window in (vol_short, vol_long):
        df[f"vol{window}"] = (
            log_change.rolling(window, min_periods=window).std(ddof=1)
            * np.sqrt(settings.trading_days)
            * 100.0
        )

    horizon_rows: list[dict[str, Any]] = []
    for horizon in settings.horizons:
        if horizon <= 0 or horizon >= len(panel):
            continue
        sp_ret = sp.iloc[-1] / sp.iloc[-1 - horizon] - 1.0
        div_ret = div.iloc[-1] / div.iloc[-1 - horizon] - 1.0
        diff_pp = (sp_ret - div_ret) * 100.0
        df[f"rel{horizon}"] = (
            (sp / sp.shift(horizon) - 1.0) - (div / div.shift(horizon) - 1.0)
        ) * 100.0
        horizon_rows.append(
            {
                "window_days": int(horizon),
                "start_date": panel.index[-1 - horizon].strftime("%Y-%m-%d"),
                "end_date": panel.index[-1].strftime("%Y-%m-%d"),
                "sp_return_pct": float(sp_ret * 100.0),
                "div_return_pct": float(div_ret * 100.0),
                "return_diff_pp": float(diff_pp),
                "ratio_multiple": float((1.0 + div_ret) / (1.0 + sp_ret)),
                "leader": "标普500" if diff_pp > 0 else ("红利低波" if diff_pp < 0 else "持平"),
            }
        )

    display_n = min(settings.ratio_lookback, len(df) - 1)
    start_pos = len(df) - 1 - display_n
    display = df.iloc[start_pos:].copy()

    sp_base = float(display["sp_nav"].iloc[0])
    div_base = float(display["div_nav"].iloc[0])
    display["sp_nav"] = display["sp_nav"] / sp_base
    display["div_nav"] = display["div_nav"] / div_base
    ratio_base = float(df["ratio"].iloc[start_pos])
    scale_cols = [
        "ratio",
        f"ma{ratio_ma_window}",
        f"ma{ma_short}",
        f"ma{ma_long}",
        "band_mean",
        "band_upper",
        "band_lower",
        "band_2sigma_upper",
        "band_2sigma_lower",
        "range_high",
        "range_low",
    ]
    for col in scale_cols:
        display[col] = display[col] / ratio_base

    last = display.iloc[-1]
    ratio_end = float(last["ratio"])
    sp_return = float(last["sp_nav"] - 1.0) * 100.0
    div_return = float(last["div_nav"] - 1.0) * 100.0

    trailing_ratio = ratio.iloc[-band_window:]
    percentile_252 = float((trailing_ratio <= trailing_ratio.iloc[-1]).mean() * 100.0)

    latest: dict[str, Any] = {
        "sp_code": SP_CODE,
        "div_code": div_code,
        "data_start": panel.index[0].strftime("%Y-%m-%d"),
        "data_end": panel.index[-1].strftime("%Y-%m-%d"),
        "data_rows": int(len(panel)),
        "window_start": display.index[0].strftime("%Y-%m-%d"),
        "window_end": display.index[-1].strftime("%Y-%m-%d"),
        "window_trading_days": int(display_n),
        "window_price_points": int(len(display)),
        "sp_close": float(last["sp_close"]),
        "div_close": float(last["div_close"]),
        "raw_price_ratio": float(last["div_close"] / last["sp_close"]),
        "sp_return_pct": sp_return,
        "div_return_pct": div_return,
        "return_diff_pp": sp_return - div_return,
        "ratio_end": ratio_end,
        "ratio_change_pct": (ratio_end - 1.0) * 100.0,
        "ratio_ma_window": ratio_ma_window,
        "ratio_ma": _num(last[f"ma{ratio_ma_window}"]),
        "ma_short_window": int(ma_short),
        "ma_long_window": int(ma_long),
        "ma_short": _num(last[f"ma{ma_short}"]),
        "ma_long": _num(last[f"ma{ma_long}"]),
        "band_window": int(band_window),
        "band_mean": _num(last["band_mean"]),
        "band_upper": _num(last["band_upper"]),
        "band_lower": _num(last["band_lower"]),
        "band_2sigma_upper": _num(last["band_2sigma_upper"]),
        "band_2sigma_lower": _num(last["band_2sigma_lower"]),
        "zscore": _num(last["zscore"]),
        "percentile_window_pct": _num(percentile_252),
        "range_high": _num(last["range_high"]),
        "range_low": _num(last["range_low"]),
        "range_position_pct": _num(last["range_pos_pct"]),
        "rel_short_pp": _num(last.get(f"rel{ma_short}")),
        "rel_long_pp": _num(last.get(f"rel{ma_long}")),
        "vol_short_window": int(vol_short),
        "vol_long_window": int(vol_long),
        "vol_short_pct": _num(last.get(f"vol{vol_short}")),
        "vol_long_pct": _num(last.get(f"vol{vol_long}")),
        "strength_state": _strength_state(ratio_end, float(last[f"ma{ma_short}"]), float(last[f"ma{ma_long}"])),
        "range_state": _range_state(_num(last["range_pos_pct"])),
    }
    latest["horizons"] = horizon_rows

    display.index.name = "date"
    history = df.copy()
    history.index.name = "date"
    horizons = pd.DataFrame(horizon_rows)
    return {
        "display": display,
        "history": history,
        "latest": latest,
        "horizons": horizons,
    }