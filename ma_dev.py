"""MA60 deviation hysteresis signal for the two dividend candidates.

Rule (signal generated on T close, executed on T+1 open):
    MA60_t = mean(close[t-59 .. t])
    dev_t  = close_t / MA60_t - 1
    dev <= -5% -> full position (1.0)
    dev >= +7% -> flat (0.0)
    otherwise  -> hold the previous 0/1 state (initial state is flat)

The strategy sleeve is sized at 50% of the overall portfolio, so a 100% sleeve
position corresponds to a 50% overall portfolio position.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from settings import DEFAULT_SETTINGS, INSTRUMENTS, Settings

BUY_LABEL = "买入"
SELL_LABEL = "卖出"


def _prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
    required = ("date", "open", "high", "low", "close")
    missing = [col for col in required if col not in bars.columns]
    if missing:
        raise ValueError(f"bars missing required columns: {missing}")
    work = bars.copy()
    work["date"] = pd.to_datetime(work["date"])
    for col in ("open", "high", "low", "close"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["date", "open", "high", "low", "close"])
    work = work.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last")
    work = work.reset_index(drop=True)
    if work.empty:
        raise ValueError("no valid rows for MA60 signal")
    if (work[["open", "close"]].to_numpy() <= 0).any():
        raise ValueError("prices must be strictly positive")
    return work


def compute_signal_frame(
    bars: pd.DataFrame,
    settings: Settings | None = None,
) -> pd.DataFrame:
    """Build MA60, deviation, hysteresis target, T+1 held position, and returns."""

    settings = settings or DEFAULT_SETTINGS
    frame = _prepare_bars(bars)
    close = frame["close"].astype("float64")
    open_px = frame["open"].astype("float64")
    window = int(settings.ma_dev_window)
    buy_th = float(settings.ma_dev_buy)
    sell_th = float(settings.ma_dev_sell)

    ma = close.rolling(window, min_periods=window).mean()
    dev = close / ma - 1.0
    frame["ma60"] = ma
    frame["dev"] = dev

    n = len(frame)
    target = np.zeros(n, dtype=float)
    trigger: list[str] = []
    state = 0.0
    for i in range(n):
        d = dev.iat[i]
        sig = ""
        if np.isfinite(d):
            if d <= buy_th and state < 0.5:
                state = 1.0
                sig = BUY_LABEL
            elif d >= sell_th and state > 0.5:
                state = 0.0
                sig = SELL_LABEL
        target[i] = state
        trigger.append(sig)

    frame["target"] = target
    frame["signal"] = trigger
    # Daily open executes the previous close's target, so day t holds target[t-1].
    frame["held"] = pd.Series(target, index=frame.index).shift(1).fillna(0.0)
    frame["held_prev"] = frame["held"].shift(1).fillna(0.0)

    actions: list[str] = []
    for i in range(n):
        sig = trigger[i]
        if sig == BUY_LABEL:
            actions.append("买入（满仓）")
        elif sig == SELL_LABEL:
            actions.append("卖出（清仓）")
        elif target[i] > 0.5:
            actions.append("维持满仓")
        else:
            actions.append("维持空仓")
    frame["action"] = actions

    prev_close = close.shift(1)
    overnight = open_px / prev_close - 1.0
    intraday = close / open_px - 1.0
    trade = (frame["held"] - frame["held_prev"]).abs()
    cost = trade * float(settings.cost_one_way)
    frame["turnover"] = trade
    frame["ret_timing"] = (
        frame["held_prev"] * overnight.fillna(0.0)
        + frame["held"] * intraday.fillna(0.0)
        - cost
    )
    frame["ret_bh"] = close.pct_change().fillna(0.0)
    frame["nav_timing"] = (1.0 + frame["ret_timing"]).cumprod()
    frame["nav_bh"] = close / close.iloc[0]
    return frame


def _extract_trades(frame: pd.DataFrame, cost_one_way: float) -> pd.DataFrame:
    """Round trips executed at the open of the day after the close signal."""

    rows: list[dict[str, Any]] = []
    held = frame["held"].to_numpy(dtype=float)
    held_prev = frame["held_prev"].to_numpy(dtype=float)
    dates = frame["date"].to_numpy()
    opens = frame["open"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)

    in_pos = False
    entry_i = -1
    def _date(i: int) -> pd.Timestamp | None:
        return pd.Timestamp(dates[i]) if 0 <= i < len(dates) else None

    for i in range(len(frame)):
        if not in_pos and held[i] > 0.5 and held_prev[i] < 0.5:
            in_pos = True
            entry_i = i
        elif in_pos and held[i] < 0.5 and held_prev[i] > 0.5:
            entry_px = float(opens[entry_i])
            exit_px = float(opens[i])
            gross = exit_px / entry_px - 1.0
            rows.append(
                {
                    "entry_signal_date": _date(entry_i - 1),
                    "entry_date": _date(entry_i),
                    "exit_signal_date": _date(i - 1),
                    "exit_date": _date(i),
                    "entry_open": entry_px,
                    "exit_price": exit_px,
                    "holding_days": int(i - entry_i),
                    "gross_return_pct": float(gross * 100.0),
                    "net_return_pct": float((gross - 2.0 * cost_one_way) * 100.0),
                    "status": "已平仓",
                }
            )
            in_pos = False

    if in_pos:
        entry_px = float(opens[entry_i])
        last_px = float(closes[-1])
        gross = last_px / entry_px - 1.0
        rows.append(
            {
                "entry_signal_date": _date(entry_i - 1),
                "entry_date": _date(entry_i),
                "exit_signal_date": None,
                "exit_date": None,
                "entry_open": entry_px,
                "exit_price": last_px,
                "holding_days": int(len(frame) - 1 - entry_i),
                "gross_return_pct": float(gross * 100.0),
                "net_return_pct": float((gross - cost_one_way) * 100.0),
                "status": "持仓中",
            }
        )
    return pd.DataFrame(rows)


def _window_metrics(display: pd.DataFrame, settings: Settings) -> dict[str, Any]:
    if len(display) < 2:
        return {}
    start = pd.Timestamp(display["date"].iloc[0])
    end = pd.Timestamp(display["date"].iloc[-1])
    years = max((end - start).days / 365.25, 1e-9)
    ret = display["ret_timing"].astype(float).copy()
    ret.iloc[0] = 0.0  # start NAV at the first displayed close
    nav = (1.0 + ret).cumprod()
    total = float(nav.iloc[-1] - 1.0)
    cagr = float((1.0 + total) ** (1.0 / years) - 1.0)
    vol = float(ret.iloc[1:].std(ddof=1) * np.sqrt(settings.trading_days)) if len(ret) > 2 else 0.0
    mdd = float((nav / nav.cummax() - 1.0).min())
    sharpe = float((cagr - settings.rf) / vol) if vol > 0 else None
    calmar = float(cagr / abs(mdd)) if mdd < 0 else None

    closes = display["close"].astype(float)
    bh_nav = closes / closes.iloc[0]
    bh_total = float(bh_nav.iloc[-1] - 1.0)
    bh_cagr = float((1.0 + bh_total) ** (1.0 / years) - 1.0)
    bh_mdd = float((bh_nav / bh_nav.cummax() - 1.0).min())

    avg_pos = float(display["held"].astype(float).mean() * 100.0)
    switches = int((display["turnover"].astype(float) > 0).sum())
    cost_drag = float(display["turnover"].astype(float).sum() * settings.cost_one_way * 100.0)
    return {
        "start": start.strftime("%Y-%m-%d"),
        "end": end.strftime("%Y-%m-%d"),
        "trading_days": int(len(display)),
        "total_return_pct": total * 100.0,
        "annual_return_pct": cagr * 100.0,
        "annual_volatility_pct": vol * 100.0,
        "sharpe": sharpe,
        "max_drawdown_pct": mdd * 100.0,
        "calmar": calmar,
        "avg_position_pct": avg_pos,
        "switches": switches,
        "cost_drag_pct": cost_drag,
        "buy_hold_total_return_pct": bh_total * 100.0,
        "buy_hold_annual_return_pct": bh_cagr * 100.0,
        "buy_hold_max_drawdown_pct": bh_mdd * 100.0,
    }


def _latest_summary(
    code: str,
    role: str,
    frame: pd.DataFrame,
    settings: Settings,
) -> dict[str, Any]:
    last = frame.iloc[-1]
    target = float(last["target"])
    held = float(last["held"])
    dev = float(last["dev"]) if np.isfinite(last["dev"]) else None
    signals = frame.loc[frame["signal"] != ""]
    last_trigger = signals.iloc[-1] if not signals.empty else None
    return {
        "code": code,
        "role": role,
        "name": INSTRUMENTS.get(code, {}).get("name", code),
        "full_name": INSTRUMENTS.get(code, {}).get("full_name", ""),
        "short_label": INSTRUMENTS.get(code, {}).get("short_label", code),
        "data_start": pd.Timestamp(frame["date"].iloc[0]).strftime("%Y-%m-%d"),
        "data_end": pd.Timestamp(last["date"]).strftime("%Y-%m-%d"),
        "close": float(last["close"]),
        "ma60": float(last["ma60"]) if np.isfinite(last["ma60"]) else None,
        "dev_pct": dev * 100.0 if dev is not None else None,
        "buy_threshold_pct": float(settings.ma_dev_buy * 100.0),
        "sell_threshold_pct": float(settings.ma_dev_sell * 100.0),
        "signal": str(last["signal"]),
        "action": str(last["action"]),
        "target": target,
        "held": held,
        "strategy_target_pct": target * 100.0,
        "strategy_held_pct": held * 100.0,
        "portfolio_target_pct": target * float(settings.ma_dev_portfolio_share) * 100.0,
        "portfolio_held_pct": held * float(settings.ma_dev_portfolio_share) * 100.0,
        "last_trigger_date": (
            pd.Timestamp(last_trigger["date"]).strftime("%Y-%m-%d") if last_trigger is not None else None
        ),
        "last_trigger_signal": str(last_trigger["signal"]) if last_trigger is not None else None,
        "last_trigger_dev_pct": (
            float(last_trigger["dev"]) * 100.0 if last_trigger is not None else None
        ),
    }


def compute_ma_dev_bundle(
    frames: dict[str, pd.DataFrame],
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compute signal, trades, window metrics, and latest readings for both candidates."""

    settings = settings or DEFAULT_SETTINGS
    missing = [code for code in settings.dividend_candidates if code not in frames]
    if missing:
        raise ValueError(f"missing candidate price frames: {missing}")

    candidates: dict[str, dict[str, Any]] = {}
    latest: dict[str, dict[str, Any]] = {}
    for code in settings.dividend_candidates:
        role = "主标的" if code == settings.dividend_primary else "备选"
        frame = compute_signal_frame(frames[code], settings)
        end = pd.Timestamp(frame["date"].iloc[-1])
        display_start = end - pd.DateOffset(years=int(settings.ma_dev_display_years))
        display = frame.loc[frame["date"] >= display_start].reset_index(drop=True)
        if display.empty:
            display = frame.tail(min(len(frame), 756)).reset_index(drop=True)
        trades = _extract_trades(frame, float(settings.cost_one_way))
        metrics = _window_metrics(display, settings)
        latest_row = _latest_summary(code, role, frame, settings)
        candidates[code] = {
            "code": code,
            "role": role,
            "frame": frame,
            "display": display,
            "trades": trades,
            "metrics": metrics,
            "latest": latest_row,
        }
        latest[code] = latest_row

    return {
        "candidates": candidates,
        "latest": latest,
        "primary": settings.dividend_primary,
        "backup": settings.dividend_backup,
        "settings": settings,
    }