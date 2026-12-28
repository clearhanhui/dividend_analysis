"""Three-ETF fixed-weight portfolio backtest and performance metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from settings import DEFAULT_SETTINGS, INSTRUMENTS, Settings

FREQUENCIES = {
    "monthly": "M",
    "quarterly": "Q",
    "buy_and_hold": None,
}

STRATEGY_LABEL = "组合 50/25/25（月末再平衡）"


def _rebalance_flags(dates: pd.DatetimeIndex, rebalance: str) -> np.ndarray:
    """Mark the last trading day of each month/quarter; never the final row."""

    if rebalance not in FREQUENCIES:
        raise ValueError(f"unknown rebalance frequency: {rebalance!r}")
    freq = FREQUENCIES[rebalance]
    flags = np.zeros(len(dates), dtype=bool)
    if freq is None or len(dates) < 2:
        return flags
    periods = dates.to_period(freq)
    flags[:-1] = periods[:-1] != periods[1:]
    return flags


def run_portfolio(
    prices: pd.DataFrame,
    weights: dict[str, float],
    *,
    cost_one_way: float,
    rebalance: str = "monthly",
) -> pd.DataFrame:
    """Simulate daily close-to-close returns with periodic close rebalancing.

    On a rebalance day, the cost is ``turnover * cost_one_way`` of the
    pre-trade portfolio value, where turnover is the sum of absolute weight
    changes (both sell and buy legs). The final row is never rebalanced because
    no holding period follows it.
    """

    if not weights or any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-negative")
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("weights must sum to 1")
    if cost_one_way < 0:
        raise ValueError("cost_one_way cannot be negative")

    codes = list(weights)
    missing = [code for code in codes if code not in prices.columns]
    if missing:
        raise ValueError(f"prices missing weight columns: {missing}")

    frame = prices.loc[:, codes].sort_index(kind="mergesort").astype(float).dropna()
    if frame.empty or (frame.to_numpy() <= 0).any():
        raise ValueError("prices must be non-empty and strictly positive")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("prices index must be sorted")

    dates = pd.DatetimeIndex(frame.index)
    target = np.array([weights[code] for code in codes], dtype=float)
    flags = _rebalance_flags(dates, rebalance)
    values = frame.to_numpy(dtype=float)
    n = len(dates)

    nav = np.empty(n, dtype=float)
    daily_return = np.zeros(n, dtype=float)
    gross_return = np.zeros(n, dtype=float)
    turnover = np.zeros(n, dtype=float)
    cost_drag = np.zeros(n, dtype=float)
    weight_path = np.empty((n, len(codes)), dtype=float)

    nav[0] = 1.0
    weight_path[0] = target
    prev_nav = 1.0
    prev_weights = target.copy()

    for i in range(1, n):
        asset_returns = values[i] / values[i - 1] - 1.0
        drifted = prev_weights * (1.0 + asset_returns)
        gross_factor = float(drifted.sum())
        if gross_factor <= 0:
            raise ValueError(f"portfolio value fell to zero on {dates[i].date()}")
        end_weights = drifted / gross_factor
        gross_return[i] = gross_factor - 1.0

        if flags[i]:
            turnover[i] = float(np.abs(end_weights - target).sum())
            cost_drag[i] = gross_factor * turnover[i] * cost_one_way
            net_factor = gross_factor - cost_drag[i]
            end_weights = target.copy()
        else:
            net_factor = gross_factor

        current_nav = prev_nav * net_factor
        nav[i] = current_nav
        daily_return[i] = net_factor - 1.0
        weight_path[i] = end_weights
        prev_nav = current_nav
        prev_weights = end_weights

    result = pd.DataFrame(
        {
            "date": dates,
            "nav": nav,
            "daily_return": daily_return,
            "gross_return": gross_return,
            "turnover": turnover,
            "cost_drag": cost_drag,
        }
    )
    for j, code in enumerate(codes):
        result[f"w_{code}"] = weight_path[:, j]
    result["drawdown"] = result["nav"] / result["nav"].cummax() - 1.0
    return result.set_index("date")


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def compute_metrics(
    nav: pd.Series,
    *,
    rf: float = 0.017,
    trading_days: int = 252,
) -> dict[str, Any]:
    """Compute return, volatility, Sharpe, drawdown, and monthly statistics."""

    series = nav.astype(float).dropna()
    if len(series) < 2:
        raise ValueError("at least two NAV observations are required")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("NAV index must be a DatetimeIndex")

    start, end = series.index[0], series.index[-1]
    total_return = float(series.iloc[-1] / series.iloc[0] - 1.0)
    years = max((end - start).days / 365.25, 1.0 / 365.25)
    annual_return = float((1.0 + total_return) ** (1.0 / years) - 1.0) if total_return > -1 else -1.0

    daily = series.pct_change().dropna()
    volatility = float(daily.std(ddof=1) * np.sqrt(trading_days)) if len(daily) > 1 else float("nan")
    sharpe = (annual_return - rf) / volatility if np.isfinite(volatility) and volatility > 0 else float("nan")

    drawdown = series / series.cummax() - 1.0
    trough = drawdown.idxmin()
    max_drawdown = float(drawdown.min())
    peak = series.loc[:trough].idxmax()
    recovered = series.loc[trough:]
    recovered = recovered.loc[recovered >= series.loc[peak]]
    recovery = recovered.index[0] if len(recovered) else None
    calmar = annual_return / abs(max_drawdown) if max_drawdown < 0 else float("nan")

    month_returns = daily.groupby(daily.index.to_period("M")).apply(lambda s: float((1.0 + s).prod() - 1.0))
    # Drop partial first/last months for best/worst-month statistics.
    first_partial = start.day != 1
    last_partial = (end + pd.Timedelta(days=1)).day != 1
    full_months = month_returns.copy()
    if len(full_months) > 2:
        if first_partial:
            full_months = full_months.iloc[1:]
        if last_partial:
            full_months = full_months.iloc[:-1]
    if full_months.empty:
        full_months = month_returns

    return {
        "start": start.strftime("%Y-%m-%d"),
        "end": end.strftime("%Y-%m-%d"),
        "trading_days": int(len(series)),
        "return_days": int(len(daily)),
        "years": float(years),
        "final_nav": float(series.iloc[-1]),
        "total_return_pct": total_return * 100.0,
        "annual_return_pct": annual_return * 100.0,
        "annual_volatility_pct": volatility * 100.0,
        "sharpe": _safe_float(sharpe),
        "max_drawdown_pct": max_drawdown * 100.0,
        "peak_date": peak.strftime("%Y-%m-%d"),
        "trough_date": trough.strftime("%Y-%m-%d"),
        "recovery_date": recovery.strftime("%Y-%m-%d") if recovery is not None else None,
        "calmar": _safe_float(calmar),
        "best_day_pct": float(daily.max() * 100.0),
        "worst_day_pct": float(daily.min() * 100.0),
        "positive_day_ratio_pct": float((daily > 0).mean() * 100.0),
        "best_month_pct": float(full_months.max() * 100.0),
        "worst_month_pct": float(full_months.min() * 100.0),
        "positive_month_ratio_pct": float((full_months > 0).mean() * 100.0),
        "full_month_count": int(len(full_months)),
        "rf_pct": rf * 100.0,
    }


def calendar_returns(nav: pd.Series) -> list[dict[str, Any]]:
    """Calendar-year returns, including clearly flagged partial first/last years."""

    series = nav.astype(float).dropna()
    rows: list[dict[str, Any]] = []
    for year in sorted(series.index.year.unique()):
        in_year = series.loc[series.index.year == year]
        if in_year.empty:
            continue
        prior = series.loc[series.index.year < year]
        base = float(prior.iloc[-1]) if len(prior) else float(in_year.iloc[0])
        end_value = float(in_year.iloc[-1])
        is_first = year == series.index[0].year
        is_last = year == series.index[-1].year
        partial = (is_first and series.index[0].month != 1) or (
            is_last and (series.index[-1].month != 12 or series.index[-1].day != 31)
        )
        rows.append(
            {
                "year": int(year),
                "return_pct": (end_value / base - 1.0) * 100.0,
                "partial": bool(partial),
                "is_ytd": bool(is_last and partial),
                "start_date": in_year.index[0].strftime("%Y-%m-%d"),
                "end_date": in_year.index[-1].strftime("%Y-%m-%d"),
            }
        )
    return rows


def run_backtest_bundle(
    prices: pd.DataFrame,
    settings: Settings | None = None,
    *,
    end: str | None = None,
) -> dict[str, Any]:
    """Slice the trailing N-year window and compute all backtest artifacts."""

    settings = settings or DEFAULT_SETTINGS
    panel = prices.sort_index(kind="mergesort").astype(float).dropna()
    if end is not None:
        panel = panel.loc[panel.index <= pd.Timestamp(end)]
    if panel.empty:
        raise ValueError("no price data available for backtest")
    end_ts = panel.index.max()
    start_ts = end_ts - pd.DateOffset(years=settings.backtest_years)
    window = panel.loc[panel.index >= start_ts]
    if len(window) < 2:
        raise ValueError("insufficient common trading days for the backtest window")

    weights = {code: float(w) for code, w in settings.weights.items()}
    missing = [code for code in weights if code not in window.columns]
    if missing:
        raise ValueError(f"price panel missing portfolio assets: {missing}")

    equity = run_portfolio(
        window,
        weights,
        cost_one_way=settings.cost_one_way,
        rebalance="monthly",
    )
    metrics = compute_metrics(equity["nav"], rf=settings.rf, trading_days=settings.trading_days)
    metrics.update(
        {
            "rule": "月末最后一个交易日收盘再平衡至目标权重",
            "cost_one_way_bps": settings.cost_one_way * 10_000.0,
            "rebalance_count": int((equity["turnover"] > 1e-12).sum()),
            "total_turnover": float(equity["turnover"].sum()),
            "total_cost_drag_pct": float(equity["cost_drag"].sum() * 100.0),
        }
    )

    # Summary table: strategy plus each constituent's buy-and-hold result.
    summary_rows: list[dict[str, Any]] = []
    base = {
        "名称": STRATEGY_LABEL,
        "代码": "组合",
        "累计收益%": metrics["total_return_pct"],
        "年化收益%": metrics["annual_return_pct"],
        "年化波动%": metrics["annual_volatility_pct"],
        "夏普": metrics["sharpe"],
        "最大回撤%": metrics["max_drawdown_pct"],
        "Calmar": metrics["calmar"],
        "调仓次数": metrics["rebalance_count"],
        "累计换手": metrics["total_turnover"],
        "累计成本拖累%": metrics["total_cost_drag_pct"],
    }
    summary_rows.append(base)
    for code, weight in weights.items():
        asset_nav = window[code] / window[code].iloc[0]
        asset_metrics = compute_metrics(asset_nav, rf=settings.rf, trading_days=settings.trading_days)
        summary_rows.append(
            {
                "名称": f"{INSTRUMENTS.get(code, {}).get('name', code)}（买入持有）",
                "代码": code,
                "累计收益%": asset_metrics["total_return_pct"],
                "年化收益%": asset_metrics["annual_return_pct"],
                "年化波动%": asset_metrics["annual_volatility_pct"],
                "夏普": asset_metrics["sharpe"],
                "最大回撤%": asset_metrics["max_drawdown_pct"],
                "Calmar": asset_metrics["calmar"],
                "调仓次数": 0,
                "累计换手": 0.0,
                "累计成本拖累%": 0.0,
            }
        )
    summary = pd.DataFrame(summary_rows)

    # Calendar-year returns for the portfolio and each asset.
    cal_rows: list[dict[str, Any]] = []
    strategy_cal = {row["year"]: row for row in calendar_returns(equity["nav"])}
    asset_cal = {
        code: {row["year"]: row for row in calendar_returns(window[code] / window[code].iloc[0])}
        for code in weights
    }
    for year in sorted(strategy_cal):
        srow = strategy_cal[year]
        row_out: dict[str, Any] = {
            "年份": year,
            "区间起点": srow["start_date"],
            "区间终点": srow["end_date"],
            "是否部分年度": "是" if srow["partial"] else "否",
            "组合%": srow["return_pct"],
        }
        for code in weights:
            row_out[f"{code}%"] = asset_cal[code][year]["return_pct"]
        cal_rows.append(row_out)
    calendar = pd.DataFrame(cal_rows)

    # Rebalancing sensitivity: monthly (main), quarterly, and buy-and-hold.
    variant_rows: list[dict[str, Any]] = []
    for rule, label in (
        ("monthly", "月末再平衡（主口径）"),
        ("quarterly", "季末再平衡"),
        ("buy_and_hold", "买入持有不再平衡"),
    ):
        sim = equity if rule == "monthly" else run_portfolio(
            window,
            weights,
            cost_one_way=settings.cost_one_way,
            rebalance=rule,
        )
        m = compute_metrics(sim["nav"], rf=settings.rf, trading_days=settings.trading_days)
        variant_rows.append(
            {
                "再平衡规则": label,
                "累计收益%": m["total_return_pct"],
                "年化收益%": m["annual_return_pct"],
                "年化波动%": m["annual_volatility_pct"],
                "夏普": m["sharpe"],
                "最大回撤%": m["max_drawdown_pct"],
                "Calmar": m["calmar"],
                "调仓次数": int((sim["turnover"] > 1e-12).sum()),
                "累计换手": float(sim["turnover"].sum()),
                "累计成本拖累%": float(sim["cost_drag"].sum() * 100.0),
            }
        )
    variants = pd.DataFrame(variant_rows)

    return {
        "window_prices": window,
        "equity": equity,
        "metrics": metrics,
        "summary": summary,
        "calendar": calendar,
        "variants": variants,
    }