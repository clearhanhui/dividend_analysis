"""Charts for the portfolio backtest and relative-strength monitor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from settings import DEFAULT_SETTINGS, INSTRUMENTS, Settings
from strength_ratio import DIV_CODE, SP_CODE

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#cfcfcf"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#bdbdbd"
plt.rcParams["grid.alpha"] = 0.28
plt.rcParams["grid.linewidth"] = 0.7

NAVY = "#1f4e79"
RED = "#c0392b"
GREEN = "#1e8449"
AMBER = "#e69f00"
SLATE = "#34495e"
PURPLE = "#7d3c98"
ASSET_COLORS = {
    "511260": "#7f8c8d",
    "515450": "#2e8b57",
    "513650": "#e67e22",
}


def _date_axis(ax: plt.Axes, dates: pd.DatetimeIndex) -> None:
    locator = mdates.MonthLocator(interval=2)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_xlim(dates[0], dates[-1] + pd.Timedelta(days=6))


def _pct_formatter(value: float, _pos: Any = None) -> str:
    return f"{value:.0f}%"


def plot_backtest(
    bundle: dict[str, Any],
    out_path: Path,
    settings: Settings | None = None,
) -> Path:
    """Three-panel chart: equity curve, drawdown, and calendar-year returns."""

    settings = settings or DEFAULT_SETTINGS
    window = bundle["window_prices"]
    equity = bundle["equity"]
    metrics = bundle["metrics"]
    calendar = bundle["calendar"]

    dates = pd.DatetimeIndex(equity.index)
    fig = plt.figure(figsize=(13.8, 11.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.9, 1.0, 1.05], hspace=0.34)

    fig.text(
        0.065,
        0.977,
        "组合净值曲线｜50% 511260 + 25% 515450 + 25% 513650",
        fontsize=17,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.065,
        0.947,
        f"{metrics['start']} ~ {metrics['end']}（{metrics['trading_days']} 个交易日）"
        f" · 月末再平衡 · 单边成本 {metrics['cost_one_way_bps']:.1f}bp · 起点=1.000",
        fontsize=10,
        color="#59616b",
        ha="left",
        va="top",
    )
    fig.text(
        0.065,
        0.919,
        f"累计收益 {metrics['total_return_pct']:+.2f}% ｜ 年化收益 {metrics['annual_return_pct']:+.2f}% ｜ "
        f"年化波动 {metrics['annual_volatility_pct']:.2f}% ｜ 夏普 {metrics['sharpe']:.2f} ｜ "
        f"最大回撤 {metrics['max_drawdown_pct']:.2f}% ｜ Calmar {metrics['calmar']:.2f}",
        fontsize=10.2,
        color="#1d2b3a",
        ha="left",
        va="top",
        fontweight="bold",
    )

    # Panel 1: portfolio and constituent cumulative curves.
    ax1 = fig.add_subplot(gs[0])
    labels = {}
    for code in ("511260", "515450", "513650"):
        if code not in window.columns:
            continue
        nav = window[code] / window[code].iloc[0]
        total = (nav.iloc[-1] - 1.0) * 100.0
        label = f"{INSTRUMENTS.get(code, {}).get('short_label', code)}  {total:+.1f}%"
        ax1.plot(
            dates,
            nav.to_numpy(),
            color=ASSET_COLORS.get(code, "#888888"),
            lw=1.15,
            alpha=0.78,
            label=label,
            zorder=2,
        )
        labels[code] = label

    strategy_total = metrics["total_return_pct"]
    ax1.plot(
        dates,
        equity["nav"].to_numpy(),
        color=NAVY,
        lw=2.5,
        label=f"组合（50/25/25）  {strategy_total:+.2f}%",
        zorder=6,
    )
    ax1.axhline(1.0, color="#8a8a8a", lw=0.8, ls="--", zorder=1)
    ax1.set_ylabel("净值（起点=1.000）", fontsize=10.5)
    ax1.set_title("组合与成分 ETF 累计净值", loc="left", fontsize=12, fontweight="bold", pad=8)
    ax1.grid(True, axis="y")
    ax1.tick_params(axis="x", labelbottom=False)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    _date_axis(ax1, dates)

    handles, legend_labels = ax1.get_legend_handles_labels()
    # Keep the portfolio first and assets in portfolio-weight order.
    order = {"组合": 0, "511260": 1, "515450": 2, "513650": 3}

    def _legend_key(label: str) -> int:
        for prefix, rank in order.items():
            if label.startswith(prefix):
                return rank
        return 99

    ordered = sorted(zip(handles, legend_labels), key=lambda pair: (_legend_key(pair[1]), pair[1]))
    ax1.legend(
        [h for h, _ in ordered],
        [l for _, l in ordered],
        loc="upper left",
        ncol=2,
        fontsize=8.8,
        frameon=True,
        framealpha=0.9,
        edgecolor="#dddddd",
        borderpad=0.6,
    )

    end_value = float(equity["nav"].iloc[-1])
    ax1.annotate(
        f"{end_value:.3f}",
        xy=(dates[-1], end_value),
        xytext=(8, 0),
        textcoords="offset points",
        color=NAVY,
        fontsize=10,
        fontweight="bold",
        va="center",
        clip_on=False,
    )

    # Panel 2: drawdown.
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    dd = equity["drawdown"].to_numpy() * 100.0
    ax2.plot(dates, dd, color=RED, lw=1.35, zorder=3)
    ax2.fill_between(dates, dd, 0.0, color=RED, alpha=0.14, zorder=2)
    ax2.axhline(0.0, color="#8a8a8a", lw=0.7)
    ax2.yaxis.set_major_formatter(FuncFormatter(_pct_formatter))
    ax2.set_ylabel("回撤", fontsize=10)
    ax2.set_title("组合回撤", loc="left", fontsize=11.5, fontweight="bold", pad=6)
    ax2.grid(True, axis="y")
    ax2.tick_params(axis="x", labelbottom=True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    trough_date = pd.Timestamp(metrics["trough_date"])
    trough_value = max(metrics["max_drawdown_pct"] * 1.28, metrics["max_drawdown_pct"] - 1.5)
    ax2.set_ylim(trough_value, 0.35)
    ax2.annotate(
        f"最大回撤 {metrics['max_drawdown_pct']:.2f}%\n{metrics['trough_date']}",
        xy=(trough_date, metrics["max_drawdown_pct"]),
        xytext=(12, -22),
        textcoords="offset points",
        fontsize=8.8,
        color=RED,
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 0.8, "alpha": 0.7},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        zorder=6,
    )

    # Panel 3: calendar-year returns (skip the partial first year).
    ax3 = fig.add_subplot(gs[2])
    cal_records = calendar.to_dict("records") if isinstance(calendar, pd.DataFrame) else list(calendar)
    last_cal_year = int(cal_records[-1]["年份"]) if cal_records else None
    rows = []
    for row in cal_records:
        year = int(row["年份"])
        partial = str(row["是否部分年度"]) == "是"
        is_ytd = bool(partial and year == last_cal_year)
        if partial and not is_ytd:
            continue
        rows.append({"year": year, "is_ytd": is_ytd, "return_pct": float(row["组合%"])})
    if rows:
        bar_labels = [f"{int(row['year'])}\nYTD" if row["is_ytd"] else str(int(row["year"])) for row in rows]
        values = [float(row["return_pct"]) for row in rows]
        colors = [RED if v >= 0 else GREEN for v in values]
        x_positions = np.arange(len(rows))
        bars = ax3.bar(x_positions, values, width=0.42, color=colors, alpha=0.86, zorder=3)
        ax3.axhline(0.0, color="#6f6f6f", lw=0.8)
        for bar, value in zip(bars, values):
            offset = 6 if value >= 0 else -12
            ax3.annotate(
                f"{value:+.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, value),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=9.5,
                color=RED if value >= 0 else GREEN,
                fontweight="bold",
            )
        ax3.set_xticks(x_positions, bar_labels)
        ax3.set_xlim(-0.6, len(rows) - 0.4)
        low = min(values + [0.0])
        high = max(values + [0.0])
        pad = max(1.5, (high - low) * 0.2)
        ax3.set_ylim(low - pad if low < 0 else -1.0, high + pad)
    ax3.yaxis.set_major_formatter(FuncFormatter(_pct_formatter))
    ax3.set_ylabel("收益", fontsize=10)
    ax3.set_title("分年度收益（2026 为年初至最新数据）", loc="left", fontsize=11.5, fontweight="bold", pad=6)
    ax3.grid(True, axis="y")
    for spine in ("top", "right"):
        ax3.spines[spine].set_visible(False)
    ax3.tick_params(axis="x", labelbottom=True)

    fig.text(
        0.065,
        0.018,
        "数据：腾讯前复权日线（含分红，作为全收益代理）｜夏普 =（年化收益 − 1.7%）/ 年化波动｜"
        "回测为历史统计，不构成投资建议",
        fontsize=8.6,
        color="#777777",
        ha="left",
        va="bottom",
    )
    fig.subplots_adjust(left=0.065, right=0.965, top=0.875, bottom=0.06)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_strength(
    result: dict[str, Any],
    out_path: Path,
    settings: Settings | None = None,
) -> Path:
    """Three-panel strength chart: ratio with band, return spread, volatility."""

    settings = settings or DEFAULT_SETTINGS
    display = result["display"]
    latest = result["latest"]
    dates = pd.DatetimeIndex(display.index)

    ma_short = latest["ma_short_window"]
    ma_long = latest["ma_long_window"]
    ratio_ma = int(latest.get("ratio_ma_window", 10))
    vol_long = latest["vol_long_window"]

    fig = plt.figure(figsize=(14.0, 11.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.85, 1.15, 1.05], hspace=0.34)

    fig.text(
        0.06,
        0.979,
        "红利低波 / 标普500：相对强弱曲线与波动范围",
        fontsize=17,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.06,
        0.950,
        f"{latest['window_start']} ~ {latest['window_end']}（近 {latest['window_trading_days']} 个交易日）"
        " · 比值 = 红利低波累计收益 / 标普500累计收益，起点=1.000",
        fontsize=9.8,
        color="#59616b",
        ha="left",
        va="top",
    )

    z_text = f"{latest['zscore']:+.2f}" if latest["zscore"] is not None else "—"
    pos_text = f"{latest['range_position_pct']:.0f}%" if latest["range_position_pct"] is not None else "—"
    band_text = (
        f"{latest['band_lower']:.3f}–{latest['band_upper']:.3f}"
        if latest["band_lower"] is not None and latest["band_upper"] is not None
        else "—"
    )
    band2_text = (
        f"{latest['band_2sigma_lower']:.3f}–{latest['band_2sigma_upper']:.3f}"
        if latest["band_2sigma_lower"] is not None and latest["band_2sigma_upper"] is not None
        else "—"
    )
    fig.text(
        0.06,
        0.923,
        f"最新（{latest['window_end']}）：比值 {latest['ratio_end']:.3f}｜"
        f"标普 {latest['sp_return_pct']:+.2f}% vs 红利 {latest['div_return_pct']:+.2f}%｜"
        f"一年区间 {latest['range_low']:.3f}–{latest['range_high']:.3f}（位置 {pos_text}）",
        fontsize=9.6,
        color="#1d2b3a",
        ha="left",
        va="top",
    )
    fig.text(
        0.06,
        0.897,
        f"252日均值 ±1σ：{band_text}｜±2σ：{band2_text}｜Z={z_text}",
        fontsize=9.6,
        color="#1d2b3a",
        ha="left",
        va="top",
    )
    fig.text(
        0.06,
        0.871,
        f"60日年化相对波动 {latest['vol_long_pct']:.2f}%｜"
        f"20日收益差 {latest['rel_short_pp']:+.2f}pp，60日 {latest['rel_long_pp']:+.2f}pp",
        fontsize=9.6,
        color="#1d2b3a",
        ha="left",
        va="top",
    )

    # Panel 1: ratio with moving averages and 252-day mean ± 1 / 2 sigma bands.
    ax1 = fig.add_subplot(gs[0])
    ax1.fill_between(
        dates,
        display["band_2sigma_lower"].to_numpy(),
        display["band_2sigma_upper"].to_numpy(),
        color="#f0b75a",
        alpha=0.10,
        zorder=1,
        label="252日均值 ±2σ",
    )
    ax1.plot(
        dates,
        display["band_2sigma_upper"].to_numpy(),
        color="#d68910",
        lw=0.95,
        ls=(0, (5, 3)),
        alpha=0.75,
        zorder=2,
    )
    ax1.plot(
        dates,
        display["band_2sigma_lower"].to_numpy(),
        color="#d68910",
        lw=0.95,
        ls=(0, (5, 3)),
        alpha=0.75,
        zorder=2,
    )
    ax1.fill_between(
        dates,
        display["band_lower"].to_numpy(),
        display["band_upper"].to_numpy(),
        color="#5b8def",
        alpha=0.16,
        zorder=1,
        label="252日均值 ±1σ",
    )
    ax1.plot(
        dates,
        display["band_upper"].to_numpy(),
        color="#6c8ebf",
        lw=0.8,
        ls=(0, (3, 2)),
        alpha=0.65,
        zorder=2,
    )
    ax1.plot(
        dates,
        display["band_lower"].to_numpy(),
        color="#6c8ebf",
        lw=0.8,
        ls=(0, (3, 2)),
        alpha=0.65,
        zorder=2,
    )
    ax1.plot(
        dates,
        display["band_mean"].to_numpy(),
        color="#6c8ebf",
        lw=0.9,
        ls=":",
        zorder=2,
    )
    ax1.plot(dates, display["ratio"].to_numpy(), color=RED, lw=2.3, zorder=5, label="强弱比值（红利/标普）")
    ax1.plot(
        dates,
        display[f"ma{ratio_ma}"].to_numpy(),
        color=SLATE,
        lw=1.45,
        zorder=4,
        label=f"MA{ratio_ma}",
    )
    ax1.axhline(1.0, color="#7f8c8d", lw=0.8, ls="--", zorder=2)
    ax1.set_ylabel("累计收益率比值（红利/标普，起点=1.000）", fontsize=10.5)
    ax1.set_title("强弱比值（红利/标普）：上升代表红利低波相对占优", loc="left", fontsize=12, fontweight="bold", pad=8)
    ax1.grid(True, axis="y")
    ax1.tick_params(axis="x", labelbottom=False)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    _date_axis(ax1, dates)

    band2_min = float(display["band_2sigma_lower"].min())
    band2_max = float(display["band_2sigma_upper"].max())
    band_min = float(display["band_lower"].min())
    band_max = float(display["band_upper"].max())
    ratio_min = float(display["ratio"].min())
    ratio_max = float(display["ratio"].max())
    ratio_ma_vals = display[f"ma{ratio_ma}"].dropna()
    if not ratio_ma_vals.empty:
        ratio_min = min(ratio_min, float(ratio_ma_vals.min()))
        ratio_max = max(ratio_max, float(ratio_ma_vals.max()))
    low = min(band2_min, band_min, ratio_min)
    high = max(band2_max, band_max, ratio_max)
    pad = max(0.015, (high - low) * 0.08)
    ax1.set_ylim(low - pad, high + pad)
    ax1.legend(
        loc="upper left",
        ncol=4,
        fontsize=8.3,
        frameon=True,
        framealpha=0.9,
        edgecolor="#dddddd",
        borderpad=0.5,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    ax1.annotate(
        f"{latest['ratio_end']:.3f}",
        xy=(dates[-1], latest["ratio_end"]),
        xytext=(8, 0),
        textcoords="offset points",
        color=RED,
        fontsize=10.5,
        fontweight="bold",
        va="center",
        clip_on=False,
        zorder=10,
    )

    # Panel 2: rolling relative return spread (S&P 500 minus dividend low-vol).
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    rel_short_col = f"rel{ma_short}"
    rel_long_col = f"rel{ma_long}"
    short_vals = display[rel_short_col].to_numpy()
    bar_colors = [RED if value >= 0 else GREEN for value in short_vals]
    ax2.bar(dates, short_vals, width=1.0, color=bar_colors, alpha=0.30, zorder=2, label=f"{ma_short}日收益差（标普−红利）")
    ax2.plot(
        dates,
        display[rel_long_col].to_numpy(),
        color=NAVY,
        lw=1.55,
        zorder=4,
        label=f"{ma_long}日收益差（标普−红利）",
    )
    ax2.axhline(0.0, color="#6f6f6f", lw=0.8, zorder=3)
    ax2.set_ylabel("百分点", fontsize=10)
    ax2.set_title("滚动相对收益差（正值=标普500更强）", loc="left", fontsize=11.5, fontweight="bold", pad=6)
    ax2.grid(True, axis="y")
    ax2.tick_params(axis="x", labelbottom=False)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    ax2.legend(
        loc="upper left",
        ncol=2,
        fontsize=8.4,
        frameon=True,
        framealpha=0.88,
        edgecolor="#dddddd",
        borderpad=0.4,
    )
    spread_max = max(float(np.nanmax(np.abs(display[rel_short_col].dropna()))), float(np.nanmax(np.abs(display[rel_long_col].dropna()))))
    ax2.set_ylim(-spread_max * 1.18, spread_max * 1.30)

    # Panel 3: annualized volatility of daily log changes in the ratio.
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    vol_col = f"vol{vol_long}"
    vol_series = display[vol_col]
    ax3.plot(dates, vol_series.to_numpy(), color=PURPLE, lw=1.7, zorder=4, label=f"{vol_long}日年化相对波动")
    ax3.fill_between(dates, 0.0, vol_series.to_numpy(), color=PURPLE, alpha=0.10, zorder=2)
    median_vol = float(vol_series.median())
    ax3.axhline(median_vol, color="#8e8e8e", lw=0.9, ls="--", zorder=3, label=f"区间中位数 {median_vol:.1f}%")
    ax3.set_ylabel("%", fontsize=10)
    ax3.set_title("相对比值波动率（越高=强弱切换越剧烈）", loc="left", fontsize=11.5, fontweight="bold", pad=6)
    ax3.grid(True, axis="y")
    for spine in ("top", "right"):
        ax3.spines[spine].set_visible(False)
    ax3.legend(
        loc="upper left",
        ncol=2,
        fontsize=8.4,
        frameon=True,
        framealpha=0.88,
        edgecolor="#dddddd",
        borderpad=0.4,
    )
    vol_high = float(np.nanmax(vol_series.to_numpy())) if vol_series.notna().any() else 1.0
    ax3.set_ylim(max(0.0, float(np.nanmin(vol_series.to_numpy())) * 0.75), vol_high * 1.28)
    latest_vol = latest["vol_long_pct"]
    if latest_vol is not None:
        ax3.annotate(
            f"{latest_vol:.1f}%",
            xy=(dates[-1], latest_vol),
            xytext=(8, 0),
            textcoords="offset points",
            color=PURPLE,
            fontsize=9.8,
            fontweight="bold",
            va="center",
            clip_on=False,
        )
    ax3.tick_params(axis="x", labelbottom=True)

    fig.text(
        0.06,
        0.018,
        "数据：腾讯前复权日线 513650 / 515450（含分红与汇率，QDII 含溢价噪音）｜"
        "每个交易日 21:05 自动刷新｜仅为历史统计，不构成投资建议",
        fontsize=8.6,
        color="#777777",
        ha="left",
        va="bottom",
    )
    fig.subplots_adjust(left=0.06, right=0.965, top=0.820, bottom=0.06)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _month_axis(ax: plt.Axes, dates: pd.DatetimeIndex, *, interval: int = 4, pad_days: int = 24) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_xlim(dates[0], dates[-1] + pd.Timedelta(days=pad_days))


def plot_ma_dev(
    bundle: dict[str, Any],
    out_path: Path,
    settings: Settings | None = None,
) -> Path:
    """Multi-candidate MA60 deviation dashboard (price/MA60 + deviation bands)."""

    settings = settings or bundle.get("settings") or DEFAULT_SETTINGS
    codes = list(settings.dividend_candidates)
    candidates = bundle["candidates"]
    latest_by_code = bundle["latest"]
    data_end = max(item["data_end"] for item in latest_by_code.values())

    fig = plt.figure(figsize=(max(15.2, 6.2 * len(codes)), 11.0))
    gs = fig.add_gridspec(2, len(codes), height_ratios=[2.35, 1.30], hspace=0.30, wspace=0.16)

    fig.text(
        0.055,
        0.982,
        "红利候选：MA60 偏离度买卖指标（-5% 买 / +7% 卖）",
        fontsize=18,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.055,
        0.954,
        f"数据截至 {data_end} ｜ 收盘价相对 MA60：跌到 -5% 买入、涨到 +7% 卖出，中间一律维持 ｜ "
        "T 日收盘出信号，T+1 开盘执行 ｜ 单边成本 4.5bp ｜ 策略占组合 50% 资金",
        fontsize=9.4,
        color="#59616b",
        ha="left",
        va="top",
    )

    for row, code in enumerate(codes):
        latest = latest_by_code[code]
        dev_text = f"{latest['dev_pct']:+.2f}%" if latest["dev_pct"] is not None else "—"
        line = (
            f"{code} {latest['name']}：收盘 {latest['close']:.3f}｜"
            f"MA60 {latest['ma60']:.3f}｜偏离 {dev_text}｜"
            f"次日开盘：{latest['action']}｜策略 {latest['strategy_target_pct']:.0f}% → "
            f"组合 {latest['portfolio_target_pct']:.0f}%"
        )
        fig.text(
            0.055,
            0.927 - row * 0.026,
            line,
            fontsize=9.3,
            color=NAVY if row == 0 else SLATE,
            fontweight="bold" if row == 0 else "normal",
            ha="left",
            va="top",
        )

    buy_th = float(settings.ma_dev_buy) * 100.0
    sell_th = float(settings.ma_dev_sell) * 100.0

    for col, code in enumerate(codes):
        cand = candidates[code]
        display = cand["display"]
        latest = cand["latest"]
        dates = pd.DatetimeIndex(display["date"])
        close = display["close"].astype(float).to_numpy()
        ma60 = display["ma60"].astype(float).to_numpy()
        dev = display["dev"].astype(float).to_numpy() * 100.0
        buy_mask = (display["signal"] == "买入").to_numpy()
        sell_mask = (display["signal"] == "卖出").to_numpy()

        # ---------------- price + MA60 + signal markers ----------------
        ax_price = fig.add_subplot(gs[0, col])
        ax_price.plot(dates, close, color=NAVY, lw=1.75, zorder=4, label="收盘价")
        ax_price.plot(dates, ma60, color=AMBER, lw=1.35, zorder=3, label="MA60")
        if buy_mask.any():
            ax_price.scatter(
                dates[buy_mask],
                close[buy_mask],
                marker="^",
                s=78,
                color=RED,
                edgecolors="white",
                linewidths=0.8,
                zorder=6,
                label="买入信号（收盘）",
            )
        if sell_mask.any():
            ax_price.scatter(
                dates[sell_mask],
                close[sell_mask],
                marker="v",
                s=78,
                color=GREEN,
                edgecolors="white",
                linewidths=0.8,
                zorder=6,
                label="卖出信号（收盘）",
            )

        for dt, px in zip(dates[buy_mask], close[buy_mask]):
            ax_price.annotate(
                "买",
                xy=(dt, px),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=RED,
                fontweight="bold",
                zorder=7,
            )
        for dt, px in zip(dates[sell_mask], close[sell_mask]):
            ax_price.annotate(
                "卖",
                xy=(dt, px),
                xytext=(0, -15),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=7.8,
                color=GREEN,
                fontweight="bold",
                zorder=7,
            )

        ax_price.set_title(
            f"{code} {latest['name']}",
            loc="left",
            fontsize=12.5,
            fontweight="bold",
            pad=9,
        )
        ax_price.set_ylabel("价格（前复权）", fontsize=10)
        ax_price.grid(True, axis="y")
        ax_price.tick_params(axis="x", labelbottom=False)
        for spine in ("top", "right"):
            ax_price.spines[spine].set_visible(False)
        _month_axis(ax_price, dates, interval=4, pad_days=26)

        price_low = float(np.nanmin(np.concatenate([close, ma60])))
        price_high = float(np.nanmax(np.concatenate([close, ma60])))
        pad = max(0.01, (price_high - price_low) * 0.13)
        ax_price.set_ylim(price_low - pad, price_high + pad)
        ax_price.legend(
            loc="upper left",
            ncol=3,
            fontsize=8.1,
            frameon=True,
            framealpha=0.9,
            edgecolor="#dddddd",
            borderpad=0.45,
            columnspacing=0.9,
            handletextpad=0.45,
        )
        badge = f"次日开盘：{latest['action']}｜组合 {latest['portfolio_target_pct']:.0f}%"
        ax_price.text(
            0.992,
            0.955,
            badge,
            transform=ax_price.transAxes,
            ha="right",
            va="top",
            fontsize=8.7,
            color="#1d2b3a",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#f4f7fb", edgecolor="#cfd8e3", alpha=0.95),
            zorder=9,
        )

        # ---------------- deviation vs MA60 ----------------
        ax_dev = fig.add_subplot(gs[1, col], sharex=ax_price)
        dmin = float(np.nanmin(dev))
        dmax = float(np.nanmax(dev))
        y_low = min(dmin - 2.0, buy_th - 3.0)
        y_high = max(dmax + 2.0, sell_th + 3.0)
        ax_dev.axhspan(y_low, buy_th, color=RED, alpha=0.055, zorder=0)
        ax_dev.axhspan(sell_th, y_high, color=GREEN, alpha=0.06, zorder=0)
        ax_dev.axhspan(buy_th, sell_th, color="#95a5a6", alpha=0.045, zorder=0)
        ax_dev.axhline(0.0, color="#8a8a8a", lw=0.8, ls="--", zorder=2)
        ax_dev.axhline(buy_th, color=RED, lw=1.05, ls="--", zorder=2, label=f"买入线 {buy_th:.0f}%")
        ax_dev.axhline(sell_th, color=GREEN, lw=1.05, ls="--", zorder=2, label=f"卖出线 +{sell_th:.0f}%")
        ax_dev.plot(dates, dev, color=SLATE, lw=1.55, zorder=4, label="偏离度 dev")
        if buy_mask.any():
            ax_dev.scatter(
                dates[buy_mask],
                dev[buy_mask],
                marker="^",
                s=58,
                color=RED,
                edgecolors="white",
                linewidths=0.7,
                zorder=6,
            )
        if sell_mask.any():
            ax_dev.scatter(
                dates[sell_mask],
                dev[sell_mask],
                marker="v",
                s=58,
                color=GREEN,
                edgecolors="white",
                linewidths=0.7,
                zorder=6,
            )
        ax_dev.set_ylim(y_low, y_high)
        ax_dev.yaxis.set_major_formatter(FuncFormatter(_pct_formatter))
        ax_dev.set_ylabel("偏离度", fontsize=10)
        ax_dev.set_title("收盘价相对 MA60 偏离度", loc="left", fontsize=10.8, fontweight="bold", pad=6)
        ax_dev.grid(True, axis="y")
        for spine in ("top", "right"):
            ax_dev.spines[spine].set_visible(False)
        _month_axis(ax_dev, dates, interval=4, pad_days=26)
        ax_dev.tick_params(axis="x", labelbottom=True)
        ax_dev.legend(
            loc="upper left",
            ncol=3,
            fontsize=8.0,
            frameon=True,
            framealpha=0.9,
            edgecolor="#dddddd",
            borderpad=0.4,
            columnspacing=0.85,
            handletextpad=0.45,
        )
        latest_dev = float(latest["dev_pct"]) if latest["dev_pct"] is not None else float(dev[-1])
        ax_dev.annotate(
            f"{latest_dev:+.2f}%",
            xy=(dates[-1], latest_dev),
            xytext=(8, 0),
            textcoords="offset points",
            color=SLATE,
            fontsize=9.4,
            fontweight="bold",
            va="center",
            clip_on=False,
            zorder=10,
        )

    fig.text(
        0.055,
        0.018,
        "规则：空仓时 dev ≤ -5% 才买入满仓，满仓时 dev ≥ +7% 才卖出清仓，中间一律维持；"
        "各红利候选独立计算、互不混用价格序列 ｜ 数据：腾讯前复权日线（含分红）｜ 仅为规则信号展示，不构成投资建议",
        fontsize=8.4,
        color="#777777",
        ha="left",
        va="bottom",
    )
    fig.subplots_adjust(left=0.055, right=0.965, top=0.775, bottom=0.07, hspace=0.30, wspace=0.16)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path