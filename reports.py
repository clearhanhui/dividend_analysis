"""Markdown report builders for the backtest and relative-strength monitor."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

import pandas as pd

from settings import DEFAULT_SETTINGS, INSTRUMENTS, Settings
from strength_ratio import DIV_CODE, SP_CODE


def _pct(value: float | None, *, signed: bool = True, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f}%" if signed else f"{value:.{digits}f}%"


def _num(value: float | None, *, digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _table(headers: Iterable[str], rows: Iterable[Iterable[Any]], aligns: Iterable[str] | None = None) -> str:
    headers = list(headers)
    rows = [list(row) for row in rows]
    aligns = list(aligns) if aligns is not None else ["---"] * len(headers)
    align_map = {"left": ":---", "right": "---:", "center": ":---:"}
    sep = [align_map.get(a, a) for a in aligns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _data_line(data_status: dict[str, Any] | None, fallback_end: str | None = None) -> str:
    if data_status:
        end = data_status.get("common_end", fallback_end or "—")
        stale = "（本次刷新失败，使用本地缓存）" if data_status.get("is_stale") else ""
        return f"数据截至 **{end}**{stale}；来源：腾讯前复权日线（`tencent.qfq`，含分红再投资）。"
    if fallback_end:
        return f"数据截至 **{fallback_end}**；来源：腾讯前复权日线（`tencent.qfq`）。"
    return ""


def build_backtest_report(
    bundle: dict[str, Any],
    settings: Settings | None = None,
    *,
    data_status: dict[str, Any] | None = None,
    generated_at: str | None = None,
) -> str:
    settings = settings or DEFAULT_SETTINGS
    metrics = bundle["metrics"]
    summary = bundle["summary"]
    calendar = bundle["calendar"]
    variants = bundle["variants"]
    generated_at = generated_at or datetime.now().isoformat(timespec="seconds")

    lines: list[str] = []
    lines.append("# dividend_strategy：三年回测报告")
    lines.append("")
    lines.append(_data_line(data_status, metrics["end"]))
    lines.append("")
    lines.append(f"- 回测区间：**{metrics['start']} ~ {metrics['end']}**（{metrics['trading_days']} 个交易日）")
    lines.append("- 组合权重：**511260 50% + 515450 25% + 513650 25%**")
    lines.append(
        f"- 再平衡：每月最后一个交易日收盘回到目标权重；单边成本 **{metrics['cost_one_way_bps']:.1f}bp**"
        "（佣金 2.5bp + 滑点 2bp）"
    )
    lines.append(
        f"- 指标口径：年化收益按自然日 CAGR；年化波动 = 日收益标准差 × √252；"
        f"夏普 =（年化收益 − {metrics['rf_pct']:.1f}%）/ 年化波动；最大回撤按净值峰谷"
    )
    lines.append("")
    lines.append("## 1. 标的与权重")
    lines.append("")
    asset_rows = []
    for code, weight in settings.weights.items():
        info = INSTRUMENTS.get(code, {})
        asset_rows.append([code, info.get("name", code), info.get("full_name", ""), f"{weight * 100:.0f}%"])
    lines.append(_table(["代码", "简称", "全称", "目标权重"], asset_rows, ["left", "left", "left", "right"]))
    lines.append("")
    lines.append("## 2. 核心指标")
    lines.append("")
    metric_rows = [
        ["累计收益", _pct(metrics["total_return_pct"])],
        ["年化收益（CAGR）", _pct(metrics["annual_return_pct"])],
        ["年化波动", _pct(metrics["annual_volatility_pct"], signed=False)],
        ["夏普（无风险利率 1.7%）", _num(metrics["sharpe"], digits=2)],
        ["最大回撤", _pct(metrics["max_drawdown_pct"])],
        ["最大回撤峰 / 谷", f"{metrics['peak_date']} / {metrics['trough_date']}"],
        ["回撤修复日", metrics["recovery_date"] or "区间内未修复"],
        ["Calmar（年化收益 / |最大回撤|）", _num(metrics["calmar"], digits=2)],
        ["最好 / 最差单月", f"{_pct(metrics['best_month_pct'])} / {_pct(metrics['worst_month_pct'])}"],
        ["正收益月份占比", f"{metrics['positive_month_ratio_pct']:.1f}%（{metrics['full_month_count']} 个完整月）"],
        ["正收益交易日占比", f"{metrics['positive_day_ratio_pct']:.1f}%"],
        ["调仓次数 / 累计换手", f"{metrics['rebalance_count']} 次 / {metrics['total_turnover'] * 100:.1f}%"],
        ["累计成本拖累（单利相加）", f"{metrics['total_cost_drag_pct']:.2f}%（收益百分点）"],
        ["期末净值（起点 = 1.000）", f"{metrics['final_nav']:.4f}"],
    ]
    lines.append(_table(["指标", "数值"], metric_rows, ["left", "left"]))
    lines.append("")
    lines.append("### 与成分 ETF 的同期对比")
    lines.append("")
    summary_rows = []
    for _, row in summary.iterrows():
        summary_rows.append(
            [
                row["名称"],
                _pct(float(row["累计收益%"])),
                _pct(float(row["年化收益%"])),
                _pct(float(row["年化波动%"]), signed=False),
                _num(float(row["夏普"]) if row["夏普"] is not None else None, digits=2),
                _pct(float(row["最大回撤%"])),
                _num(float(row["Calmar"]) if row["Calmar"] is not None else None, digits=2),
            ]
        )
    lines.append(
        _table(
            ["策略 / 标的", "累计收益", "年化收益", "年化波动", "夏普", "最大回撤", "Calmar"],
            summary_rows,
            ["left", "right", "right", "right", "right", "right", "right"],
        )
    )
    lines.append("")
    lines.append("## 3. 分年度收益")
    lines.append("")
    cal_headers = ["年份", "区间", "组合", "511260 十年国债", "515450 红利低波", "513650 标普500"]
    last_cal_year = int(calendar["年份"].iloc[-1]) if len(calendar) else None
    cal_rows = []
    for _, row in calendar.iterrows():
        year = int(row["年份"])
        is_partial = str(row["是否部分年度"]) == "是"
        if is_partial:
            label = f"{year} YTD" if year == last_cal_year else f"{year}（部分）"
        else:
            label = str(year)
        cal_rows.append(
            [
                label,
                f"{row['区间起点']} ~ {row['区间终点']}",
                _pct(float(row["组合%"])),
                _pct(float(row["511260%"])),
                _pct(float(row["515450%"])),
                _pct(float(row["513650%"])),
            ]
        )
    lines.append(_table(cal_headers, cal_rows, ["left", "left", "right", "right", "right", "right"]))
    lines.append("")
    lines.append("## 4. 再平衡敏感性")
    lines.append("")
    var_rows = []
    for _, row in variants.iterrows():
        var_rows.append(
            [
                row["再平衡规则"],
                _pct(float(row["累计收益%"])),
                _pct(float(row["年化收益%"])),
                _pct(float(row["年化波动%"]), signed=False),
                _num(float(row["夏普"]) if row["夏普"] is not None else None, digits=2),
                _pct(float(row["最大回撤%"])),
                _num(float(row["Calmar"]) if row["Calmar"] is not None else None, digits=2),
                f"{int(row['调仓次数'])} 次",
            ]
        )
    lines.append(
        _table(
            ["规则", "累计收益", "年化收益", "年化波动", "夏普", "最大回撤", "Calmar", "调仓"],
            var_rows,
            ["left", "right", "right", "right", "right", "right", "right", "right"],
        )
    )
    lines.append("")
    lines.append("## 5. 口径与局限")
    lines.append("")
    lines.append("- 价格采用腾讯前复权日线，已计入分红再投资，作为各 ETF 的全收益代理；未单独计赎回费、红利税等。")
    lines.append("- 再平衡按月末收盘成交估算，属于理想化执行；实际成交价格、冲击成本与折溢价会带来偏差。")
    lines.append("- 513650 为 QDII ETF，前复权价格包含人民币汇率变化与场内折溢价，不等于标普500纯指数收益。")
    lines.append("- 3 年区间样本有限，结果对起点、再平衡频率与成本假设敏感；回测为历史统计，不代表未来收益。")
    lines.append("")
    lines.append(f"生成时间：{generated_at}")
    lines.append("")
    return "\n".join(lines)


def build_ratio_report(
    result: dict[str, Any],
    settings: Settings | None = None,
    *,
    data_status: dict[str, Any] | None = None,
    generated_at: str | None = None,
) -> str:
    settings = settings or DEFAULT_SETTINGS
    latest = result["latest"]
    horizons = result["horizons"]
    generated_at = generated_at or datetime.now().isoformat(timespec="seconds")

    lines: list[str] = []
    lines.append("# 红利低波 / 标普500：相对强弱与波动范围")
    lines.append("")
    lines.append(_data_line(data_status, latest["data_end"]))
    lines.append("")
    lines.append(
        f"- 观察窗口：**{latest['window_start']} ~ {latest['window_end']}**"
        f"（近 {latest['window_trading_days']} 个交易日，起点 = 1.000）"
    )
    lines.append(
        f"- 标普500腿：**{SP_CODE} 标普500ETF**；红利低波腿：**{DIV_CODE} 红利低波50ETF**；均为前复权日线"
    )
    lines.append("")
    lines.append("## 1. 方法与公式")
    lines.append("")
    lines.append("把两只 ETF 的区间累计收益都换算成“期初 = 1”的财富曲线，再相除：")
    lines.append("")
    lines.append(r"\[")
    div_code = latest["div_code"]
    lines.append(
        r"RS(t)=\frac{P_{" + div_code + r"}(t)/P_{" + div_code + r"}(t_0)}{P_{" + SP_CODE + r"}(t)/P_{" + SP_CODE + r"}(t_0)}"
    )
    lines.append(r"\]")
    lines.append("")
    lines.append("- `RS > 1`：从窗口起点算起，红利低波ETF 的累计收益高于标普500ETF；`RS` 上行代表红利低波相对走强。")
    lines.append(f"- **波动范围**：用 {latest['band_window']} 日滚动均值 ± 1σ 与 ± 2σ 作通道，并给出当前值在滚动区间中的位置与 Z 分数。")
    lines.append("- **相对波动率**：对比值日对数变化取滚动标准差 × √252，衡量强弱切换的剧烈程度。")
    lines.append("")
    lines.append("## 2. 最新读数")
    lines.append("")
    latest_rows = [
        ["最新数据日", latest["window_end"]],
        ["强弱比值（起点 = 1）", f"{latest['ratio_end']:.4f}"],
        ["区间比值变动", _pct(latest["ratio_change_pct"])],
        ["标普500ETF 区间收益", _pct(latest["sp_return_pct"])],
        ["红利低波50ETF 区间收益", _pct(latest["div_return_pct"])],
        ["收益差（标普 − 红利）", f"{latest['return_diff_pp']:+.2f}pp"],
        [f"MA{latest.get('ratio_ma_window', 10)}", _num(latest.get("ratio_ma"), digits=3)],
        ["强弱状态", latest["strength_state"]],
        [f"{latest['band_window']}日均值 ± 1σ", f"{_num(latest['band_mean'], digits=3)}（{_num(latest['band_lower'], digits=3)} ~ {_num(latest['band_upper'], digits=3)}）"],
        [f"{latest['band_window']}日均值 ± 2σ", f"{_num(latest['band_mean'], digits=3)}（{_num(latest['band_2sigma_lower'], digits=3)} ~ {_num(latest['band_2sigma_upper'], digits=3)}）"],
        ["Z 分数（相对均值的标准差数）", _num(latest["zscore"], digits=2, signed=True)],
        [f"{latest['band_window']}日区间（低 ~ 高）", f"{_num(latest['range_low'], digits=3)} ~ {_num(latest['range_high'], digits=3)}"],
        ["当前区间位置（0%=下沿，100%=上沿）", f"{_num(latest['range_position_pct'], digits=1)}%"],
        ["滚动分位（当前值在近一年中的百分位）", f"{_num(latest['percentile_window_pct'], digits=1)}%"],
        ["区间位置状态", latest["range_state"]],
        [f"{latest['vol_short_window']}日年化相对波动", _pct(latest["vol_short_pct"], signed=False)],
        [f"{latest['vol_long_window']}日年化相对波动", _pct(latest["vol_long_pct"], signed=False)],
        [f"{latest['ma_short_window']}日相对收益差", f"{_num(latest['rel_short_pp'], digits=2, signed=True)}pp"],
        [f"{latest['ma_long_window']}日相对收益差", f"{_num(latest['rel_long_pp'], digits=2, signed=True)}pp"],
    ]
    lines.append(_table(["指标", "读数"], latest_rows, ["left", "left"]))
    lines.append("")
    lines.append("## 3. 多周期强弱对比")
    lines.append("")
    horizon_rows = []
    for _, row in horizons.iterrows():
        horizon_rows.append(
            [
                f"{int(row['window_days'])} 日",
                row["start_date"],
                _pct(float(row["sp_return_pct"])),
                _pct(float(row["div_return_pct"])),
                f"{float(row['return_diff_pp']):+.2f}pp",
                f"{float(row['ratio_multiple']):.4f}",
                row["leader"],
            ]
        )
    lines.append(
        _table(
            ["周期", "起点", "标普500", "红利低波", "收益差", "收益率比值（红利/标普）", "相对占优"],
            horizon_rows,
            ["left", "left", "right", "right", "right", "right", "center"],
        )
    )
    lines.append("")
    lines.append("## 4. 读图与解读")
    lines.append("")
    lines.append(
        f"- 观察窗口内，标普500ETF 累计 **{latest['sp_return_pct']:+.2f}%**，红利低波50ETF 累计 "
        f"**{latest['div_return_pct']:+.2f}%**；收益率比值（红利/标普）由 1.000 变为 **{latest['ratio_end']:.3f}**，"
        f"相对收益差 **{latest['return_diff_pp']:+.2f}pp**。"
    )
    ratio_ma_window = latest.get("ratio_ma_window", 10)
    ratio_ma = latest.get("ratio_ma")
    ratio_ma_text = _num(ratio_ma, digits=3)
    ratio_vs_ma = "上方" if ratio_ma is not None and latest["ratio_end"] >= ratio_ma else "下方"
    lines.append(
        f"- 最新比值 **{latest['ratio_end']:.3f}** 位于 MA{ratio_ma_window}（{ratio_ma_text}）{ratio_vs_ma}，"
        f"状态为“{latest['strength_state']}”；相对 {latest['band_window']} 日均值的 Z 分数为 "
        f"**{_num(latest['zscore'], digits=2, signed=True)}**，处于滚动区间的 "
        f"**{_num(latest['range_position_pct'], digits=1)}%** 位置（{latest['range_state']}）。"
    )
    lines.append(
        f"- 短线与中线动量：{latest['ma_short_window']}日相对收益差 **{_num(latest['rel_short_pp'], digits=2, signed=True)}pp**，"
        f"{latest['ma_long_window']}日相对收益差 **{_num(latest['rel_long_pp'], digits=2, signed=True)}pp**；"
        f"{latest['vol_long_window']}日年化相对波动 **{_pct(latest['vol_long_pct'], signed=False)}**。"
    )
    lines.append(
        "- 这些读数只描述“谁在最近更强、强弱比值处于什么位置”，不构成对未来收益或风格切换的预测。"
    )
    lines.append("")
    lines.append("## 5. 更新方式与局限")
    lines.append("")
    lines.append("- 定时任务每个交易日 **21:05** 刷新前复权日线并重绘本报告与 `ratio_strength.png`；21:05 运行时可纳入当日收盘数据。")
    lines.append("- 比值基于可交易的 ETF 前复权价格，包含分红、汇率（513650 为 QDII）与场内折溢价，不等于标普500纯指数 / 红利低波纯指数之比。")
    lines.append("- 513650 于 2023-04-04 上市，因此全部共同历史约 3.7 年；近一年窗口的 252 日滚动统计使用更早的数据预热。")
    lines.append("- 报告为历史统计，不构成投资建议；比值短期波动较大，单一读数不足以单独支撑交易决策。")
    lines.append("")
    lines.append(f"生成时间：{generated_at}")
    lines.append("")
    return "\n".join(lines)


def _fmt_date(value: Any) -> str:
    if value is None:
        return "—"
    if pd.isna(value):
        return "—"
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def build_ma_dev_report(
    bundle: dict[str, Any],
    settings: Settings | None = None,
    *,
    data_status: dict[str, Any] | None = None,
    generated_at: str | None = None,
) -> str:
    settings = settings or DEFAULT_SETTINGS
    candidates = bundle["candidates"]
    latest_by_code = bundle["latest"]
    data_end = max(item["data_end"] for item in latest_by_code.values())
    generated_at = generated_at or datetime.now().isoformat(timespec="seconds")

    lines: list[str] = []
    lines.append("# dividend_strategy：MA60 偏离度信号（-5% 买 / +7% 卖）")
    lines.append("")
    lines.append(_data_line(data_status, data_end))
    lines.append("")
    candidate_labels = "、".join(
        f"**{code} {INSTRUMENTS.get(code, {}).get('name', code)}**" for code in settings.dividend_candidates
    )
    lines.append(f"- 红利候选：{candidate_labels}（各自独立计算信号，不重复占仓）")
    lines.append(
        f"- 规则：`MA60 = 最近 {settings.ma_dev_window} 个交易日收盘价均值`，`dev = 收盘价 / MA60 - 1`；"
        f"`dev ≤ {settings.ma_dev_buy * 100:.0f}%` 买入满仓，`dev ≥ {settings.ma_dev_sell * 100:.0f}%` 清仓，"
        "中间区间维持原仓位；初始空仓。"
    )
    lines.append(
        f"- 执行：T 日收盘出信号，T+1 开盘按目标仓位调仓；单边成本 **{settings.cost_one_way * 10000:.1f}bp**；"
        f"策略占组合 **{settings.ma_dev_portfolio_share * 100:.0f}%** 资金（满仓时组合贡献 50% 仓位）。"
    )
    lines.append("")
    lines.append("## 1. 最新读数")
    lines.append("")
    latest_rows = []
    for code in settings.dividend_candidates:
        latest = latest_by_code[code]
        last_trigger = (
            f"{latest['last_trigger_date']} {latest['last_trigger_signal']}（{latest['last_trigger_dev_pct']:+.2f}%）"
            if latest["last_trigger_date"]
            else "—"
        )
        latest_rows.append(
            [
                f"{code} {latest['name']}",
                latest["role"],
                f"{latest['close']:.3f}",
                _num(latest["ma60"], digits=3),
                _pct(latest["dev_pct"]),
                f"次日开盘：{latest['action']}",
                f"{latest['strategy_target_pct']:.0f}%",
                f"{latest['portfolio_target_pct']:.0f}%",
                last_trigger,
            ]
        )
    lines.append(
        _table(
            ["标的", "角色", "收盘", "MA60", "偏离度", "下一交易日开盘", "策略目标", "组合仓位", "最近触发"],
            latest_rows,
            ["left", "center", "right", "right", "right", "left", "right", "right", "left"],
        )
    )
    lines.append("")
    lines.append(
        "> “策略目标”是该策略 50% 资金袖套内的目标仓位；“组合仓位”按策略占 50% 资金折算："
        "满仓对应组合 50%，空仓对应组合 0%。"
    )
    lines.append("")

    lines.append("## 2. 观察窗口内信号（T 日收盘触发）")
    lines.append("")
    for code in settings.dividend_candidates:
        cand = candidates[code]
        display = cand["display"]
        signals = display.loc[display["signal"] != ""].copy()
        latest = latest_by_code[code]
        start_text = pd.Timestamp(display["date"].iloc[0]).strftime("%Y-%m-%d")
        end_text = pd.Timestamp(display["date"].iloc[-1]).strftime("%Y-%m-%d")
        lines.append(f"### {code} {latest['name']}（{latest['role']}，{start_text} ~ {end_text}）")
        lines.append("")
        if signals.empty:
            lines.append("窗口内没有触发信号。")
        else:
            rows = []
            for _, row in signals.iterrows():
                rows.append(
                    [
                        _fmt_date(row["date"]),
                        row["signal"],
                        f"{float(row['close']):.3f}",
                        f"{float(row['ma60']):.3f}",
                        _pct(float(row["dev"]) * 100.0),
                        row["action"],
                        f"{float(row['target']) * 100:.0f}%",
                        f"{float(row['target']) * settings.ma_dev_portfolio_share * 100:.0f}%",
                    ]
                )
            lines.append(
                _table(
                    ["信号日", "操作", "收盘", "MA60", "偏离度", "下一交易日开盘", "策略目标", "组合仓位"],
                    rows,
                    ["left", "center", "right", "right", "right", "left", "right", "right"],
                )
            )
        lines.append("")

    lines.append("## 3. 最近交易（T+1 开盘成交，单边 4.5bp）")
    lines.append("")
    for code in settings.dividend_candidates:
        cand = candidates[code]
        latest = latest_by_code[code]
        display = cand["display"]
        window_start = pd.Timestamp(display["date"].iloc[0])
        trades = cand["trades"]
        if not trades.empty:
            keep = trades["status"].eq("持仓中") | (
                pd.to_datetime(trades["exit_date"], errors="coerce") >= window_start
            )
            trades = trades.loc[keep].tail(8)
        lines.append(f"### {code} {latest['name']}（{latest['role']}）")
        lines.append("")
        if trades.empty:
            lines.append("窗口内没有已执行交易。")
        else:
            trade_rows = []
            for _, row in trades.iterrows():
                trade_rows.append(
                    [
                        _fmt_date(row["entry_signal_date"]),
                        _fmt_date(row["entry_date"]),
                        f"{float(row['entry_open']):.3f}",
                        _fmt_date(row["exit_signal_date"]),
                        _fmt_date(row["exit_date"]),
                        f"{float(row['exit_price']):.3f}",
                        f"{int(row['holding_days'])}",
                        _pct(float(row["gross_return_pct"])),
                        _pct(float(row["net_return_pct"])),
                        row["status"],
                    ]
                )
            lines.append(
                _table(
                    [
                        "买入信号日",
                        "买入执行日",
                        "买入价",
                        "卖出信号日",
                        "卖出执行日",
                        "卖出价",
                        "持有交易日",
                        "毛涨跌",
                        "净收益",
                        "状态",
                    ],
                    trade_rows,
                    ["left", "left", "right", "left", "left", "right", "right", "right", "right", "center"],
                )
            )
            lines.append("")
            lines.append(
                "> 买入价/卖出价为执行日开盘价；持仓中的交易按最新收盘价盯市，净收益仅扣买入单边成本。"
            )
        lines.append("")

    lines.append("## 4. 近 3 年策略表现（规则校验，按 T+1 开盘与 4.5bp 成本）")
    lines.append("")
    perf_rows = []
    for code in settings.dividend_candidates:
        cand = candidates[code]
        m = cand["metrics"]
        latest = latest_by_code[code]
        if not m:
            continue
        perf_rows.append(
            [
                f"{code} {latest['name']}（{latest['role']}）",
                _pct(m["total_return_pct"]),
                _pct(m["annual_return_pct"]),
                _pct(m["annual_volatility_pct"], signed=False),
                _num(m["sharpe"], digits=2),
                _pct(m["max_drawdown_pct"]),
                _num(m["calmar"], digits=2),
                f"{m['avg_position_pct']:.1f}%",
                f"{int(m['switches'])} 次",
                _pct(m["buy_hold_total_return_pct"]),
            ]
        )
    lines.append(
        _table(
            [
                "标的",
                "累计收益",
                "年化收益",
                "年化波动",
                "夏普",
                "最大回撤",
                "Calmar",
                "平均仓位",
                "调仓次数",
                "同期买入持有",
            ],
            perf_rows,
            ["left", "right", "right", "right", "right", "right", "right", "right", "right", "right"],
        )
    )
    lines.append("")
    lines.append(
        "> 绩效仅供校验指标规则与成本处理，不代表未来收益；年化收益按自然日复利，年化波动为日收益标准差 × √252，"
        f"夏普 =（年化收益 − {settings.rf * 100:.1f}%）/ 年化波动。"
    )
    lines.append("")
    lines.append("## 5. 口径与说明")
    lines.append("")
    lines.append(
        f"- 价格采用腾讯前复权日线（含分红再投资）；各红利候选（{' / '.join(settings.dividend_candidates)}）"
        "各自用自身日线计算，互不混用价格序列。"
    )
    lines.append("- 滞回规则：初始空仓；空仓期间只有 `dev ≤ -5%` 才买入，满仓期间只有 `dev ≥ +7%` 才卖出；其余时间不加不减、不做空。")
    lines.append("- 信号在 T 日收盘后确定，T+1 开盘成交；因此每个交易日 21:05 看到的“次日开盘动作”对应当日收盘后的下一个交易日开盘。")
    lines.append(
        f"- 红利候选为 {' / '.join(settings.dividend_candidates)}，信号独立展示，各候选不重复占仓；本报告不构成投资建议。"
    )
    lines.append("")
    lines.append(f"生成时间：{generated_at}")
    lines.append("")
    return "\n".join(lines)