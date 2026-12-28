"""CLI entry point for the dividend strategy project.

Examples
--------
    python run.py all --offline
    python run.py all --refresh
    python run.py backtest --offline
    python run.py ratio --offline
    python run.py signal --offline
    python run.py daily
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from charts import plot_backtest, plot_ma_dev, plot_strength  # noqa: E402
from dashboard import build_dashboard_payload, save_dashboard  # noqa: E402
from ma_dev import compute_ma_dev_bundle  # noqa: E402
from market_calendar import is_trading_day  # noqa: E402
from portfolio_bt import run_backtest_bundle  # noqa: E402
from price_data import (  # noqa: E402
    DataError,
    load_bars_and_closes,
    load_prices,
    write_csv,
    write_json,
    write_text,
)
from reports import build_backtest_report, build_ma_dev_report, build_ratio_report  # noqa: E402
from settings import DEFAULT_SETTINGS, Settings  # noqa: E402
from strength_ratio import SP_CODE, compute_ratio_analysis  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def _round_frame(frame: pd.DataFrame, digits: int = 6) -> pd.DataFrame:
    out = frame.copy()
    numeric = out.select_dtypes(include=["number"]).columns
    out[numeric] = out[numeric].round(digits)
    return out


def save_backtest(
    bundle: dict[str, Any],
    settings: Settings,
    *,
    data_status: dict[str, Any] | None,
    generated_at: str,
) -> dict[str, str]:
    settings.ensure_dirs()
    out = settings.output_dir
    metrics = bundle["metrics"]
    equity = bundle["equity"]
    summary = bundle["summary"].copy()
    calendar = bundle["calendar"].copy()
    variants = bundle["variants"].copy()

    metrics_payload = dict(metrics)
    metrics_payload.update(
        {
            "generated_at": generated_at,
            "weights": settings.weights,
            "price_source": "tencent.qfq",
            "data_status": data_status,
        }
    )
    write_json(out / "backtest_metrics.json", _jsonable(metrics_payload))

    equity_out = equity.reset_index()
    equity_out["date"] = pd.to_datetime(equity_out["date"]).dt.strftime("%Y-%m-%d")
    write_csv(out / "backtest_equity.csv", _round_frame(equity_out, 8))
    write_csv(out / "backtest_summary.csv", _round_frame(summary, 4))
    write_csv(out / "backtest_calendar_returns.csv", _round_frame(calendar, 4))
    write_csv(out / "backtest_variants.csv", _round_frame(variants, 4))

    plot_backtest(bundle, out / "backtest_equity.png", settings)
    report = build_backtest_report(
        bundle,
        settings,
        data_status=data_status,
        generated_at=generated_at,
    )
    write_text(out / "backtest_report.md", report)

    return {
        "metrics": str(out / "backtest_metrics.json"),
        "equity_csv": str(out / "backtest_equity.csv"),
        "summary_csv": str(out / "backtest_summary.csv"),
        "calendar_csv": str(out / "backtest_calendar_returns.csv"),
        "variants_csv": str(out / "backtest_variants.csv"),
        "chart": str(out / "backtest_equity.png"),
        "report": str(out / "backtest_report.md"),
    }


def save_ratio(
    result: dict[str, Any],
    settings: Settings,
    *,
    data_status: dict[str, Any] | None,
    generated_at: str,
) -> dict[str, str]:
    settings.ensure_dirs()
    out = settings.output_dir
    display = result["display"].reset_index()
    history = result["history"].reset_index()
    horizons = result["horizons"].copy()
    display["date"] = pd.to_datetime(display["date"]).dt.strftime("%Y-%m-%d")
    history["date"] = pd.to_datetime(history["date"]).dt.strftime("%Y-%m-%d")

    write_csv(out / "ratio_series.csv", _round_frame(display, 6))
    write_csv(out / "ratio_history.csv", _round_frame(history, 6))
    write_csv(out / "ratio_horizons.csv", _round_frame(horizons, 6))

    latest_payload = dict(result["latest"])
    latest_payload.update(
        {
            "generated_at": generated_at,
            "price_source": "tencent.qfq",
            "data_status": data_status,
        }
    )
    write_json(out / "ratio_latest.json", _jsonable(latest_payload))

    plot_strength(result, out / "ratio_strength.png", settings)
    report = build_ratio_report(
        result,
        settings,
        data_status=data_status,
        generated_at=generated_at,
    )
    write_text(out / "ratio_report.md", report)

    return {
        "latest_json": str(out / "ratio_latest.json"),
        "series_csv": str(out / "ratio_series.csv"),
        "history_csv": str(out / "ratio_history.csv"),
        "horizons_csv": str(out / "ratio_horizons.csv"),
        "chart": str(out / "ratio_strength.png"),
        "report": str(out / "ratio_report.md"),
    }


def _portfolio_panel_from_frames(frames: dict[str, pd.DataFrame], settings: Settings) -> pd.DataFrame:
    closes = {
        code: frames[code].set_index("date")["close"].astype("float64")
        for code in settings.weights
    }
    panel = pd.DataFrame(closes).sort_index(kind="mergesort").dropna(how="any")
    if panel.empty:
        raise DataError("no common trading dates for portfolio codes")
    return panel


def _compute_ratio_results(
    frames: dict[str, pd.DataFrame],
    settings: Settings,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for code in settings.dividend_candidates:
        pair = pd.DataFrame(
            {
                SP_CODE: frames[SP_CODE].set_index("date")["close"].astype("float64"),
                code: frames[code].set_index("date")["close"].astype("float64"),
            }
        ).sort_index(kind="mergesort").dropna(how="any")
        if pair.empty:
            raise DataError(f"no common trading dates for {SP_CODE} / {code}")
        results[code] = compute_ratio_analysis(pair, settings, div_code=code)
    return results


def save_ratio_cache(
    result: dict[str, Any],
    settings: Settings,
    code: str,
    *,
    data_status: dict[str, Any] | None,
    generated_at: str,
) -> dict[str, str]:
    settings.ensure_dirs()
    out = settings.output_dir
    suffix = f"_{code}"
    display = result["display"].reset_index()
    history = result["history"].reset_index()
    horizons = result["horizons"].copy()
    display["date"] = pd.to_datetime(display["date"]).dt.strftime("%Y-%m-%d")
    history["date"] = pd.to_datetime(history["date"]).dt.strftime("%Y-%m-%d")
    write_csv(out / f"ratio_series{suffix}.csv", _round_frame(display, 6))
    write_csv(out / f"ratio_history{suffix}.csv", _round_frame(history, 6))
    write_csv(out / f"ratio_horizons{suffix}.csv", _round_frame(horizons, 6))
    payload = dict(result["latest"])
    payload.update(
        {
            "generated_at": generated_at,
            "price_source": "tencent.qfq",
            "data_status": data_status,
        }
    )
    write_json(out / f"ratio_latest{suffix}.json", _jsonable(payload))
    return {
        "latest_json": str(out / f"ratio_latest{suffix}.json"),
        "series_csv": str(out / f"ratio_series{suffix}.csv"),
        "history_csv": str(out / f"ratio_history{suffix}.csv"),
        "horizons_csv": str(out / f"ratio_horizons{suffix}.csv"),
    }


def save_ratio_suite(
    ratio_results: dict[str, dict[str, Any]],
    settings: Settings,
    *,
    data_status: dict[str, Any] | None,
    generated_at: str,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    primary = settings.dividend_primary
    primary_paths = save_ratio(
        ratio_results[primary], settings, data_status=data_status, generated_at=generated_at
    )
    cache_paths = {
        code: save_ratio_cache(
            ratio_results[code], settings, code, data_status=data_status, generated_at=generated_at
        )
        for code in settings.dividend_candidates
    }
    return primary_paths, cache_paths


def _ma_dev_long_frame(bundle: dict[str, Any], settings: Settings, *, display_only: bool) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    keep_cols = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "ma60",
        "dev",
        "target",
        "held",
        "signal",
        "action",
    ]
    for code in settings.dividend_candidates:
        cand = bundle["candidates"][code]
        frame = cand["display"] if display_only else cand["frame"]
        part = frame.loc[:, keep_cols].copy()
        part.insert(0, "code", code)
        part.insert(1, "role", cand["role"])
        part["date"] = pd.to_datetime(part["date"]).dt.strftime("%Y-%m-%d")
        part["dev_pct"] = part["dev"] * 100.0
        part = part.drop(columns=["dev"])
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def save_ma_dev(
    bundle: dict[str, Any],
    settings: Settings,
    *,
    data_status: dict[str, Any] | None,
    generated_at: str,
) -> dict[str, str]:
    settings.ensure_dirs()
    out = settings.output_dir
    write_csv(out / "ma_dev_history.csv", _round_frame(_ma_dev_long_frame(bundle, settings, display_only=False), 6))
    write_csv(out / "ma_dev_series.csv", _round_frame(_ma_dev_long_frame(bundle, settings, display_only=True), 6))

    trade_parts: list[pd.DataFrame] = []
    for code in settings.dividend_candidates:
        cand = bundle["candidates"][code]
        tr = cand["trades"].copy()
        if tr.empty:
            continue
        tr.insert(0, "code", code)
        tr.insert(1, "role", cand["role"])
        trade_parts.append(tr)
    trades_out = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()
    write_csv(out / "ma_dev_trades.csv", trades_out)

    latest_payload: dict[str, Any] = {
        "generated_at": generated_at,
        "data_end": max(item["data_end"] for item in bundle["latest"].values()),
        "primary": settings.dividend_primary,
        "backup": settings.dividend_backup,
        "rule": {
            "ma_window": int(settings.ma_dev_window),
            "buy_dev_pct": float(settings.ma_dev_buy * 100.0),
            "sell_dev_pct": float(settings.ma_dev_sell * 100.0),
            "execution": "T日收盘出信号，T+1开盘执行",
            "cost_one_way_bps": float(settings.cost_one_way * 10000.0),
            "portfolio_share_pct": float(settings.ma_dev_portfolio_share * 100.0),
        },
        "candidates": bundle["latest"],
        "metrics": {code: bundle["candidates"][code]["metrics"] for code in settings.dividend_candidates},
        "price_source": "tencent.qfq",
        "data_status": data_status,
    }
    write_json(out / "ma_dev_latest.json", _jsonable(latest_payload))

    plot_ma_dev(bundle, out / "ma_dev_signal.png", settings)
    report = build_ma_dev_report(
        bundle,
        settings,
        data_status=data_status,
        generated_at=generated_at,
    )
    write_text(out / "ma_dev_report.md", report)

    return {
        "latest_json": str(out / "ma_dev_latest.json"),
        "history_csv": str(out / "ma_dev_history.csv"),
        "series_csv": str(out / "ma_dev_series.csv"),
        "trades_csv": str(out / "ma_dev_trades.csv"),
        "chart": str(out / "ma_dev_signal.png"),
        "report": str(out / "ma_dev_report.md"),
    }


def _print_backtest_summary(bundle: dict[str, Any]) -> None:
    m = bundle["metrics"]
    print(
        "[backtest] "
        f"{m['start']} ~ {m['end']} | 累计 {m['total_return_pct']:+.2f}% | 年化 {m['annual_return_pct']:+.2f}% | "
        f"波动 {m['annual_volatility_pct']:.2f}% | 夏普 {m['sharpe']:.2f} | 最大回撤 {m['max_drawdown_pct']:.2f}%"
    )


def _print_ratio_summary(result: dict[str, Any], code: str | None = None) -> None:
    latest = result["latest"]
    z_text = f"{latest['zscore']:+.2f}" if latest["zscore"] is not None else "—"
    pos_text = f"{latest['range_position_pct']:.1f}%" if latest["range_position_pct"] is not None else "—"
    prefix = f"[ratio:{code}]" if code else "[ratio]"
    print(
        f"{prefix} "
        f"{latest['window_start']} ~ {latest['window_end']} | 比值 {latest['ratio_end']:.3f} | "
        f"标普 {latest['sp_return_pct']:+.2f}% vs 红利 {latest['div_return_pct']:+.2f}% | "
        f"Z {z_text} | 位置 {pos_text} | {latest['strength_state']}"
    )


def _print_ma_dev_summary(bundle: dict[str, Any], settings: Settings) -> None:
    for code in settings.dividend_candidates:
        latest = bundle["latest"][code]
        dev_text = f"{latest['dev_pct']:+.2f}%" if latest["dev_pct"] is not None else "—"
        print(
            f"[signal] {code} {latest['role']} | {latest['data_end']} | 收盘 {latest['close']:.3f} | "
            f"MA60 {latest['ma60']:.3f} | 偏离 {dev_text} | {latest['action']} | "
            f"策略 {latest['strategy_target_pct']:.0f}% -> 组合 {latest['portfolio_target_pct']:.0f}%"
        )


def _status_line(status: dict[str, Any]) -> str:
    states = {code: info.get("state") for code, info in status.get("codes", {}).items()}
    return f"data_end={status.get('common_end')} states={states} stale={status.get('is_stale')}"


def command_backtest(settings: Settings, *, offline: bool, end: str | None) -> int:
    prices, status = load_prices(settings, refresh=not offline, allow_stale=True, end=end)
    bundle = run_backtest_bundle(prices, settings)
    generated_at = datetime.now().isoformat(timespec="seconds")
    paths = save_backtest(bundle, settings, data_status=status, generated_at=generated_at)
    print(_status_line(status))
    _print_backtest_summary(bundle)
    print(f"[saved] chart={paths['chart']} report={paths['report']}")
    return 0


def command_ratio(settings: Settings, *, offline: bool, end: str | None) -> int:
    prices, status = load_prices(settings, refresh=not offline, allow_stale=True, end=end)
    result = compute_ratio_analysis(prices, settings)
    generated_at = datetime.now().isoformat(timespec="seconds")
    paths = save_ratio(result, settings, data_status=status, generated_at=generated_at)
    print(_status_line(status))
    _print_ratio_summary(result)
    print(f"[saved] chart={paths['chart']} report={paths['report']}")
    return 0


def command_signal(settings: Settings, *, offline: bool, end: str | None) -> int:
    codes = settings.dividend_candidates
    frames, _, status = load_bars_and_closes(
        codes, settings, refresh=not offline, allow_stale=True, end=end
    )
    bundle = compute_ma_dev_bundle(frames, settings)
    generated_at = datetime.now().isoformat(timespec="seconds")
    paths = save_ma_dev(bundle, settings, data_status=status, generated_at=generated_at)
    print(_status_line(status))
    _print_ma_dev_summary(bundle, settings)
    print(f"[saved] chart={paths['chart']} report={paths['report']}")
    return 0


def _run_monitor_suite(
    frames: dict[str, pd.DataFrame],
    settings: Settings,
    *,
    data_status: dict[str, Any] | None,
    generated_at: str,
) -> dict[str, Any]:
    ratio_results = _compute_ratio_results(frames, settings)
    signal_bundle = compute_ma_dev_bundle(frames, settings)
    ratio_paths, ratio_cache_paths = save_ratio_suite(
        ratio_results, settings, data_status=data_status, generated_at=generated_at
    )
    signal_paths = save_ma_dev(
        signal_bundle, settings, data_status=data_status, generated_at=generated_at
    )
    dashboard_payload = build_dashboard_payload(
        ratio_results, signal_bundle, settings, generated_at=generated_at, data_status=data_status
    )
    dashboard_paths = save_dashboard(dashboard_payload, settings)
    return {
        "ratio_results": ratio_results,
        "signal_bundle": signal_bundle,
        "ratio_paths": ratio_paths,
        "ratio_cache_paths": ratio_cache_paths,
        "signal_paths": signal_paths,
        "dashboard_paths": dashboard_paths,
    }


def command_all(settings: Settings, *, offline: bool, end: str | None) -> int:
    all_codes = tuple(dict.fromkeys((*settings.weights.keys(), *settings.dividend_candidates)))
    frames, _, status = load_bars_and_closes(
        all_codes, settings, refresh=not offline, allow_stale=True, end=end
    )
    prices = _portfolio_panel_from_frames(frames, settings)
    generated_at = datetime.now().isoformat(timespec="seconds")
    bundle = run_backtest_bundle(prices, settings)
    backtest_paths = save_backtest(bundle, settings, data_status=status, generated_at=generated_at)
    suite = _run_monitor_suite(
        frames, settings, data_status=status, generated_at=generated_at
    )
    print(_status_line(status))
    _print_backtest_summary(bundle)
    for code in settings.dividend_candidates:
        _print_ratio_summary(suite["ratio_results"][code], code)
    _print_ma_dev_summary(suite["signal_bundle"], settings)
    print(
        f"[saved] backtest_chart={backtest_paths['chart']} ratio_chart={suite['ratio_paths']['chart']} "
        f"signal_chart={suite['signal_paths']['chart']} dashboard={suite['dashboard_paths']['html']}"
    )
    return 0


def command_daily(
    settings: Settings,
    *,
    offline: bool,
    end: str | None,
    trading_day_only: bool = False,
) -> int:
    settings.ensure_dirs()
    started = datetime.now().isoformat(timespec="seconds")
    if trading_day_only and end is None:
        today = date.today()
        calendar_path = settings.data_dir / "trade_calendar.csv"
        if not is_trading_day(today, calendar_path):
            run_payload = {
                "started_at": started,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "command": "daily",
                "offline": offline,
                "status": "skipped_non_trading_day",
                "date": today.isoformat(),
            }
            with (settings.log_dir / "daily_runs.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(run_payload, ensure_ascii=False) + "\n")
            print(f"[skip] {today.isoformat()} 不是 A 股交易日，跳过本次定时更新")
            return 0
    run_payload: dict[str, Any] = {"started_at": started, "command": "daily", "offline": offline}
    try:
        all_codes = tuple(dict.fromkeys((*settings.weights.keys(), *settings.dividend_candidates)))
        frames, _, status = load_bars_and_closes(
            all_codes, settings, refresh=not offline, allow_stale=True, end=end
        )
        generated_at = datetime.now().isoformat(timespec="seconds")
        suite = _run_monitor_suite(
            frames, settings, data_status=status, generated_at=generated_at
        )
        ratio_results = suite["ratio_results"]
        signal_bundle = suite["signal_bundle"]
        paths = suite["ratio_paths"]
        signal_paths = suite["signal_paths"]
        primary = settings.dividend_primary
        latest = ratio_results[primary]["latest"]
        ratios_summary = {
            code: {
                "role": "主标的" if code == primary else "备选",
                "latest": ratio_results[code]["latest"],
            }
            for code in settings.dividend_candidates
        }
        run_status = "stale_fallback" if status.get("is_stale") else ("offline" if offline else "ok")
        run_payload.update(
            {
                "finished_at": generated_at,
                "status": run_status,
                "data_end": latest["data_end"],
                "window_start": latest["window_start"],
                "window_end": latest["window_end"],
                "ratio_end": latest["ratio_end"],
                "sp_return_pct": latest["sp_return_pct"],
                "div_return_pct": latest["div_return_pct"],
                "zscore": latest["zscore"],
                "range_position_pct": latest["range_position_pct"],
                "strength_state": latest["strength_state"],
                "range_state": latest["range_state"],
                "div_code": primary,
                "ratios": ratios_summary,
                "signal": signal_bundle["latest"],
                "data_status": status,
                "files": {
                    "ratio": paths,
                    "ratio_cache": suite["ratio_cache_paths"],
                    "ma_dev": signal_paths,
                    "dashboard": suite["dashboard_paths"],
                },
            }
        )
        write_json(settings.output_dir / "daily_run.json", _jsonable(run_payload))
        with (settings.log_dir / "daily_runs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_jsonable(run_payload), ensure_ascii=False) + "\n")
        print(_status_line(status))
        for code in settings.dividend_candidates:
            _print_ratio_summary(ratio_results[code], code)
        _print_ma_dev_summary(signal_bundle, settings)
        print(
            f"[saved] chart={paths['chart']} signal_chart={signal_paths['chart']} "
            f"dashboard={suite['dashboard_paths']['html']}"
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - persisted for the scheduled task log
        run_payload.update(
            {
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        try:
            write_json(settings.output_dir / "daily_run.json", _jsonable(run_payload))
            with (settings.log_dir / "daily_runs.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(_jsonable(run_payload), ensure_ascii=False) + "\n")
        except Exception:  # pragma: no cover - best-effort error persistence
            pass
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="dividend_strategy：三年组合回测、标普500/红利低波强弱曲线，以及 515450/512890/515080 的 MA60 偏离度信号。"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_backtest = sub.add_parser("backtest", help="运行三年组合回测并输出指标与净值图")
    p_backtest.add_argument("--offline", action="store_true", help="只读本地缓存，不联网")
    p_backtest.add_argument("--end", default=None, help="可选截止日期 YYYY-MM-DD（默认最新数据）")

    p_ratio = sub.add_parser("ratio", help="计算标普500/红利低波强弱曲线与波动范围")
    p_ratio.add_argument("--offline", action="store_true", help="只读本地缓存，不联网")
    p_ratio.add_argument("--end", default=None, help="可选截止日期 YYYY-MM-DD（默认最新数据）")

    p_signal = sub.add_parser("signal", help="计算 515450/512890/515080 的 MA60 偏离度信号并出图")
    p_signal.add_argument("--offline", action="store_true", help="只读本地缓存，不联网")
    p_signal.add_argument("--end", default=None, help="可选截止日期 YYYY-MM-DD（默认最新数据）")

    p_daily = sub.add_parser("daily", help="交易日晚 21:05 定时任务入口：刷新行情并重绘强弱曲线与 MA60 信号")
    p_daily.add_argument("--offline", action="store_true", help="只读本地缓存，不联网")
    p_daily.add_argument("--end", default=None, help="可选截止日期 YYYY-MM-DD（默认最新数据）")
    p_daily.add_argument(
        "--trading-day-only",
        action="store_true",
        help="仅 A 股交易日执行；非交易日直接跳过（计划任务入口使用）",
    )

    p_all = sub.add_parser("all", help="刷新数据并同时运行回测、强弱曲线与 MA60 信号")
    p_all.add_argument("--offline", action="store_true", help="只读本地缓存，不联网")
    p_all.add_argument("--end", default=None, help="可选截止日期 YYYY-MM-DD（默认最新数据）")

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = build_parser().parse_args(argv)
    settings = DEFAULT_SETTINGS
    if args.command == "backtest":
        return command_backtest(settings, offline=args.offline, end=args.end)
    if args.command == "ratio":
        return command_ratio(settings, offline=args.offline, end=args.end)
    if args.command == "signal":
        return command_signal(settings, offline=args.offline, end=args.end)
    if args.command == "daily":
        return command_daily(
            settings,
            offline=args.offline,
            end=args.end,
            trading_day_only=args.trading_day_only,
        )
    if args.command == "all":
        return command_all(settings, offline=args.offline, end=args.end)
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())