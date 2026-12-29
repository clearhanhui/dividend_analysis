"""Build the local HTML dashboard payload for all dividend candidates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from settings import DEFAULT_SETTINGS, Settings
from strength_ratio import SP_CODE

TEMPLATE_PATH = Path(__file__).resolve().parent / "dashboard_template.html"
DATA_PLACEHOLDER = "__DASHBOARD_DATA_JSON__"


def _num(value: Any, digits: int = 4) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, digits) if np.isfinite(number) else None


def _series(values: Any, digits: int = 4) -> list[float | None]:
    result: list[float | None] = []
    for value in values:
        result.append(_num(value, digits))
    return result


def _date_text(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _ratio_payload(result: dict[str, Any]) -> dict[str, Any]:
    # Use the full common history so the dashboard time axis can show the
    # complete S&P 500 ETF history (from its 2023-04 listing) instead of only
    # the latest 252-trading-day display slice. The frontend rebases each
    # selected range to 1.000 at the range start.
    display = result["history"]
    latest = result["latest"]
    ma_window = int(latest.get("ratio_ma_window", 10))
    ma_col = f"ma{ma_window}"
    series_cols = [
        "ratio",
        ma_col,
        "band_mean",
        "band_upper",
        "band_lower",
        "band_2sigma_upper",
        "band_2sigma_lower",
        "rel20",
        "rel60",
        "vol60",
    ]
    series: dict[str, Any] = {"dates": [_date_text(d) for d in pd.DatetimeIndex(display.index)]}
    ratio_like = {"ratio", ma_col, "band_mean", "band_upper", "band_lower", "band_2sigma_upper", "band_2sigma_lower"}
    for col in series_cols:
        digits = 5 if col in ratio_like else 3
        series[col] = _series(display[col].to_numpy(), digits)

    latest_keys = [
        "div_code",
        "data_start",
        "data_end",
        "window_start",
        "window_end",
        "window_trading_days",
        "sp_return_pct",
        "div_return_pct",
        "return_diff_pp",
        "ratio_end",
        "ratio_change_pct",
        "ratio_ma_window",
        "ratio_ma",
        "band_window",
        "band_mean",
        "band_upper",
        "band_lower",
        "band_2sigma_upper",
        "band_2sigma_lower",
        "zscore",
        "percentile_window_pct",
        "range_high",
        "range_low",
        "range_position_pct",
        "rel_short_pp",
        "rel_long_pp",
        "vol_short_window",
        "vol_long_window",
        "vol_short_pct",
        "vol_long_pct",
        "strength_state",
        "range_state",
    ]
    latest_slim: dict[str, Any] = {}
    for key in latest_keys:
        value = latest.get(key)
        if isinstance(value, (int, np.integer)):
            latest_slim[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            latest_slim[key] = _num(value, 5)
        else:
            latest_slim[key] = value

    horizons: list[dict[str, Any]] = []
    for row in result["horizons"].to_dict("records"):
        horizons.append(
            {
                "window_days": int(row["window_days"]),
                "start_date": str(row["start_date"]),
                "end_date": str(row["end_date"]),
                "sp_return_pct": _num(row["sp_return_pct"], 2),
                "div_return_pct": _num(row["div_return_pct"], 2),
                "return_diff_pp": _num(row["return_diff_pp"], 2),
                "ratio_multiple": _num(row["ratio_multiple"], 4),
                "leader": str(row["leader"]),
            }
        )
    return {"latest": latest_slim, "series": series, "horizons": horizons}


def _ma_dev_payload(cand: dict[str, Any]) -> dict[str, Any]:
    # Use the full listing history for the chart series so the time axis can
    # show arbitrary historical windows; the 3-year rule-validation metrics
    # still come from ``cand["display"]`` (see below).
    display = cand["frame"]
    latest = cand["latest"]
    metrics = cand["metrics"]
    dev_pct = pd.Series(
        display["dev"].to_numpy(dtype=float) * 100.0,
        index=pd.DatetimeIndex(display["date"]),
    )
    dev_ma10 = dev_pct.rolling(10, min_periods=10).mean()
    dev_band_window = 252
    dev_mean = dev_pct.rolling(dev_band_window, min_periods=dev_band_window).mean()
    dev_std = dev_pct.rolling(dev_band_window, min_periods=dev_band_window).std(ddof=1)
    dev_band_upper = dev_mean + dev_std
    dev_band_lower = dev_mean - dev_std
    dev_band_2sigma_upper = dev_mean + 2.0 * dev_std
    dev_band_2sigma_lower = dev_mean - 2.0 * dev_std
    series = {
        "dates": [_date_text(d) for d in display["date"]],
        "open": _series(display["open"].to_numpy(), 4),
        "high": _series(display["high"].to_numpy(), 4),
        "low": _series(display["low"].to_numpy(), 4),
        "close": _series(display["close"].to_numpy(), 4),
        "ma60": _series(display["ma60"].to_numpy(), 4),
        "dev": _series(dev_pct.to_numpy(), 3),
        "dev_ma10": _series(dev_ma10.to_numpy(), 3),
        "dev_mean": _series(dev_mean.to_numpy(), 3),
        "dev_band_upper": _series(dev_band_upper.to_numpy(), 3),
        "dev_band_lower": _series(dev_band_lower.to_numpy(), 3),
        "dev_band_2sigma_upper": _series(dev_band_2sigma_upper.to_numpy(), 3),
        "dev_band_2sigma_lower": _series(dev_band_2sigma_lower.to_numpy(), 3),
        "target": [int(x) for x in display["target"].fillna(0.0).to_numpy()],
        "held": [int(x) for x in display["held"].fillna(0.0).to_numpy()],
        "signal": [str(s) for s in display["signal"].fillna("").to_numpy()],
    }

    latest_slim: dict[str, Any] = {}
    for key, value in latest.items():
        if key == "role":
            continue
        if isinstance(value, (bool, np.bool_)):
            latest_slim[key] = bool(value)
        elif isinstance(value, (int, np.integer)):
            latest_slim[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            latest_slim[key] = _num(value, 4)
        else:
            latest_slim[key] = value
    latest_slim.update(
        {
            "dev_band_window": dev_band_window,
            "dev_band_mean": _num(dev_mean.iloc[-1], 3),
            "dev_band_sigma": _num(dev_std.iloc[-1], 3),
            "dev_band_upper": _num(dev_band_upper.iloc[-1], 3),
            "dev_band_lower": _num(dev_band_lower.iloc[-1], 3),
            "dev_band_2sigma_upper": _num(dev_band_2sigma_upper.iloc[-1], 3),
            "dev_band_2sigma_lower": _num(dev_band_2sigma_lower.iloc[-1], 3),
        }
    )

    metrics_slim: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, (int, np.integer)):
            metrics_slim[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            metrics_slim[key] = _num(value, 3)
        else:
            metrics_slim[key] = value

    trades: list[dict[str, Any]] = []
    trades_df = cand["trades"]
    if not trades_df.empty:
        for _, row in trades_df.tail(8).iterrows():
            trades.append(
                {
                    "entry_signal_date": _date_text(row["entry_signal_date"]),
                    "entry_date": _date_text(row["entry_date"]),
                    "entry_open": _num(row["entry_open"], 4),
                    "exit_signal_date": _date_text(row["exit_signal_date"]),
                    "exit_date": _date_text(row["exit_date"]),
                    "exit_price": _num(row["exit_price"], 4),
                    "holding_days": int(row["holding_days"]),
                    "gross_return_pct": _num(row["gross_return_pct"], 2),
                    "net_return_pct": _num(row["net_return_pct"], 2),
                    "status": str(row["status"]),
                }
            )
    return {"latest": latest_slim, "metrics": metrics_slim, "series": series, "trades": trades}


def build_dashboard_payload(
    ratio_results: dict[str, dict[str, Any]],
    signal_bundle: dict[str, Any],
    settings: Settings | None = None,
    *,
    generated_at: str,
    data_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = settings or DEFAULT_SETTINGS
    candidates: dict[str, Any] = {}
    for code in settings.dividend_candidates:
        if code not in ratio_results:
            raise ValueError(f"missing ratio result for {code}")
        latest_ma = signal_bundle["latest"][code]
        candidates[code] = {
            "code": code,
            "name": latest_ma["name"],
            "full_name": latest_ma["full_name"],
            "short_label": latest_ma["short_label"],
            "ratio": _ratio_payload(ratio_results[code]),
            "ma_dev": _ma_dev_payload(signal_bundle["candidates"][code]),
        }

    data_ends = [candidates[code]["ma_dev"]["latest"]["data_end"] for code in candidates]
    data_ends += [candidates[code]["ratio"]["latest"]["data_end"] for code in candidates]
    meta = {
        "generated_at": generated_at,
        "data_end": max(data_ends),
        "primary": settings.dividend_primary,
        "backup": settings.dividend_backup,
        "candidates": list(settings.dividend_candidates),
        "sp_code": SP_CODE,
        "sp_name": "标普500ETF",
        "rule": {
            "ma_window": int(settings.ma_dev_window),
            "buy_dev_pct": round(float(settings.ma_dev_buy * 100.0), 2),
            "sell_dev_pct": round(float(settings.ma_dev_sell * 100.0), 2),
            "execution": "T 日收盘出信号，T+1 开盘执行",
            "cost_one_way_bps": round(float(settings.cost_one_way * 10000.0), 2),
            "portfolio_share_pct": round(float(settings.ma_dev_portfolio_share * 100.0), 2),
        },
        "price_source": "tencent.qfq",
        "data_status": {
            "is_stale": bool((data_status or {}).get("is_stale", False)),
            "failed_codes": list((data_status or {}).get("failed_codes", [])),
            "common_end": (data_status or {}).get("common_end", max(data_ends)),
        },
    }
    return {"meta": meta, "candidates": candidates}


def render_dashboard_html(payload: dict[str, Any], template_text: str | None = None) -> str:
    template = template_text if template_text is not None else TEMPLATE_PATH.read_text(encoding="utf-8")
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    data_json = data_json.replace("</", "<\\/")
    if DATA_PLACEHOLDER not in template:
        raise ValueError(f"dashboard template missing {DATA_PLACEHOLDER}")
    return template.replace(DATA_PLACEHOLDER, data_json)


def save_dashboard(
    payload: dict[str, Any],
    settings: Settings,
    *,
    template_text: str | None = None,
) -> dict[str, str]:
    settings.ensure_dirs()
    out = settings.output_dir
    data_path = out / "dashboard_data.json"
    html_path = out / "daily_dashboard.html"
    index_path = out / "index.html"
    html = render_dashboard_html(payload, template_text)
    data_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(html, encoding="utf-8")
    # GitHub Pages serves index.html at the site root.
    index_path.write_text(html, encoding="utf-8")
    return {"data_json": str(data_path), "html": str(html_path), "index_html": str(index_path)}