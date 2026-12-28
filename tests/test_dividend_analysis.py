"""Synthetic-data tests for the dividend_analysis backtest, ratio monitor, and MA60 signal."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dashboard  # noqa: E402
import ma_dev  # noqa: E402
import market_calendar  # noqa: E402
import portfolio_bt  # noqa: E402
import price_data  # noqa: E402
import strength_ratio  # noqa: E402
from settings import Settings  # noqa: E402


def _synthetic_prices(periods: int = 320, *, start: str = "2023-01-02") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=periods)
    t = np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            "511260": 100.0 * np.exp(0.00020 * t + 0.001 * np.sin(t / 9.0)),
            "515450": 1.0 * np.exp(0.00045 * t + 0.015 * np.sin(t / 13.0)),
            "513650": 1.0 * np.exp(0.00050 * t + 0.020 * np.sin(t / 11.0)),
        },
        index=dates,
    )


def test_buy_and_hold_zero_cost_matches_weighted_asset_returns():
    prices = pd.DataFrame(
        {"A": [100.0, 101.0, 103.0, 106.0], "B": [10.0, 9.8, 10.1, 10.5]},
        index=pd.bdate_range("2024-01-02", periods=4),
    )
    sim = portfolio_bt.run_portfolio(prices, {"A": 0.6, "B": 0.4}, cost_one_way=0.0, rebalance="buy_and_hold")
    expected = 0.6 * (106.0 / 100.0) + 0.4 * (10.5 / 10.0)
    assert sim["nav"].iloc[-1] == pytest.approx(expected)
    assert sim["turnover"].sum() == 0.0
    assert sim["w_A"].iloc[-1] == pytest.approx(0.6 * 1.06 / expected)


def test_monthly_rebalance_resets_weights_and_charges_turnover_cost():
    dates = pd.bdate_range("2024-01-02", "2024-04-30")
    t = np.arange(len(dates), dtype=float)
    prices = pd.DataFrame(
        {"A": 100.0 * (1.01 ** t), "B": 100.0 * (1.002 ** t)},
        index=dates,
    )
    weights = {"A": 0.6, "B": 0.4}
    cost = 0.001
    sim = portfolio_bt.run_portfolio(prices, weights, cost_one_way=cost, rebalance="monthly")
    zero_cost = portfolio_bt.run_portfolio(prices, weights, cost_one_way=0.0, rebalance="monthly")

    periods = dates.to_period("M")
    expected_rebalance = dates[:-1][periods[:-1] != periods[1:]]
    actual_rebalance = sim.index[sim["turnover"] > 0]
    assert list(actual_rebalance) == list(expected_rebalance)
    assert sim.index[-1] not in set(actual_rebalance)
    assert sim["turnover"].iloc[-1] == 0.0

    for dt in expected_rebalance:
        assert sim.loc[dt, "w_A"] == pytest.approx(0.6)
        assert sim.loc[dt, "w_B"] == pytest.approx(0.4)
        assert sim.loc[dt, "cost_drag"] == pytest.approx(
            (1.0 + sim.loc[dt, "gross_return"]) * sim.loc[dt, "turnover"] * cost
        )

    assert sim["nav"].iloc[-1] < zero_cost["nav"].iloc[-1]


def test_compute_metrics_known_drawdown_and_sharpe_identity():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    nav = pd.Series([1.0, 1.1, 0.99, 1.05], index=dates)
    metrics = portfolio_bt.compute_metrics(nav, rf=0.02, trading_days=252)

    assert metrics["total_return_pct"] == pytest.approx(5.0)
    assert metrics["max_drawdown_pct"] == pytest.approx(-10.0)
    assert metrics["peak_date"] == "2024-01-02"
    assert metrics["trough_date"] == "2024-01-03"
    assert metrics["recovery_date"] is None
    assert metrics["calmar"] == pytest.approx(metrics["annual_return_pct"] / 10.0)
    assert metrics["annual_volatility_pct"] > 0
    assert metrics["sharpe"] == pytest.approx(
        (metrics["annual_return_pct"] / 100.0 - 0.02) / (metrics["annual_volatility_pct"] / 100.0)
    )


def test_calendar_returns_flags_partial_first_year_only():
    dates = pd.DatetimeIndex(["2023-12-21", "2023-12-29", "2024-06-28", "2024-12-31"])
    nav = pd.Series([1.0, 1.02, 1.10, 1.20], index=dates)
    rows = portfolio_bt.calendar_returns(nav)
    assert [row["year"] for row in rows] == [2023, 2024]
    assert rows[0]["partial"] is True
    assert rows[0]["return_pct"] == pytest.approx(2.0)
    assert rows[1]["partial"] is False
    assert rows[1]["is_ytd"] is False
    assert rows[1]["return_pct"] == pytest.approx((1.20 / 1.02 - 1.0) * 100.0)


def test_ratio_curve_rebased_and_stronger_sp500_is_detected():
    periods = 420
    dates = pd.bdate_range("2024-01-02", periods=periods)
    t = np.arange(periods, dtype=float)
    prices = pd.DataFrame(
        {
            "513650": 1.0 * np.exp(0.0009 * t),
            "515450": 1.0 * np.exp(0.0003 * t),
        },
        index=dates,
    )
    settings = Settings(
        ratio_lookback=60,
        band_window=120,
        ma_windows=(20, 60),
        vol_windows=(20, 60),
        horizons=(5, 20, 60, 120, 252),
    )
    result = strength_ratio.compute_ratio_analysis(prices, settings)
    display = result["display"]
    latest = result["latest"]

    assert len(display) == 61
    assert display["ratio"].iloc[0] == pytest.approx(1.0)
    assert display.index[0] == dates[-61]
    assert display.index[-1] == dates[-1]
    assert latest["ratio_end"] == pytest.approx(np.exp(-0.0006 * 60))  # dividend / S&P 500
    assert latest["raw_price_ratio"] == pytest.approx(prices["515450"].iloc[-1] / prices["513650"].iloc[-1])
    assert latest["ratio_change_pct"] == pytest.approx((latest["ratio_end"] - 1.0) * 100.0)
    assert latest["ratio_ma_window"] == 10
    assert latest["ratio_ma"] is not None
    assert "ma10" in display.columns
    assert display["ma10"].notna().all()
    assert latest["strength_state"] == "标普500相对强势"
    assert latest["range_position_pct"] == pytest.approx(0.0)
    assert latest["percentile_window_pct"] == pytest.approx(100.0 / 120.0)
    assert latest["zscore"] is not None and latest["zscore"] < 0
    assert latest["band_2sigma_lower"] < latest["band_lower"] < latest["band_mean"]
    assert latest["band_mean"] < latest["band_upper"] < latest["band_2sigma_upper"]
    assert latest["band_2sigma_lower"] == pytest.approx(latest["band_mean"] - 2.0 * (latest["band_mean"] - latest["band_lower"]))
    assert latest["band_2sigma_upper"] == pytest.approx(latest["band_mean"] + 2.0 * (latest["band_upper"] - latest["band_mean"]))
    assert display["band_2sigma_lower"].notna().all() and display["band_2sigma_upper"].notna().all()
    assert latest["rel_short_pp"] > 0 and latest["rel_long_pp"] > 0
    assert latest["vol_long_pct"] == pytest.approx(0.0, abs=1e-9)
    assert all(row["leader"] == "标普500" for row in latest["horizons"])


def test_ratio_flat_series_handles_zero_variance_without_infinities():
    periods = 300
    dates = pd.bdate_range("2024-01-02", periods=periods)
    prices = pd.DataFrame({"513650": 1.0, "515450": 2.0}, index=dates)
    settings = Settings(ratio_lookback=60, band_window=120, ma_windows=(20, 60), vol_windows=(20, 60))
    result = strength_ratio.compute_ratio_analysis(prices, settings)
    latest = result["latest"]

    assert latest["ratio_end"] == pytest.approx(1.0)
    assert latest["zscore"] is None
    assert latest["range_position_pct"] is None
    assert latest["vol_long_pct"] == pytest.approx(0.0)


def test_validate_price_frame_drops_bad_rows_and_duplicates():
    raw = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-02"],
            "open": [10.0, 10.0, 1.6, 10.1],
            "high": [10.5, 10.5, 1.5, 10.6],
            "low": [9.8, 9.8, 1.4, 9.9],
            "close": [10.2, 0.0, 1.7, 10.3],
            "volume": [100.0, 100.0, 100.0, 200.0],
            "amount": [1000.0, 1000.0, 1000.0, 2000.0],
            "source": ["tencent.qfq"] * 4,
        }
    )
    clean, issues = price_data.validate_price_frame(raw, "TEST")
    assert len(clean) == 1
    assert clean["date"].iloc[0] == pd.Timestamp("2024-01-02")
    assert clean["close"].iloc[0] == pytest.approx(10.3)
    assert clean["volume"].iloc[0] == pytest.approx(200.0)
    assert issues["bad_close"] == 1
    assert issues["bad_ohlc"] == 1
    assert issues["duplicate_dates"] == 1


def test_backtest_bundle_integration_on_synthetic_panel():
    prices = _synthetic_prices(periods=620, start="2022-12-01")
    settings = Settings(backtest_years=2, ratio_lookback=60, band_window=120)
    bundle = portfolio_bt.run_backtest_bundle(prices, settings)

    assert bundle["equity"]["nav"].iloc[0] == pytest.approx(1.0)
    assert len(bundle["summary"]) == 4
    assert len(bundle["variants"]) == 3
    assert bundle["variants"].loc[0, "累计收益%"] == pytest.approx(bundle["metrics"]["total_return_pct"])
    assert set(bundle["calendar"].columns) == {
        "年份",
        "区间起点",
        "区间终点",
        "是否部分年度",
        "组合%",
        "511260%",
        "515450%",
        "513650%",
    }
    for col in ("w_511260", "w_515450", "w_513650"):
        assert col in bundle["equity"].columns
        assert bundle["equity"][col].sum(axis=0) > 0  # column exists and has finite values

    weights_sum = bundle["equity"][["w_511260", "w_515450", "w_513650"]].sum(axis=1)
    assert np.allclose(weights_sum.to_numpy(), 1.0)
    assert bundle["metrics"]["rebalance_count"] > 0
    assert bundle["metrics"]["total_cost_drag_pct"] > 0


def _ma_dev_bars(closes: list[float], opens: list[float] | None = None) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=len(closes))
    if opens is None:
        opens = closes
    return pd.DataFrame(
        {
            "date": dates,
            "open": opens,
            "high": np.maximum(opens, closes) + 0.5,
            "low": np.minimum(opens, closes) - 0.5,
            "close": closes,
        }
    )


def test_ma_dev_buy_then_sell_uses_next_open_and_cost():
    closes = [100.0] * 60 + [94.0, 94.0, 108.0, 108.0]
    opens = [100.0] * 60 + [100.0, 94.0, 94.0, 108.0]
    frame = ma_dev.compute_signal_frame(_ma_dev_bars(closes, opens))
    settings = Settings()

    buy = frame.loc[frame["signal"] == "买入"]
    sell = frame.loc[frame["signal"] == "卖出"]
    assert list(buy.index) == [60]
    assert list(sell.index) == [62]
    assert buy.at[60, "target"] == 1.0 and buy.at[60, "held"] == 0.0
    assert frame.at[61, "held"] == 1.0  # bought at day-61 open
    assert frame.at[61, "signal"] == ""
    assert sell.at[62, "target"] == 0.0 and sell.at[62, "held"] == 1.0
    assert frame.at[63, "held"] == 0.0  # sold at day-63 open
    assert frame.at[61, "turnover"] == pytest.approx(1.0)
    assert frame.at[61, "ret_timing"] == pytest.approx(-settings.cost_one_way)
    assert frame.at[63, "turnover"] == pytest.approx(1.0)
    assert frame.at[63, "ret_timing"] == pytest.approx(-settings.cost_one_way)

    trades = ma_dev._extract_trades(frame, settings.cost_one_way)
    assert len(trades) == 1
    row = trades.iloc[0]
    assert row["status"] == "已平仓"
    assert row["entry_date"] == frame.at[61, "date"]
    assert row["exit_date"] == frame.at[63, "date"]
    assert row["entry_open"] == pytest.approx(94.0)
    assert row["exit_price"] == pytest.approx(108.0)
    assert row["gross_return_pct"] == pytest.approx((108.0 / 94.0 - 1.0) * 100.0)
    assert row["net_return_pct"] == pytest.approx(((108.0 / 94.0 - 1.0) - 2 * settings.cost_one_way) * 100.0)


def test_ma_dev_initial_flat_ignores_sell_zone_and_holds_through_middle():
    # First signal is +8% from flat: must stay flat (no short). Later drops to -6%: buy.
    # Then +4% (middle of -5%~+7%): must keep full until +8% triggers sell.
    closes = [100.0] * 60 + [108.0, 108.0, 94.0, 94.0, 104.0, 108.0, 108.0]
    frame = ma_dev.compute_signal_frame(_ma_dev_bars(closes))
    assert frame.at[60, "dev"] >= 0.07
    assert frame.at[60, "target"] == 0.0
    assert frame.at[60, "signal"] == ""
    assert frame.at[60, "action"] == "维持空仓"

    buy_rows = frame.loc[frame["signal"] == "买入"]
    sell_rows = frame.loc[frame["signal"] == "卖出"]
    assert not buy_rows.empty and not sell_rows.empty
    buy_i = int(buy_rows.index[-1])
    sell_i = int(sell_rows.index[-1])
    assert buy_i < sell_i
    assert frame.loc[buy_i : sell_i - 1, "target"].eq(1.0).all()
    assert frame.at[sell_i, "held"] == 1.0
    assert frame.at[sell_i, "target"] == 0.0
    assert frame.at[sell_i, "dev"] >= 0.07


def test_ma_dev_bundle_metrics_and_latest_readings():
    dates = pd.bdate_range("2022-01-03", periods=900)
    t = np.arange(len(dates), dtype=float)
    closes = 1.0 + 0.25 * np.sin(t / 35.0) + 0.0003 * t
    opens = closes * (1.0 + 0.001 * np.sin(t / 7.0))
    bars = pd.DataFrame(
        {
            "date": dates,
            "open": opens,
            "high": np.maximum(opens, closes) + 0.01,
            "low": np.minimum(opens, closes) - 0.01,
            "close": closes,
        }
    )
    settings = Settings()
    bundle = ma_dev.compute_ma_dev_bundle(
        {"515450": bars, "512890": bars.copy(), "515080": bars.copy()}, settings
    )
    assert list(bundle["candidates"].keys()) == ["515450", "512890", "515080"]
    assert bundle["latest"]["515450"]["role"] == "主标的"
    assert bundle["latest"]["512890"]["role"] == "备选"
    assert bundle["latest"]["515080"]["role"] == "备选"
    for code in ("515450", "512890", "515080"):
        cand = bundle["candidates"][code]
        latest = cand["latest"]
        assert latest["portfolio_target_pct"] == pytest.approx(latest["target"] * 50.0)
        assert latest["portfolio_held_pct"] == pytest.approx(latest["held"] * 50.0)
        assert "start" in cand["metrics"] and "total_return_pct" in cand["metrics"]
        assert cand["display"]["ma60"].notna().all()
        assert cand["display"]["dev"].notna().all()


def test_ratio_supports_alternative_dividend_code():
    periods = 240
    dates = pd.bdate_range("2024-01-02", periods=periods)
    t = np.arange(periods, dtype=float)
    prices = pd.DataFrame(
        {
            "513650": 1.0 * np.exp(0.0009 * t),
            "515450": 1.0 * np.exp(0.0003 * t),
            "512890": 1.0 * np.exp(0.0015 * t),
        },
        index=dates,
    )
    settings = Settings(ratio_lookback=60, band_window=120, ma_windows=(20, 60), vol_windows=(20, 60))

    primary = strength_ratio.compute_ratio_analysis(prices, settings)
    backup = strength_ratio.compute_ratio_analysis(prices, settings, div_code="512890")

    assert primary["latest"]["div_code"] == "515450"
    assert primary["latest"]["sp_code"] == "513650"
    assert primary["latest"]["ratio_end"] < 1.0  # dividend / S&P 500
    assert primary["latest"]["strength_state"] == "标普500相对强势"
    assert backup["latest"]["div_code"] == "512890"
    assert backup["latest"]["sp_code"] == "513650"
    assert backup["latest"]["ratio_end"] > 1.0  # dividend / S&P 500
    assert backup["latest"]["strength_state"] == "红利低波相对强势"
    assert len(backup["display"]) == len(primary["display"])


def _synthetic_frames(periods: int = 420, start: str = "2024-01-02") -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range(start, periods=periods)
    t = np.arange(periods, dtype=float)
    params = {
        "511260": (0.00020, 0.0010, 0.0),
        "515450": (0.00045, 0.0150, 0.3),
        "512890": (0.00050, 0.0120, 1.1),
        "515080": (0.00042, 0.0135, 1.7),
        "513650": (0.00060, 0.0200, 2.0),
    }
    frames: dict[str, pd.DataFrame] = {}
    for code, (drift, amp, phase) in params.items():
        close = 1.0 * np.exp(drift * t + amp * np.sin(t / 17.0 + phase))
        open_ = close * (1.0 + 0.001 * np.sin(t / 5.0 + phase))
        frames[code] = pd.DataFrame(
            {
                "date": dates,
                "open": open_,
                "high": np.maximum(open_, close) + 0.02,
                "low": np.minimum(open_, close) - 0.02,
                "close": close,
            }
        )
    return frames


def test_dashboard_payload_and_html_cover_all_dividend_candidates():
    frames = _synthetic_frames()
    settings = Settings()
    ratio_results: dict[str, dict] = {}
    for code in settings.dividend_candidates:
        pair = pd.DataFrame(
            {
                "513650": frames["513650"].set_index("date")["close"],
                code: frames[code].set_index("date")["close"],
            }
        ).sort_index()
        ratio_results[code] = strength_ratio.compute_ratio_analysis(pair, settings, div_code=code)
    signal_bundle = ma_dev.compute_ma_dev_bundle(frames, settings)
    common_end = frames["513650"]["date"].iloc[-1].strftime("%Y-%m-%d")

    payload = dashboard.build_dashboard_payload(
        ratio_results,
        signal_bundle,
        settings,
        generated_at="2026-12-22T08:00:00",
        data_status={"is_stale": False, "failed_codes": [], "common_end": common_end},
    )

    assert payload["meta"]["primary"] == "515450"
    assert payload["meta"]["backup"] == "512890"
    assert payload["meta"]["candidates"] == ["515450", "512890", "515080"]
    assert payload["meta"]["data_end"] == common_end
    assert payload["meta"]["rule"]["buy_dev_pct"] == -5.0
    assert payload["meta"]["rule"]["sell_dev_pct"] == 7.0
    assert payload["meta"]["rule"]["cost_one_way_bps"] == 4.5
    assert list(payload["candidates"].keys()) == ["515450", "512890", "515080"]
    for code in ("515450", "512890", "515080"):
        cand = payload["candidates"][code]
        assert "role" not in cand
        assert cand["ratio"]["latest"]["div_code"] == code
        ratio_dates = cand["ratio"]["series"]["dates"]
        assert len(ratio_dates) == len(frames["513650"])  # full common history for the time axis
        assert len(cand["ratio"]["series"]["ratio"]) == len(ratio_dates)
        assert len(cand["ratio"]["series"]["ma10"]) == len(ratio_dates)
        assert cand["ratio"]["series"]["ma10"][-1] is not None
        assert cand["ma_dev"]["series"]["dates"][-1] == common_end
        assert len(cand["ma_dev"]["series"]["dev"]) == len(cand["ma_dev"]["series"]["dates"])
        dev_ma10 = cand["ma_dev"]["series"]["dev_ma10"]
        assert len(dev_ma10) == len(cand["ma_dev"]["series"]["dates"])
        assert dev_ma10[:9] == [None] * 9
        assert dev_ma10[-1] == pytest.approx(sum(cand["ma_dev"]["series"]["dev"][-10:]) / 10.0, abs=0.01)
        for key in (
            "dev_mean",
            "dev_band_upper",
            "dev_band_lower",
            "dev_band_2sigma_upper",
            "dev_band_2sigma_lower",
        ):
            assert len(cand["ma_dev"]["series"][key]) == len(cand["ma_dev"]["series"]["dates"])
        # dev needs 60 bars to warm up, then the 252-day band needs 252 valid dev points.
        assert cand["ma_dev"]["series"]["dev_band_upper"][:310] == [None] * 310
        assert cand["ma_dev"]["series"]["dev_band_upper"][310] is not None
        band_latest = cand["ma_dev"]["latest"]
        band_mid = band_latest["dev_band_mean"]
        band_up = band_latest["dev_band_upper"]
        assert band_up == pytest.approx(band_mid + band_latest["dev_band_sigma"], abs=0.01)
        assert band_latest["dev_band_2sigma_upper"] == pytest.approx(
            band_mid + 2.0 * band_latest["dev_band_sigma"], abs=0.01
        )
        assert cand["ma_dev"]["latest"]["data_end"] == common_end
    # JSON payload must not contain NaN / Infinity when embedded in the HTML.
    json.dumps(payload, ensure_ascii=False, allow_nan=False)

    html = dashboard.render_dashboard_html(payload)
    assert dashboard.DATA_PLACEHOLDER not in html
    assert "const DATA = {" in html
    assert '"primary":"515450"' in html
    assert '"512890"' in html
    assert '"515080"' in html
    assert "ratio-range-start" in html and "madev-range-start" in html
    assert "近 1 年" in html and "近 3 年" in html and "全部" in html
    assert "红利累计收益 / 标普500累计收益" in html
    assert "上升 = 红利低波相对占优" in html
    assert "dev_band_2sigma_upper" in html and "偏离度 ±1σ 通道" in html and "偏离度 ±2σ 通道" in html


def test_trading_day_calendar_cache_and_weekday_fallback(tmp_path):
    calendar_path = tmp_path / "trade_calendar.csv"
    calendar_path.write_text(
        "trade_date\n2026-09-30\n2026-10-09\n2026-12-21\n2026-12-22\n2026-12-31\n",
        encoding="utf-8",
    )
    # Dates inside the cached range are answered strictly from the calendar.
    assert market_calendar.is_trading_day(date(2026, 12, 22), calendar_path, refresh=False) is True
    assert market_calendar.is_trading_day(date(2026, 10, 1), calendar_path, refresh=False) is False
    assert market_calendar.is_trading_day(date(2026, 10, 3), calendar_path, refresh=False) is False
    # Beyond the cached range, weekday fallback avoids skipping a normal weekday.
    assert market_calendar.is_trading_day(date(2027, 1, 1), calendar_path, refresh=False) is True
    assert market_calendar.is_trading_day(date(2027, 1, 2), calendar_path, refresh=False) is False
    # Missing cache without network also falls back to weekday logic.
    assert market_calendar.is_trading_day(date(2026, 12, 22), tmp_path / "missing.csv", refresh=False) is True
    assert market_calendar.is_trading_day(date(2026, 12, 26), tmp_path / "missing.csv", refresh=False) is False