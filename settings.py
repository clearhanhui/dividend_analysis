"""Configuration for the three-ETF portfolio, strength ratio, and MA60 dividend signal."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


@dataclass(frozen=True)
class Settings:
    """Paths, sample windows, weights, and cost assumptions.

    Returns, weights, fees, and volatility are stored as decimals. Reports
    convert them to percentages at the presentation boundary only.
    """

    data_dir: Path = field(default_factory=lambda: _env_path("SPDIV_DATA_DIR", HERE / "data"))
    output_dir: Path = field(default_factory=lambda: _env_path("SPDIV_OUTPUT_DIR", HERE / "outputs"))
    log_dir: Path = field(default_factory=lambda: _env_path("SPDIV_LOG_DIR", HERE / "logs"))

    # Fetch from an early date so dividend ETFs keep their full listing history
    # (512890 from 2019-01, 515450 from 2020-02); 513650 only lists in 2023-04.
    price_start: str = "2005-01-01"
    backtest_years: int = 3
    ratio_lookback: int = 252
    band_window: int = 252
    ratio_ma_window: int = 10
    ma_windows: tuple[int, int] = (20, 60)
    vol_windows: tuple[int, int] = (20, 60)
    horizons: tuple[int, ...] = (5, 20, 60, 120, 252)

    trading_days: int = 252
    rf: float = 0.017  # Matches the existing 红利波段 project's Sharpe convention.
    # Commission 2.5bp + slippage 2bp per side; ETFs have no stamp duty.
    cost_one_way: float = 4.5e-4

    weights: dict[str, float] = field(
        default_factory=lambda: {"511260": 0.50, "515450": 0.25, "513650": 0.25}
    )
    dividend_candidates: tuple[str, ...] = ("515450", "512890", "515080")
    dividend_primary: str = "515450"
    dividend_backup: str = "512890"

    # Strategy 1 tuned rule: MA60 deviation, -5% buy / +7% sell, T+1 open execution.
    ma_dev_window: int = 60
    ma_dev_buy: float = -0.05
    ma_dev_sell: float = 0.07
    ma_dev_portfolio_share: float = 0.50
    ma_dev_display_years: int = 3

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.output_dir, self.log_dir):
            path.mkdir(parents=True, exist_ok=True)


INSTRUMENTS: dict[str, dict[str, str]] = {
    "511260": {
        "name": "十年国债ETF",
        "full_name": "国泰上证10年期国债ETF",
        "short_label": "511260 十年国债ETF",
    },
    "515450": {
        "name": "红利低波50ETF",
        "full_name": "南方标普中国A股大盘红利低波50ETF",
        "short_label": "515450 红利低波50ETF",
    },
    "513650": {
        "name": "标普500ETF",
        "full_name": "南方标普500ETF(QDII)",
        "short_label": "513650 标普500ETF",
    },
    "512890": {
        "name": "红利低波ETF",
        "full_name": "华泰柏瑞中证红利低波动ETF",
        "short_label": "512890 红利低波ETF",
    },
    "515080": {
        "name": "中证红利ETF",
        "full_name": "招商中证红利ETF",
        "short_label": "515080 中证红利ETF",
    },
}

DEFAULT_SETTINGS = Settings()