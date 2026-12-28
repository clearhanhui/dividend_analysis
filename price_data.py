"""Price loading, validation, and local caching.

Primary source: local ``tencent_data.fetch_daily(adjust="qfq")``. Tencent's
forward-adjusted daily bars account for distributions, so they are used as
total-return proxies for both the portfolio backtest and the relative-strength
curve. Because qfq history is recalculated after a distribution, each online
refresh re-downloads the full small window instead of appending to an old qfq
series (which could mix adjustment vintages).
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from settings import DEFAULT_SETTINGS, INSTRUMENTS, Settings  # noqa: E402
from tencent_data import fetch_daily  # noqa: E402

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("date", "open", "high", "low", "close", "volume", "amount", "source")


class DataError(RuntimeError):
    """Raised when market data cannot be fetched or validated."""


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def write_text(path: Path, text: str) -> None:
    _atomic_write_text(path, text)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def validate_price_frame(frame: pd.DataFrame, code: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize a daily price frame and drop structurally invalid rows."""

    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise DataError(f"{code}: missing required columns {missing}")

    work = frame.copy()
    issues = {
        "bad_date": 0,
        "bad_close": 0,
        "bad_ohlc": 0,
        "bad_volume": 0,
        "duplicate_dates": 0,
    }

    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    issues["bad_date"] = int(work["date"].isna().sum())
    work = work.loc[work["date"].notna()].copy()
    work["date"] = work["date"].astype("datetime64[ns]")

    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = 0.0 if col in ("volume", "amount") else float("nan")

    bad_close = work["close"].isna() | (work["close"] <= 0)
    issues["bad_close"] = int(bad_close.sum())
    work = work.loc[~bad_close].copy()

    eps = 1e-6
    low_ok = work["low"].le(work[["open", "close"]].min(axis=1) + eps)
    high_ok = work["high"].ge(work[["open", "close"]].max(axis=1) - eps)
    bad_ohlc = ~(low_ok & high_ok)
    issues["bad_ohlc"] = int(bad_ohlc.sum())
    work = work.loc[~bad_ohlc].copy()

    bad_volume = work["volume"].isna() | (work["volume"] < 0) | (work["amount"] < 0)
    issues["bad_volume"] = int(bad_volume.sum())
    work = work.loc[~bad_volume].copy()

    work = work.sort_values("date", kind="mergesort")
    dup = work.duplicated(subset="date", keep="last")
    issues["duplicate_dates"] = int(dup.sum())
    work = work.loc[~dup].reset_index(drop=True)

    if work.empty:
        raise DataError(f"{code}: no valid rows after validation")
    if not work["date"].is_monotonic_increasing:
        raise DataError(f"{code}: dates are not strictly increasing after normalization")

    work["source"] = work.get("source", pd.Series(index=work.index, dtype="object")).fillna("tencent.qfq")
    for col in PRICE_COLUMNS:
        if col not in work.columns:
            work[col] = 0.0
    return work.loc[:, PRICE_COLUMNS], issues


def _cache_path(code: str, settings: Settings) -> Path:
    return settings.data_dir / f"{code}_price.csv"


def _read_cache(code: str, settings: Settings) -> pd.DataFrame | None:
    path = _cache_path(code, settings)
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    clean, _ = validate_price_frame(raw, code)
    return clean


def refresh_price(code: str, settings: Settings, *, end: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch one ETF's qfq daily bars, validate, and atomically update cache."""

    raw = fetch_daily(
        code,
        start=settings.price_start,
        end=end,
        adjust="qfq",
        timeout=20,
        retries=2,
    )
    clean, issues = validate_price_frame(raw, code)
    write_csv(_cache_path(code, settings), clean.assign(date=clean["date"].dt.strftime("%Y-%m-%d")))
    meta = {
        "code": code,
        "name": INSTRUMENTS.get(code, {}).get("name", code),
        "source": "tencent.qfq",
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(clean)),
        "start": clean["date"].iloc[0].strftime("%Y-%m-%d"),
        "end": clean["date"].iloc[-1].strftime("%Y-%m-%d"),
        "issues": issues,
    }
    return clean, meta


def _load_code_frame(
    code: str,
    settings: Settings,
    *,
    refresh: bool,
    allow_stale: bool,
    end: str | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one code (cache or refreshed full OHLC), validating on the way."""

    cached = _read_cache(code, settings)
    state = "cached"
    error: str | None = None
    meta: dict[str, Any] = {}

    if refresh or cached is None:
        try:
            cached, meta = refresh_price(code, settings, end=end)
            state = "refreshed"
        except Exception as exc:  # noqa: BLE001 - surfaced in metadata/log
            error = f"{type(exc).__name__}: {exc}"
            if cached is None or not allow_stale:
                raise DataError(f"{code}: refresh failed and no usable cache: {error}") from exc
            state = "stale_fallback"

    clean, issues = validate_price_frame(cached, code)
    if state != "refreshed":
        meta = {
            "code": code,
            "name": INSTRUMENTS.get(code, {}).get("name", code),
            "source": str(clean["source"].iloc[-1]),
            "fetched_at": datetime.fromtimestamp(_cache_path(code, settings).stat().st_mtime).isoformat(
                timespec="seconds"
            ),
            "rows": int(len(clean)),
            "start": clean["date"].iloc[0].strftime("%Y-%m-%d"),
            "end": clean["date"].iloc[-1].strftime("%Y-%m-%d"),
            "issues": issues,
        }
    status = {"state": state, "error": error, **meta}
    return clean, status


def load_bars_and_closes(
    codes: tuple[str, ...] | list[str],
    settings: Settings | None = None,
    *,
    refresh: bool = False,
    allow_stale: bool = True,
    end: str | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, Any]]:
    """Load full OHLC frames plus their common-date close panel in one pass."""

    settings = settings or DEFAULT_SETTINGS
    settings.ensure_dirs()
    unique_codes = tuple(dict.fromkeys(codes))
    if not unique_codes:
        raise DataError("no ETF codes requested")

    frames: dict[str, pd.DataFrame] = {}
    statuses: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for code in unique_codes:
        clean, code_status = _load_code_frame(
            code, settings, refresh=refresh, allow_stale=allow_stale, end=end
        )
        frames[code] = clean
        statuses[code] = code_status
        if code_status["state"] == "stale_fallback":
            failures.append(code)

    closes = {
        code: frames[code].set_index("date")["close"].astype("float64")
        for code in unique_codes
    }
    panel = pd.DataFrame(closes).sort_index(kind="mergesort")
    panel = panel.dropna(how="any")
    if panel.empty:
        raise DataError("no common trading dates across requested ETFs")

    status = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "refresh_requested": bool(refresh),
        "is_stale": bool(failures),
        "failed_codes": failures,
        "codes": statuses,
        "common_rows": int(len(panel)),
        "common_start": panel.index.min().strftime("%Y-%m-%d"),
        "common_end": panel.index.max().strftime("%Y-%m-%d"),
    }
    if refresh:
        write_json(settings.data_dir / "meta.json", status)
    return frames, panel, status


def load_prices(
    settings: Settings | None = None,
    *,
    refresh: bool = False,
    allow_stale: bool = True,
    end: str | None = None,
    codes: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a common-date close panel (date index, one column per ETF).

    Parameters
    ----------
    refresh:
        If True, fetch fresh data for every code. If a fetch fails and a valid
        cache exists, the cached series is used when ``allow_stale`` is True.
    allow_stale:
        Whether a network failure may fall back to the existing cache.
    end:
        Optional ``YYYY-MM-DD`` upper bound passed to the data provider. Used
        mainly for reproducible tests/research; scheduled runs use today.
    """

    settings = settings or DEFAULT_SETTINGS
    codes = tuple(codes or settings.weights.keys())
    _, panel, status = load_bars_and_closes(
        codes, settings, refresh=refresh, allow_stale=allow_stale, end=end
    )
    return panel, status