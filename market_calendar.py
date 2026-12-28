"""Cached A-share trading calendar with weekday fallback.

The scheduled task runs on weekdays at 21:05. Before doing work it can ask
``is_trading_day`` whether today is an exchange trading day, so statutory
holidays that fall on a weekday are skipped. The calendar is fetched from
akshare on demand and cached locally; if the network or calendar is unavailable
we fall back to a simple Monday-Friday check so an update is never missed on a
normal weekday.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path


def load_trading_days(path: Path) -> set[date]:
    if not path.exists():
        return set()
    days: set[date] = set()
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
    except OSError:
        return set()
    for row in rows:
        if not row:
            continue
        value = row[0].strip()
        try:
            days.add(date.fromisoformat(value))
        except ValueError:
            continue
    return days


def fetch_trading_days(path: Path) -> set[date]:
    try:
        import akshare as ak
        import pandas as pd
    except Exception:  # pragma: no cover - optional dependency/runtime issue
        return set()
    try:
        frame = ak.tool_trade_date_hist_sina()
        raw = frame["trade_date"].dropna().tolist()
        values = sorted({pd.Timestamp(value).date() for value in raw})
    except Exception:  # pragma: no cover - network/provider failure
        return set()
    if not values:
        return set()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            "trade_date\n" + "\n".join(day.isoformat() for day in values) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
    except OSError:  # pragma: no cover - best effort cache write
        pass
    return set(values)


def is_trading_day(day: date, calendar_path: Path, *, refresh: bool = True) -> bool:
    days = load_trading_days(calendar_path)
    if refresh and (not days or day > max(days)):
        refreshed = fetch_trading_days(calendar_path)
        if refreshed:
            days = refreshed
    if days and min(days) <= day <= max(days):
        return day in days
    return day.weekday() < 5