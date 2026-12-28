"""Tencent qfq daily kline client.

Used by both the Bollinger strategy data layer (``boll.data``) and the bulk
all-market ETF puller (``etf_data.pull``). The endpoint returns at most 640 bars per
call, so history is paged backwards until the requested start date is covered
(or the listing date is reached).

Units are normalised on parse: volume is converted from "lots" (手) to shares
and amount from "万元" to yuan.
"""

from __future__ import annotations

import math
import time
from datetime import datetime
from typing import Any, Sequence

import pandas as pd

TENCENT_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Referer": "https://quote.eastmoney.com/",
}
PAGE_LIMIT = 640
MAX_PAGES = 200

OUTPUT_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount", "source"]


def symbol(code: str) -> str:
    """Map a 6-digit ETF/stock code to a Tencent symbol (``sh`` / ``sz``)."""

    if len(code) == 8 and code[:2] in ("sh", "sz") and code[2:].isdigit():
        return code
    if len(code) != 6 or not code.isdigit():
        raise ValueError(f"invalid A-share code: {code!r}")
    if code.startswith(("5", "6")):
        return f"sh{code}"
    if code.startswith(("0", "1", "3")):
        return f"sz{code}"
    raise ValueError(f"cannot infer exchange for {code!r}")


def parse_qfq_rows(rows: Sequence[Sequence[Any]], *, source: str = "tencent.qfq") -> pd.DataFrame:
    """Convert raw Tencent rows into a typed, de-duplicated frame.

    Row layout: ``[date, open, close, high, low, volume, ..., amount, ...]``.
    """

    records: list[dict[str, Any]] = []
    for row in rows:
        if len(row) < 6:
            continue
        amount = row[8] if len(row) > 8 else None
        records.append(
            {
                "date": row[0],
                "open": row[1],
                "close": row[2],
                "high": row[3],
                "low": row[4],
                "volume": pd.to_numeric(row[5], errors="coerce") * 100.0,
                "amount": (
                    pd.to_numeric(amount, errors="coerce") * 1e4
                    if amount not in (None, "", {})
                    else math.nan
                ),
            }
        )
    frame = pd.DataFrame(records)
    if frame.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"])
    for column in ("open", "close", "high", "low", "volume", "amount"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["date", "open", "close"]).sort_values("date")
    frame = frame.drop_duplicates("date", keep="last").reset_index(drop=True)
    frame["source"] = source
    return frame[OUTPUT_COLUMNS]


def _get_json(session: Any, params: dict[str, Any], *, timeout: int, retries: int) -> dict[str, Any]:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            response = session.get(TENCENT_URL, params=params, headers=HEADERS, timeout=timeout)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            payload = response.json()
            if not isinstance(payload, dict):
                raise RuntimeError("unexpected payload type")
            return payload
        except Exception as exc:  # noqa: BLE001 - network raises many types
            last = exc
            if attempt < retries - 1:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Tencent request failed after {retries} attempts: {last}") from last


def fetch_daily(
    code: str,
    *,
    start: str = "2004-01-01",
    end: str | None = None,
    adjust: str = "qfq",
    page_limit: int = PAGE_LIMIT,
    timeout: int = 25,
    retries: int = 3,
    session: Any | None = None,
    pause: float = 0.0,
) -> pd.DataFrame:
    """Fetch daily bars, paging backwards from ``end``.

    ``adjust="qfq"`` returns forward-adjusted prices; ``adjust=""`` returns the
    raw (unadjusted) series, which is useful for cross-checking adjustments.
    """

    import requests

    sym = symbol(code)
    owns_session = session is None
    session = session or requests.Session()
    end_text = end or datetime.now().strftime("%Y-%m-%d")
    frames: list[pd.DataFrame] = []
    cursor = end_text
    pages = 0

    try:
        for _ in range(MAX_PAGES):
            params = {"param": f"{sym},day,{start},{cursor},{page_limit},{adjust}"}
            payload = _get_json(session, params, timeout=timeout, retries=retries)
            node = ((payload or {}).get("data") or {}).get(sym) or {}
            key = "qfqday" if adjust == "qfq" else "day"
            rows = node.get(key) or node.get("qfqday") or node.get("day") or []
            pages += 1
            if not rows:
                break
            part = parse_qfq_rows(rows)
            frames.append(part)
            earliest = part["date"].min()
            if earliest <= pd.Timestamp(start) or len(rows) < page_limit:
                break
            cursor = (earliest - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if pause:
                time.sleep(pause)
    finally:
        if owns_session:
            session.close()

    if not frames:
        raise RuntimeError(f"Tencent returned no rows for {sym}")

    frame = pd.concat(frames, ignore_index=True)
    frame = frame.drop_duplicates("date", keep="last").sort_values("date")
    frame = frame[frame["date"] >= pd.Timestamp(start)]
    frame = frame.reset_index(drop=True)
    frame["source"] = f"tencent.{adjust}" if adjust else "tencent.raw"
    frame.attrs["pages"] = pages
    return frame


def fetch_qfq_daily(code: str, **kwargs: Any) -> pd.DataFrame:
    """Forward-adjusted daily bars (the primary source)."""

    return fetch_daily(code, adjust="qfq", **kwargs)


def fetch_unadjusted_daily(code: str, **kwargs: Any) -> pd.DataFrame:
    """Raw, unadjusted daily bars (used to validate the qfq adjustment)."""

    return fetch_daily(code, adjust="", **kwargs)
