"""Market data: daily from Yahoo Finance, intraday from Upstox or Yahoo. Cached on disk."""
import csv
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

import upstox_feed

BASE = Path(__file__).resolve().parent
CACHE = BASE / ".cache"
EVENTS = BASE / "events"
IST = timezone(timedelta(hours=5, minutes=30))
HEADERS = {"User-Agent": "Mozilla/5.0"}
SYMBOL_RE = re.compile(r"^\^?[A-Z0-9&\-_.]{1,24}$")


class DataError(Exception):
    pass


# Chart timeframes. `range` and `history` describe Yahoo, which only keeps short intraday history.
TIMEFRAMES = {
    "1m": {"label": "1 min", "minutes": 1, "range": "8d", "interval": "1m", "history": "about 8 days"},
    "5m": {"label": "5 min", "minutes": 5, "range": "60d", "interval": "5m", "history": "about 60 days"},
    "15m": {"label": "15 min", "minutes": 15, "range": "60d", "interval": "15m", "history": "about 60 days"},
    "30m": {"label": "30 min", "minutes": 30, "range": "60d", "interval": "30m", "history": "about 60 days"},
    "1h": {"label": "1 hour", "minutes": 60, "range": "730d", "interval": "60m", "history": "about 2 years"},
    "1d": {"label": "Daily", "minutes": None, "history": "full history"},
    "1wk": {"label": "Weekly", "minutes": None, "history": "full history"},
}


def check_symbol(symbol):
    symbol = (symbol or "").strip().upper()
    if not SYMBOL_RE.match(symbol):
        raise DataError("That is not a valid symbol.")
    if not symbol.startswith("^") and "." not in symbol:
        symbol += ".NS"
    return symbol


def _get_json(url, params):
    try:
        response = requests.get(url, params=params, headers=HEADERS, timeout=20)
    except requests.RequestException as exc:
        raise DataError("Could not reach Yahoo Finance. Check the internet connection.") from exc
    if response.status_code == 404:
        raise DataError("Yahoo Finance has no data for this symbol.")
    if response.status_code != 200:
        raise DataError(f"Yahoo Finance answered with error {response.status_code}. Try again shortly.")
    return response.json()


def chart(symbol, rng, interval, ttl):
    """Raw chart result for a symbol, reusing a cached copy younger than ttl seconds."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{re.sub(r'[^A-Za-z0-9]', '_', symbol)}_{rng}_{interval}.json"
    if path.exists() and time.time() - path.stat().st_mtime < ttl:
        return json.loads(path.read_text(encoding="utf-8"))
    params = {"interval": interval, "events": "div,split"}
    if rng == "full":  # "range=max" would return monthly candles, so ask by timestamps
        params.update(period1=0, period2=int(time.time()) + 86400)
    else:
        params["range"] = rng
    try:
        payload = _get_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}", params)
        result = payload["chart"]["result"][0]
        if not result.get("timestamp"):
            raise DataError("Yahoo Finance has no price history for this symbol.")
    except (DataError, KeyError, IndexError, TypeError) as exc:
        if path.exists():  # an older copy is better than nothing when offline
            return json.loads(path.read_text(encoding="utf-8"))
        if isinstance(exc, DataError):
            raise
        raise DataError("Yahoo Finance has no data for this symbol.") from exc
    path.write_text(json.dumps(result), encoding="utf-8")
    return result


def to_frame(result, intraday=False):
    stamps = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(IST).tz_localize(None)
    q = result["indicators"]["quote"][0]
    df = pd.DataFrame(
        {k[0]: q.get(k) for k in ("open", "high", "low", "close", "volume")},
        index=stamps if intraday else stamps.normalize(),
    ).astype(float)
    return tidy(df)


def tidy(df):
    """Remove broken and empty candles and put the rest in order."""
    df = df.dropna(subset=["o", "h", "l", "c"])
    df["v"] = df["v"].fillna(0)
    df = df[(df[["o", "h", "l", "c"]] > 0).all(axis=1)]
    df = df[~((df["v"] == 0) & (df["h"] == df["l"]))]  # exchange holidays
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["h"] = df[["o", "h", "c"]].max(axis=1)
    df["l"] = df[["o", "l", "c"]].min(axis=1)
    return df


def repair_spikes(df, longest=15):
    """Undo a source error around splits and bonuses: a few days shown at a multiple of the price.

    Only a large jump that is reversed by a matching jump within `longest` days is changed.
    Returns the frame and the (first day, last day) of every stretch that was corrected.
    """
    close = df["c"].to_numpy()
    ratio = np.r_[1.0, close[1:] / close[:-1]]
    big = np.flatnonzero((ratio > 1.35) | (ratio < 0.65))
    fixed, done = [], -1
    for a, b in zip(big, big[1:]):
        if a <= done or b - a > longest or not 0.8 <= ratio[a] * ratio[b] <= 1.25:
            continue
        size = np.sqrt(max(ratio[a], 1 / ratio[a]) * max(ratio[b], 1 / ratio[b]))
        factor = min((1.5, 2, 3, 4, 5, 10), key=lambda f: abs(f / size - 1))
        if abs(factor / size - 1) > 0.15:
            continue
        if not fixed:
            df = df.copy()
        scale = factor if ratio[a] > 1 else 1 / factor
        df.iloc[a:b, df.columns.get_indexer(["o", "h", "l", "c"])] /= scale
        df.iloc[a:b, df.columns.get_loc("v")] *= scale
        fixed.append((df.index[a], df.index[b - 1]))
        done = b
    return df, fixed


def now_ist():
    return datetime.now(IST).replace(tzinfo=None)


def closed_only(df):
    """Drop today's candle while the market is still open."""
    now = now_ist()
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 30):
        return df[df.index.date < now.date()]
    return df


def daily(symbol):
    return chart(symbol, "full", "1d", ttl=15 * 60)


def history_label(timeframe):
    """How far back the candles of this size go."""
    if timeframe in upstox_feed.PLANS and upstox_feed.LIST.exists():
        return "last 1 year" if timeframe == "1m" else "since 2022"
    return TIMEFRAMES[timeframe]["history"]


def intraday(symbol, timeframe):
    """Finished intraday candles inside market hours (09:15 to 15:30).

    Returns (candles, name of the source, warning or None).
    """
    spec = TIMEFRAMES[timeframe]
    df, source, problem = None, "Yahoo Finance", None
    if upstox_feed.instrument_key(symbol):
        try:
            rows = upstox_feed.history(symbol, timeframe, now_ist().date())
            if rows:
                df, source = tidy(upstox_feed.frame(rows)), "Upstox"
        except upstox_feed.FeedError as exc:
            problem = f"{exc}, so this is Yahoo's shorter history."
    if df is None:
        ttl = 60 if timeframe == "1m" else 5 * 60
        df = to_frame(chart(symbol, spec["range"], spec["interval"], ttl), intraday=True)
    minute = df.index.hour * 60 + df.index.minute - 555
    df = df[(minute >= 0) & (minute < 375)]
    if len(df):
        start = df.index[-1]
        market_close = start.normalize() + pd.Timedelta(hours=15, minutes=30)
        if min(start + pd.Timedelta(minutes=spec["minutes"]), market_close) > now_ist():
            df = df.iloc[:-1]      # this candle is still forming
    return df, source, problem


def weekly(df):
    """Weekly candles from daily ones, each dated by its last trading day."""
    week = df.index.to_period("W-FRI")
    out = df.groupby(week).agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"})
    out.index = pd.DatetimeIndex(df.index.to_series().groupby(week).last())
    if len(out) and now_ist() < week[-1].end_time.normalize() + pd.Timedelta(hours=15, minutes=30):
        out = out.iloc[:-1]        # the week is not over yet
    return out


def dividends(result):
    events = (result.get("events") or {}).get("dividends") or {}
    out = []
    for item in events.values():
        day = pd.Timestamp(item["date"], unit="s", tz="UTC").tz_convert(IST).tz_localize(None).normalize()
        out.append((day, float(item["amount"])))
    return sorted(out)


def search(text):
    payload = _get_json(
        "https://query2.finance.yahoo.com/v1/finance/search",
        {"q": text, "quotesCount": 20, "newsCount": 0},
    )
    found = []
    for item in payload.get("quotes", []):
        symbol = item.get("symbol", "")
        if item.get("quoteType") == "EQUITY" and symbol.endswith((".NS", ".BO")):
            found.append({
                "symbol": symbol,
                "name": item.get("longname") or item.get("shortname") or symbol,
                "sector": item.get("sector") or "",
                "industry": item.get("industry") or "",
            })
    return sorted(found, key=lambda x: not x["symbol"].endswith(".NS"))[:10]


def profile(symbol):
    try:
        for item in search(symbol.split(".")[0]):
            if item["symbol"] == symbol:
                return item
    except DataError:
        pass
    return {"symbol": symbol, "name": symbol, "sector": "", "industry": ""}


def event_rows(filename, symbol):
    """Rows for this stock from an optional CSV file in the events folder."""
    path = EVENTS / filename
    if not path.exists():
        return []
    base = symbol.split(".")[0]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [r for r in csv.DictReader(handle)
                if (r.get("symbol") or "").strip().upper().split(".")[0] == base]
