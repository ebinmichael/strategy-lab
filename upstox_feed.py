"""Longer intraday history from Upstox's historical candle feed (January 2022 onwards).

Needs upstox-data/NSE.json.gz, Upstox's public list that turns NSE symbols into its codes.
The feed is asked without a login. Upstox's documentation shows a login token in its
examples, so this may stop working one day; the app then falls back to Yahoo's shorter history.
"""
import gzip
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
LIST = BASE / "upstox-data" / "NSE.json.gz"
CACHE = BASE / ".cache" / "upstox"
API = "https://api.upstox.com/v3/historical-candle"
HEADERS = {"Accept": "application/json", "User-Agent": "strategy-lab"}
IST = timezone(timedelta(hours=5, minutes=30))
FIRST_DAY = date(2022, 1, 1)
SHARES = {"EQ", "BE", "BZ", "SM", "ST"}
SEARCHABLE = {"EQ", "BE", "BZ"}     # main board; Yahoo has no daily prices for many SME shares
KEEP_DAYS = 7      # past candles are fetched again after a week, so new bonus or split adjustments arrive
GAP = 0.13         # seconds between requests: stays under Upstox's 500 a minute
# timeframe: (unit, interval, months per request, days of history or None for everything)
PLANS = {
    "1m": ("minutes", 1, 1, 365),      # all of it would be 4.6 lakh candles: too slow to test
    "5m": ("minutes", 5, 1, None),
    "15m": ("minutes", 15, 1, None),
    "30m": ("minutes", 30, 3, None),
    "1h": ("hours", 1, 3, None),
}


class FeedError(Exception):
    pass


_shares = None
_list_lock = threading.Lock()
_pace_lock = threading.Lock()
_next_request = 0.0


def shares():
    """NSE symbol -> (Upstox instrument key, company name, series), read once from the stock list."""
    global _shares
    with _list_lock:
        if _shares is None:
            with gzip.open(LIST, "rt", encoding="utf-8") as handle:
                rows = json.load(handle)
            _shares = {r["trading_symbol"]: (r["instrument_key"], r.get("name") or r["trading_symbol"],
                                             r["instrument_type"])
                       for r in rows if r.get("segment") == "NSE_EQ" and r.get("instrument_type") in SHARES}
    return _shares


def instrument_key(symbol):
    """The key for an NSE symbol such as RELIANCE.NS, or None if Upstox cannot be used for it."""
    if not symbol.endswith(".NS") or not LIST.exists():
        return None
    try:
        found = shares().get(symbol[:-3])
    except (OSError, ValueError, KeyError):
        return None
    return found[0] if found else None


def listing():
    """Main board NSE shares as [symbol, company name] for the search box. Empty without the list."""
    if not LIST.exists():
        return []
    try:
        return sorted([symbol, name] for symbol, (_, name, series) in shares().items() if series in SEARCHABLE)
    except (OSError, ValueError, KeyError):
        return []


def _wait_turn():
    global _next_request
    with _pace_lock:
        now = time.monotonic()
        wait = _next_request - now
        _next_request = max(now, _next_request) + GAP
    if wait > 0:
        time.sleep(wait)


def _get(url):
    _wait_turn()
    try:
        response = requests.get(url, headers=HEADERS, timeout=30)
        body = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise FeedError("Upstox could not be reached") from exc
    if response.status_code != 200 or body.get("status") != "success":
        if response.status_code in (401, 403):
            raise FeedError("Upstox asked for a login")
        if response.status_code == 429:
            raise FeedError("Upstox's request limit was reached")
        raise FeedError(f"Upstox answered with error {response.status_code}")
    return body["data"]["candles"]


def blocks(first, last, months):
    """Calendar months or quarters that together cover first..last."""
    year, month = first.year, (first.month - 1) // months * months + 1
    while date(year, month, 1) <= last:
        next_year, next_month = year + (month - 1 + months) // 12, (month - 1 + months) % 12 + 1
        yield date(year, month, 1), date(next_year, next_month, 1) - timedelta(days=1)
        year, month = next_year, next_month


def _block(key, unit, interval, start, end, today, ttl):
    """Candles of one month or quarter, from disk when they are still good."""
    path = CACHE / f"{key.split('|')[-1]}_{unit}{interval}_{start:%Y%m}.json"
    if path.exists():
        written = path.stat().st_mtime
        age = time.time() - written
        complete = datetime.fromtimestamp(written, IST).date() > end     # saved after the block ended
        if age < ttl or (complete and age < KEEP_DAYS * 86400):
            return json.loads(path.read_text(encoding="utf-8"))
    try:
        rows = _get(f"{API}/{quote(key, safe='')}/{unit}/{interval}/{min(end, today)}/{start}")
    except FeedError:
        if path.exists():           # an older copy is better than nothing
            return json.loads(path.read_text(encoding="utf-8"))
        raise
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def history(symbol, timeframe, today):
    """Raw candle rows [time, open, high, low, close, volume, ...] up to now."""
    key = instrument_key(symbol)
    unit, interval, months, days = PLANS[timeframe]
    first = max(FIRST_DAY, today - timedelta(days=days)) if days else FIRST_DAY
    ttl = 60 if timeframe == "1m" else 300
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        parts = pool.map(lambda b: _block(key, unit, interval, *b, today, ttl), blocks(first, today, months))
        rows = [row for part in parts for row in part]
    try:                              # today's candles come from a separate address
        rows += _get(f"{API}/intraday/{quote(key, safe='')}/{unit}/{interval}")
    except FeedError:
        pass
    return [row for row in rows if row[0][:10] >= first.isoformat()]


def frame(rows):
    """Rows as an o, h, l, c, v table indexed by India time."""
    return pd.DataFrame([row[1:6] for row in rows], columns=list("ohlcv"), dtype=float,
                        index=pd.DatetimeIndex([row[0][:19] for row in rows]))
