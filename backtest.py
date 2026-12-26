"""Runs one strategy on one stock and timeframe and packages the result."""
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import data
import engine
from registry import INTRADAY
from strategies import SECTOR_INDICES, Stock, Unavailable, sector_index

DATE = "%Y-%m-%d"
MOMENT = "%Y-%m-%d %H:%M"
USES_NIFTY = {26, 30}
USES_SECTOR = {27}
MOST_TRADES = 500      # trades listed for one strategy
CHART_POINTS = 1500    # points drawn on the return chart


def window(dates, since=None, until=None):
    """First and last candle inside the chosen dates (either end may be left open)."""
    start = 0 if since is None else int(dates.searchsorted(since))
    end = len(dates) - 1 if until is None else int(dates.searchsorted(until + pd.Timedelta(days=1))) - 1
    if end - start < 1:
        raise data.DataError("There is too little data in that date range. Pick a wider one.")
    return start, end


class Session:
    """Everything downloaded for one stock."""

    def __init__(self, symbol):
        self.symbol = data.check_symbol(symbol)
        raw = data.daily(self.symbol)
        # `live` may include today's unfinished candle
        self.live, repaired = data.repair_spikes(data.to_frame(raw))
        self.repaired = [(a.strftime(DATE), b.strftime(DATE)) for a, b in repaired]
        self.df = data.closed_only(self.live)
        if len(self.df) < 60:
            raise data.DataError("This stock has too little price history to test.")
        self.meta = raw.get("meta", {})
        self.profile = data.profile(self.symbol)
        self.dividends = data.dividends(raw)

        def index_close(symbol):
            try:
                return data.closed_only(data.to_frame(data.daily(symbol)))["c"]
            except data.DataError:
                return None

        with ThreadPoolExecutor(6) as pool:
            names = ["^NSEI", *SECTOR_INDICES]
            closes = dict(zip(names, pool.map(index_close, names)))
        sectors = {k: s for k, s in closes.items() if k != "^NSEI" and s is not None}
        self.index_starts = {k: s.index[0] for k, s in closes.items() if s is not None and len(s)}
        daily = Stock(self.df, self.symbol, sector_index(self.profile["sector"], self.profile["industry"]),
                      closes["^NSEI"], sectors, self.dividends)
        self._stocks = {"1d": daily}
        self._sources = {}
        self._lock = threading.Lock()

    def stock(self, timeframe="1d"):
        """Candles of the chosen size, fetched the first time they are asked for."""
        with self._lock:
            if timeframe not in self._stocks:
                if timeframe == "1wk":
                    df = data.weekly(self.df)
                else:
                    df, *self._sources[timeframe] = data.intraday(self.symbol, timeframe)
                if len(df) < 30:
                    label = data.TIMEFRAMES[timeframe]["label"]
                    raise data.DataError(f"Not enough {label} data for this stock.")
                self._stocks[timeframe] = Stock(df, self.symbol, timeframe=timeframe)
            return self._stocks[timeframe]

    def source(self, timeframe="1d"):
        """Where the candles came from."""
        self.stock(timeframe)
        return self._sources.get(timeframe, ["Yahoo Finance", None])[0]

    def data_note(self, timeframe="1d"):
        """Warnings about these candles: a fallback source, or missing volume."""
        stock = self.stock(timeframe)
        notes = [self._sources.get(timeframe, ["", None])[1]]
        if stock.intraday:
            first = np.r_[True, stock.day[1:] != stock.day[:-1]]
            if (stock.v.to_numpy()[first] > 0).mean() <= 0.5:
                label = data.TIMEFRAMES[timeframe]["label"]
                notes.append(f"The data source gives no volume for the first {label} candle of most days, "
                             "so volume and VWAP rules are less reliable on this chart.")
        return " ".join(n for n in notes if n) or None

    def jumps(self, timeframe="1d"):
        """Candles with a move too large to be normal: often an unadjusted demerger or bonus."""
        stock = self.stock(timeframe)
        change = stock.c.pct_change()
        return [d.strftime(DATE) for d in change[change.abs() > 0.35].index]


def index_limit(session, strategy, since):
    """Index based strategies can only start a year after their index data begins.

    Returns (date to start from, note to show or None).
    """
    if strategy["base"] in USES_NIFTY:           # the short twin needs the same index
        symbol = "^NSEI"
    elif strategy["base"] in USES_SECTOR:
        symbol = session.stock().sector
    else:
        return since, None
    first = session.index_starts.get(symbol)
    if first is None:
        return since, None
    usable = first + pd.DateOffset(years=1)
    wanted = session.stock().dates[0] if since is None else since
    if wanted >= usable:
        return since, None
    return usable, f"Tested from {usable.strftime(DATE)}: index data starts late"


def why_not(strategy, timeframe):
    """Why a strategy cannot run on this chart."""
    allowed = strategy["tfs"]
    if strategy["style"] == "day":
        if timeframe not in INTRADAY:
            return "Day trade rule: choose an intraday chart (1 min to 1 hour)."
        return f"Needs a {data.TIMEFRAMES[allowed[-1]]['label']} chart or smaller."
    return "Works on the " + " or ".join(data.TIMEFRAMES[k]["label"].lower() for k in allowed) + " chart only."


def _run(session, strategy, since, until, cost, timeframe, square_off):
    stock = session.stock(timeframe)
    day_mode = stock.intraday and (square_off or strategy["style"] == "day")
    sig = strategy["fn"](stock)
    note = None
    if timeframe == "1d":
        since, note = index_limit(session, strategy, since)
        if note and until is not None and since >= until:
            raise Unavailable("The index data this needs starts after the chosen dates.")
    start, end = window(stock.dates, since, until)
    # Cut the prices at the end date, so nothing after it can affect a trade.
    o, h, l, c = (a[:end + 1] for a in stock.arrays)
    dates = stock.dates[:end + 1]
    clock = (stock.day[:end + 1], stock.minute[:end + 1]) if day_mode else None
    trades = engine.simulate(o, h, l, c, sig, start, cost, session=clock)
    # All dates at once: looking them up one by one is slow with thousands of trades.
    bought = dates[np.array([t["entry_i"] for t in trades], dtype=int)]
    sold = dates[np.array([t["exit_i"] for t in trades], dtype=int)]
    for t, first, last in zip(trades, bought, sold):
        t["entry_date"], t["exit_date"] = first, last
        t["hold"] = t["exit_i"] - t["entry_i"] + 1
    wanted = sig.entry[start:end + 1]
    if day_mode:
        wanted = wanted & engine.tradable(*clock)[start:]
    if stock.intraday:
        trading_days = len(np.unique(stock.day[start:end + 1]))
    else:
        trading_days = (end - start + 1) * (5 if timeframe == "1wk" else 1)
    in_time = not day_mode or stock.minute[-1] + stock.minutes < engine.LAST_ENTRY
    return {
        "trades": trades, "signal_dates": dates[start:][wanted],
        "curve": engine.equity_curve(c, trades, start, cost),
        "dates": dates[start:], "close": c[start:], "hold_curve": c[start:] / c[start],
        "signal_now": bool(sig.entry[-1]) and in_time,     # always about the latest candle
        "trading_days": trading_days, "note": note,
    }


def run(session, strategy, since, until, cost, timeframe="1d", square_off=True):
    base = {"id": strategy["id"], "name": strategy["name"], "group": strategy["group"],
            "style": strategy["style"], "side": strategy["side"], "note": strategy["note"]}
    if timeframe not in strategy["tfs"]:
        return {**base, "status": "unavailable", "reason": why_not(strategy, timeframe)}, None
    try:
        raw = _run(session, strategy, since, until, cost, timeframe, square_off)
    except Unavailable as exc:
        return {**base, "status": "unavailable", "reason": str(exc)}, None
    if raw["note"]:
        base["note"] = f"{base['note']}. {raw['note']}".lstrip(". ")
    summary = engine.summarize(raw["trades"], raw["signal_dates"], raw["dates"][0], raw["dates"][-1],
                               raw["curve"], raw["trading_days"])
    summary["signal_now"] = raw["signal_now"]
    summary["buy_hold"] = float((raw["hold_curve"][-1] - 1) * 100)
    return {**base, "status": "ok", **summary}, raw


def _activity(raw, intraday):
    """How many times the buy condition came: per day on intraday charts, else per month."""
    signals = pd.DatetimeIndex(raw["signal_dates"])
    if intraday:
        labels = raw["dates"].normalize().unique()[-40:]
        keys = signals.normalize()
        names = [d.strftime("%d %b") for d in labels]
    else:
        labels = pd.period_range(raw["dates"][0], raw["dates"][-1], freq="M")[-36:]
        keys = signals.to_period("M")
        names = [str(m) for m in labels]
    counts = keys.value_counts()
    return [{"label": name, "signals": int(counts.get(key, 0))} for key, name in zip(labels, names)]


def detail(session, strategy, since, until, cost, timeframe="1d", square_off=True):
    result, raw = run(session, strategy, since, until, cost, timeframe, square_off)
    result.update(buy=strategy["buy"], stop=strategy["stop"], sell=strategy["sell"])
    if raw is None:
        return result
    intraday = session.stock(timeframe).intraday
    shape = MOMENT if intraday else DATE
    dates, trades = raw["dates"], raw["trades"]
    result["intraday"] = intraday
    result["activity"] = _activity(raw, intraday)

    # The return chart needs only a picture of the whole period.
    keep = np.unique(np.r_[0:len(dates):max(1, len(dates) // CHART_POINTS), len(dates) - 1])
    result["series"] = {
        "dates": list(dates[keep].strftime(shape)),
        "strategy": [round(float(v - 1) * 100, 2) for v in raw["curve"][keep]],
        "hold": [round(float(v - 1) * 100, 2) for v in raw["hold_curve"][keep]],
    }
    # Buy and sell arrows need every candle, so on short candles show 300 up to the latest trade.
    first, last = 0, len(dates)
    if intraday:
        if trades:
            last = min(last, max(300, int(dates.searchsorted(trades[-1]["exit_date"])) + 30))
        first = max(0, last - 300)
    result["price"] = {
        "dates": list(dates[first:last].strftime(shape)),
        "close": [round(float(v), 2) for v in raw["close"][first:last]],
    }
    result["trade_total"] = len(trades)
    result["trade_list"] = [{
        "entry_date": t["entry_date"].strftime(shape), "entry": round(float(t["entry"]), 2),
        "stop": round(float(t["stop"]), 2), "exit_date": t["exit_date"].strftime(shape),
        "exit": round(float(t["exit"]), 2), "reason": t["reason"],
        "ret": round(float(t["ret"]) * 100, 2), "r": round(float(t["r"]), 2),
        "open": t["open"], "half_booked": bool(t.get("booked")),
    } for t in trades[-MOST_TRADES:]]
    return result
