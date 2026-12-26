"""Trade simulation and performance numbers.

Rules of the simulation (chosen to be on the cautious side):
  * A signal is decided at the close; the trade happens at the next open.
  * One position at a time. A strategy either buys first or sells first (short).
  * If stop and target are both touched in one candle, the stop is assumed first.
  * A gap past the stop exits at the open, not at the stop price.
  * The round-trip cost is taken from every trade.
  * Day trading mode: no new trade from 15:00, everything is closed at 15:15.

A short trade is simulated as a purchase on the negated prices (high and low swap places),
so both directions go through exactly the same code.
"""
import math
from dataclasses import dataclass

import numpy as np

MIN_TRADES = 20      # below this a result says very little
LAST_ENTRY = 345     # minutes after 09:15: no new buy from 15:00
SQUARE_OFF = 360     # minutes after 09:15: sell at 15:15


def tradable(day, minute):
    """Signal candles after which a buy is allowed in day trading mode."""
    ok = np.zeros(len(day), dtype=bool)
    ok[:-1] = (day[1:] == day[:-1]) & (minute[1:] < LAST_ENTRY)
    return ok


@dataclass
class Signals:
    entry: np.ndarray                # True where the buy condition is met at the close
    stop: np.ndarray                 # stop price decided at that close
    target: np.ndarray = None        # fixed target price
    exit: np.ndarray = None          # True where the sell condition is met at the close
    target_r: float = None           # target as a multiple of risk
    partial_r: float = None          # sell half here; `exit` then applies to the rest
    trail: np.ndarray = None         # trailing stop level
    trigger: np.ndarray = None       # buy only if the next candle reaches this price
    max_hold: int = None             # exit after this many candles
    max_stop: float = None           # widest stop allowed, as a fraction of price
    dividends: dict = None           # bar index -> dividend per share
    moving_target: np.ndarray = None  # target that moves: the value of the previous candle applies
    side: int = 1                    # 1 = buy first, -1 = sell first (short)


def simulate(o, h, l, c, sig, start=0, cost=0.003, session=None):
    """`session` = (day number, minutes after 09:15) per candle turns on day trading mode."""
    trades = []
    pos = None
    side = sig.side
    size = len(c)

    def signed(a):
        """A price column as the loop sees it (negated for a short).

        A memoryview gives plain numbers one at a time without first copying the whole
        column into a list, which matters with 90,000 candles and 1,500 strategies.
        """
        if a is None:
            return None
        a = np.ascontiguousarray(a, dtype=float)
        return memoryview(a if side > 0 else -a)

    opens, highs, lows, closes = signed(o), signed(h if side > 0 else l), signed(l if side > 0 else h), signed(c)
    stops, targets, trail = signed(sig.stop), signed(sig.target), signed(sig.trail)
    triggers, moving = signed(sig.trigger), signed(sig.moving_target)
    signals = sig.entry[:size]
    if session is not None:
        day, minute = session
        signals = signals & tradable(day, minute)
        day_end = np.zeros(size, dtype=bool)
        day_end[:-1] = day[1:] != day[:-1]
        day_end, minute = day_end.tolist(), minute.tolist()
    entries = np.flatnonzero(signals)

    def close_position(t, price, reason, is_open=False):
        booked = pos["booked"]
        out = 0.5 * booked[1] + 0.5 * price if booked else price
        entry = pos["entry"]
        ret = (out - entry + side * pos["income"]) / abs(entry) - cost
        ret = max(ret, -1.0)      # a short can lose more than the money put in; stop at all of it
        trades.append({
            "side": side, "entry_i": pos["entry_i"], "entry": abs(entry), "stop": abs(pos["stop0"]),
            "exit_i": t, "exit": abs(out), "reason": reason, "ret": ret,
            "r": ret * abs(entry) / pos["risk"], "booked": booked and (booked[0], abs(booked[1])),
            "open": is_open,
        })

    def check_levels(t):
        """Returns True if the position closed inside candle t."""
        if lows[t] <= pos["stop"]:
            close_position(t, min(opens[t], pos["stop"]), "Stop loss")
            return True
        if sig.partial_r and pos["booked"] is None:
            level = pos["entry"] + sig.partial_r * pos["risk"]
            if highs[t] >= level:
                pos["booked"] = (t, max(opens[t], level))
                pos["stop"] = max(pos["stop"], pos["entry"])
        if highs[t] >= pos["target"]:          # never true when there is no target (NaN)
            close_position(t, max(opens[t], pos["target"]), "Target")
            return True
        if moving is not None:
            level = moving[t - 1]
            if level > pos["entry"] and highs[t] >= level:
                close_position(t, max(opens[t], level), "Target")
                return True
        return False

    t = max(start + 1, 1)
    while t < size:
        if pos is None:
            # Jump straight to the next candle that can have a buy.
            k = entries.searchsorted(t - 1)
            if k == len(entries) or entries[k] + 1 >= size:
                break
            s = int(entries[k])
            t = s + 1
            price, inside_candle = opens[t], False
            if triggers is not None:
                level = triggers[s]
                if not highs[t] >= level:
                    t += 1
                    continue
                if opens[t] < level:
                    price, inside_candle = level, True
            stop = stops[s]
            if sig.max_stop:
                floor = price - abs(price) * sig.max_stop
                stop = max(stop, floor) if math.isfinite(stop) else floor
            if not (math.isfinite(stop) and stop < price and (side < 0 or stop > 0)):
                t += 1
                continue
            risk = price - stop
            target = targets[s] if targets is not None else math.nan
            if sig.target_r:
                target = price + sig.target_r * risk
            if target <= price:
                t += 1
                continue
            pos = {"entry_i": t, "entry": price, "stop": stop, "stop0": stop, "risk": risk,
                   "target": target, "booked": None, "income": 0.0}
            if inside_candle:
                # Order of prices inside the candle is unknown: assume the worst.
                if lows[t] <= stop:
                    close_position(t, stop, "Stop loss")
                    pos = None
                    t += 1
                    continue
            elif check_levels(t):
                pos = None
                t += 1
                continue
        else:
            if session is not None and minute[t] >= SQUARE_OFF:
                close_position(t, opens[t], "Square off")
                pos = None
                t += 1
                continue
            if sig.dividends and t in sig.dividends:
                pos["income"] += sig.dividends[t]
            may_exit = sig.partial_r is None or pos["booked"] is not None
            closed = True
            if sig.exit is not None and may_exit and sig.exit[t - 1]:
                close_position(t, opens[t], "Sell signal" if side > 0 else "Cover signal")
            elif sig.max_hold and t - pos["entry_i"] >= sig.max_hold:
                close_position(t, opens[t], "Time exit")
            else:
                closed = check_levels(t)
            if closed:
                pos = None
                t += 1
                continue
        if session is not None and day_end[t]:     # the data has no 15:15 candle that day
            close_position(t, closes[t], "Square off")
            pos = None
        elif trail is not None and pos["stop"] < trail[t] < closes[t]:
            pos["stop"] = trail[t]
        t += 1

    if pos is not None:
        close_position(size - 1, closes[-1], "Open at end of period", is_open=True)
    return trades


def equity_curve(c, trades, start, cost):
    """Candle-by-candle value of 1 rupee that follows the strategy with full capital."""
    if not trades:
        return np.ones(len(c) - start)
    first = np.array([t["entry_i"] for t in trades])
    last = np.array([t["exit_i"] for t in trades])
    entry = np.array([t["entry"] for t in trades], dtype=float)
    value = np.r_[1.0, np.cumprod([1 + t["ret"] for t in trades])]    # after 0, 1, 2... trades
    curve = value[np.searchsorted(last, np.arange(len(c)), side="right")]

    # Candles while a trade is open follow the price. All trades are filled in one go.
    held = last - first
    trade = np.repeat(np.arange(len(trades)), held)
    at = np.arange(held.sum()) + np.repeat(first - np.r_[0, np.cumsum(held)[:-1]], held)
    worth = c[at] / entry[trade]
    booked = [t["booked"] or (len(c), 0.0) for t in trades]         # half sold on the way
    sold = at >= np.array([b[0] for b in booked])[trade]
    price = np.array([b[1] for b in booked], dtype=float)[trade]
    worth[sold] = 0.5 * price[sold] / entry[trade][sold] + 0.5 * worth[sold]
    if trades[0].get("side", 1) < 0:
        worth = 2 - worth
    curve[at] = value[trade] * np.maximum(worth - cost / 2, 0)
    return curve[start:]


def _basic(trades):
    rets = np.array([t["ret"] for t in trades])
    if not len(rets):
        return {"trades": 0, "win_rate": None, "avg_ret": None}
    return {"trades": len(rets), "win_rate": float((rets > 0).mean() * 100), "avg_ret": float(rets.mean() * 100)}


def summarize(trades, signal_dates, first_date, last_date, curve, trading_days):
    """Numbers shown on the dashboard. Trades need entry_date, ret, r, hold, entry, stop, open."""
    closed = [t for t in trades if not t["open"]]
    rets = np.array([t["ret"] for t in closed])
    wins, losses = rets[rets > 0], rets[rets <= 0]
    n = len(rets)
    days = max(trading_days, 1)

    peak = np.maximum.accumulate(curve) if len(curve) else np.array([1.0])
    drawdown = float(((curve - peak) / peak).min() * 100) if len(curve) else 0.0

    sized = 1.0  # risking 1% of capital per trade, never borrowing
    for t in trades:
        risk_fraction = abs(t["entry"] - t["stop"]) / t["entry"]
        sized *= 1 + min(1.0, 0.01 / risk_fraction) * t["ret"]

    cut = first_date + (last_date - first_date) * 0.7
    earlier = _basic([t for t in closed if t["entry_date"] < cut])
    later = _basic([t for t in closed if t["entry_date"] >= cut])

    gains, pains = float(wins.sum()), float(-losses.sum())
    profit_factor = gains / pains if pains > 0 else None
    avg_ret = float(rets.mean() * 100) if n else None

    if not n:
        verdict = "No trades"
    elif n < MIN_TRADES:
        verdict = "Too few trades"
    elif (avg_ret > 0 and (profit_factor is None or profit_factor >= 1.3)
          and later["trades"] >= 5 and later["avg_ret"] > 0):
        verdict = "Held up"
    elif avg_ret > 0:
        verdict = "Slightly positive"
    else:
        verdict = "Lost money"

    return {
        "signals": len(signal_dates),
        "signals_per_month": len(signal_dates) / days * 21,     # about 21 trading days a month
        "signals_per_day": len(signal_dates) / days,
        "trades": n,
        "trades_per_month": n / days * 21,
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate": float(len(wins) / n * 100) if n else None,
        "loss_rate": float(len(losses) / n * 100) if n else None,
        "avg_win": float(wins.mean() * 100) if len(wins) else None,
        "avg_loss": float(losses.mean() * 100) if len(losses) else None,
        "avg_ret": avg_ret,
        "avg_r": float(np.mean([t["r"] for t in closed])) if n else None,
        "profit_factor": profit_factor,
        "total_return": float((curve[-1] - 1) * 100) if len(curve) else 0.0,
        "sized_return": float((sized - 1) * 100),
        "max_drawdown": drawdown,
        "avg_hold": float(np.mean([t["hold"] for t in closed])) if n else None,
        "earlier": earlier,
        "later": later,
        "open_trade": any(t["open"] for t in trades),
        "last_signal": str(signal_dates[-1])[:16].removesuffix(" 00:00") if len(signal_dates) else None,
        "verdict": verdict,
    }
