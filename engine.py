"""Trade simulation and performance numbers.

Rules of the simulation (chosen to be on the cautious side):
  * A signal is decided at the close; the trade happens at the next open.
  * One position at a time, buy side only.
  * If stop and target are both touched in one candle, the stop is assumed first.
  * A gap below the stop exits at the open, not at the stop price.
  * The round-trip cost is taken from every trade.
  * Day trading mode: no new buy from 15:00, everything is sold at 15:15.
"""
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


def simulate(o, h, l, c, sig, start=0, cost=0.003, session=None):
    """`session` = (day number, minutes after 09:15) per candle turns on day trading mode."""
    trades = []
    pos = None
    if session is not None:
        day, minute = session
        allowed = tradable(day, minute)
        day_end = np.zeros(len(c), dtype=bool)
        day_end[:-1] = day[1:] != day[:-1]

    def close_position(t, price, reason, is_open=False):
        booked = pos["booked"]
        out = 0.5 * booked[1] + 0.5 * price if booked else price
        ret = (out + pos["income"]) / pos["entry"] - 1 - cost
        trades.append({
            "entry_i": pos["entry_i"], "entry": pos["entry"], "stop": pos["stop0"],
            "exit_i": t, "exit": out, "reason": reason, "ret": ret,
            "r": ret * pos["entry"] / pos["risk"], "booked": booked, "open": is_open,
        })

    def check_levels(t):
        """Returns True if the position closed inside candle t."""
        if l[t] <= pos["stop"]:
            close_position(t, min(o[t], pos["stop"]), "Stop loss")
            return True
        if sig.partial_r and pos["booked"] is None:
            level = pos["entry"] + sig.partial_r * pos["risk"]
            if h[t] >= level:
                pos["booked"] = (t, max(o[t], level))
                pos["stop"] = max(pos["stop"], pos["entry"])
        if np.isfinite(pos["target"]) and h[t] >= pos["target"]:
            close_position(t, max(o[t], pos["target"]), "Target")
            return True
        if sig.moving_target is not None:
            level = sig.moving_target[t - 1]
            if np.isfinite(level) and level > pos["entry"] and h[t] >= level:
                close_position(t, max(o[t], level), "Target")
                return True
        return False

    for t in range(max(start + 1, 1), len(c)):
        if pos is None:
            s = t - 1
            if not sig.entry[s] or (session is not None and not allowed[s]):
                continue
            price, inside_candle = o[t], False
            if sig.trigger is not None:
                level = sig.trigger[s]
                if not h[t] >= level:
                    continue
                if o[t] < level:
                    price, inside_candle = level, True
            stop = sig.stop[s]
            if sig.max_stop:
                floor = price * (1 - sig.max_stop)
                stop = max(stop, floor) if np.isfinite(stop) else floor
            if not (np.isfinite(stop) and 0 < stop < price):
                continue
            risk = price - stop
            target = sig.target[s] if sig.target is not None else np.nan
            if sig.target_r:
                target = price + sig.target_r * risk
            if np.isfinite(target) and target <= price:
                continue
            pos = {"entry_i": t, "entry": price, "stop": stop, "stop0": stop, "risk": risk,
                   "target": target, "booked": None, "income": 0.0}
            if inside_candle:
                # Order of prices inside the candle is unknown: assume the worst.
                if l[t] <= stop:
                    close_position(t, stop, "Stop loss")
                    pos = None
                    continue
            elif check_levels(t):
                pos = None
                continue
        else:
            if session is not None and minute[t] >= SQUARE_OFF:
                close_position(t, o[t], "Square off")
                pos = None
                continue
            if sig.dividends and t in sig.dividends:
                pos["income"] += sig.dividends[t]
            may_exit = sig.partial_r is None or pos["booked"] is not None
            closed = True
            if sig.exit is not None and may_exit and sig.exit[t - 1]:
                close_position(t, o[t], "Sell signal")
            elif sig.max_hold and t - pos["entry_i"] >= sig.max_hold:
                close_position(t, o[t], "Time exit")
            else:
                closed = check_levels(t)
            if closed:
                pos = None
                continue
        if session is not None and day_end[t]:     # the data has no 15:15 candle that day
            close_position(t, c[t], "Square off")
            pos = None
            continue
        if sig.trail is not None:
            level = sig.trail[t]
            if np.isfinite(level) and pos["stop"] < level < c[t]:
                pos["stop"] = level

    if pos is not None:
        close_position(len(c) - 1, c[-1], "Open at end of period", is_open=True)
    return trades


def equity_curve(c, trades, start, cost):
    """Candle-by-candle value of 1 rupee that follows the strategy with full capital."""
    curve = np.ones(len(c))
    value, done = 1.0, start
    for tr in trades:
        first, last = tr["entry_i"], tr["exit_i"]
        curve[done:first] = value
        for t in range(first, last):
            booked = tr["booked"]
            if booked and t >= booked[0]:
                worth = (0.5 * booked[1] + 0.5 * c[t]) / tr["entry"]
            else:
                worth = c[t] / tr["entry"]
            curve[t] = value * (worth - cost / 2)
        value *= 1 + tr["ret"]
        curve[last] = value
        done = last + 1
    curve[done:] = value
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
        risk_fraction = (t["entry"] - t["stop"]) / t["entry"]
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
        "last_signal": str(signal_dates[-1])[:16].removesuffix(" 00:00") if signal_dates else None,
        "verdict": verdict,
    }
