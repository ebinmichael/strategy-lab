"""The swing and positional rules from the original list.

Each daily rule receives a Stock object and returns Signals. A rule may only look
at bars up to t when it decides bar t; test_lab.py checks this.
"""
from functools import cached_property

import numpy as np
import pandas as pd

import data
import indicators as ind
from engine import Signals
from session import SessionHelpers

SECTOR_INDICES = {
    "^CNXIT": "IT", "^NSEBANK": "Bank", "^CNXPHARMA": "Pharma", "^CNXAUTO": "Auto",
    "^CNXFMCG": "FMCG", "^CNXMETAL": "Metal", "^CNXENERGY": "Energy",
    "^CNXREALTY": "Realty", "^CNXINFRA": "Infrastructure",
}


def sector_index(sector, industry):
    industry = (industry or "").lower()
    if sector == "Consumer Cyclical":
        return "^CNXAUTO" if "auto" in industry else None
    if sector == "Basic Materials":
        metals = ("steel", "metal", "alumin", "copper", "mining")
        return "^CNXMETAL" if any(word in industry for word in metals) else None
    return {
        "Technology": "^CNXIT", "Financial Services": "^NSEBANK", "Healthcare": "^CNXPHARMA",
        "Consumer Defensive": "^CNXFMCG", "Energy": "^CNXENERGY", "Utilities": "^CNXENERGY",
        "Real Estate": "^CNXREALTY", "Industrials": "^CNXINFRA",
    }.get(sector)


class Unavailable(Exception):
    """The strategy cannot be tested for this stock; the message says why."""


class Stock(SessionHelpers):
    def __init__(self, df, symbol="TEST.NS", sector=None, nifty=None, sectors=None, dividends=(),
                 timeframe="1d"):
        self.df = df
        self.symbol = symbol
        self.sector = sector            # sector index symbol or None
        self.timeframe = timeframe
        self.minutes = data.TIMEFRAMES[timeframe]["minutes"]
        self.intraday = self.minutes is not None
        self.year = 52 if timeframe == "1wk" else 250
        # Percentage sizes meant for daily candles shrink for smaller candles.
        self.scale = (self.minutes / 375) ** 0.5 if self.intraday else 1.0
        self.dates = df.index
        self.n = len(df)
        self.o, self.h, self.l, self.c, self.v = (df[k] for k in "ohlcv")
        self.nifty = None if nifty is None else nifty.reindex(df.index, method="ffill")
        self.sectors = {k: s.reindex(df.index, method="ffill") for k, s in (sectors or {}).items()}
        self.dividends = list(dividends)
        self._cache = {}

    def _memo(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def forget(self):
        """Drop the stored indicators (they are rebuilt when needed)."""
        self._cache.clear()

    def pct(self, fraction):
        return fraction * self.scale

    # Short strategies run on a mirrored copy of the chart, whose prices are negative
    # (see mirror.py). Percentages of a price must go through these two, so they turn round too.
    sign = 1

    def times(self, level, factor):
        """level * factor: `factor` 0.95 means 5% under it (5% over it when mirrored)."""
        return level * (factor if self.sign > 0 else 2 - factor)

    def gain(self, ratio):
        """ratio - 1 for a ratio of two prices (the fall instead of the rise when mirrored)."""
        return self.sign * (ratio - 1)

    def sma(self, n):
        return self._memo(("sma", n), lambda: self.c.rolling(n).mean())

    def ema(self, n):
        return self._memo(("ema", n), lambda: self.c.ewm(span=n, adjust=False, min_periods=n).mean())

    def hh(self, n):
        """Highest high of the n bars before today."""
        return self._memo(("hh", n), lambda: self.h.rolling(n).max().shift(1))

    def ll(self, n):
        return self._memo(("ll", n), lambda: self.l.rolling(n).min().shift(1))

    def avg_volume(self, n):
        if not self.intraday:
            return self._memo(("vol", n), lambda: self.v.rolling(n).mean().shift(1))
        # Intraday data often has no volume for the first candle: leave those out of the average.
        known = self.v.where(self.v > 0)
        return self._memo(("vol", n), lambda: known.rolling(n, min_periods=n // 2 + 1).mean().shift(1))

    def pivots(self, highs, k=5):
        values = (self.h if highs else self.l).to_numpy()
        return self._memo(("pivot", highs, k), lambda: ind.pivots(values, k, highs))

    def walk(self, k=5):
        """Yield (t, swing highs known at t, swing lows known at t)."""
        highs, lows = self.pivots(True, k), self.pivots(False, k)
        seen_h, seen_l, i, j = [], [], 0, 0
        for t in range(self.n):
            while i < len(highs) and highs[i][0] <= t:
                seen_h.append(highs[i])
                i += 1
            while j < len(lows) and lows[j][0] <= t:
                seen_l.append(lows[j])
                j += 1
            yield t, seen_h, seen_l

    @cached_property
    def atr(self):
        return ind.atr(self.h, self.l, self.c)

    @cached_property
    def arrays(self):
        return tuple(s.to_numpy() for s in (self.o, self.h, self.l, self.c))

    def blank(self):
        return np.full(self.n, np.nan)

    def false(self):
        return np.zeros(self.n, dtype=bool)


# ---------------------------------------------------------------- helpers

def flags(value):
    if value is None:
        return None
    return np.asarray(value.fillna(False) if isinstance(value, pd.Series) else value, dtype=bool)


def prices(x, value):
    if value is None:
        return None
    if np.isscalar(value):
        return np.full(x.n, float(value))
    return np.asarray(value, dtype=float)


def make(x, entry, stop, target=None, exit=None, trail=None, trigger=None, moving_target=None, **kw):
    return Signals(flags(entry), prices(x, stop), target=prices(x, target), exit=flags(exit),
                   trail=prices(x, trail), trigger=prices(x, trigger),
                   moving_target=prices(x, moving_target), **kw)


def fresh(cond):
    """True only on the first bar of a run where the condition holds."""
    cond = cond.fillna(False).astype(bool)
    return cond & ~cond.shift(1, fill_value=False).astype(bool)


def cross_up(a, b):
    return (a > b) & (a.shift(1) <= (b.shift(1) if isinstance(b, pd.Series) else b))


def cross_down(a, b):
    return (a < b) & (a.shift(1) >= (b.shift(1) if isinstance(b, pd.Series) else b))


def swing_target(previous_high, close, stop):
    """Previous high if it is at least 1R away, otherwise 2R."""
    risk = close - stop
    return previous_high if previous_high - close >= risk else close + 2 * risk


def month_start(x):
    month = pd.Series(x.dates.year * 12 + x.dates.month, index=x.dates)
    return month != month.shift(1)


# ---------------------------------------------------------------- breakouts

def vcp(x):
    def window(first, last):  # bars t-first .. t-last
        high = x.h.shift(last).rolling(first - last + 1).max()
        low = x.l.shift(last).rolling(first - last + 1).min()
        return high, low, (high - low) / high.abs()

    _, _, range1 = window(45, 26)
    _, _, range2 = window(25, 11)
    high3, low3, range3 = window(10, 1)
    year_high = x.h.rolling(x.year).max()
    cond = ((x.c > x.sma(50)) & (x.c > x.sma(200)) & (x.c >= x.times(year_high, 1 - x.pct(0.25)))
            & (range1 > range2) & (range2 > range3) & (range3 <= x.pct(0.08))
            & (x.c > high3) & (x.v >= 1.5 * x.avg_volume(50)))
    return make(x, fresh(cond), low3, exit=x.c < x.ema(20), partial_r=2, max_stop=x.pct(0.08))


def year_breakout(x):
    cond = x.c > x.hh(x.year)
    return make(x, fresh(cond), x.c - 2 * x.atr, exit=x.c < x.sma(50), max_stop=x.pct(0.08))


def donchian(x):
    return make(x, fresh(x.c > x.hh(55)), x.c - 2 * x.atr, exit=x.c < x.ll(20))


def breakout20(x):
    return make(x, fresh(x.c > x.hh(20)), x.c - 2 * x.atr, exit=x.c < x.ll(10))


def bull_flag(x):
    o, h, l, c = x.arrays
    entry, stop, target = x.false(), x.blank(), x.blank()
    for t in range(40, x.n):
        p = t - 15 + int(h[t - 15:t - 4].argmax())
        if h[p] < h[p + 1:t].max():
            continue
        pole_low = l[max(p - 15, 0):p + 1].min()
        if x.gain(h[p] / pole_low) < x.pct(0.15):
            continue
        flag_low = l[p + 1:t].min()
        if flag_low < h[p] - 0.5 * (h[p] - pole_low) or c[t - 1] >= c[p]:
            continue
        if c[t] > h[p + 1:t].max():
            entry[t], stop[t], target[t] = True, flag_low, c[t] + h[p] - pole_low
    return make(x, fresh(pd.Series(entry)).to_numpy(), stop, target=target)


def cup_handle(x):
    o, h, l, c = x.arrays
    entry, stop, target = x.false(), x.blank(), x.blank()
    for t in range(60, x.n):
        for r in range(t - 6, max(t - 22, 40), -1):          # right rim
            if h[r] < h[r - 5:t].max():
                continue
            left_from = max(r - 150, 0)
            left_to = r - 34
            if left_to <= left_from:
                continue
            left = left_from + int(h[left_from:left_to].argmax())
            rim = h[left]
            if not x.times(rim, 1 - x.pct(0.05)) <= h[r] <= x.times(rim, 1 + x.pct(0.05)):
                continue
            if h[left + 1:r].max() > x.times(rim, 1 + x.pct(0.02)):
                continue
            bottom = left + int(l[left:r].argmin())
            depth = (rim - l[bottom]) / abs(rim)
            position = (bottom - left) / (r - left)
            if not (x.pct(0.12) <= depth <= x.pct(0.35) and 0.25 <= position <= 0.75):
                continue
            handle_high, handle_low = h[r + 1:t].max(), l[r + 1:t].min()
            if handle_low < (rim + l[bottom]) / 2 or (h[r] - handle_low) / abs(h[r]) > x.pct(0.12):
                continue
            if c[t] > handle_high and c[t - 1] <= handle_high:
                entry[t], stop[t], target[t] = True, handle_low, c[t] + rim - l[bottom]
                break
    return make(x, entry, stop, target=target)


def darvas(x):
    o, h, l, c = x.arrays
    year_high = x.h.rolling(x.year, min_periods=min(60, x.year)).max().to_numpy()
    entry, stop, trail = x.false(), x.blank(), x.blank()
    state, top, top_i, bottom, bottom_i, box_low = "top", h[0], 0, np.nan, 0, np.nan
    for t in range(1, x.n):
        if state == "top":
            if h[t] > top:
                top, top_i = h[t], t
            elif t - top_i >= 3:
                state = "bottom"
                bottom_i = top_i + 1 + int(l[top_i + 1:t + 1].argmin())
                bottom = l[bottom_i]
        elif state == "bottom":
            if h[t] > top:
                state, top, top_i = "top", h[t], t
            elif l[t] < bottom:
                bottom, bottom_i = l[t], t
            elif t - bottom_i >= 3:
                state, box_low = "box", bottom
        elif c[t] > top or c[t] < bottom:
            if c[t] > top and c[t] >= x.times(year_high[t], 1 - x.pct(0.10)):
                entry[t], stop[t] = True, bottom
            state, top, top_i = "top", h[t], t
        trail[t] = box_low
    return make(x, entry, stop, trail=trail, max_stop=x.pct(0.12))


def inside_bar(x):
    cond = (x.h < x.h.shift(1)) & (x.l > x.l.shift(1)) & (x.c > x.sma(50)) & (x.sma(50) > x.sma(200))
    return make(x, cond, x.l.shift(1), trigger=x.h.shift(1), target_r=2)


# ---------------------------------------------------------------- trend

def ma_cross(x):
    fast, slow = x.sma(20), x.sma(50)
    return make(x, cross_up(fast, slow), x.l.rolling(10).min(), exit=cross_down(fast, slow))


def golden_cross(x):
    fast, slow = x.sma(50), x.sma(200)
    return make(x, cross_up(fast, slow), x.times(x.c, 1 - x.pct(0.10)), exit=cross_down(fast, slow))


def supertrend(x):
    line, up = ind.supertrend(x.h, x.l, x.c)
    started = line.shift(1).notna()
    return make(x, up & ~up.shift(1, fill_value=False) & started, line,
                exit=~up & up.shift(1, fill_value=False), trail=line.where(up))


def adx_trend(x):
    strength, plus, minus = ind.adx(x.h, x.l, x.c)
    cond = (strength > 25) & (plus > minus)
    return make(x, fresh(cond), x.c - 2 * x.atr, exit=(plus < minus) | (strength < 20))


def ichimoku(x):
    def mid(n):
        return (x.h.rolling(n).max() + x.l.rolling(n).min()) / 2

    tenkan, kijun = mid(9), mid(26)
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = mid(52).shift(26)
    top = pd.concat([span_a, span_b], axis=1).max(axis=1, skipna=False)
    bottom = pd.concat([span_a, span_b], axis=1).min(axis=1, skipna=False)
    stop = kijun.where(kijun < x.c, bottom)
    return make(x, fresh((x.c > top) & (tenkan > kijun)), stop, exit=x.c < kijun)


def parabolic_sar(x):
    dot, up = ind.psar(x.h, x.l)
    before = up.shift(1, fill_value=False)
    warm = pd.Series(np.arange(x.n) >= 20, index=x.dates)
    return make(x, up & ~before & warm, dot, exit=~up & before, trail=dot.where(up))


def turtle(x):
    o, h, l, c = x.arrays
    hh20, hh55, ll10, atr = x.hh(20).to_numpy(), x.hh(55).to_numpy(), x.ll(10).to_numpy(), x.atr.to_numpy()
    entry = x.false()
    inside, last_won, price, n_value = False, False, 0.0, 0.0
    for t in range(1, x.n):
        if inside and (c[t] < ll10[t] or c[t] < price - 2 * n_value):
            inside, last_won = False, c[t] > price
        if not inside and c[t] > hh20[t] and np.isfinite(atr[t]):
            entry[t] = not last_won          # skip the signal after a winning one
            inside, price, n_value = True, c[t], atr[t]
        if c[t] > hh55[t] and not c[t - 1] > hh55[t - 1]:
            entry[t] = True                  # 55-day breakout is never skipped
    return make(x, entry, x.c - 2 * x.atr, exit=x.c < x.ll(10))


# ---------------------------------------------------------------- pullbacks

def ema_pullback(x):
    ema = x.ema(20)
    touched = (x.l <= ema) | (x.l.shift(1) <= ema.shift(1))
    cond = ((x.c > x.sma(200)) & (ema > x.sma(50)) & touched & (x.c > x.h.shift(1)) & (x.c > ema))
    stop = x.l.rolling(5).min()
    target = np.maximum(x.hh(20), x.c + 1.5 * (x.c - stop))
    return make(x, cond, stop, target=target)


def fibonacci(x):
    o, h, l, c = x.arrays
    trend = x.sma(200).to_numpy()
    entry, stop, target = x.false(), x.blank(), x.blank()
    for t in range(100, x.n):
        if not c[t] > trend[t]:
            continue
        top_i = t - 40 + int(h[t - 40:t - 2].argmax())
        top = h[top_i]
        low = l[top_i - 60:top_i].min() if top_i >= 60 else np.nan
        if not x.gain(top / low) >= x.pct(0.15):
            continue
        rise = top - low
        dip = l[t - 2:t + 1].min()
        if not top - 0.618 * rise <= dip <= top - 0.382 * rise:
            continue
        if l[top_i + 1:t + 1].min() < top - 0.618 * rise:
            continue
        if c[t] > o[t] and c[t] > h[t - 1]:
            entry[t], stop[t], target[t] = True, x.times(top - 0.618 * rise, 1 - x.pct(0.01)), top
    return make(x, entry, stop, target=target)


def three_down(x):
    c = x.c
    cond = (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3)) & (c > x.sma(200))
    return make(x, cond, c - 2 * x.atr, exit=c > x.sma(5), max_hold=7)


def rsi2(x):
    value = ind.rsi(x.c, 2)
    cond = (value < 10) & (x.c > x.sma(200))
    return make(x, cond, x.times(x.c, 1 - x.pct(0.08)), exit=(x.c > x.sma(5)) | (value > 70))


def support_bounce(x):
    o, h, l, c = x.arrays
    entry, stop, target = x.false(), x.blank(), x.blank()
    for t, highs, lows in x.walk():
        if t < 1 or not (c[t] > o[t] and c[t] > c[t - 1]):
            continue
        recent = [p for _, i, p in lows[-30:] if i >= t - 120]        # swings are 6+ candles apart
        for base in reversed(recent):
            cluster = [p for p in recent if abs(p / base - 1) <= x.pct(0.02)]
            if len(cluster) < 2:
                continue
            level = sum(cluster) / len(cluster)
            if x.times(level, 1 - x.pct(0.02)) <= l[t] <= x.times(level, 1 + x.pct(0.01)) and c[t] > level:
                floor = x.times(level, 1 - x.pct(0.015))
                above = [p for _, i, p in highs[-30:] if i >= t - 120 and p > c[t]]
                goal = c[t] + 2 * (c[t] - floor)
                entry[t], stop[t], target[t] = True, floor, max(min(above, default=goal), goal)
                break
    return make(x, entry, stop, target=target)


# ---------------------------------------------------------------- mean reversion

def rsi_bounce(x):
    value = ind.rsi(x.c, 14)
    return make(x, cross_up(value, 30), x.l.rolling(10).min(), exit=(value > 55) | (x.c > x.sma(20)))


def bollinger(x):
    mid = x.sma(20)
    lower = mid - 2 * x.c.rolling(20).std(ddof=0)
    cond = (x.c.shift(1) < lower.shift(1)) & (x.c > lower)
    return make(x, cond, x.times(x.l.rolling(2).min(), 0.999), exit=x.c >= mid)


# ---------------------------------------------------------------- momentum

def relative_strength(x):
    if x.nifty is None:
        raise Unavailable("NIFTY 50 data could not be loaded.")
    own = x.gain(x.c / x.c.shift(126))
    market = x.gain(x.nifty / x.nifty.shift(126))
    good = (own > market) & (own > 0)
    ready = own.notna() & market.notna()
    first = month_start(x)
    return make(x, first & good & ready, x.times(x.c, 0.85), exit=first & ~good & ready)


def sector_rotation(x):
    if not x.sector or x.sector not in x.sectors:
        raise Unavailable("No matching NIFTY sector index for this stock.")
    table = pd.DataFrame({k: x.gain(s / s.shift(63)) for k, s in x.sectors.items()})
    rank = table.rank(axis=1, ascending=False)[x.sector]
    index = x.sectors[x.sector]
    above = index > index.rolling(200).mean()
    # A "top 3" place only means something once enough sector indices have data.
    ready = rank.notna() & index.rolling(200).mean().notna() & (table.notna().sum(axis=1) >= 6)
    first = month_start(x)
    return make(x, first & (rank <= 3) & above & ready, x.times(x.c, 0.90),
                exit=first & ((rank > 4) | ~above) & ready)


def high_volume_breakout(x):
    cond = (x.c > x.hh(20)) & (x.v >= 2 * x.avg_volume(20))
    return make(x, fresh(cond), x.l, exit=x.c < x.ema(20), partial_r=2, max_stop=x.pct(0.08))


def canslim(x):
    if x.nifty is None:
        raise Unavailable("NIFTY 50 data could not be loaded.")
    own = x.gain(x.c / x.c.shift(126))
    market = x.gain(x.nifty / x.nifty.shift(126))
    uptrend = (x.nifty > x.nifty.rolling(50).mean()) & (x.nifty > x.nifty.rolling(200).mean())
    cond = (x.c > x.hh(50)) & (own > market) & uptrend & (x.v >= 1.4 * x.avg_volume(50))
    return make(x, fresh(cond), x.times(x.c, 0.92), target=x.times(x.c, 1.22), exit=x.c < x.sma(50))


# ---------------------------------------------------------------- price action

def _zone_retests(x, find_zone, expiry):
    """Shared by zone strategies: wait for price to come back to a zone and turn up."""
    o, h, l, c = x.arrays
    entry, stop, target = x.false(), x.blank(), x.blank()
    zones, seen = [], set()
    for t in range(3, x.n):
        for zone in list(zones):
            if c[t] < zone["low"] or t - zone["born"] > expiry:
                zones.remove(zone)
            elif l[t] <= zone["high"]:
                turned = c[t] > o[t] and c[t] > zone["low"]
                if turned:
                    floor = zone["floor"]
                    entry[t], stop[t] = True, floor
                    target[t] = swing_target(h[zone["base"]:t].max(), c[t], floor)
                if turned or zone["first_touch_only"]:
                    zones.remove(zone)
        zone = find_zone(t)
        if zone and zone["base"] not in seen:
            seen.add(zone["base"])
            zones.append({**zone, "born": t})
    return make(x, entry, stop, target=target)


def demand_zone(x):
    o, h, l, c = x.arrays
    atr = x.atr.to_numpy()

    def find(t):
        i = t - 3
        if h[i] - l[i] < 0.8 * atr[i] and c[t] - h[i] >= 2 * atr[i]:
            return {"low": l[i], "high": h[i], "floor": x.times(l[i], 1 - x.pct(0.005)), "base": i, "first_touch_only": True}

    return _zone_retests(x, find, expiry=120)


def engulfing(x):
    o, c = x.o, x.c
    cond = ((c.shift(1) < o.shift(1)) & (c > o) & (o <= c.shift(1)) & (c >= o.shift(1))
            & (c.shift(1) < c.shift(6)) & (x.l <= x.times(x.l.rolling(20).min(), 1 + x.pct(0.03))))
    return make(x, cond, x.l.rolling(2).min(), trigger=x.h, target_r=2)


def hammer(x):
    body = (x.c - x.o).abs()
    top = pd.concat([x.o, x.c], axis=1).max(axis=1)
    bottom = pd.concat([x.o, x.c], axis=1).min(axis=1)
    cond = ((bottom - x.l >= 2 * body) & (x.h - top <= body) & (x.h - x.l >= 0.5 * x.atr)
            & (x.c < x.c.shift(5)) & (x.l <= x.times(x.l.rolling(20).min(), 1 + x.pct(0.03))))
    return make(x, cond, x.times(x.l, 0.999), trigger=x.h, target_r=2)


def double_bottom(x):
    o, h, l, c = x.arrays
    entry, sell, stop, target = x.false(), x.false(), x.blank(), x.blank()
    for t, highs, lows in x.walk():
        if t < 1:
            continue
        if lows:
            _, b, second = lows[-1]
            for _, a, first in reversed(lows[-6:-1]):
                if not (10 <= b - a <= 60 and abs(second / first - 1) <= x.pct(0.02) and t - b <= 40):
                    continue
                base = min(first, second)
                peak = h[a:b + 1].max()
                if peak >= x.times(base, 1 + x.pct(0.05)) and l[a:b + 1].min() >= x.times(base, 1 - x.pct(0.01)) and c[t] > peak >= c[t - 1]:
                    entry[t], stop[t], target[t] = True, second, c[t] + peak - base
                    break
        if highs:
            _, b, second = highs[-1]
            for _, a, first in reversed(highs[-6:-1]):
                if not (10 <= b - a <= 60 and abs(second / first - 1) <= x.pct(0.02) and t - b <= 40):
                    continue
                trough = l[a:b + 1].min()
                if trough <= x.times(max(first, second), 1 - x.pct(0.05)) and c[t] < trough <= c[t - 1]:
                    sell[t] = True
                    break
    return make(x, entry, stop, target=target, exit=sell)


def head_shoulders(x):
    o, h, l, c = x.arrays
    entry, sell, stop, target = x.false(), x.false(), x.blank(), x.blank()
    for t, highs, lows in x.walk():
        if t < 1:
            continue
        if len(lows) >= 3:
            (_, a, left), (_, m, head), (_, b, right) = lows[-3:]
            if (head < x.times(min(left, right), 1 - x.pct(0.03)) and abs(right / left - 1) <= x.pct(0.05)
                    and b - a <= 120 and t - b <= 30):
                neck = h[a:b + 1].max()
                if c[t] > neck >= c[t - 1]:
                    entry[t], stop[t], target[t] = True, right, c[t] + neck - head
        if len(highs) >= 3:
            (_, a, left), (_, m, head), (_, b, right) = highs[-3:]
            if (head > x.times(max(left, right), 1 + x.pct(0.03)) and abs(right / left - 1) <= x.pct(0.05)
                    and b - a <= 120 and t - b <= 30):
                neck = l[a:b + 1].min()
                if c[t] < neck <= c[t - 1]:
                    sell[t] = True
    return make(x, entry, stop, target=target, exit=sell)


# ---------------------------------------------------------------- smart money

def order_block(x):
    o, h, l, c = x.arrays
    atr = x.atr.to_numpy()

    def find(t):
        for i in range(t - 1, t - 4, -1):
            if c[i] < o[i]:                              # last down candle
                if c[t] - h[i] >= 2 * atr[i]:
                    return {"low": l[i], "high": h[i], "floor": x.times(l[i], 1 - x.pct(0.005)), "base": i,
                            "first_touch_only": False}
                return None

    return _zone_retests(x, find, expiry=60)


def fair_value_gap(x):
    o, h, l, c = x.arrays
    atr = x.atr.to_numpy()

    def find(t):
        if c[t - 1] > o[t - 1] and l[t] - h[t - 2] >= 0.3 * atr[t]:
            return {"low": h[t - 2], "high": l[t], "floor": l[t - 2], "base": t - 2,
                    "first_touch_only": False}

    return _zone_retests(x, find, expiry=60)


def liquidity_sweep(x):
    o, h, l, c = x.arrays
    entry, stop, target = x.false(), x.blank(), x.blank()
    for t, highs, lows in x.walk():
        if not lows or not highs or t - lows[-1][1] > 60:
            continue
        level = lows[-1][2]
        if l[t] < level < c[t]:
            floor = x.times(l[t], 1 - x.pct(0.005))
            entry[t], stop[t], target[t] = True, floor, swing_target(highs[-1][2], c[t], floor)
    return make(x, entry, stop, target=target)


def break_of_structure(x):
    o, h, l, c = x.arrays
    entry, stop = x.false(), x.blank()
    pending = None
    for t, highs, lows in x.walk():
        if pending:
            level, since = pending
            if t - since > 10 or c[t] < x.times(level, 1 - x.pct(0.02)):
                pending = None
            elif l[t] <= x.times(level, 1 + x.pct(0.01)) and c[t] > level:
                entry[t], stop[t] = True, lows[-1][2]
                pending = None
        if t and highs and len(lows) >= 2 and lows[-1][2] > lows[-2][2]:
            level = highs[-1][2]
            if c[t] > level >= c[t - 1]:
                pending = (level, t)
    return make(x, entry, stop, target_r=2)


def change_of_character(x):
    o, h, l, c = x.arrays
    entry, stop, target = x.false(), x.blank(), x.blank()
    for t, highs, lows in x.walk():
        if t < 10 or len(highs) < 2 or len(lows) < 2:
            continue
        downtrend = highs[-1][2] < highs[-2][2] and lows[-1][2] < lows[-2][2]
        level = highs[-1][2]
        if downtrend and c[t] > level >= c[t - 1]:
            floor = l[t - 10:t + 1].min()
            entry[t], stop[t], target[t] = True, floor, swing_target(highs[-2][2], c[t], floor)
    return make(x, entry, stop, target=target)


# ---------------------------------------------------------------- events

def _bar_of(x, day):
    """Index of the first trading day on or after `day`, or None if it is not in the data."""
    day = pd.Timestamp(day)
    if day < x.dates[0] or day > x.dates[-1]:
        return None
    return int(x.dates.searchsorted(day))


def _parse_day(text):
    try:
        return pd.Timestamp((text or "").strip())
    except ValueError:
        return pd.NaT


def results_runup(x):
    rows = data.event_rows("results_dates.csv", x.symbol)
    days = [d for d in (_parse_day(r.get("date")) for r in rows) if pd.notna(d)]
    if not days:
        raise Unavailable("Needs results dates: add them to events/results_dates.csv.")
    entry, sell = x.false(), x.false()
    uptrend = (x.c > x.sma(50)).to_numpy()
    for day in days:
        i = _bar_of(x, day)
        if i is not None and i >= 13:
            entry[i - 13] = uptrend[i - 13]
            sell[i - 2] = True
    return make(x, entry, x.c * 0.93, exit=sell)


def dividend_capture(x):
    entry, sell, paid = x.false(), x.false(), {}
    for day, amount in x.dividends:
        i = _bar_of(x, day)
        if i is not None and i >= 3:
            entry[i - 3], sell[i - 1] = True, True
            paid[i] = paid.get(i, 0) + amount
    if not paid:
        raise Unavailable("No dividends found for this stock.")
    return make(x, entry, x.c * 0.95, exit=sell, dividends=paid)


def index_rebalancing(x):
    rows = data.event_rows("index_changes.csv", x.symbol)
    pairs = [(_parse_day(r.get("announce_date")), _parse_day(r.get("effective_date"))) for r in rows]
    pairs = [p for p in pairs if pd.notna(p[0]) and pd.notna(p[1])]
    if not pairs:
        raise Unavailable("Needs index change dates: add them to events/index_changes.csv.")
    entry, sell = x.false(), x.false()
    for announced, effective in pairs:
        a, e = _bar_of(x, announced), _bar_of(x, effective)
        if a is not None and e is not None and e - a >= 2:
            entry[a], sell[e - 1] = True, True
    return make(x, entry, x.c * 0.94, exit=sell)
