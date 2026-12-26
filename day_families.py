"""Day trading strategy families (intraday candles, closed the same day).

Written for the buy side; mirror.py makes the short side. Times are minutes after 09:15.
"""
from functools import partial

import numpy as np
import pandas as pd

import indicators as ind
from daytrade import EXIT, GAP, LV, ORB, VW, _yesterday, once, target_or_2r
from families import family
from registry import INTRADAY, UPTO15, UPTO30, UPTO5
from strategies import cross_up, make

TIME = "Time of day"
EXIT_TEXT = "2R target, or square off at 3:15 pm"
RANGE_TFS = {5: UPTO5, 15: UPTO15, 30: UPTO30, 45: UPTO15, 60: INTRADAY, 90: UPTO30}
CLOCK = {15: "9:30", 30: "9:45", 45: "10:00", 105: "11:00", 165: "12:00", 225: "13:00", 285: "2:00"}


def ranges(*minutes, **more):
    return [{"m": m, "tfs": RANGE_TFS[m], "label": f"{m} min", **more} for m in minutes]


# ---------------------------------------------------------------- opening range

def range_target(x, m, goal):
    high, low = x.opening(m)
    return make(x, once(x, x.c > high), low, target_r=goal or None)


family(ORB, "Opening range with other targets", "ORB {m} min, {text}",
       "Close [above] the first {m}-minute [high]", "[Low|High] of that range", "{text}, or square off at 3:15 pm",
       range_target,
       [{"m": m, "goal": g, "text": f"{g}R target" if g else "no target", "tfs": RANGE_TFS[m],
         "label": f"{m}m · {g}R" if g else f"{m}m · hold"}
        for m in (5, 15, 30, 45, 60, 90) for g in (1, 1.5, 2, 3, 0) if not (g == 2 and m in (5, 15, 30, 60))])


def range_middle(x, m):
    high, low = x.opening(m)
    return make(x, once(x, x.c > high), (high + low) / 2, target_r=2)


family(ORB, "Opening range, tight stop", "ORB {m} min, middle stop", "Close [above] the first {m}-minute [high]",
       "Middle of that range", EXIT_TEXT, range_middle, ranges(5, 15, 30, 60))


def range_volume(x, m):
    high, low = x.opening(m)
    return make(x, once(x, (x.c > high) & (x.v >= 1.5 * x.avg_volume(20))), low, target_r=2)


family(ORB, "Opening range with volume", "ORB {m} min with volume",
       "Close [above] the first {m}-minute [high] on 1.5x average volume", "[Low|High] of that range", EXIT_TEXT,
       range_volume, ranges(5, 30, 60, 90))


def range_vwap(x, m):
    high, low = x.opening(m)
    return make(x, once(x, (x.c > high) & (x.c > x.vwap)), low, target_r=2)


family(ORB, "Opening range with VWAP", "ORB {m} min [above|below] VWAP",
       "Close [above] the first {m}-minute [high] and [above] VWAP", "[Low|High] of that range", EXIT_TEXT,
       range_vwap, ranges(5, 15, 30, 60))


def range_gap(x, m, way):
    high, low = x.opening(m)
    previous = x.yesterday("c")
    gap = x.day_open > previous if way > 0 else x.day_open < previous
    return make(x, once(x, gap & (x.c > high)), low, target_r=2)


family(ORB, "Opening range after a gap", "ORB {m} min after a gap [up|down]",
       "Opens [above] yesterday's close, then closes [above] the first {m}-minute [high]", "[Low|High] of that range",
       EXIT_TEXT, range_gap, ranges(5, 15, 30, way=1))
family(ORB, "Opening range against the gap", "ORB {m} min against a gap [down|up]",
       "Opens [below] yesterday's close, yet closes [above] the first {m}-minute [high]", "[Low|High] of that range",
       EXIT_TEXT, range_gap, ranges(15, 30, 60, way=-1))


def range_small(x, m):
    high, low = x.opening(m)
    return make(x, once(x, ((high - low) / low.abs() <= 0.01) & (x.c > high)), low, target_r=3)


family(ORB, "Small opening range", "Small {m} min range [breakout|breakdown]",
       "First {m} minutes span 1% or less, then a close [above] them", "[Low|High] of that range",
       "3R target, or square off at 3:15 pm", range_small, ranges(15, 30, 60))


# ---------------------------------------------------------------- VWAP

def vwap_spread(x):
    def make_spread():
        typical = (x.h + x.l + x.c) / 3
        traded = x.by_day(x.v).cumsum().replace(0, np.nan)
        square = x.by_day(typical ** 2 * x.v).cumsum() / traded
        return np.sqrt((square - x.vwap ** 2).clip(lower=0))

    return x._memo("vwap_spread", make_spread)


def band_break(x, k):
    band = x.vwap + k * vwap_spread(x)
    return make(x, once(x, x.after(30) & cross_up(x.c, band)), x.vwap, exit=x.c < x.vwap)


family(VW, "VWAP band [breakout|breakdown]", "VWAP {k} deviation [breakout|breakdown]",
       "After 9:45, close crosses [above] the VWAP [+|-] {k} deviation band", "VWAP", "Close [below] VWAP, or 3:15 pm",
       band_break, [{"k": k} for k in (1, 2)], tfs=INTRADAY)


def band_return(x, k):
    band = x.vwap - k * vwap_spread(x)
    cond = x.after(30) & (x.c.shift(1) < band.shift(1)) & (x.c > band)
    return make(x, once(x, cond), x.times(x.day_low_so_far, 0.999), moving_target=x.vwap)


family(VW, "VWAP band [dip|bounce]", "VWAP {k} deviation [dip|bounce]",
       "Close returns inside the VWAP [-|+] {k} deviation band", "Day's [low|high]", "VWAP, or square off at 3:15 pm",
       band_return, [{"k": k} for k in (1, 2, 2.5)], tfs=INTRADAY)


def vwap_stretch(x, percent):
    cond = (x.c < x.times(x.vwap, 1 - percent / 100)) & (x.c > x.o) & (x.c > x.h.shift(1)) & (x.bar_no >= 3)
    return make(x, once(x, cond), x.times(x.day_low_so_far, 0.999), moving_target=x.vwap)


family(VW, "VWAP stretch reversion", "{percent}% [below|above] VWAP reversion",
       "{percent}% [below] VWAP with a [green|red] turn candle", "Day's [low|high]", "VWAP, or square off at 3:15 pm",
       vwap_stretch, [{"percent": p, "label": f"{p}%"} for p in (0.5, 1, 2, 2.5)], tfs=INTRADAY)


def first_pullback(x, m):
    above = x.by_day((x.c > x.vwap).astype(int)).cumsum().shift(1)
    mostly = above >= 0.8 * x.bar_no
    cond = x.after(m) & mostly & (x.l <= x.times(x.vwap, 1.001)) & (x.c > x.vwap) & (x.c > x.o)
    return make(x, once(x, cond), np.minimum(x.l, x.vwap) - 0.5 * x.atr, target_r=2)


family(VW, "First VWAP pullback", "First VWAP pullback after {time}",
       "Mostly [above] VWAP all day, then the first touch after {time} holds", "Half an ATR [below|above] VWAP",
       EXIT_TEXT, first_pullback, [{"m": m, "time": CLOCK[m], "label": CLOCK[m]} for m in (30, 45, 105)], tfs=UPTO15)


def vwap_ema_pair(x, fast, slow):
    cond = cross_up(x.ema(fast), x.ema(slow)) & (x.c > x.vwap) & x.after(15) & x.before(315)
    return make(x, cond, x.l.rolling(5).min(), exit=x.ema(fast) < x.ema(slow))


family(VW, "EMA pair with VWAP", "VWAP with {fast}/{slow} EMA",
       "{fast} EMA crosses [above] {slow} EMA while price is [above] VWAP", "5-candle [low]",
       "{fast} EMA [below] {slow} EMA, or 3:15 pm", vwap_ema_pair,
       [{"fast": f, "slow": s} for f, s in ((5, 13), (8, 21), (20, 50))], tfs=INTRADAY)


def vwap_supertrend(x, n, mult):
    line, up = x._memo(("supertrend", n, mult), lambda: ind.supertrend(x.h, x.l, x.c, n, mult))
    cond = up & ~up.shift(1, fill_value=False) & line.shift(1).notna() & (x.c > x.vwap) & x.after(15) & x.before(315)
    return make(x, cond, line, exit=~up & up.shift(1, fill_value=False), trail=line.where(up))


family(VW, "Supertrend and VWAP settings", "Supertrend ({n}, {mult}) with VWAP [up|down]",
       "Supertrend turns [up] while price is [above] VWAP", "Supertrend line (trails)",
       "Supertrend turns [down], or 3:15 pm", vwap_supertrend,
       [{"n": n, "mult": m} for n, m in ((7, 2), (7, 3), (10, 2))], tfs=INTRADAY)


def vwap_rsi_strength(x, n):
    value = x._memo(("rsi", n), lambda: ind.rsi(x.c, n))
    cond = cross_up(value, 60) & (x.c > x.vwap) & x.after(15)
    return make(x, once(x, cond), x.l.rolling(5).min(), target_r=2)


family(VW, "RSI [strength|weakness] with VWAP", "RSI({n}) [over 60|under 40] [above|below] VWAP",
       "RSI({n}) crosses [above 60|below 40] while price is [above] VWAP", "5-candle [low]", EXIT_TEXT,
       vwap_rsi_strength, [{"n": n} for n in (7, 14)], tfs=INTRADAY)


def vwap_macd(x):
    line, signal = x._memo(("macd", 12, 26, 9), lambda: ind.macd(x.c))
    cond = cross_up(line, signal) & (x.c > x.vwap) & x.after(15) & x.before(315)
    return make(x, cond, x.l.rolling(5).min(), exit=line < signal)


def vwap_bollinger(x):
    upper = x.sma(20) + 2 * x.c.rolling(20).std(ddof=0)
    cond = cross_up(x.c, upper) & (x.c > x.vwap) & x.after(30)
    return make(x, once(x, cond), x.sma(20), target_r=2)


family(VW, "MACD with VWAP", "MACD [crossover|crossunder] [above|below] VWAP",
       "MACD crosses [above] its signal while price is [above] VWAP", "5-candle [low]",
       "MACD crosses back, or 3:15 pm", vwap_macd, [{}], tfs=INTRADAY)
family(VW, "Bollinger with VWAP", "Bollinger [breakout|breakdown] [above|below] VWAP",
       "Close crosses the [upper|lower] band while [above] VWAP", "20 SMA", EXIT_TEXT, vwap_bollinger, [{}],
       tfs=INTRADAY)


def vwap_channel(x, n):
    cond = (x.c > x.hh(n)) & (x.c > x.vwap) & x.after(15)
    return make(x, once(x, cond), x.ll(n), target_r=2)


family(VW, "N-candle [high|low] with VWAP", "{n}-candle [high|low] [above|below] VWAP",
       "Close [above] the {n}-candle [high] while [above] VWAP", "{n}-candle [low]", EXIT_TEXT, vwap_channel,
       [{"n": n} for n in (6, 12, 24)], tfs=INTRADAY)


# ---------------------------------------------------------------- pivots and levels

def pivot_levels(x, kind):
    """(pivot, R1, S1, R2) for today, from yesterday (Woodie also uses today's open)."""
    high, low, close = _yesterday(x)
    if kind == "woodie":
        pivot = (high + low + 2 * x.day_open) / 4
        return pivot, 2 * pivot - low, 2 * pivot - high, pivot + high - low
    pivot = (high + low + close) / 3
    if kind == "fibonacci":
        return pivot, pivot + 0.382 * (high - low), pivot - 0.382 * (high - low), pivot + 0.618 * (high - low)
    return pivot, 2 * pivot - low, 2 * pivot - high, pivot + high - low


def level_break(x, kind, which):
    pivot, r1, _, r2 = pivot_levels(x, kind)
    level, stop = {"R1": (r1, pivot), "R2": (r2, r1), "P": (pivot, pivot - x.atr)}[which]
    return make(x, once(x, (x.day_open <= level) & (x.c > level)), stop, target_r=2)


def level_bounce(x, kind):
    pivot, _, s1, _ = pivot_levels(x, kind)
    cond = (x.day_open >= s1) & (x.l <= s1) & (x.c > s1) & (x.c > x.o)
    stop = x.day_low_so_far - 0.2 * x.atr
    return make(x, once(x, cond), stop, target=target_or_2r(x, pivot, stop))


PIVOTS = [{"kind": "fibonacci", "title": "Fibonacci", "label": "Fibonacci"},
          {"kind": "woodie", "title": "Woodie", "label": "Woodie"}]
family(LV, "Other pivots: [R1 breakout|S1 breakdown]", "{title} pivot [R1 breakout|S1 breakdown]",
       "Opens [below] {title} [R1|S1], then closes [above] it", "Pivot point", EXIT_TEXT,
       partial(level_break, which="R1"), PIVOTS, tfs=INTRADAY)
family(LV, "Other pivots: [S1 bounce|R1 rejection]", "{title} pivot [S1 bounce|R1 rejection]",
       "Touches {title} [S1|R1] and closes back [above] it, [green|red]", "[Below|Above] the day's [low|high]",
       "Pivot point (2R if closer than 1R)", level_bounce, PIVOTS, tfs=INTRADAY)
family(LV, "Second pivot level [breakout|breakdown]", "{title} [R2 breakout|S2 breakdown]",
       "Opens [below] [R2|S2], then closes [above] it", "[R1|S1]", EXIT_TEXT, partial(level_break, which="R2"),
       [{"kind": "classic", "title": "Pivot", "label": "Classic"}, {"kind": "fibonacci", "title": "Fibonacci", "label": "Fibonacci"}],
       tfs=INTRADAY)
family(LV, "Central pivot cross", "Pivot point [crossover|crossunder]",
       "Opens [below] the pivot point, then closes [above] it", "1 ATR [below|above] the pivot", EXIT_TEXT,
       partial(level_break, kind="classic", which="P"), [{}], tfs=INTRADAY)


def camarilla_h3(x):
    high, low, close = _yesterday(x)
    step = (high - low) * 1.1
    h3 = close + step / 4
    return make(x, once(x, (x.day_open <= h3) & (x.c > h3)), close, target_r=2)


family(LV, "Camarilla [H3 breakout|L3 breakdown]", "Camarilla [H3 breakout|L3 breakdown]",
       "Opens [below] [H3|L3], then closes [above] it", "Yesterday's close", EXIT_TEXT, camarilla_h3, [{}], tfs=INTRADAY)


def previous_week(x):
    """(high, low) of the last completed week, on every candle."""
    def make_levels():
        first = np.unique(x.day, return_index=True)[1]
        calendar = x.dates[first].isocalendar()
        week = (calendar["year"].to_numpy() * 100 + calendar["week"].to_numpy()).astype(int)
        days = x.day_bars
        out = []
        for column, how in (("h", "max"), ("l", "min")):
            per_week = days[column].groupby(week).agg(how).shift(1)
            out.append(x.per_candle(pd.Series(per_week.reindex(week).to_numpy(), index=days.index)))
        return out

    return x._memo("previous_week", make_levels)


def week_break(x):
    high, _ = previous_week(x)
    return make(x, once(x, (x.day_open <= high) & (x.c > high)), high - x.atr, target_r=2)


def week_bounce(x):
    _, low = previous_week(x)
    cond = (x.day_open >= low) & (x.l < low) & (x.c > low) & (x.c > x.o)
    return make(x, once(x, cond), x.times(x.day_low_so_far, 0.999), target_r=2)


family(LV, "Last week's [high|low]", "Previous week [high breakout|low breakdown]",
       "Close crosses [above] last week's [high]", "1 ATR [below|above] that level", EXIT_TEXT, week_break, [{}],
       tfs=INTRADAY)
family(LV, "Last week's [low bounce|high rejection]", "Previous week [low bounce|high rejection]",
       "Goes past last week's [low] and closes back [above] it", "Day's [low|high]", EXIT_TEXT, week_bounce, [{}],
       tfs=INTRADAY)


def days_high(x, n):
    level = x.per_candle(x.day_bars["h"].rolling(n).max().shift(1))
    return make(x, once(x, (x.day_open <= level) & (x.c > level)), level - x.atr, target_r=2)


family(LV, "Several days' [high|low]", "{n}-day [high breakout|low breakdown]",
       "Close crosses [above] the highest price of the last {n} days".replace("highest", "[highest]"),
       "1 ATR [below|above] that level", EXIT_TEXT, days_high, [{"n": n} for n in (2, 3, 5, 10)], tfs=INTRADAY)


# ---------------------------------------------------------------- gaps and momentum

def gap_on(x, percent):
    high, low = x.opening(15)
    cond = (x.day_open >= x.times(x.yesterday("c"), 1 + percent / 100)) & (x.c > high)
    return make(x, once(x, cond), low, target_r=2)


family(GAP, "Gap [up|down] continuation", "Gap [up|down] {percent}% and go",
       "Gap [up|down] {percent}%+, then close [above] the first 15-minute [high]", "First 15-minute [low]", EXIT_TEXT,
       gap_on, [{"percent": p, "label": f"{p}%"} for p in (0.5, 1, 1.5, 2)], tfs=UPTO15)


def gap_back(x, percent):
    high, _ = x.opening(15)
    previous = x.yesterday("c")
    cond = (x.day_open <= x.times(previous, 1 - percent / 100)) & (x.c > high)
    return make(x, once(x, cond), x.times(x.day_low_so_far, 0.999), target=previous)


family(GAP, "Gap [down|up] fill sizes", "Gap [down|up] {percent}% fill",
       "Gap [down|up] {percent}%+, then close [above] the first 15-minute [high]", "Day's [low|high]",
       "Yesterday's close, or 3:15 pm", gap_back, [{"percent": p, "label": f"{p}%"} for p in (0.5, 1, 1.5, 3)],
       tfs=UPTO15)


def day_high_after(x, m):
    return make(x, once(x, x.after(m) & (x.c > x.day_high_before), until=345), x.l.rolling(5).min(), target_r=2)


family(TIME, "New day [high|low] after a time", "New day [high|low] after {time}",
       "Close [above] the day's earlier [high] after {time}", "5-candle [low]", EXIT_TEXT, day_high_after,
       [{"m": m, "time": CLOCK[m], "label": CLOCK[m]} for m in (45, 165, 225)], tfs=INTRADAY)


def open_cross(x, m):
    return make(x, once(x, x.after(m) & cross_up(x.c, x.day_open)), x.day_low_so_far, target_r=2)


family(TIME, "Day's open cross", "Crosses [above|below] the day's open after {time}",
       "Close crosses [above] the day's opening price after {time}", "Day's [low|high]", EXIT_TEXT, open_cross,
       [{"m": m, "time": CLOCK[m], "label": CLOCK[m]} for m in (45, 105, 225)], tfs=INTRADAY)


def with_the_day(x, m):
    closed_by_then = pd.Series(x.minute + x.minutes >= m, index=x.dates)
    first = x.first_of_day(closed_by_then)
    return make(x, first & (x.c > x.day_open) & x.before(m + 30), x.day_low_so_far)


family(TIME, "Follow the day at a set time", "[Buy|Short] at {time} if the day is [up|down]",
       "At {time}, price is [above] the day's open", "Day's [low|high]", "Square off at 3:15 pm", with_the_day,
       [{"m": m, "time": CLOCK[m], "label": CLOCK[m]} for m in (15, 30, 45, 105, 165, 225, 285)], tfs=UPTO15)


def first_direction(x, m):
    inside = pd.Series(x.minute < m, index=x.dates)
    low = x.by_day(x.l.where(inside)).cummin()
    last = x.first_of_day(pd.Series(x.minute + x.minutes >= m, index=x.dates))
    return make(x, last & (x.c > x.day_open), low.ffill(), target_r=2)


family(TIME, "Follow the first candle", "First {m} minutes [green|red]",
       "The first {m} minutes close [above] the day's open", "[Low|High] of those minutes", EXIT_TEXT, first_direction,
       [{"m": m, "tfs": RANGE_TFS[m], "label": f"{m} min"} for m in (5, 15, 30, 60)])
