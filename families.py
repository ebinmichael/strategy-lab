"""Swing strategy families: one idea tried with several settings.

Every family is written for the buy side. mirror.py makes the short side from it, and the
[bracketed] words in the texts turn round with it. Values such as "20-candle" count candles.
"""
from functools import partial
from inspect import signature

import numpy as np
import pandas as pd

import indicators as ind
from registry import ANY, DAILY, add, next_number
from strategies import cross_down, cross_up, fresh, make
from words import say

BO, AV, TR, PB, MO, MR, VOL, CS, CH, CAL = (
    "Breakouts", "Moving averages", "Trend following", "Pullbacks", "Momentum", "Mean reversion",
    "Volume", "Candlestick patterns", "Chart patterns", "Calendar & events")


def family(group, title, name, buy, stop, sell, build, settings, tfs=ANY, note=""):
    """Register `build(x, **setting)` once per setting.

    `title` names the family; `name`, `buy`, `stop` and `sell` may use {key} for a setting.
    A setting may carry "label" (the chip text) and "tfs".
    """
    wanted = signature(build).parameters      # the other keys of a setting are only for the texts
    for setting in settings:
        values = {k: v for k, v in setting.items() if k in wanted}
        label = setting.get("label") or "/".join(str(v) for v in values.values())
        fill = setting

        def texts(side):
            return {
                "name": say(name, side).format(**fill), "family": say(title, side),
                "buy": say(buy, side).format(**fill), "stop": say(stop, side).format(**fill),
                "sell": say(sell, side).format(**fill),
            }

        add(next_number(), group=group, fn=partial(build, **values), tfs=setting.get("tfs", tfs),
            note=note, variant=label if len(settings) > 1 else "", short=texts(-1), **texts(1))


# ---------------------------------------------------------------- helpers

def low_of(x, n):
    return x.l.rolling(n).min()


def high_of(x, n):
    return x.h.rolling(n).max()


def atr_stop(x, k=2):
    return x.c - k * x.atr


def strength(x):
    """Where the close sits inside the candle: 0 at the low, 1 at the high."""
    return (x.c - x.l) / (x.h - x.l).replace(0, np.nan)


AVERAGES = {
    "SMA": lambda x, n: x.c.rolling(n).mean(),
    "EMA": lambda x, n: ind.ema(x.c, n),
    "WMA": lambda x, n: ind.wma(x.c, n),
    "HMA": lambda x, n: ind.hma(x.c, n),
    "DEMA": lambda x, n: ind.dema(x.c, n),
    "TEMA": lambda x, n: ind.tema(x.c, n),
    "ZLEMA": lambda x, n: ind.zlema(x.c, n),
    "VWMA": lambda x, n: ind.vwma(x.c, x.v, n),
    "KAMA": lambda x, n: ind.kama(x.c, n),
}


def average(x, kind, n):
    return x._memo(("average", kind, n), lambda: AVERAGES[kind](x, n))


def memo(x, key, fn):
    return x._memo(key, fn)


def crossing(x, line, signal, stop=None, where=True):
    """Buy when `line` crosses above `signal`, sell when it crosses back."""
    cond = cross_up(line, signal) & where
    return make(x, cond, low_of(x, 10) if stop is None else stop, exit=cross_down(line, signal))


def threshold(x, value, level, back, stop=None, where=True):
    """Buy when `value` crosses above `level`, sell once it is under `back`."""
    return make(x, cross_up(value, level) & where, low_of(x, 10) if stop is None else stop, exit=value < back)


def rsi_of(x, n):
    return memo(x, ("rsi", n), lambda: ind.rsi(x.c, n))


# ---------------------------------------------------------------- moving averages

PAIRS = [(5, 13), (5, 20), (8, 21), (9, 21), (10, 30), (10, 50), (20, 50), (20, 100), (50, 100), (50, 200)]
ALREADY = {("SMA", 20, 50), ("SMA", 50, 200), ("EMA", 9, 21)}      # classic strategies 10, 11 and 56


def ma_pair(x, kind, fast, slow):
    return crossing(x, average(x, kind, fast), average(x, kind, slow))


for kind in ("SMA", "EMA", "WMA", "HMA", "DEMA", "TEMA", "ZLEMA", "VWMA"):
    family(AV, f"{kind} [crossover|crossunder]", f"{kind} {{fast}}/{{slow}} [crossover|crossunder]",
           f"{{fast}} {kind} crosses [above] the {{slow}} {kind}", "10-candle [low]",
           f"{{fast}} {kind} crosses back [below] the {{slow}} {kind}", partial(ma_pair, kind=kind),
           [{"fast": f, "slow": s} for f, s in PAIRS if (kind, f, s) not in ALREADY])


def price_cross(x, kind, n):
    line = average(x, kind, n)
    return make(x, cross_up(x.c, line), atr_stop(x), exit=x.c < line)


for kind in ("SMA", "EMA", "HMA", "TEMA", "KAMA", "VWMA"):
    family(AV, f"Price crosses the {kind}", f"Price crosses [above] {kind} {{n}}",
           f"Close crosses [above] the {{n}} {kind}", "2x ATR", f"Close [below] the {{n}} {kind}",
           partial(price_cross, kind=kind),
           [{"n": n} for n in (10, 20, 50, 100, 200) if (kind, n) != ("SMA", 200)])


def ma_turn(x, kind, n):
    line = average(x, kind, n)
    up = line > line.shift(1)
    cond = up & ~up.shift(1, fill_value=False) & line.shift(2).notna()
    return make(x, cond, low_of(x, 10), exit=line < line.shift(1))


for kind in ("SMA", "EMA", "HMA", "ZLEMA", "KAMA"):
    family(AV, f"{kind} turns [up]", f"{kind} {{n}} turns [up]", f"The {{n}} {kind} starts [rising]",
           "10-candle [low]", f"The {{n}} {kind} starts [falling]", partial(ma_turn, kind=kind),
           [{"n": n} for n in (10, 20, 50, 100) if (kind, n) != ("HMA", 20)])


def ma_stack(x, kind, a, b, c):
    one, two, three = average(x, kind, a), average(x, kind, b), average(x, kind, c)
    cond = (one > two) & (two > three) & (x.c > one)
    return make(x, fresh(cond), atr_stop(x), exit=one < two)


for kind in ("SMA", "EMA", "HMA"):
    family(AV, f"Three {kind} lined [up]", f"{kind} {{a}}/{{b}}/{{c}} lined [up]",
           f"{{a}} {kind} [above] {{b}} [above] {{c}}, and price [above] the {{a}}", "2x ATR",
           f"{{a}} {kind} crosses [below] the {{b}}", partial(ma_stack, kind=kind),
           [{"a": a, "b": b, "c": c} for a, b, c in
            ((5, 10, 20), (5, 13, 34), (9, 21, 55), (10, 20, 50), (20, 50, 100), (50, 100, 200))])


def guppy(x):
    fast = [average(x, "EMA", n) for n in (3, 5, 8, 10, 12, 15)]
    slow = [average(x, "EMA", n) for n in (30, 35, 40, 45, 50, 60)]
    low_fast = pd.concat(fast, axis=1).min(axis=1, skipna=False)
    high_slow = pd.concat(slow, axis=1).max(axis=1, skipna=False)
    return make(x, fresh(low_fast > high_slow), slow[-1], exit=x.c < slow[0])


family(AV, "Guppy averages", "Guppy averages turn [up]", "All six short EMAs move [above] all six long EMAs",
       "60 EMA", "Close [below] the 30 EMA", guppy, [{}])


# ---------------------------------------------------------------- breakouts

def channel(x, n):
    return make(x, fresh(x.c > x.hh(n)), atr_stop(x), exit=x.c < x.ll(max(n // 2, 3)))


family(BO, "[Breakout|Breakdown] of N candles", "{n}-candle [breakout|breakdown]",
       "Close [above] the {n}-candle [high]", "2x ATR", "Close [below] the [low] of half as many candles",
       channel, [{"n": n} for n in (5, 10, 30, 40, 100, 150, 200)])


def channel_volume(x, n, times):
    cond = (x.c > x.hh(n)) & (x.v >= times * x.avg_volume(20))
    return make(x, fresh(cond), atr_stop(x), exit=x.c < x.ema(20))


family(BO, "[Breakout|Breakdown] with volume", "{n}-candle [breakout|breakdown], {times}x volume",
       "Close [above] the {n}-candle [high] on {times}x average volume", "2x ATR", "Close [below] the 20 EMA",
       channel_volume,
       [{"n": n, "times": t, "label": f"{n} · {t}x"} for n in (10, 20, 50, 100) for t in (1.5, 2, 3)
        if (n, t) != (20, 2)])


def channel_trend(x, n):
    return make(x, fresh((x.c > x.hh(n)) & (x.c > x.sma(200))), atr_stop(x), exit=x.c < x.ll(10))


family(BO, "[Breakout|Breakdown] with the big trend", "{n}-candle [breakout|breakdown] [above|below] 200 SMA",
       "Close [above] the {n}-candle [high] while [above] the 200 SMA", "2x ATR", "Close [below] the 10-candle [low]",
       channel_trend, [{"n": n} for n in (10, 20, 55)])


def channel_target(x, n, r):
    return make(x, fresh(x.c > x.hh(n)), low_of(x, 10), target_r=r)


family(BO, "[Breakout|Breakdown] with fixed target", "{n}-candle [breakout|breakdown], {r}R target",
       "Close [above] the {n}-candle [high]", "10-candle [low]", "{r}R target", channel_target,
       [{"n": n, "r": r, "label": f"{n} · {r}R"} for n in (10, 20, 50) for r in (1, 2, 3)])


def donchian_middle(x, n):
    mid = (x.hh(n) + x.ll(n)) / 2
    return make(x, cross_up(x.c, mid), atr_stop(x), exit=x.c < mid)


family(BO, "Donchian middle line", "Donchian {n} middle line cross [up|down]",
       "Close crosses [above] the middle of the {n}-candle range", "2x ATR", "Close back [below] the middle",
       donchian_middle, [{"n": n} for n in (10, 20, 55, 100)])


def bollinger_break(x, n, k):
    mid, spread = x.sma(n), x.c.rolling(n).std(ddof=0)
    return make(x, cross_up(x.c, mid + k * spread), mid, exit=x.c < mid)


family(BO, "Bollinger band [breakout|breakdown]", "Bollinger ({n}, {k}) [breakout|breakdown]",
       "Close crosses the [upper|lower] band ({n}, {k})", "{n} SMA", "Close [below] the {n} SMA",
       bollinger_break, [{"n": n, "k": k} for n, k in ((10, 1.5), (10, 2), (20, 1.5), (20, 2.5), (20, 3), (50, 2), (50, 2.5))])


def keltner_break(x, n, k):
    mid = x.ema(n)
    return make(x, fresh(x.c > mid + k * x.atr), mid, exit=x.c < mid)


family(BO, "Keltner channel [breakout|breakdown]", "Keltner ({n}, {k} ATR) [breakout|breakdown]",
       "Close [above] the {n} EMA [+|-] {k} ATR", "{n} EMA", "Close [below] the {n} EMA", keltner_break,
       [{"n": n, "k": k} for n, k in ((10, 1.5), (10, 2), (20, 1.5), (20, 2.5), (20, 3), (50, 2))])


def atr_jump(x, k):
    return make(x, x.c > x.c.shift(1) + k * x.atr.shift(1), atr_stop(x), target_r=2, max_hold=10)


family(BO, "One-candle ATR jump", "{k} ATR jump [up|down]",
       "Close [rises|falls] more than {k} ATR in one candle", "2x ATR", "2R target, or after 10 candles",
       atr_jump, [{"k": k} for k in (1, 2, 2.5, 3)])


def narrow(x, n):
    size = x.h - x.l
    return make(x, (size <= size.rolling(n).min()) & (x.c > x.sma(50)), x.l, trigger=x.h, target_r=2)


family(BO, "Narrow range [breakout|breakdown]", "NR{n} [breakout|breakdown]",
       "Smallest candle of the last {n}, [above] 50 SMA; next candle crosses its [high]",
       "[Low|High] of the narrow candle", "2R target", narrow, [{"n": n} for n in (3, 5, 10, 14, 20)])


def tight(x, n):
    cond = (x.c > x.hh(n)) & (x.hh(n) - x.ll(n) <= 3 * x.atr.shift(1))
    return make(x, fresh(cond), x.ll(n), target_r=2)


family(BO, "Tight range [breakout|breakdown]", "Tight {n}-candle range [breakout|breakdown]",
       "Last {n} candles span 3 ATR or less, then a close [above] them", "Other side of the range", "2R target",
       tight, [{"n": n} for n in (5, 7, 15, 20)])


def envelope(x, n, percent):
    mid = x.sma(n)
    return make(x, fresh(x.c > x.times(mid, 1 + x.pct(percent / 100))), mid, exit=x.c < mid)


family(BO, "Envelope [breakout|breakdown]", "{percent}% envelope [breakout|breakdown] (SMA {n})",
       "Close moves {percent}% [above] the {n} SMA (smaller on small candles)", "{n} SMA",
       "Close [below] the {n} SMA", envelope,
       [{"n": n, "percent": p, "label": f"{n} · {p}%"} for n, p in ((20, 2), (20, 3), (20, 5), (50, 5), (50, 10))])


def regression_break(x, n):
    value, _ = memo(x, ("linreg", n), lambda: ind.linreg(x.c, n))
    spread = (x.c - value).rolling(n).std(ddof=0)
    return make(x, cross_up(x.c, value + 2 * spread), value, exit=x.c < value)


family(BO, "Regression channel [breakout|breakdown]", "Regression channel ({n}) [breakout|breakdown]",
       "Close leaves the {n}-candle regression channel [upwards|downwards]", "Regression line",
       "Close back [below] the line", regression_break, [{"n": n} for n in (20, 50, 100)])


# ---------------------------------------------------------------- trend following

def supertrend(x, n, mult):
    line, up = memo(x, ("supertrend", n, mult), lambda: ind.supertrend(x.h, x.l, x.c, n, mult))
    cond = up & ~up.shift(1, fill_value=False) & line.shift(1).notna()
    return make(x, cond, line, exit=~up & up.shift(1, fill_value=False), trail=line.where(up))


family(TR, "Supertrend settings", "Supertrend ({n}, {mult}) turns [up]", "Supertrend ({n}, {mult}) turns [up]",
       "Supertrend line (trails)", "Supertrend turns [down]", supertrend,
       [{"n": n, "mult": m} for n, m in ((7, 2), (7, 3), (10, 1.5), (10, 2), (10, 4), (14, 2), (14, 3), (20, 5))])


def sar(x, step, limit):
    dot, up = memo(x, ("psar", step, limit), lambda: ind.psar(x.h, x.l, step, limit))
    before = up.shift(1, fill_value=False)
    warm = pd.Series(np.arange(x.n) >= 20, index=x.dates)
    return make(x, up & ~before & warm, dot, exit=~up & before, trail=dot.where(up))


family(TR, "Parabolic SAR settings", "Parabolic SAR ({step}, {limit}) [buy|sell]",
       "SAR dots flip [below|above] the price", "SAR dot (trails)", "Dots flip back", sar,
       [{"step": s, "limit": m} for s, m in ((0.01, 0.1), (0.03, 0.2), (0.04, 0.3))])


def adx_of(x, n):
    return memo(x, ("adx", n), lambda: ind.adx(x.h, x.l, x.c, n))


def di_cross(x, n):
    _, plus, minus = adx_of(x, n)
    return crossing(x, plus, minus, stop=atr_stop(x))


family(TR, "DI crossover", "[+|-]DI takes the lead ({n})", "[+|-]DI crosses above [-|+]DI ({n})", "2x ATR",
       "[+|-]DI falls under [-|+]DI", di_cross, [{"n": n} for n in (7, 10, 14, 21)])


def adx_break(x, n, level):
    value, plus, minus = adx_of(x, n)
    return make(x, cross_up(value, level) & (plus > minus), atr_stop(x), exit=plus < minus)


family(TR, "ADX trend start", "ADX {n} rises over {level} ([up|down])",
       "ADX ({n}) crosses above {level} while [+|-]DI leads", "2x ATR", "[+|-]DI falls under [-|+]DI", adx_break,
       [{"n": n, "level": v} for n, v in ((7, 25), (7, 30), (14, 20), (14, 25), (14, 30))])


def ichimoku_lines(x):
    def make_lines():
        def mid(n):
            return (x.h.rolling(n).max() + x.l.rolling(n).min()) / 2

        tenkan, kijun = mid(9), mid(26)
        a, b = ((tenkan + kijun) / 2).shift(26), mid(52).shift(26)
        return tenkan, kijun, a, b

    return memo(x, "ichimoku", make_lines)


def tenkan_cross(x):
    tenkan, kijun, _, _ = ichimoku_lines(x)
    return crossing(x, tenkan, kijun)


def kijun_cross(x):
    _, kijun, _, _ = ichimoku_lines(x)
    return make(x, cross_up(x.c, kijun), low_of(x, 10), exit=x.c < kijun)


def cloud_break(x):
    _, _, a, b = ichimoku_lines(x)
    top = pd.concat([a, b], axis=1).max(axis=1, skipna=False)
    bottom = pd.concat([a, b], axis=1).min(axis=1, skipna=False)
    return make(x, cross_up(x.c, top), bottom, exit=x.c < bottom)


family(TR, "Ichimoku Tenkan/Kijun", "Ichimoku Tenkan/Kijun [crossover|crossunder]",
       "Tenkan crosses [above] Kijun", "10-candle [low]", "Tenkan crosses back [below]", tenkan_cross, [{}])
family(TR, "Ichimoku Kijun cross", "Price crosses [above] the Kijun", "Close crosses [above] the Kijun line",
       "10-candle [low]", "Close [below] Kijun", kijun_cross, [{}])
family(TR, "Ichimoku cloud [breakout|breakdown]", "Kumo cloud [breakout|breakdown]",
       "Close crosses the [top|bottom] of the cloud", "Other side of the cloud", "Close leaves the cloud the other way",
       cloud_break, [{}])


def macd_of(x, fast, slow, signal=9):
    return memo(x, ("macd", fast, slow, signal), lambda: ind.macd(x.c, fast, slow, signal))


def macd_cross(x, fast, slow, signal):
    line, sig = macd_of(x, fast, slow, signal)
    return crossing(x, line, sig)


family(TR, "MACD settings crossover", "MACD ({fast}, {slow}, {signal}) [crossover|crossunder]",
       "MACD ({fast}, {slow}) crosses [above] its {signal} signal line", "10-candle [low]",
       "MACD crosses back [below] the signal line", macd_cross,
       [{"fast": f, "slow": s, "signal": g} for f, s, g in ((3, 10, 16), (5, 35, 5), (8, 17, 9), (19, 39, 9), (24, 52, 18))])


def macd_zero(x, fast, slow):
    line, _ = macd_of(x, fast, slow)
    return make(x, cross_up(line, 0), atr_stop(x), exit=line < 0)


family(TR, "MACD zero line settings", "MACD ({fast}, {slow}) zero cross [up|down]",
       "MACD ({fast}, {slow}) crosses [above] zero", "2x ATR", "MACD back [below] zero", macd_zero,
       [{"fast": f, "slow": s} for f, s in ((5, 35), (8, 17), (19, 39), (24, 52))])


def macd_turn(x, fast, slow, signal):
    line, sig = macd_of(x, fast, slow, signal)
    bar = line - sig
    cond = (bar < 0) & (bar > bar.shift(1)) & (bar.shift(1) < bar.shift(2))
    return make(x, cond, low_of(x, 5), exit=cross_down(line, sig), target_r=3)


family(TR, "MACD histogram turn", "MACD ({fast}, {slow}) histogram turns [up]",
       "Histogram is [below|above] zero and turns [up]", "5-candle [low]", "3R target, or MACD crosses [below] signal",
       macd_turn, [{"fast": f, "slow": s, "signal": g} for f, s, g in ((12, 26, 9), (5, 35, 5), (8, 17, 9))])


def aroon(x, n):
    up, down = memo(x, ("aroon", n), lambda: ind.aroon(x.h, x.l, n))
    return make(x, cross_up(up, down) & (up > 70), atr_stop(x), exit=down > up)


family(TR, "Aroon settings", "Aroon ({n}) [bullish|bearish] cross", "Aroon [Up|Down] ({n}) takes the lead and is over 70",
       "2x ATR", "Aroon [Down|Up] takes the lead", aroon, [{"n": n} for n in (10, 14, 50)])


def vortex(x, n):
    plus, minus = memo(x, ("vortex", n), lambda: ind.vortex(x.h, x.l, x.c, n))
    return make(x, cross_up(plus, minus), atr_stop(x), exit=plus < minus)


family(TR, "Vortex settings", "Vortex ({n}) [bullish|bearish] cross", "[VI+|VI-] ({n}) crosses above [VI-|VI+]", "2x ATR",
       "[VI+|VI-] falls under [VI-|VI+]", vortex, [{"n": n} for n in (7, 21, 28)])


def trix(x, n):
    line, signal = memo(x, ("trix", n), lambda: ind.trix(x.c, n))
    return make(x, cross_up(line, signal), low_of(x, 10), exit=line < signal)


family(TR, "TRIX settings", "TRIX ({n}) [crossover|crossunder]", "TRIX ({n}) crosses [above] its signal line",
       "10-candle [low]", "TRIX [below] its signal line", trix, [{"n": n} for n in (9, 21)])


def slope_turn(x, n):
    _, slope = memo(x, ("linreg", n), lambda: ind.linreg(x.c, n))
    return make(x, cross_up(slope, 0), low_of(x, 10), exit=slope < 0)


family(TR, "Regression slope", "{n}-candle regression slope turns [up]",
       "The {n}-candle regression line starts [rising]", "10-candle [low]", "Its slope turns [negative]",
       slope_turn, [{"n": n} for n in (10, 20, 50, 100)])


def heikin_run(x, n):
    opened, closed, _ = memo(x, "heikin", lambda: ind.heikin_ashi(x.o, x.h, x.l, x.c))
    green = closed > opened
    run = green.astype(float).rolling(n).sum()
    return make(x, (run == n) & (run.shift(1) == n - 1) & ~green.shift(n, fill_value=True), low_of(x, n + 1), exit=~green)


family(TR, "Heikin Ashi run", "Heikin Ashi [green|red] run of {n}", "{n} [green|red] Heikin Ashi in a row after a [red|green] one",
       "[Low|High] of the run", "First [red|green] Heikin Ashi candle", heikin_run, [{"n": n} for n in (1, 3, 4)])


def chandelier(x, n, k):
    long_stop = high_of(x, n) - k * x.atr
    short_stop = low_of(x, n) + k * x.atr
    return make(x, cross_up(x.c, short_stop.shift(1)), long_stop, exit=x.c < long_stop.shift(1), trail=long_stop)


family(TR, "Chandelier exit", "Chandelier ({n}, {k}) turns [up]",
       "Close crosses [above] the {n}-candle [low] [+|-] {k} ATR", "Chandelier line (trails)",
       "Close [below] the {n}-candle [high] [-|+] {k} ATR", chandelier, [{"n": n, "k": k} for n, k in ((22, 3), (14, 2), (10, 3))])


def elder_impulse(x):
    line, sig = macd_of(x, 12, 26)
    bar, mean = line - sig, x.ema(13)
    both = (mean > mean.shift(1)) & (bar > bar.shift(1))
    return make(x, fresh(both), low_of(x, 5), exit=(mean < mean.shift(1)) & (bar < bar.shift(1)))


family(TR, "Elder impulse", "Elder impulse turns [green|red]", "13 EMA and MACD histogram both start [rising]",
       "5-candle [low]", "Both turn [down]", elder_impulse, [{}])


# ---------------------------------------------------------------- pullbacks

def average_touch(x, kind, n):
    line = average(x, kind, n)
    cond = ((x.c > x.sma(200)) if n < 100 else (line > line.shift(10))) & (x.l <= line) & (x.c > line) & (x.c > x.o)
    return make(x, cond, low_of(x, 5), target_r=2)


for kind in ("EMA", "SMA"):
    family(PB, f"Touch of the {kind}", f"Pullback to the {{n}} {kind}",
           f"[Uptrend|Downtrend], price touches the {{n}} {kind} and closes [green|red] back [above] it", "5-candle [low]",
           "2R target", partial(average_touch, kind=kind), [{"n": n} for n in (10, 20, 50, 100, 200)])


def lower_closes(x, n):
    down = (x.c < x.c.shift(1)).astype(float).rolling(n).sum() == n
    return make(x, down & (x.c > x.sma(200)), atr_stop(x), exit=x.c > x.sma(5), max_hold=7)


family(PB, "[Down|Up] closes in a trend", "{n} [lower|higher] closes [above|below] 200 SMA",
       "{n} [lower|higher] closes in a row, still [above] the 200 SMA", "2x ATR",
       "Close [above] 5 SMA, or after 7 candles", lower_closes, [{"n": n} for n in (2, 4, 5)])


def rsi_dip(x, n, level):
    return make(x, (rsi_of(x, n) < level) & (x.c > x.sma(200)), atr_stop(x, 3), exit=x.c > x.sma(5))


family(PB, "RSI [dip|bounce] in a trend", "RSI({n}) [under|over] [{level}|{other}] in [an uptrend|a downtrend]",
       "RSI({n}) [under|over] [{level}|{other}] while [above|below] the 200 SMA", "3x ATR", "Close [above|below] 5 SMA",
       rsi_dip, [{"n": n, "level": v, "other": 100 - v, "label": f"{n} · {v}"} for n, v in
                 ((2, 5), (2, 15), (2, 25), (3, 10), (3, 20), (4, 15), (4, 25), (5, 30), (7, 35), (14, 40))])


def new_low_buy(x, n):
    return make(x, (x.c < x.c.rolling(n).min().shift(1)) & (x.c > x.sma(200)), atr_stop(x, 3), exit=x.c > x.sma(5),
                max_hold=10)


family(PB, "N-candle [low|high] in a trend", "{n}-candle [low|high] close [above|below] 200 SMA",
       "[Lowest|Highest] close of {n} candles while [above] the 200 SMA",
       "3x ATR", "Close [above] 5 SMA, or after 10 candles", new_low_buy, [{"n": n} for n in (5, 7, 10, 20)])


# ---------------------------------------------------------------- momentum

def rsi_momentum(x, n, level):
    value = rsi_of(x, n)
    return threshold(x, value, level, level - 10, where=x.c > x.sma(50))


family(MO, "RSI [strength|weakness]", "RSI({n}) crosses [{level}|{other}]",
       "RSI({n}) crosses [above|below] [{level}|{other}] with price [above|below] 50 SMA", "10-candle [low]",
       "RSI [below|above] [{back}|{other_back}]", rsi_momentum,
       [{"n": n, "level": v, "other": 100 - v, "back": v - 10, "other_back": 110 - v, "label": f"{n} · {v}"}
        for n in (7, 9, 14, 21) for v in (50, 60, 70) if (n, v) != (14, 60)])


def roc_zero(x, n):
    change = x.gain(x.c / x.c.shift(n))
    return make(x, cross_up(change, 0), atr_stop(x), exit=change < 0)


family(MO, "Rate of change", "{n}-candle rate of change turns [positive]", "{n}-candle rate of change crosses [above] zero",
       "2x ATR", "It crosses back [below] zero",
       roc_zero, [{"n": n} for n in (5, 10, 20, 50, 100)])


def stoch_momentum(x, n, smooth):
    k, _ = memo(x, ("stochastic", n, smooth), lambda: ind.stochastic(x.h, x.l, x.c, n, smooth))
    return threshold(x, k, 80, 50)


family(MO, "Stochastic [strength|weakness]", "Stochastic ({n}, {smooth}) [over] [80|20]",
       "%K ({n}, {smooth}) crosses [above|below] [80|20]", "10-candle [low]", "%K back [below|above] 50", stoch_momentum,
       [{"n": n, "smooth": s} for n, s in ((9, 3), (14, 3), (21, 5))])


def stoch_rsi(x, n):
    k, d = memo(x, ("stochrsi", n), lambda: ind.stoch_rsi(x.c, n))
    return make(x, cross_up(k, d) & (k < 30), low_of(x, 5), exit=k > 80)


family(MO, "Stochastic RSI", "Stochastic RSI ({n}) [bullish|bearish] cross",
       "Stochastic RSI crosses its average [from under 30|from over 70]", "5-candle [low]", "Stochastic RSI [over 80|under 20]",
       stoch_rsi, [{"n": n} for n in (14, 21)])


def cci_of(x, n):
    return memo(x, ("cci", n), lambda: ind.cci(x.h, x.l, x.c, n))


def cci_break(x, n):
    return threshold(x, cci_of(x, n), 100, 0)


family(MO, "CCI [strength|weakness]", "CCI ({n}) breaks [+100|-100]", "CCI ({n}) crosses [above|below] [+100|-100]",
       "10-candle [low]", "CCI back [below|above] zero", cci_break, [{"n": n} for n in (10, 14, 20, 50)])


def cci_zero(x, n):
    return threshold(x, cci_of(x, n), 0, -50)


family(MO, "CCI zero line", "CCI ({n}) zero cross [up|down]", "CCI ({n}) crosses [above] zero", "10-candle [low]",
       "CCI [under -50|over +50]", cci_zero, [{"n": n} for n in (10, 20, 50)])


def williams_momentum(x, n):
    value = memo(x, ("williams", n), lambda: ind.williams_r(x.h, x.l, x.c, n))
    return threshold(x, value, -20, -50)


family(MO, "Williams %R [strength|weakness]", "Williams %R ({n}) [breakout|breakdown]",
       "%R ({n}) crosses [above -20|below -80]", "10-candle [low]", "%R back [below|above] -50", williams_momentum,
       [{"n": n} for n in (7, 14, 28)])


def awesome_of(x):
    return memo(x, "awesome", lambda: ind.awesome(x.h, x.l))


def awesome_zero(x):
    value = awesome_of(x)
    return make(x, cross_up(value, 0), atr_stop(x), exit=value < 0)


def awesome_saucer(x):
    value = awesome_of(x)
    cond = (value > 0) & (value.shift(2) > value.shift(1)) & (value > value.shift(1))
    return make(x, cond, low_of(x, 5), exit=value < 0, target_r=3)


def accelerator(x):
    value = awesome_of(x)
    change = value - value.rolling(5).mean()
    return make(x, cross_up(change, 0), atr_stop(x), exit=change < 0)


family(MO, "Awesome oscillator", "Awesome oscillator turns [positive]", "Awesome oscillator crosses [above] zero",
       "2x ATR", "It crosses back [below] zero", awesome_zero, [{}])
family(MO, "Awesome saucer", "Awesome oscillator saucer [buy|sell]",
       "Oscillator [positive], steps back for a candle, then turns [up]",
       "5-candle [low]", "3R target, or it crosses zero", awesome_saucer, [{}])
family(MO, "Accelerator oscillator", "Accelerator oscillator turns [positive]",
       "Accelerator oscillator crosses [above] zero", "2x ATR", "It crosses back [below] zero", accelerator, [{}])


def fisher(x, n):
    line = memo(x, ("fisher", n), lambda: ind.fisher(x.h, x.l, n))
    return crossing(x, line, line.shift(1), stop=low_of(x, 5), where=line < -1)


family(MO, "Fisher transform", "Fisher transform ({n}) turns [up]", "Fisher ({n}) turns [up] from [under -1|over +1]",
       "5-candle [low]", "Fisher turns [down]", fisher, [{"n": n} for n in (9, 21)])


def tsi_zero(x):
    value = memo(x, "tsi", lambda: ind.tsi(x.c))
    return make(x, cross_up(value, 0), atr_stop(x), exit=value < 0)


def tsi_signal(x):
    value = memo(x, "tsi", lambda: ind.tsi(x.c))
    return crossing(x, value, ind.ema(value, 7))


family(MO, "True strength index", "TSI zero cross [up|down]", "True strength index crosses [above] zero", "2x ATR",
       "It crosses back [below] zero", tsi_zero, [{}])
family(MO, "TSI signal line", "TSI signal [crossover|crossunder]", "TSI crosses [above] its 7 EMA", "10-candle [low]",
       "TSI crosses back [below] it", tsi_signal, [{}])


def kst_cross(x):
    line, signal = memo(x, "kst", lambda: ind.kst(x.c))
    return crossing(x, line, signal)


def coppock_turn(x):
    value = memo(x, "coppock", lambda: ind.coppock(x.c))
    cond = (value < 0) & (value > value.shift(1)) & (value.shift(1) <= value.shift(2))
    return make(x, cond, atr_stop(x, 3), exit=(value > 0) & (value < value.shift(1)))


family(MO, "Know Sure Thing", "KST [crossover|crossunder]", "Know Sure Thing crosses [above] its signal line",
       "10-candle [low]", "KST crosses back [below]", kst_cross, [{}])
family(MO, "Coppock curve", "Coppock curve turns [up]", "Coppock curve turns [up] while [below|above] zero", "3x ATR",
       "Curve turns [down] on the other side of zero", coppock_turn, [{}])


def dpo_zero(x, n):
    value = ind.dpo(x.c, n)
    return make(x, cross_up(value, 0), atr_stop(x), exit=value < 0)


family(MO, "Detrended price", "Detrended price ({n}) turns [positive]", "Detrended price oscillator ({n}) crosses [above] zero",
       "2x ATR", "It crosses back [below] zero", dpo_zero, [{"n": n} for n in (10, 20)])


def ultimate_of(x):
    return memo(x, "ultimate", lambda: ind.ultimate(x.h, x.l, x.c))


def ultimate_mid(x):
    return threshold(x, ultimate_of(x), 55, 45)


family(MO, "Ultimate oscillator [strength|weakness]", "Ultimate oscillator [over] [55|45]",
       "Ultimate oscillator crosses [above|below] [55|45]", "10-candle [low]", "It goes back [under 45|over 55]",
       ultimate_mid, [{}])


def elder_ray(x):
    mean = x.ema(13)
    power = x.l - mean
    cond = (mean > mean.shift(1)) & (power < 0) & (power > power.shift(1))
    return make(x, fresh(cond), low_of(x, 5), exit=mean < mean.shift(1))


family(MO, "Elder ray", "Elder ray [buy|sell]", "13 EMA [rising], [low|high] is [below|above] it but recovering",
       "5-candle [low]", "13 EMA turns [down]", elder_ray, [{}])


def balance(x):
    value = ((x.c - x.o) / (x.h - x.l).replace(0, np.nan)).fillna(0).rolling(14).mean()
    return make(x, cross_up(value, 0), atr_stop(x), exit=value < 0)


family(MO, "Balance of power", "Balance of power turns [positive]", "14-candle balance of power crosses [above] zero",
       "2x ATR", "It crosses back [below] zero", balance, [{}])


def vigor(x):
    line, signal = memo(x, "vigor", lambda: ind.vigor(x.o, x.h, x.l, x.c))
    return crossing(x, line, signal)


family(MO, "Relative vigor", "Relative vigor [crossover|crossunder]", "Relative vigor index crosses [above] its signal",
       "10-candle [low]", "It crosses back [below]", vigor, [{}])


# ---------------------------------------------------------------- mean reversion

def rsi_recover(x, n, level):
    value = rsi_of(x, n)
    return make(x, cross_up(value, level), low_of(x, 10), exit=value > 55)


family(MR, "RSI [oversold|overbought] turn", "RSI({n}) back [over|under] [{level}|{other}]",
       "RSI({n}) crosses back [above|below] [{level}|{other}]", "10-candle [low]", "RSI [above 55|below 45]", rsi_recover,
       [{"n": n, "level": v, "other": 100 - v, "label": f"{n} · {v}"}
        for n in (5, 7, 9, 14, 21) for v in (20, 30, 40) if (n, v) != (14, 30)])


def stochastic_low(x, n, smooth):
    k, d = memo(x, ("stochastic", n, smooth), lambda: ind.stochastic(x.h, x.l, x.c, n, smooth))
    return make(x, cross_up(k, d) & (k < 20), low_of(x, 5), exit=k > 80)


family(MR, "Stochastic [oversold|overbought] settings", "Stochastic ({n}, {smooth}) [bullish|bearish] cross",
       "%K ({n}, {smooth}) crosses %D [under 20|over 80]", "5-candle [low]", "%K [above 80|below 20]", stochastic_low,
       [{"n": n, "smooth": s} for n, s in ((5, 3), (9, 3), (21, 5))])


def band_bounce(x, n, k):
    mid = x.sma(n)
    edge = mid - k * x.c.rolling(n).std(ddof=0)
    cond = (x.c.shift(1) < edge.shift(1)) & (x.c > edge)
    return make(x, cond, x.times(x.l.rolling(2).min(), 0.999), exit=x.c >= mid)


family(MR, "Bollinger band [dip|bounce]", "Bollinger ({n}, {k}) [lower|upper] band return",
       "Close back inside the [lower|upper] band ({n}, {k})", "Signal candle [low]", "Close back at the middle band",
       band_bounce, [{"n": n, "k": k} for n, k in ((10, 1.5), (10, 2), (10, 2.5), (20, 1.5), (20, 2.5), (20, 3), (50, 2), (50, 2.5))])


def zscore(x, n, z):
    value = (x.c - x.sma(n)) / x.c.rolling(n).std(ddof=0).replace(0, np.nan)
    return make(x, fresh(value < -z), atr_stop(x, 3), exit=value > 0)


family(MR, "Z-score settings", "Z-score [-|+]{z} ({n})", "Price {z} standard deviations [below] its {n} average",
       "3x ATR", "Price back at the average", zscore,
       [{"n": n, "z": z} for n, z in ((10, 1.5), (10, 2), (10, 2.5), (20, 1.5), (20, 2.5), (50, 2), (50, 2.5))])


def stretched(x, n, percent):
    mean = x.sma(n)
    cond = (x.c < x.times(mean, 1 - x.pct(percent / 100))) & (x.c > x.o)
    return make(x, cond, x.times(low_of(x, 3), 0.995), exit=x.c >= mean)


family(MR, "Far [below|above] the average", "{percent}% [below|above] the {n} SMA",
       "[Green|Red] candle {percent}% or more [below] the {n} SMA (smaller on small candles)", "3-candle [low]",
       "Close back at the {n} SMA", stretched,
       [{"n": n, "percent": p, "label": f"{n} · {p}%"} for n, p in ((20, 3), (20, 5), (20, 8), (50, 8), (50, 12), (200, 15))])


def falls(x, n):
    down = (x.c < x.c.shift(1)).astype(float).rolling(n).sum() == n
    return make(x, down, atr_stop(x, 3), exit=x.c > x.h.shift(1), max_hold=7)


family(MR, "[Down|Up] closes in a row", "{n} [lower|higher] closes in a row", "{n} [lower|higher] closes, any trend",
       "3x ATR", "Close [above] the previous [high], or after 7 candles", falls, [{"n": n} for n in (3, 4, 5, 7)])


def bar_strength(x, level):
    return make(x, strength(x) < level / 100, atr_stop(x, 3), exit=x.c > x.h.shift(1), max_hold=7)


family(MR, "Internal bar strength", "Close in the [bottom|top] {level}% of the candle",
       "Close in the [bottom|top] {level}% of the candle, any trend", "3x ATR",
       "Close [above] the previous [high], or after 7 candles", bar_strength, [{"level": v} for v in (5, 10, 20, 30)])


def cci_return(x, n, level):
    value = cci_of(x, n)
    return make(x, cross_up(value, -level), low_of(x, 10), exit=value > 100)


family(MR, "CCI [oversold|overbought] settings", "CCI ({n}) back [over -{level}|under +{level}]",
       "CCI ({n}) crosses back [above -{level}|below +{level}]", "10-candle [low]", "CCI [above +100|below -100]", cci_return,
       [{"n": n, "level": v, "label": f"{n} · {v}"} for n, v in ((10, 100), (50, 100), (20, 150), (20, 200))])


def williams_return(x, n, level):
    value = memo(x, ("williams", n), lambda: ind.williams_r(x.h, x.l, x.c, n))
    return make(x, cross_up(value, -level), low_of(x, 10), exit=value > -30)


family(MR, "Williams %R [oversold|overbought] settings", "Williams %R ({n}) leaves [-{level}|-{other}]",
       "%R ({n}) crosses back [above -{level}|below -{other}]", "10-candle [low]", "%R [above -30|below -70]",
       williams_return, [{"n": n, "level": v, "other": 100 - v, "label": f"{n} · -{v}"}
                         for n, v in ((7, 80), (14, 80), (28, 80), (14, 90))])


def connors(x, level):
    value = memo(x, "connors", lambda: ind.connors_rsi(x.c))
    return make(x, (value < level) & (x.c > x.sma(200)), atr_stop(x, 3), exit=value > 60)


family(MR, "Connors RSI", "Connors RSI [under|over] [{level}|{other}]",
       "Connors RSI [under|over] [{level}|{other}] while [above|below] 200 SMA", "3x ATR", "Connors RSI back past the middle",
       connors, [{"level": v, "other": 100 - v, "label": str(v)} for v in (10, 20, 30)])


def keltner_back(x, n, k):
    mid = x.ema(n)
    return make(x, cross_up(x.c, mid - k * x.atr), low_of(x, 3), exit=x.c >= mid)


family(MR, "Keltner band [dip|bounce]", "Keltner ({n}, {k} ATR) [lower|upper] band return",
       "Close back inside the {n} EMA [-|+] {k} ATR", "3-candle [low]", "Close back at the {n} EMA", keltner_back,
       [{"n": n, "k": k} for n, k in ((10, 1.5), (20, 1.5), (20, 3), (50, 2), (50, 3))])


def ultimate_low(x):
    value = ultimate_of(x)
    return make(x, cross_up(value, 35), low_of(x, 10), exit=value > 60)


family(MR, "Ultimate oscillator [oversold|overbought]", "Ultimate oscillator back [over 35|under 65]",
       "Ultimate oscillator crosses back [above 35|below 65]", "10-candle [low]", "It passes [60|40]", ultimate_low, [{}])


def cmo_return(x, n):
    value = memo(x, ("cmo", n), lambda: ind.cmo(x.c, n))
    return make(x, cross_up(value, -50), low_of(x, 10), exit=value > 0)


family(MR, "Chande momentum [oversold|overbought]", "Chande momentum ({n}) back [over -50|under +50]",
       "Chande momentum ({n}) crosses back [above -50|below +50]", "10-candle [low]", "It gets [above|below] zero",
       cmo_return, [{"n": n} for n in (9, 14, 20)])


# ---------------------------------------------------------------- volume

def obv_cross(x, n):
    total = memo(x, "obv", lambda: ind.obv(x.c, x.v))
    return crossing(x, total, ind.ema(total, n), stop=atr_stop(x))


family(VOL, "On-balance volume", "OBV crosses [above] its {n} EMA", "On-balance volume crosses [above] its {n} EMA",
       "2x ATR", "It crosses back [below]", obv_cross, [{"n": n} for n in (10, 20, 50)])


def cmf_zero(x, n):
    value = memo(x, ("cmf", n), lambda: ind.cmf(x.h, x.l, x.c, x.v, n))
    return make(x, cross_up(value, 0), atr_stop(x), exit=value < 0)


family(VOL, "Money flow zero line", "Chaikin money flow ({n}) turns [positive]",
       "CMF ({n}) crosses [above] zero", "2x ATR", "CMF back [below] zero", cmf_zero, [{"n": n} for n in (10, 20, 50)])


def mfi_of(x, n):
    return memo(x, ("mfi", n), lambda: ind.mfi(x.h, x.l, x.c, x.v, n))


def mfi_return(x, n, level):
    value = mfi_of(x, n)
    return make(x, cross_up(value, level), low_of(x, 10), exit=value > 60)


family(VOL, "Money Flow Index [oversold|overbought]", "MFI({n}) back [over|under] [{level}|{other}]",
       "MFI ({n}) crosses back [above|below] [{level}|{other}]", "10-candle [low]", "MFI [above 60|below 40]", mfi_return,
       [{"n": n, "level": v, "other": 100 - v, "label": f"{n} · {v}"} for n, v in ((7, 20), (7, 30), (14, 30), (21, 30))])


def mfi_momentum(x, n):
    return threshold(x, mfi_of(x, n), 55, 45)


family(VOL, "Money Flow Index [strength|weakness]", "MFI({n}) [over] [55|45]", "MFI ({n}) crosses [above|below] [55|45]",
       "10-candle [low]", "MFI back [under 45|over 55]", mfi_momentum, [{"n": n} for n in (10, 14, 20)])


def surge(x, times):
    cond = (x.v >= times * x.avg_volume(20)) & (x.c > x.o) & (strength(x) > 0.7)
    return make(x, cond, x.l, target_r=2, max_hold=20)


family(VOL, "Volume surge candle", "{times}x volume [green|red] candle",
       "{times}x average volume on a [green|red] candle closing near its [high]", "Candle [low]",
       "2R target, or after 20 candles", surge, [{"times": t} for t in (2, 4, 5)])


def trend_line(x, key, fn, n):
    value = memo(x, key, fn)
    return crossing(x, value, ind.ema(value, n), stop=atr_stop(x))


def pvt(x):
    return trend_line(x, "pvt", lambda: (ind.change(x.c).fillna(0) * x.v).cumsum(), 20)


def eom(x):
    value = memo(x, "eom", lambda: ind.ease_of_movement(x.h, x.l, x.v))
    return make(x, cross_up(value, 0), atr_stop(x), exit=value < 0)


def klinger(x):
    line, signal = memo(x, "klinger", lambda: ind.klinger(x.h, x.l, x.c, x.v))
    return crossing(x, line, signal, stop=atr_stop(x))


def chaikin_osc(x):
    total = memo(x, "adline", lambda: ind.money_flow_volume(x.h, x.l, x.c, x.v).cumsum())
    value = ind.ema(total, 3) - ind.ema(total, 10)
    return make(x, cross_up(value, 0), atr_stop(x), exit=value < 0)


def quiet_trend(x):
    return trend_line(x, "nvi", lambda: ind.negative_volume(x.c, x.v), 50)


family(VOL, "Price volume trend", "Price volume trend [crossover|crossunder]", "Price-volume trend crosses [above] its 20 EMA",
       "2x ATR", "It crosses back [below]", pvt, [{}])
family(VOL, "Ease of movement", "Ease of movement turns [positive]", "14-candle ease of movement crosses [above] zero",
       "2x ATR", "It crosses back [below] zero", eom, [{}])
family(VOL, "Klinger oscillator", "Klinger [crossover|crossunder]", "Klinger volume line crosses [above] its signal",
       "2x ATR", "It crosses back [below]", klinger, [{}])
family(VOL, "Chaikin oscillator", "Chaikin oscillator turns [positive]", "3/10 oscillator of the A/D line crosses [above] zero",
       "2x ATR", "It crosses back [below] zero", chaikin_osc, [{}])
family(VOL, "Quiet-day trend", "Quiet-candle volume index [crossover|crossunder]",
       "Index of quieter candles' price changes crosses [above] its 50 EMA", "2x ATR", "It crosses back [below]",
       quiet_trend, [{}])


def vwma_over(x, n):
    return crossing(x, average(x, "VWMA", n), x.sma(n))


family(VOL, "VWMA against SMA", "VWMA/SMA {n} [crossover|crossunder]", "{n} VWMA crosses [above] the {n} SMA",
       "10-candle [low]", "VWMA crosses back [below]", vwma_over, [{"n": n} for n in (10, 50)])


def force(x, n):
    value = memo(x, ("force", n), lambda: ind.ema(x.c.diff() * x.v, n))
    return make(x, cross_up(value, 0) & (x.c > x.sma(50)), atr_stop(x), exit=value < 0)


family(VOL, "Force index settings", "Force index ({n}) turns [positive]",
       "Force index ({n}) crosses [above] zero, price [above] 50 SMA", "2x ATR", "Force index [below] zero", force,
       [{"n": n} for n in (2, 20, 50)])


# ---------------------------------------------------------------- candlestick patterns

def parts(x, back=0):
    """open, high, low, close, body size and candle size, `back` candles ago."""
    o, h, l, c = (s.shift(back) for s in (x.o, x.h, x.l, x.c))
    return o, h, l, c, (c - o).abs(), h - l


def near_low(x):
    return x.l.rolling(3).min() <= x.times(x.l.rolling(20).min(), 1 + x.pct(0.02))


def uptrend(x):
    return x.c > x.sma(50)


def long_body(x, back=0):
    body, size = parts(x, back)[4:]
    return (body >= 0.6 * size) & (size >= x.atr.shift(back + 1))


def three_inside(x):
    o2, _, _, c2, _, _ = parts(x, 2)
    o1, _, _, c1, _, _ = parts(x, 1)
    return (c2 < o2) & (c1 > o1) & (o1 > c2) & (c1 < o2) & (x.c > o2) & near_low(x)


def three_outside(x):
    o2, _, _, c2, _, _ = parts(x, 2)
    o1, _, _, c1, _, _ = parts(x, 1)
    return (c2 < o2) & (c1 > o1) & (o1 <= c2) & (c1 >= o2) & (x.c > c1) & near_low(x)


def kicker(x):
    o1, _, _, c1, _, _ = parts(x, 1)
    return (c1 < o1) & (x.o > o1) & (x.c > x.o) & long_body(x)


def belt_hold(x):
    return (x.o - x.l <= 0.05 * (x.h - x.l)) & (x.c > x.o) & long_body(x) & near_low(x)


def counterattack(x):
    o1, _, _, c1, _, _ = parts(x, 1)
    return (c1 < o1) & long_body(x, 1) & (x.o < c1) & (x.c > x.o) & ((x.c - c1).abs() <= 0.1 * x.atr) & near_low(x)


def abandoned_baby(x):
    o2, _, l2, c2, _, _ = parts(x, 2)
    _, h1, _, _, body1, size1 = parts(x, 1)
    return (c2 < o2) & (body1 <= 0.15 * size1) & (h1 < l2) & (x.l > h1) & (x.c > x.o)


def rising_three(x):
    o4, h4, l4, c4, _, _ = parts(x, 4)
    inside = True
    for back in (1, 2, 3):
        _, h, l, _, body, _ = parts(x, back)
        inside = inside & (h <= h4) & (l >= l4)
    return (c4 > o4) & long_body(x, 4) & inside & (x.c.shift(1) < c4) & (x.c > x.o) & (x.c > h4)


def separating(x):
    o1, _, _, c1, _, _ = parts(x, 1)
    return (c1 < o1) & ((x.o - o1).abs() <= 0.1 * x.atr) & (x.c > x.o) & long_body(x) & uptrend(x)


def tasuki(x):
    o2, h2, _, c2, _, _ = parts(x, 2)
    o1, _, l1, c1, _, _ = parts(x, 1)
    return (c2 > o2) & (c1 > o1) & (l1 > h2) & (x.c < x.o) & (x.o < c1) & (x.c > h2) & uptrend(x)


def doji_star(x):
    o2, _, _, c2, _, _ = parts(x, 2)
    _, h1, _, c1, body1, size1 = parts(x, 1)
    return (c2 < o2) & long_body(x, 2) & (body1 <= 0.1 * size1) & (c1 < c2) & (x.c > x.o) & (x.c > (o2 + c2) / 2) & near_low(x)


def homing_pigeon(x):
    o1, _, _, c1, _, _ = parts(x, 1)
    return (c1 < o1) & long_body(x, 1) & (x.c < x.o) & (x.o < o1) & (x.c > c1) & near_low(x)


def matching_low(x):
    o1, _, _, c1, _, _ = parts(x, 1)
    return (c1 < o1) & (x.c < x.o) & ((x.c - c1).abs() <= 0.05 * x.atr) & near_low(x)


def stick_sandwich(x):
    o2, _, _, c2, _, _ = parts(x, 2)
    o1, _, l1, c1, _, _ = parts(x, 1)
    return (c2 < o2) & (c1 > o1) & (l1 > c2) & (x.c < x.o) & ((x.c - c2).abs() <= 0.1 * x.atr) & near_low(x)


def ladder_bottom(x):
    cond = near_low(x) & (x.c > x.o) & (x.o > x.o.shift(1))
    for back in (2, 3, 4):
        o, _, _, c, _, _ = parts(x, back)
        cond = cond & (c < o) & (c < x.c.shift(back + 1))
    o, h, _, c, _, _ = parts(x, 1)
    return cond & (c < o) & (h > o + 0.2 * x.atr)


def three_line_strike(x):
    cond = True
    for back in (1, 2, 3):
        o, _, _, c, _, _ = parts(x, back)
        cond = cond & (c < o)
    return (cond & (x.c.shift(1) < x.c.shift(2)) & (x.c.shift(2) < x.c.shift(3)) & (x.o <= x.c.shift(1))
            & (x.c >= x.o.shift(3)) & near_low(x))


def pin_bar(x):
    lower = pd.concat([x.o, x.c], axis=1).min(axis=1) - x.l
    size = x.h - x.l
    return (lower >= 0.66 * size) & (size >= x.atr.shift(1)) & near_low(x)


def island(x):
    _, h2, l2, _, _, _ = parts(x, 2)
    _, h1, _, _, _, _ = parts(x, 1)
    return (h1 < l2) & (x.l > h1) & (x.c > x.o) & near_low(x)


def long_doji(x):
    body, size = (x.c - x.o).abs(), x.h - x.l
    return (body <= 0.1 * size) & (size >= 1.5 * x.atr.shift(1)) & near_low(x)


def window_up(x):
    return (x.l > x.h.shift(1)) & (x.c > x.o) & uptrend(x)


def two_green(x):
    o2, _, _, c2, _, _ = parts(x, 2)
    o1, _, _, c1, _, _ = parts(x, 1)
    return (c2 < o2) & (c1 > o1) & (x.c > x.o) & (x.c > o2) & (c1 < o2) & near_low(x)


def higher_close_run(x):
    cond = True
    for back in range(5):
        cond = cond & (x.c.shift(back) > x.c.shift(back + 1)) & (x.l.shift(back) > x.l.shift(back + 1))
    return cond


PATTERNS = [
    (three_inside, "Three inside [up|down]", "Harami, then a third candle that closes [above] the first"),
    (three_outside, "Three outside [up|down]", "Engulfing candle, then a further [higher|lower] close"),
    (kicker, "[Bullish|Bearish] kicker", "A long [green|red] candle that gaps past the previous [red|green] open"),
    (belt_hold, "[Bullish|Bearish] belt hold", "Long [green|red] candle opening at its [low] after a move the other way"),
    (counterattack, "[Bullish|Bearish] counterattack", "Gap the wrong way, then a close level with the previous close"),
    (abandoned_baby, "Abandoned baby [bottom|top]", "A doji left alone by gaps on both sides"),
    (rising_three, "[Rising|Falling] three methods", "Long [green|red] candle, three small ones inside it, then a new [high]"),
    (separating, "[Bullish|Bearish] separating lines", "Same open as the previous [red|green] candle, then a long [green|red] one"),
    (tasuki, "[Upside|Downside] tasuki gap", "Gap [up], then a pullback candle that does not close the gap"),
    (doji_star, "[Morning|Evening] doji star", "Long [red|green] candle, a doji beyond it, then a strong [green|red] candle"),
    (homing_pigeon, "[Homing pigeon|Descending hawk]", "Small [red|green] candle inside a long [red|green] one, after a move"),
    (matching_low, "Matching [low|high]", "Two [red|green] candles closing at the same price at a [low]"),
    (stick_sandwich, "[Stick sandwich|Bearish sandwich]", "[Red, green, red|Green, red, green] with the outer closes level"),
    (ladder_bottom, "Ladder [bottom|top]", "Three [falling|rising] candles, one with a wick, then a [green|red] one"),
    (three_line_strike, "[Three line strike|Bearish three line strike]", "Three [red|green] candles all taken back by one [green|red] candle"),
    (pin_bar, "[Bullish|Bearish] pin bar", "Long [lower|upper] wick at a [low]"),
    (island, "Island reversal [bottom|top]", "Gap one way and then gap back, leaving an island"),
    (long_doji, "Long doji at a [low|high]", "Wide candle with almost no body at a [low]"),
    (window_up, "Gap [up|down] window", "Whole candle [above|below] the previous one, in [an uptrend|a downtrend]"),
    (two_green, "Two [green|red] after a [red|green]", "[Red|Green] candle then two [green|red] ones that take it back"),
    (higher_close_run, "Five [rising|falling] candles", "Five [higher|lower] closes with [higher lows|lower highs]"),
]


def pattern(x, find, mode):
    cond = find(x).fillna(False) if find is not None else None
    if mode == "trend":
        cond = cond & (x.c > x.sma(200))
    elif mode == "volume":
        cond = cond & (x.v >= 1.5 * x.avg_volume(20))
    return make(x, cond, low_of(x, 3), trigger=x.h, target_r=2, max_hold=20)


for find, title, words in PATTERNS:
    family(CS, title, f"{title} ({{kind}})", f"{words}{{extra}}; next candle crosses its [high]", "3-candle [low]", "2R target, or after 20 candles",
           partial(pattern, find=find),
           [{"mode": "plain", "label": "Plain", "kind": "plain", "extra": ""},
            {"mode": "trend", "label": "With trend", "kind": "with trend", "extra": ", with price past the 200 SMA"},
            {"mode": "volume", "label": "With volume", "kind": "with volume", "extra": ", on 1.5x volume"}])


# ---------------------------------------------------------------- chart patterns

def swing_break(x, shape, k=5):
    """Close above the last swing high when the recent swings form `shape`."""
    o, h, l, c = x.arrays
    entry, stop, target = x.false(), x.blank(), x.blank()
    for t, highs, lows in x.walk(k):
        if t < 1 or len(highs) < 2 or len(lows) < 2:
            continue
        h1, h2, l1, l2 = highs[-2][2], highs[-1][2], lows[-2][2], lows[-1][2]
        if not (c[t] > h2 >= c[t - 1]) or t - min(highs[-2][1], lows[-2][1]) > 120:
            continue
        if shape == "triangle" and not (h2 < h1 and l2 > l1):
            continue
        if shape == "wedge" and not (h2 < h1 and l2 < l1 and (h1 - h2) > (l1 - l2)):
            continue
        if shape == "rectangle" and not (abs(h2 / h1 - 1) <= x.pct(0.02) and abs(l2 / l1 - 1) <= x.pct(0.02)):
            continue
        if shape == "onetwothree" and not (l2 > l1 and lows[-2][1] < highs[-1][1] < lows[-1][1]):
            continue
        entry[t], stop[t], target[t] = True, l2, c[t] + max(h1, h2) - min(l1, l2)
    return make(x, entry, stop, target=target)


for shape, title, words in (
        ("triangle", "Symmetrical triangle", "[Lower highs and higher lows|Higher lows and lower highs], then a close [above] the last swing [high]"),
        ("wedge", "[Falling|Rising] wedge", "Swings narrowing while [falling|rising], then a close [above] the last swing [high]"),
        ("rectangle", "Rectangle [breakout|breakdown]", "Two level swing highs and lows, then a close past the [top|bottom]"),
        ("onetwothree", "1-2-3 reversal [up|down]", "[Low|High], [high|low], [higher low|lower high], then a close past point two")):
    family(CH, title, title, words, "Last swing [low]", "Pattern height added", partial(swing_break, shape=shape), [{}])


def rounding(x, n):
    o, h, l, c = x.arrays
    left = x.h.shift(n * 2 // 3).rolling(n // 3).max()
    lowest = x.l.rolling(n).min()
    middle = x.l.shift(n // 3).rolling(n // 3).min()
    cond = (middle <= x.times(lowest, 1.001)) & (x.gain(left / lowest) >= x.pct(0.08)) & cross_up(x.c, left)
    return make(x, cond, x.l.rolling(n // 4).min(), target=x.c + (left - lowest))


family(CH, "Rounding [bottom|top]", "Rounding [bottom|top] ({n})",
       "A saucer over {n} candles, then a close past its [left rim]".replace("[left rim]", "left rim"),
       "[Low|High] of the right side", "Depth of the saucer added", rounding, [{"n": n} for n in (30, 60, 120)])


def v_reversal(x, n):
    fall = x.c.shift(n) - x.c.rolling(n).min()
    cond = (fall >= 3 * x.atr) & cross_up(x.c, x.c.shift(n)) & near_low(x).shift(n // 2, fill_value=False)
    return make(x, cond, low_of(x, n), target_r=2)


family(CH, "V reversal", "V reversal [up|down] ({n})", "A sharp [fall|rise] of 3 ATR fully [recovered|given back] within {n} candles",
       "[Low|High] of the V", "2R target", v_reversal, [{"n": n} for n in (5, 10, 15)])


def small_flag(x, n):
    pole = x.c.shift(n) - x.c.shift(n + 8)
    pause = x.h.rolling(n).max().shift(1) - x.l.rolling(n).min().shift(1)
    cond = (pole >= 3 * x.atr) & (pause <= pole * 0.5) & (x.c > x.hh(n))
    return make(x, fresh(cond), x.ll(n), target=x.c + pole)


family(CH, "Short flag [breakout|breakdown]", "{n}-candle flag after a strong [rise|fall]",
       "A 3 ATR [rise|fall], {n} quiet candles, then a close past them", "Other side of the flag", "Pole height added",
       small_flag, [{"n": n} for n in (3, 5, 8)])


# ---------------------------------------------------------------- calendar (daily chart)

def weekday_trade(x, day):
    today = pd.Series(x.dates.day_of_week, index=x.dates)
    return make(x, today == (day - 1) % 5, x.times(x.c, 0.95), max_hold=1)      # signal the close before


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
family(CAL, "One day of the week", "[Buy|Short] {label} only", "[Buy|Short] at {label}'s open", "5% [below|above]",
       "Next day's open", weekday_trade, [{"day": i, "label": name} for i, name in enumerate(DAYS)], tfs=DAILY,
       note="Holidays shift the days")


def month_of_year(x, month):
    now = pd.Series(x.dates.month, index=x.dates)
    first = now != now.shift(1)
    return make(x, first & (now == month), x.times(x.c, 0.85), exit=first & (now == month % 12 + 1))


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
family(CAL, "One month of the year", "[Buy|Short] for {label}", "[Buy|Short] on the second trading day of {label}",
       "15% [below|above]", "Second trading day of the next month", month_of_year,
       [{"month": i + 1, "label": name} for i, name in enumerate(MONTHS)], tfs=DAILY)


def late_month(x, start, leave):
    day = x.dates.day
    month = x.dates.year * 12 + x.dates.month
    count = pd.Series(1, index=x.dates).groupby(month).cumsum()
    return make(x, fresh(pd.Series(day >= start, index=x.dates)), x.times(x.c, 0.95), exit=count == leave)


family(CAL, "Turn of the month settings", "[Buy|Short] the turn of the month: {start}th to day {leave}",
       "[Buy|Short] on the first close on or after the {start}th", "5% [below|above]",
       "After trading day {leave} of the next month", late_month,
       [{"start": s, "leave": d, "label": f"{s}th / day {d}"} for s, d in ((20, 3), (22, 3), (25, 5), (28, 2), (28, 5))],
       tfs=DAILY)
