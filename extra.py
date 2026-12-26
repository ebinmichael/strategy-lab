"""More strategies that work on candles of any size. "Day" and "20-day" mean candles here."""
import numpy as np
import pandas as pd

import indicators as ind
from registry import DAILY, LONG, rule
from strategies import _zone_retests, cross_down, cross_up, fresh, make, month_start, swing_target

BO, TR, PB, MR, MO, VOL, PA, SM, CAL = (
    "Breakouts", "Trend following", "Pullbacks", "Mean reversion", "Momentum", "Volume",
    "Price action", "Smart money", "Calendar & events")


def low_of(x, n):
    return x.l.rolling(n).min()


def atr_stop(x, k=2):
    return x.c - k * x.atr


def closing_strength(x):
    """Where the close sits inside the candle: 0 at the low, 1 at the high."""
    return (x.c - x.l) / (x.h - x.l).replace(0, np.nan)


def near_low(x):
    return x.l.rolling(3).min() <= x.times(x.l.rolling(20).min(), 1 + x.pct(0.02))


def empty(x):
    return x.false(), x.blank(), x.blank()


# ---------------------------------------------------------------- breakouts

def _narrow_range(x, n):
    size = x.h - x.l
    return make(x, (size <= size.rolling(n).min()) & (x.c > x.sma(50)), x.l, trigger=x.h, target_r=2)


@rule(44, "NR4 breakout", BO, "Smallest candle of the last 4, above 50 SMA; next candle crosses its high",
      "Low of the narrow candle", "2R target")
def nr4(x):
    return _narrow_range(x, 4)


@rule(45, "NR7 breakout", BO, "Smallest candle of the last 7, above 50 SMA; next candle crosses its high",
      "Low of the narrow candle", "2R target")
def nr7(x):
    return _narrow_range(x, 7)


@rule(46, "Tight range breakout", BO, "Last 10 candles span 3 ATR or less, then a close above them",
      "Low of the range", "2R target")
def tight_range(x):
    cond = (x.c > x.hh(10)) & (x.hh(10) - x.ll(10) <= 3 * x.atr.shift(1))
    return make(x, fresh(cond), x.ll(10), target_r=2)


@rule(47, "Ascending triangle", BO, "Two swing highs at one level and a higher low, then a close above the top",
      "Last swing low", "Triangle height added to the breakout")
def ascending_triangle(x):
    o, h, l, c = x.arrays
    entry, stop, target = empty(x)
    for t, highs, lows in x.walk(3):
        if t < 1 or len(highs) < 2 or len(lows) < 2:
            continue
        top = max(highs[-1][2], highs[-2][2])
        flat = abs(highs[-1][2] / highs[-2][2] - 1) <= x.pct(0.015)
        if flat and lows[-1][2] > lows[-2][2] and c[t] > top >= c[t - 1]:
            entry[t], stop[t], target[t] = True, lows[-1][2], c[t] + top - lows[-2][2]
    return make(x, entry, stop, target=target)


def _bands(x):
    mid = x.sma(20)
    return mid, x.c.rolling(20).std(ddof=0)


@rule(48, "Bollinger squeeze breakout", BO, "Bands at their narrowest in 100 candles, then a close above the upper band",
      "20 SMA", "Close below 20 SMA")
def squeeze_breakout(x):
    mid, spread = _bands(x)
    width = 4 * spread / mid.abs()
    squeezed = (width <= width.rolling(100).min() * 1.05).astype(float)
    cond = (squeezed.rolling(5).max().shift(1) == 1) & (x.c > mid + 2 * spread)
    return make(x, fresh(cond), mid, exit=x.c < mid)


@rule(49, "Bollinger upper band breakout", BO, "Close crosses above the upper band (20, 2)",
      "20 SMA", "Close below 20 SMA")
def upper_band(x):
    mid, spread = _bands(x)
    return make(x, cross_up(x.c, mid + 2 * spread), mid, exit=x.c < mid)


@rule(50, "Keltner channel breakout", BO, "Close above 20 EMA + 2 ATR", "20 EMA", "Close below 20 EMA")
def keltner_breakout(x):
    return make(x, fresh(x.c > x.ema(20) + 2 * x.atr), x.ema(20), exit=x.c < x.ema(20))


@rule(51, "TTM squeeze", BO, "Bollinger bands move back outside the Keltner channel with price above 20 SMA",
      "2x ATR", "Close below 20 EMA")
def ttm_squeeze(x):
    mid, spread = _bands(x)
    squeeze = 2 * spread < 1.5 * x.atr
    released = squeeze.shift(1, fill_value=False) & ~squeeze
    return make(x, released & (x.c > mid), atr_stop(x), exit=x.c < x.ema(20))


@rule(52, "All-time high breakout", BO, "Close above every earlier high in the data (after one year)",
      "2x ATR", "Close below 50 SMA", tfs=LONG)
def all_time_high(x):
    warm = pd.Series(np.arange(x.n) >= x.year, index=x.dates)
    return make(x, fresh(x.c > x.h.cummax().shift(1)) & warm, atr_stop(x), exit=x.c < x.sma(50))


@rule(53, "ATR volatility breakout", BO, "Close jumps more than 1.5 ATR above the previous close",
      "2x ATR", "2R target, or after 10 candles")
def atr_breakout(x):
    cond = x.c > x.c.shift(1) + 1.5 * x.atr.shift(1)
    return make(x, cond, atr_stop(x), target_r=2, max_hold=10)


@rule(54, "Breakout and retest", BO, "20-candle high is broken, price comes back to it and holds",
      "1 ATR below the level", "2R target")
def breakout_retest(x):
    o, h, l, c = x.arrays
    level_before, atr = x.hh(20).to_numpy(), x.atr.to_numpy()
    entry, stop, _ = empty(x)
    pending = None
    for t in range(21, x.n):
        if pending:
            level, since = pending
            if t - since > 10 or c[t] < x.times(level, 1 - x.pct(0.02)):
                pending = None
            elif l[t] <= x.times(level, 1 + x.pct(0.005)) and c[t] > level:
                entry[t], stop[t], pending = True, level - atr[t], None
                continue
        if not pending and c[t] > level_before[t] and not c[t - 1] > level_before[t - 1]:
            pending = (level_before[t], t)
    return make(x, entry, stop, target_r=2)


@rule(55, "Flat base breakout", BO, "20%+ advance, then a 25-candle base under 12% deep, then a close above it",
      "Low of the base, at most 8%", "Close below 50 SMA", tfs=LONG)
def flat_base(x):
    top, floor = x.hh(25), x.ll(25)
    cond = (((top - floor) / top.abs() <= x.pct(0.12)) & (x.gain(x.c.shift(25) / x.c.shift(75)) >= x.pct(0.20))
            & (x.c > top))
    return make(x, fresh(cond), floor, exit=x.c < x.sma(50), max_stop=x.pct(0.08))


# ---------------------------------------------------------------- trend

@rule(56, "EMA 9/21 crossover", TR, "9 EMA crosses above 21 EMA", "10-candle low", "9 EMA crosses below 21 EMA")
def ema_cross(x):
    return make(x, cross_up(x.ema(9), x.ema(21)), low_of(x, 10), exit=cross_down(x.ema(9), x.ema(21)))


@rule(57, "Triple EMA (8, 21, 55)", TR, "8 EMA above 21 above 55, and price above 8 EMA",
      "2x ATR", "8 EMA falls below 21 EMA")
def triple_ema(x):
    a, b, c = x.ema(8), x.ema(21), x.ema(55)
    return make(x, fresh((a > b) & (b > c) & (x.c > a)), atr_stop(x), exit=a < b)


@rule(58, "MACD crossover", TR, "MACD line crosses above its signal line", "10-candle low",
      "MACD crosses below the signal line")
def macd_cross(x):
    line, signal = ind.macd(x.c)
    return make(x, cross_up(line, signal), low_of(x, 10), exit=cross_down(line, signal))


@rule(59, "MACD zero line", TR, "MACD line crosses above zero", "2x ATR", "MACD falls below zero")
def macd_zero(x):
    line, _ = ind.macd(x.c)
    return make(x, cross_up(line, 0), atr_stop(x), exit=line < 0)


@rule(60, "200 SMA crossover", TR, "Close crosses above the 200 SMA", "2x ATR", "Close below the 200 SMA")
def price_cross_200(x):
    return make(x, cross_up(x.c, x.sma(200)), atr_stop(x), exit=x.c < x.sma(200))


@rule(61, "Heikin Ashi reversal", TR, "Two green Heikin Ashi candles after a red one, the second with no lower wick",
      "3-candle low", "First red Heikin Ashi candle")
def heikin(x):
    opened, closed, low = ind.heikin_ashi(x.o, x.h, x.l, x.c)
    green = closed > opened
    cond = (green & green.shift(1, fill_value=False) & ~green.shift(2, fill_value=True)
            & (low >= x.times(opened, 0.9999)))
    return make(x, cond, low_of(x, 3), exit=~green)


@rule(62, "Hull moving average turn", TR, "20 Hull average turns upward", "10-candle low", "Hull average turns down")
def hull_turn(x):
    line = ind.hma(x.c, 20)
    up = line > line.shift(1)
    cond = up & ~up.shift(1, fill_value=False) & line.shift(2).notna()
    return make(x, cond, low_of(x, 10), exit=(line < line.shift(1)))


@rule(63, "Aroon crossover", TR, "Aroon Up crosses above Aroon Down and is over 70", "2x ATR",
      "Aroon Down above Aroon Up")
def aroon_cross(x):
    up, down = ind.aroon(x.h, x.l)
    return make(x, cross_up(up, down) & (up > 70), atr_stop(x), exit=down > up)


@rule(64, "Vortex crossover", TR, "VI+ crosses above VI-", "2x ATR", "VI+ falls below VI-")
def vortex_cross(x):
    plus, minus = ind.vortex(x.h, x.l, x.c)
    return make(x, cross_up(plus, minus), atr_stop(x), exit=plus < minus)


@rule(65, "TRIX crossover", TR, "TRIX (15) crosses above its signal line", "10-candle low",
      "TRIX below its signal line")
def trix_cross(x):
    line, signal = ind.trix(x.c)
    return make(x, cross_up(line, signal), low_of(x, 10), exit=line < signal)


@rule(66, "Williams Alligator", TR, "Lips above teeth above jaw, price above the lips", "Jaw line",
      "Close below the teeth")
def alligator(x):
    middle = (x.h + x.l) / 2
    jaw, teeth, lips = (ind.wilder(middle, n).shift(s) for n, s in ((13, 8), (8, 5), (5, 3)))
    cond = (lips > teeth) & (teeth > jaw) & (x.c > lips)
    return make(x, fresh(cond), jaw, exit=x.c < teeth)


@rule(67, "Higher highs, higher lows", TR, "Last two swing highs and swing lows are both rising",
      "Last swing low", "Close below the last swing low")
def higher_highs(x):
    o, h, l, c = x.arrays
    rising, sell, stop = x.false(), x.false(), x.blank()
    for t, highs, lows in x.walk():
        if len(highs) < 2 or len(lows) < 2:
            continue
        stop[t] = lows[-1][2]
        rising[t] = highs[-1][2] > highs[-2][2] and lows[-1][2] > lows[-2][2] and c[t] > lows[-1][2]
        sell[t] = c[t] < lows[-1][2]
    return make(x, fresh(pd.Series(rising, index=x.dates)), stop, exit=sell)


@rule(68, "Moving average ribbon", TR, "10, 20, 30, 40 and 50 EMA stacked in order, price on top",
      "50 EMA", "Close below 30 EMA")
def ribbon(x):
    lines = [x.ema(n) for n in (10, 20, 30, 40, 50)]
    cond = x.c > lines[0]
    for fast, slow in zip(lines, lines[1:]):
        cond &= fast > slow
    return make(x, fresh(cond), lines[-1], exit=x.c < lines[2])


# ---------------------------------------------------------------- pullbacks

def _to_high(x, stop, n=20):
    """Previous n-candle high, but at least 1.5R away."""
    return np.maximum(x.hh(n), x.c + 1.5 * (x.c - stop))


@rule(69, "50 SMA pullback", PB, "Uptrend, touches the rising 50 SMA and closes back above it",
      "5-candle low", "Previous 20-candle high, at least 1.5R")
def sma50_pullback(x):
    line = x.sma(50)
    cond = ((x.c > x.sma(200)) & (line > line.shift(10)) & (x.l <= x.times(line, 1 + x.pct(0.01)))
            & (x.c > line) & (x.c > x.o))
    stop = low_of(x, 5)
    return make(x, cond, stop, target=_to_high(x, stop))


@rule(70, "10 EMA pullback in a strong trend", PB, "ADX above 30, touches 10 EMA and closes green above it",
      "3-candle low", "2R target")
def ema10_pullback(x):
    strength = ind.adx(x.h, x.l, x.c)[0]
    cond = ((strength > 30) & (x.ema(10) > x.ema(20)) & (x.ema(20) > x.ema(50))
            & (x.l <= x.ema(10)) & (x.c > x.ema(10)) & (x.c > x.o))
    return make(x, cond, low_of(x, 3), target_r=2)


@rule(71, "Holy Grail setup", PB, "ADX above 30 and rising, touch of 20 EMA; next candle crosses its high",
      "Low of the touch candle", "2R target")
def holy_grail(x):
    strength, plus, minus = ind.adx(x.h, x.l, x.c)
    cond = ((strength > 30) & (strength > strength.shift(3)) & (plus > minus) & (x.l <= x.ema(20))
            & (x.l.shift(1) > x.ema(20).shift(1)))
    return make(x, cond, x.l, trigger=x.h, target_r=2)


@rule(72, "Supertrend pullback", PB, "Supertrend up, price within 1 ATR of the line, green candle",
      "Supertrend line", "2R target, or Supertrend turns down")
def supertrend_pullback(x):
    line, up = ind.supertrend(x.h, x.l, x.c)
    cond = up & (x.l <= line + x.atr) & (x.c > x.o)
    return make(x, fresh(cond), line, target_r=2, exit=~up & up.shift(1, fill_value=False))


@rule(73, "Cumulative RSI-2", PB, "Two-candle total of RSI(2) below 35, above 200 SMA", "3x ATR", "RSI(2) above 65")
def cumulative_rsi(x):
    value = ind.rsi(x.c, 2)
    cond = (value + value.shift(1) < 35) & (x.c > x.sma(200))
    return make(x, cond, atr_stop(x, 3), exit=value > 65)


@rule(74, "Internal bar strength dip", PB, "Close in the bottom 20% of the candle, above 200 SMA", "3x ATR",
      "Close above the previous high, or after 7 candles")
def ibs_dip(x):
    cond = (closing_strength(x) < 0.2) & (x.c > x.sma(200))
    return make(x, cond, atr_stop(x, 3), exit=x.c > x.h.shift(1), max_hold=7)


@rule(75, "Williams %R dip", PB, "%R (14) below -90, above 200 SMA", "3x ATR", "%R back above -30")
def williams_dip(x):
    value = ind.williams_r(x.h, x.l, x.c)
    return make(x, (value < -90) & (x.c > x.sma(200)), atr_stop(x, 3), exit=value > -30)


# ---------------------------------------------------------------- mean reversion

@rule(76, "Stochastic oversold", MR, "%K crosses above %D below 25", "5-candle low", "%K above 80")
def stochastic_cross(x):
    k, d = ind.stochastic(x.h, x.l, x.c)
    return make(x, cross_up(k, d) & (k < 25), low_of(x, 5), exit=k > 80)


@rule(77, "CCI oversold", MR, "CCI (20) crosses back above -100", "10-candle low", "CCI above 100")
def cci_bounce(x):
    value = ind.cci(x.h, x.l, x.c)
    return make(x, cross_up(value, -100), low_of(x, 10), exit=value > 100)


@rule(78, "Z-score reversion", MR, "Price 2 standard deviations below its 20 average", "3x ATR",
      "Price back at the average")
def zscore(x):
    mid, spread = _bands(x)
    z = (x.c - mid) / spread.replace(0, np.nan)
    return make(x, fresh(z < -2), atr_stop(x, 3), exit=z > 0)


@rule(79, "Stretched below 20 EMA", MR, "3 ATR below 20 EMA, then a green higher close", "Below the 3-candle low",
      "Close back at 20 EMA")
def stretched(x):
    below = (x.c < x.ema(20) - 3 * x.atr).astype(float)
    cond = (below.rolling(3).max() == 1) & (x.c > x.o) & (x.c > x.c.shift(1))
    return make(x, cond, x.times(low_of(x, 3), 1 - x.pct(0.005)), exit=x.c >= x.ema(20))


@rule(80, "Keltner lower band", MR, "Close back above 20 EMA - 2 ATR", "3-candle low", "Close at 20 EMA")
def keltner_low(x):
    return make(x, cross_up(x.c, x.ema(20) - 2 * x.atr), low_of(x, 3), exit=x.c >= x.ema(20))


def _divergence(x, values, limit=None):
    o, h, l, c = x.arrays
    values = values.to_numpy()
    entry, stop, _ = empty(x)
    for t, highs, lows in x.walk():
        if len(lows) < 2 or lows[-1][0] != t:      # act only when the new swing low is confirmed
            continue
        (_, a, first), (_, b, second) = lows[-2], lows[-1]
        lower_price = second < first and 5 <= b - a <= 60
        if lower_price and values[b] > values[a] and c[t] > c[t - 1] and (limit is None or values[a] < limit):
            entry[t], stop[t] = True, second
    return make(x, entry, stop, target_r=2)


@rule(81, "RSI bullish divergence", MR, "Lower swing low in price but higher low in RSI", "Second swing low",
      "2R target")
def rsi_divergence(x):
    return _divergence(x, ind.rsi(x.c, 14), limit=40)


@rule(82, "MACD bullish divergence", MR, "Lower swing low in price but higher low in MACD", "Second swing low",
      "2R target")
def macd_divergence(x):
    return _divergence(x, ind.macd(x.c)[0])


# ---------------------------------------------------------------- volume

@rule(83, "Volume spike candle", VOL, "3x average volume on a green candle closing near its high", "Candle low",
      "2R target, or after 20 candles")
def volume_spike(x):
    cond = (x.v >= 3 * x.avg_volume(20)) & (x.c > x.o) & (closing_strength(x) > 0.7)
    return make(x, cond, x.l, target_r=2, max_hold=20)


@rule(84, "Pocket pivot", VOL, "Up candle with more volume than any down candle of the last 10, above 50 SMA",
      "2-candle low", "Close below 50 SMA")
def pocket_pivot(x):
    down_volume = x.v.where(x.c < x.c.shift(1), 0.0)
    cond = (x.c > x.c.shift(1)) & (x.v > down_volume.rolling(10).max().shift(1)) & (x.c > x.sma(50))
    return make(x, fresh(cond), low_of(x, 2), exit=x.c < x.sma(50))


@rule(85, "Volume dry-up breakout", VOL, "5 quiet candles, then a 5-candle high on above-average volume",
      "5-candle low", "2R target")
def dry_up(x):
    quiet = x.v.rolling(5).mean().shift(1) < 0.7 * x.avg_volume(50)
    cond = quiet & (x.c > x.hh(5)) & (x.v > x.avg_volume(50))
    return make(x, cond, x.ll(5), target_r=2)


@rule(86, "OBV leads price", VOL, "On-balance volume makes a 50-candle high before price does", "2x ATR",
      "OBV below its 20 EMA")
def obv_breakout(x):
    total = ind.obv(x.c, x.v)
    cond = fresh(total > total.rolling(50).max().shift(1)) & (x.c <= x.hh(50))
    return make(x, cond, atr_stop(x), exit=total < ind.ema(total, 20))


@rule(87, "Chaikin money flow", VOL, "CMF (20) crosses above 0.05, price above 50 SMA", "2x ATR", "CMF below -0.05")
def money_flow(x):
    value = ind.cmf(x.h, x.l, x.c, x.v)
    return make(x, cross_up(value, 0.05) & (x.c > x.sma(50)), atr_stop(x), exit=value < -0.05)


@rule(88, "Money Flow Index bounce", VOL, "MFI (14) crosses back above 20", "10-candle low", "MFI above 60")
def mfi_bounce(x):
    value = ind.mfi(x.h, x.l, x.c, x.v)
    return make(x, cross_up(value, 20), low_of(x, 10), exit=value > 60)


@rule(89, "Accumulation line breakout", VOL, "A/D line and price both make 20-candle highs", "2x ATR",
      "Close below the 10-candle low")
def accumulation(x):
    total = ind.money_flow_volume(x.h, x.l, x.c, x.v).cumsum()
    cond = (total > total.rolling(20).max().shift(1)) & (x.c > x.hh(20))
    return make(x, fresh(cond), atr_stop(x), exit=x.c < x.ll(10))


@rule(90, "Volume-weighted average crossover", VOL, "20 VWMA crosses above 20 SMA", "10-candle low",
      "VWMA crosses back below")
def vwma_cross(x):
    weighted = (x.c * x.v).rolling(20).sum() / x.v.rolling(20).sum().replace(0, np.nan)
    return make(x, cross_up(weighted, x.sma(20)), low_of(x, 10), exit=cross_down(weighted, x.sma(20)))


@rule(91, "Selling climax reversal", VOL, "3x volume, wide candle at a 20-candle low that closes in its upper half",
      "Candle low", "2R target")
def climax(x):
    cond = ((x.v >= 3 * x.avg_volume(20)) & (x.h - x.l >= 2 * x.atr.shift(1))
            & (x.l <= low_of(x, 20)) & (closing_strength(x) > 0.5))
    return make(x, cond, x.l, target_r=2)


@rule(92, "Force index", VOL, "13 Force Index crosses above zero, price above 50 SMA", "2x ATR",
      "Force Index below zero")
def force_index(x):
    force = ind.ema(x.c.diff() * x.v, 13)
    return make(x, cross_up(force, 0) & (x.c > x.sma(50)), atr_stop(x), exit=force < 0)


@rule(93, "Rising volume, three candles", VOL, "3 green candles with higher closes and higher volume",
      "Low of the first", "2R target")
def rising_volume(x):
    green = x.c > x.o
    cond = (green & green.shift(1, fill_value=False) & green.shift(2, fill_value=False)
            & (x.c > x.c.shift(1)) & (x.c.shift(1) > x.c.shift(2))
            & (x.v > x.v.shift(1)) & (x.v.shift(1) > x.v.shift(2)))
    return make(x, fresh(cond), x.l.shift(2), target_r=2)


# ---------------------------------------------------------------- momentum

@rule(94, "RSI 60 momentum", MO, "RSI (14) crosses above 60, price above 50 SMA", "10-candle low", "RSI below 50")
def rsi_momentum(x):
    value = ind.rsi(x.c, 14)
    return make(x, cross_up(value, 60) & (x.c > x.sma(50)), low_of(x, 10), exit=value < 50)


@rule(95, "Rate of change surge", MO, "20-candle rate of change at a 100-candle high", "2x ATR",
      "Rate of change below zero")
def roc_surge(x):
    change = x.gain(x.c / x.c.shift(20))
    cond = (change > change.rolling(100).max().shift(1)) & (change > 0)
    return make(x, fresh(cond), atr_stop(x), exit=change < 0)


@rule(96, "Wide range candle", MO, "Candle of 2 ATR or more closing near its high, above the last 10",
      "Middle of the candle", "2R target")
def wide_range(x):
    cond = ((x.h - x.l >= 2 * x.atr.shift(1)) & (x.c > x.o) & (closing_strength(x) > 0.8)
            & (x.c > x.hh(10)))
    return make(x, cond, (x.h + x.l) / 2, target_r=2)


@rule(97, "Near 52-week high", MO, "Monthly check: within 5% of the 1-year high and above 50 SMA", "10% below",
      "Monthly check finds price under 50 SMA", tfs=DAILY)
def near_high(x):
    first = month_start(x)
    cond = first & (x.c >= x.times(x.h.rolling(250).max(), 0.95)) & (x.c > x.sma(50))
    return make(x, cond, x.times(x.c, 0.90), exit=first & (x.c < x.sma(50)))


@rule(98, "12-month momentum", MO, "Monthly check: price higher than a year ago", "15% below",
      "Monthly check finds it lower than a year ago", tfs=DAILY)
def year_momentum(x):
    first = month_start(x)
    change = x.gain(x.c / x.c.shift(250))
    return make(x, first & (change > 0), x.times(x.c, 0.85), exit=first & (change <= 0))


# ---------------------------------------------------------------- price action

def _candle(x, back=0):
    o, h, l, c = (s.shift(back) for s in (x.o, x.h, x.l, x.c))
    return o, h, l, c, (c - o).abs(), h - l


@rule(99, "Morning star", PA, "Big red, small pause, then green above the middle of the red, near a low",
      "Low of the pattern", "2R target")
def morning_star(x):
    o2, _, _, c2, body2, size2 = _candle(x, 2)
    body1 = _candle(x, 1)[4]
    cond = ((c2 < o2) & (body2 >= 0.6 * size2) & (body1 <= 0.4 * body2) & (x.c > x.o)
            & (x.c > (o2 + c2) / 2) & near_low(x))
    return make(x, cond, low_of(x, 3), target_r=2)


@rule(100, "Piercing line", PA, "Opens below a red candle's close and closes past its middle; buy above the high",
      "Low of the two", "2R target")
def piercing(x):
    o1, _, _, c1, _, _ = _candle(x, 1)
    cond = (c1 < o1) & (x.o < c1) & (x.c > (o1 + c1) / 2) & (x.c < o1) & near_low(x)
    return make(x, cond, low_of(x, 2), trigger=x.h, target_r=2)


@rule(101, "Bullish harami", PA, "Small green candle inside a big red one, near a low; buy above its high",
      "Low of the two", "2R target")
def harami(x):
    o1, _, _, c1, body1, size1 = _candle(x, 1)
    cond = (c1 < o1) & (body1 >= 0.6 * size1) & (x.c > x.o) & (x.o > c1) & (x.c < o1) & near_low(x)
    return make(x, cond, low_of(x, 2), trigger=x.h, target_r=2)


@rule(102, "Bullish marubozu", PA, "Large green candle with almost no wicks", "Candle low", "2R target")
def marubozu(x):
    size = x.h - x.l
    cond = (x.c > x.o) & (x.c - x.o >= 0.9 * size) & (size >= 1.5 * x.atr.shift(1))
    return make(x, cond, x.l, target_r=2)


@rule(103, "Three white soldiers", PA, "Three strong green candles, each opening inside the one before",
      "Low of the first", "2R target, or after 15 candles")
def soldiers(x):
    cond = x.c > x.o
    for back in range(3):
        o, _, _, c, body, size = _candle(x, back)
        cond &= (c > o) & (body >= 0.5 * size)
    for back in range(2):
        o, _, _, c, _, _ = _candle(x, back)
        o1, _, _, c1, _, _ = _candle(x, back + 1)
        cond &= (c > c1) & (o >= o1) & (o <= c1)
    return make(x, fresh(cond), x.l.shift(2), target_r=2, max_hold=15)


@rule(104, "Tweezer bottom", PA, "Two candles with the same low, red then green, near a low; buy above the high",
      "That low", "2R target")
def tweezer(x):
    cond = (((x.l - x.l.shift(1)).abs() <= x.l.abs() * x.pct(0.002)) & (x.c.shift(1) < x.o.shift(1))
            & (x.c > x.o) & near_low(x))
    return make(x, cond, low_of(x, 2), trigger=x.h, target_r=2)


def _wicks(x):
    top = pd.concat([x.o, x.c], axis=1).max(axis=1)
    bottom = pd.concat([x.o, x.c], axis=1).min(axis=1)
    return x.h - top, bottom - x.l, (x.c - x.o).abs(), x.h - x.l


@rule(105, "Inverted hammer", PA, "Long upper wick after a fall, near a low; buy above the high", "Candle low",
      "2R target")
def inverted_hammer(x):
    upper, lower, body, size = _wicks(x)
    cond = (upper >= 2 * body) & (lower <= body) & (size >= 0.5 * x.atr) & (x.c < x.c.shift(5)) & near_low(x)
    return make(x, cond, x.times(x.l, 1 - x.pct(0.001)), trigger=x.h, target_r=2)


@rule(106, "Dragonfly doji", PA, "Tiny body with a long lower wick near a low; buy above the high", "Candle low",
      "2R target")
def dragonfly(x):
    upper, lower, body, size = _wicks(x)
    cond = (body <= 0.1 * size) & (lower >= 0.6 * size) & (size >= 0.5 * x.atr) & near_low(x)
    return make(x, cond, x.times(x.l, 1 - x.pct(0.001)), trigger=x.h, target_r=2)


@rule(107, "Outside candle reversal", PA, "Takes out both ends of the previous candle and closes above its high",
      "Candle low", "2R target")
def outside_reversal(x):
    cond = (x.l < x.l.shift(1)) & (x.h > x.h.shift(1)) & (x.c > x.h.shift(1)) & near_low(x)
    return make(x, cond, x.l, target_r=2)


@rule(108, "Triple bottom", PA, "Three swing lows at one level, then a close above the highs between",
      "Lowest of the three", "Pattern height added")
def triple_bottom(x):
    o, h, l, c = x.arrays
    entry, stop, target = empty(x)
    for t, highs, lows in x.walk():
        if t < 1 or len(lows) < 3:
            continue
        points = [p for _, _, p in lows[-3:]]
        a, b = lows[-3][1], lows[-1][1]
        floor = min(points)
        if b - a > 120 or t - b > 40 or x.gain(max(points) / floor) > x.pct(0.025):
            continue
        neck = h[a:b + 1].max()
        if c[t] > neck >= c[t - 1]:
            entry[t], stop[t], target[t] = True, floor, c[t] + neck - floor
    return make(x, entry, stop, target=target)


# ---------------------------------------------------------------- smart money

@rule(109, "Breaker block", SM, "Low is swept, the swing high breaks, then price retests that high's candle",
      "Below the swept low", "Previous high (2R if closer than 1R)")
def breaker(x):
    o, h, l, c = x.arrays
    zones = {}
    for t, highs, lows in x.walk():
        if t < 1 or len(lows) < 2 or not highs or lows[-1][2] >= lows[-2][2]:
            continue
        _, at, level = highs[-1]
        if lows[-2][1] < at < lows[-1][1] and c[t] > level >= c[t - 1]:
            zones[t] = {"low": l[at], "high": h[at], "floor": x.times(lows[-1][2], 1 - x.pct(0.005)),
                        "base": at, "first_touch_only": False}
    return _zone_retests(x, zones.get, expiry=40)


@rule(110, "Optimal trade entry", SM, "Pullback into 62-79% of an up leg, then a turn-up candle",
      "Below the start of the leg", "Top of the leg")
def optimal_entry(x):
    o, h, l, c = x.arrays
    atr = x.atr.to_numpy()
    entry, stop, target = empty(x)
    for t, highs, lows in x.walk(3):
        if t < 1 or not highs or not lows:
            continue
        _, top_at, top = highs[-1]
        start_at, start = next(((i, p) for _, i, p in reversed(lows) if i < top_at), (None, None))
        if start_at is None:
            continue
        leg = top - start
        if not leg >= 3 * atr[t]:
            continue
        deepest = l[top_at + 1:t + 1].min()
        in_zone = top - 0.79 * leg <= l[max(t - 1, top_at + 1):t + 1].min() <= top - 0.62 * leg
        if in_zone and deepest >= top - 0.79 * leg and c[t] > o[t] and c[t] > h[t - 1]:
            entry[t], stop[t], target[t] = True, x.times(start, 1 - x.pct(0.002)), top
    return make(x, entry, stop, target=target)


@rule(111, "Equal lows sweep", SM, "Two equal swing lows are broken and price closes back above them",
      "Below the sweep", "Swing high (2R if closer than 1R)")
def equal_lows(x):
    o, h, l, c = x.arrays
    entry, stop, target = empty(x)
    for t, highs, lows in x.walk():
        if len(lows) < 2 or not highs or abs(lows[-1][2] / lows[-2][2] - 1) > x.pct(0.005):
            continue
        level = min(lows[-1][2], lows[-2][2])
        if l[t] < level < c[t]:
            floor = x.times(l[t], 1 - x.pct(0.005))
            entry[t], stop[t], target[t] = True, floor, swing_target(highs[-1][2], c[t], floor)
    return make(x, entry, stop, target=target)


@rule(112, "Wyckoff spring", SM, "Dips below a 30-candle range on volume and closes back inside",
      "Below the spring", "Top of the range")
def spring(x):
    floor, top = x.ll(30), x.hh(30)
    cond = ((x.l < floor) & (x.c > floor) & (top - floor <= 10 * x.atr) & (x.v >= x.avg_volume(20)))
    return make(x, cond, x.times(x.l, 1 - x.pct(0.003)), target=top)


# ---------------------------------------------------------------- calendar

@rule(113, "Turn of the month", CAL, "First close on or after the 25th", "5% below",
      "After the 3rd trading day of the next month", tfs=DAILY)
def turn_of_month(x):
    late = pd.Series(x.dates.day >= 25, index=x.dates)
    month = x.dates.year * 12 + x.dates.month
    day_of_month = pd.Series(1, index=x.dates).groupby(month).cumsum()
    return make(x, fresh(late), x.times(x.c, 0.95), exit=day_of_month == 3)


@rule(114, "Monday to Friday", CAL, "Buy after Friday's close (Monday open)", "5% below", "Sell at Friday's open",
      tfs=DAILY, note="Holidays shift the days")
def week_hold(x):
    weekday = pd.Series(x.dates.day_of_week, index=x.dates)
    return make(x, weekday == 4, x.times(x.c, 0.95), exit=weekday == 3)


@rule(115, "Turnaround Tuesday", CAL, "Monday closes lower; buy Tuesday's open", "3x ATR",
      "Close above the previous high, or after 4 days", tfs=DAILY)
def turnaround(x):
    weekday = pd.Series(x.dates.day_of_week, index=x.dates)
    return make(x, (weekday == 0) & (x.c < x.c.shift(1)), atr_stop(x, 3), exit=x.c > x.h.shift(1), max_hold=4)
