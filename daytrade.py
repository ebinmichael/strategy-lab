"""Day trading strategies. They run on intraday candles and are always sold the same day.

Times are minutes after 09:15, so 315 is 2:30 pm. Session values (VWAP, opening range,
yesterday's levels) come from session.py and never use later candles.
"""
import numpy as np
import pandas as pd

import indicators as ind
from registry import INTRADAY, UPTO15, UPTO30, UPTO5, rule
from strategies import cross_up, make

ORB, VW, LV, GAP = "Opening range", "VWAP", "Pivots & levels", "Gaps & intraday momentum"
EXIT = "2R target, or square off at 3:15 pm"


def once(x, condition, until=315):
    """First candle of the day where the condition holds, up to 2:30 pm by default."""
    return x.first_of_day(condition & x.before(until))


def target_or_2r(x, level, stop):
    """The level if it is at least 1R away, otherwise 2R."""
    risk = x.c - stop
    return level.where(level - x.c >= risk, x.c + 2 * risk)


# ---------------------------------------------------------------- opening range

def _range_breakout(x, minutes):
    high, low = x.opening(minutes)
    return make(x, once(x, x.c > high), low, target_r=2)


@rule(9, "Opening range breakout (15 min)", ORB, "Close above the first 15-minute high", "First 15-minute low",
      EXIT, tfs=UPTO15)
def orb15(x):
    return _range_breakout(x, 15)


@rule(116, "Opening range breakout (5 min)", ORB, "Close above the first 5-minute high", "First 5-minute low",
      EXIT, tfs=UPTO5)
def orb5(x):
    return _range_breakout(x, 5)


@rule(117, "Opening range breakout (30 min)", ORB, "Close above the first 30-minute high", "First 30-minute low",
      EXIT, tfs=UPTO30)
def orb30(x):
    return _range_breakout(x, 30)


@rule(118, "Initial balance breakout (60 min)", ORB, "Close above the first hour's high", "First hour's low",
      EXIT, tfs=INTRADAY)
def orb60(x):
    return _range_breakout(x, 60)


@rule(119, "15-min breakout with volume", ORB, "Close above the 15-minute high on 1.5x average volume",
      "First 15-minute low", EXIT, tfs=UPTO15)
def orb_volume(x):
    high, low = x.opening(15)
    return make(x, once(x, (x.c > high) & (x.v >= 1.5 * x.avg_volume(20))), low, target_r=2)


@rule(120, "15-min breakout retest", ORB, "Breakout first, then a pullback to the range high that holds",
      "Middle of the opening range", EXIT, tfs=UPTO15)
def orb_retest(x):
    high, low = x.opening(15)
    broke_before = x.by_day((x.c > high).astype(int)).cumsum().shift(1) > 0
    cond = broke_before & (x.l <= x.times(high, 1.001)) & (x.c > high) & (x.c > x.o)
    return make(x, once(x, cond), (high + low) / 2, target_r=2)


def _first_candle(x):
    return x.by_day(x.h).transform("first"), x.by_day(x.l).transform("first"), x.bar_no > 0


@rule(121, "First candle breakout", ORB, "Close above the first candle's high within the first hour",
      "First candle low", EXIT, tfs=UPTO30)
def first_candle(x):
    high, low, later = _first_candle(x)
    return make(x, once(x, later & (x.c > high), until=60), low, target_r=2)


@rule(122, "Open = low", ORB, "First candle opens at its low; close above its high later", "Day's low", EXIT,
      tfs=INTRADAY)
def open_low(x):
    high, low, later = _first_candle(x)
    flat = (x.day_open - low) / x.day_open.abs() <= 0.0005
    return make(x, once(x, flat & later & (x.c > high)), x.day_low_so_far, target_r=2)


# ---------------------------------------------------------------- VWAP

@rule(24, "VWAP reversion", VW, "1.5% below VWAP with a green turn-up candle", "Day's low",
      "VWAP, or square off at 3:15 pm", tfs=INTRADAY)
def vwap_reversion(x):
    cond = (x.c < x.times(x.vwap, 0.985)) & (x.c > x.o) & (x.c > x.h.shift(1)) & (x.bar_no >= 3)
    return make(x, once(x, cond), x.times(x.day_low_so_far, 0.999), moving_target=x.vwap)


@rule(123, "VWAP crossover", VW, "Close crosses above VWAP after the first 15 minutes", "5-candle low",
      "Close below VWAP, or 3:15 pm", tfs=INTRADAY)
def vwap_cross(x):
    cond = cross_up(x.c, x.vwap) & x.after(15)
    return make(x, once(x, cond), x.l.rolling(5).min(), exit=x.c < x.vwap)


@rule(124, "VWAP trend pullback", VW, "6 closes above VWAP, then a touch of VWAP that holds",
      "Half an ATR below VWAP", "Day's high (2R if closer than 1R)", tfs=UPTO30)
def vwap_pullback(x):
    above = (x.c > x.vwap).astype(float).rolling(6).sum().shift(1) == 6
    cond = (x.bar_no >= 6) & above & (x.l <= x.times(x.vwap, 1.001)) & (x.c > x.vwap) & (x.c > x.o)
    stop = np.minimum(x.l, x.vwap) - 0.5 * x.atr
    return make(x, once(x, cond), stop, target=target_or_2r(x, x.day_high_before, stop))


@rule(125, "VWAP with 9/20 EMA", VW, "9 EMA crosses above 20 EMA while price is above VWAP", "5-candle low",
      "9 EMA below 20 EMA, or 3:15 pm", tfs=INTRADAY)
def vwap_ema(x):
    cond = cross_up(x.ema(9), x.ema(20)) & (x.c > x.vwap) & x.after(15) & x.before(315)
    return make(x, cond, x.l.rolling(5).min(), exit=x.ema(9) < x.ema(20))


@rule(126, "RSI oversold below VWAP", VW, "RSI (14) crosses back above 30 while under VWAP", "10-candle low",
      "VWAP, or 3:15 pm", tfs=INTRADAY)
def vwap_rsi(x):
    cond = cross_up(ind.rsi(x.c, 14), 30) & (x.c < x.vwap) & x.after(15) & x.before(315)
    return make(x, cond, x.l.rolling(10).min(), moving_target=x.vwap)


@rule(127, "Supertrend with VWAP", VW, "Supertrend turns up while price is above VWAP", "Supertrend line (trails)",
      "Supertrend turns down, or 3:15 pm", tfs=INTRADAY)
def vwap_supertrend(x):
    line, up = ind.supertrend(x.h, x.l, x.c)
    turned = up & ~up.shift(1, fill_value=False) & line.shift(1).notna()
    cond = turned & (x.c > x.vwap) & x.after(15) & x.before(315)
    return make(x, cond, line, exit=~up & up.shift(1, fill_value=False), trail=line.where(up))


# ---------------------------------------------------------------- yesterday's levels

def _yesterday(x):
    return x.yesterday("h"), x.yesterday("l"), x.yesterday("c")


@rule(128, "Previous day high breakout", LV, "Opens below yesterday's high, then closes above it",
      "1 ATR below that high", EXIT, tfs=INTRADAY)
def pdh_breakout(x):
    high = x.yesterday("h")
    return make(x, once(x, (x.day_open <= high) & (x.c > high)), high - x.atr, target_r=2)


@rule(129, "Previous day low bounce", LV, "Dips below yesterday's low and closes back above it, green",
      "Day's low", EXIT, tfs=INTRADAY)
def pdl_bounce(x):
    low = x.yesterday("l")
    cond = (x.day_open >= low) & (x.l < low) & (x.c > low) & (x.c > x.o)
    return make(x, once(x, cond), x.times(x.day_low_so_far, 0.999), target_r=2)


@rule(130, "Red to green", LV, "Opens below yesterday's close, then closes above it", "Day's low", EXIT,
      tfs=INTRADAY)
def red_to_green(x):
    previous = x.yesterday("c")
    return make(x, once(x, (x.day_open < previous) & (x.c > previous)), x.day_low_so_far, target_r=2)


def _pivot(x):
    high, low, close = _yesterday(x)
    return (high + low + close) / 3, high, low, close


def _cpr(x):
    pivot, high, low, _ = _pivot(x)
    a = (high + low) / 2
    b = 2 * pivot - a
    return pivot, np.minimum(a, b), np.maximum(a, b)


@rule(131, "Narrow CPR breakout", LV, "CPR narrower than 0.25% and price closes above its top",
      "Bottom of the CPR", EXIT, tfs=INTRADAY)
def cpr_breakout(x):
    pivot, bottom, top = _cpr(x)
    narrow = (top - bottom) / pivot.abs() <= 0.0025
    return make(x, once(x, narrow & (x.day_open <= top) & (x.c > top)), bottom, target_r=2)


@rule(132, "CPR support bounce", LV, "Opens above the CPR, dips into it and closes back above", "Below the CPR",
      "Yesterday's high (2R if closer than 1R)", tfs=INTRADAY)
def cpr_bounce(x):
    _, bottom, top = _cpr(x)
    cond = (x.day_open > top) & (x.l <= top) & (x.c > top) & (x.c > x.o)
    stop = np.minimum(bottom, x.l) - 0.2 * x.atr
    return make(x, once(x, cond), stop, target=target_or_2r(x, x.yesterday("h"), stop))


@rule(133, "Pivot R1 breakout", LV, "Opens below R1, then closes above it", "Pivot point",
      "R2 (2R if closer than 1R)", tfs=INTRADAY)
def r1_breakout(x):
    pivot, high, low, _ = _pivot(x)
    r1 = 2 * pivot - low
    return make(x, once(x, (x.day_open <= r1) & (x.c > r1)), pivot,
                target=target_or_2r(x, pivot + high - low, pivot))


@rule(134, "Pivot S1 bounce", LV, "Touches S1 and closes back above it, green", "Below the day's low",
      "Pivot point (2R if closer than 1R)", tfs=INTRADAY)
def s1_bounce(x):
    pivot, high, _, _ = _pivot(x)
    s1 = 2 * pivot - high
    cond = (x.day_open >= s1) & (x.l <= s1) & (x.c > s1) & (x.c > x.o)
    stop = x.day_low_so_far - 0.2 * x.atr
    return make(x, once(x, cond), stop, target=target_or_2r(x, pivot, stop))


def _camarilla(x):
    high, low, close = _yesterday(x)
    step = (high - low) * 1.1
    return close + step / 4, close + step / 2, close - step / 4, close - step / 2  # H3, H4, L3, L4


@rule(135, "Camarilla H4 breakout", LV, "Opens below H4, then closes above it", "H3", EXIT, tfs=INTRADAY)
def camarilla_breakout(x):
    h3, h4, _, _ = _camarilla(x)
    return make(x, once(x, (x.day_open <= h4) & (x.c > h4)), h3, target_r=2)


@rule(136, "Camarilla L3 bounce", LV, "Touches L3 and closes back above it, green", "L4",
      "H3 (2R if closer than 1R)", tfs=INTRADAY)
def camarilla_bounce(x):
    h3, _, l3, l4 = _camarilla(x)
    cond = (x.day_open >= l3) & (x.l <= l3) & (x.c > l3) & (x.c > x.o)
    return make(x, once(x, cond), l4, target=target_or_2r(x, h3, l4))


# ---------------------------------------------------------------- gaps and momentum

@rule(25, "Gap fill", GAP, "Gap down 2%+, then close above the first 15-minute high", "Day's low",
      "Yesterday's close, or 3:15 pm", tfs=UPTO15)
def gap_fill(x):
    high, _ = x.opening(15)
    previous = x.yesterday("c")
    cond = (x.day_open <= x.times(previous, 0.98)) & (x.c > high)
    return make(x, once(x, cond), x.times(x.day_low_so_far, 0.999), target=previous)


@rule(28, "Gap and go", GAP, "Gap up 3%+ with volume, then close above the first 15-minute high",
      "First 15-minute low", EXIT, tfs=UPTO15)
def gap_and_go(x):
    high, low = x.opening(15)
    volume, usual = x.opening_volume(15)
    cond = ((x.day_open >= x.times(x.yesterday("c"), 1.03)) & (usual.isna() | (volume >= 1.5 * usual))
            & (x.c > high))
    return make(x, once(x, cond), low, target_r=2)


@rule(137, "Strong first 15 minutes", GAP, "Up 1%+ in 15 minutes and closing near the range high",
      "First 15-minute low", EXIT, tfs=UPTO15)
def strong_open(x):
    high, low = x.opening(15)
    inside = pd.Series(x.minute < 15, index=x.dates)
    range_close = x.by_day(x.c.where(inside)).transform("last")
    strong = (x.gain(range_close / x.day_open) >= 0.01) & (range_close >= low + 0.8 * (high - low))
    return make(x, once(x, x.after(15) & strong), low, target_r=2)


@rule(138, "New day high after 11 am", GAP, "Close above the day's earlier high after 11:00", "5-candle low",
      EXIT, tfs=INTRADAY)
def late_high(x):
    cond = x.after(105) & (x.c > x.day_high_before)
    return make(x, once(x, cond), x.l.rolling(5).min(), target_r=2)


@rule(139, "Last hour breakout", GAP, "New day high after 2:00 pm", "6-candle low", "Square off at 3:15 pm",
      tfs=INTRADAY)
def last_hour(x):
    cond = x.after(285) & (x.c > x.day_high_before)
    return make(x, once(x, cond, until=345), x.l.rolling(6).min())


@rule(140, "Lunch range breakout", GAP, "Close above the 12:00-1:30 range after 1:30", "Low of that range",
      EXIT, tfs=UPTO30)
def lunch_range(x):
    inside = pd.Series((x.minute >= 165) & (x.minute < 255), index=x.dates)
    high = x.by_day(x.h.where(inside)).transform("max").where(x.after(255))
    low = x.by_day(x.l.where(inside)).transform("min").where(x.after(255))
    return make(x, once(x, x.c > high, until=330), low, target_r=2)


@rule(141, "Gap down reversal", GAP, "Gap down 1.5%+, then a green close above the day's open", "Day's low",
      "Yesterday's close, or 3:15 pm", tfs=INTRADAY)
def gap_reversal(x):
    previous = x.yesterday("c")
    cond = (x.day_open <= x.times(previous, 0.985)) & (x.c > x.day_open) & (x.c > x.o) & x.after(15)
    return make(x, once(x, cond), x.times(x.day_low_so_far, 0.999), target=previous)


@rule(142, "Gap up holds VWAP", GAP, "Gap up 1.5%+, pulls back to VWAP and closes above it", "Day's low",
      "Day's high (2R if closer than 1R)", tfs=INTRADAY)
def gap_hold(x):
    cond = ((x.day_open >= x.times(x.yesterday("c"), 1.015)) & (x.l <= x.times(x.vwap, 1.002)) & (x.c > x.vwap)
            & (x.c > x.o) & x.after(15))
    stop = x.day_low_so_far
    return make(x, once(x, cond), stop, target=target_or_2r(x, x.day_high_before, stop))


@rule(143, "Inside day breakout", GAP, "Yesterday was an inside day; close above its high", "Middle of yesterday",
      EXIT, tfs=INTRADAY)
def inside_day(x):
    days = x.day_bars
    inside = (days["h"] < days["h"].shift(1)) & (days["l"] > days["l"].shift(1))
    was_inside = x.per_candle(inside.astype(float).shift(1)) == 1
    high, low = x.yesterday("h"), x.yesterday("l")
    return make(x, once(x, was_inside & (x.c > high)), (high + low) / 2, target_r=2)


@rule(144, "NR7 day breakout", GAP, "Yesterday's range smallest of 7 days; close above the 15-minute high",
      "First 15-minute low", EXIT, tfs=UPTO15)
def narrow_day(x):
    size = x.day_bars["h"] - x.day_bars["l"]
    narrow = x.per_candle((size <= size.rolling(7).min()).astype(float).shift(1)) == 1
    high, low = x.opening(15)
    return make(x, once(x, narrow & (x.c > high)), low, target_r=2)


@rule(145, "Volume spike day high", GAP, "3x average volume green candle making a new day high", "Candle low",
      EXIT, tfs=INTRADAY)
def day_volume_spike(x):
    cond = (x.v >= 3 * x.avg_volume(20)) & (x.c > x.o) & (x.c > x.day_high_before) & x.after(15)
    return make(x, once(x, cond), x.l, target_r=2)


@rule(146, "Opening volume drive", GAP, "First 15 minutes trade 2x the usual volume; close above that high",
      "First 15-minute low", EXIT, tfs=UPTO15)
def volume_drive(x):
    high, low = x.opening(15)
    volume, usual = x.opening_volume(15)
    return make(x, once(x, (volume >= 2 * usual) & (x.c > high)), low, target_r=2)
