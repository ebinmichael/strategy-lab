"""Puts every strategy in one list.

Numbers 1-146 are single rules (strategies.py, extra.py, daytrade.py). After them come the
families (families.py, day_families.py: one idea with several settings), and mirror.py adds
the short side of everything.
"""
import daytrade  # noqa: F401  (importing registers the rules)
import extra     # noqa: F401
import strategies as s
from registry import DAILY, LONG, RULES, add

B, T, P, M, MO, PA, SM, V, E = ("Breakouts", "Trend following", "Pullbacks", "Mean reversion", "Momentum",
                                "Price action", "Smart money", "Volume", "Calendar & events")

add(1, "VCP tightening break", B, s.vcp, "Above 50 and 200 SMA, near the 1-year high, three shrinking ranges, close above the last on 1.5x volume", "Low of the last tight range, at most 8%", "Half at 2R, stop to entry, rest on a close below 20 EMA")
add(2, "52-week high breakout", B, s.year_breakout, "Close above the 52-week high", "2x ATR, at most 8%", "Close below 50 SMA", tfs=LONG)
add(3, "Donchian channel (55)", B, s.donchian, "Close above the 55-candle high", "2x ATR", "Close below the 20-candle low")
add(4, "20-day high breakout", B, s.breakout20, "Close above the 20-candle high", "2x ATR", "Close below the 10-candle low")
add(5, "Bull flag", B, s.bull_flag, "Sharp rise (15%+ on daily), short drift down, close above the flag", "Low of the flag", "Height of the pole added to the breakout")
add(6, "Cup and handle", B, s.cup_handle, "Rounded cup, shallow handle, close above the handle", "Low of the handle", "Depth of the cup added to the breakout")
add(7, "Darvas box", B, s.darvas, "Close above the box top, near the 1-year high", "Box bottom, at most 12%", "Stop moves up under each new box")
add(8, "Inside bar breakout", B, s.inside_bar, "Uptrend, inside candle, next candle crosses the mother candle high", "Mother candle low", "2R target")
add(10, "Moving average crossover", T, s.ma_cross, "20 SMA crosses above 50 SMA", "10-candle low", "20 SMA crosses below 50 SMA")
add(11, "Golden cross", T, s.golden_cross, "50 SMA crosses above 200 SMA", "10% below", "50 SMA crosses below 200 SMA")
add(12, "Supertrend (10, 3)", T, s.supertrend, "Indicator turns to buy", "Supertrend line (trails)", "Indicator turns to sell")
add(13, "ADX trend strength", T, s.adx_trend, "ADX above 25 and +DI above -DI", "2x ATR", "+DI below -DI, or ADX below 20")
add(14, "Ichimoku cloud", T, s.ichimoku, "Close above the cloud and Tenkan above Kijun", "Kijun, or cloud bottom", "Close below Kijun")
add(15, "Parabolic SAR", T, s.parabolic_sar, "Dots flip below price", "SAR dot (trails)", "Dots flip above price")
add(16, "Turtle trading", T, s.turtle, "20-candle breakout, skipped after a winner; 55-candle breakout always", "2x ATR", "Close below the 10-candle low", note="Single unit, no pyramiding")
add(17, "20 EMA pullback", P, s.ema_pullback, "Uptrend, touch of 20 EMA, close above the previous high", "5-candle low", "Previous 20-candle high, at least 1.5R")
add(18, "Fibonacci retracement", P, s.fibonacci, "Strong rise, dip into the 38-62% zone, turn-up candle", "Just below the 61.8% level", "Previous high")
add(19, "Three down days", P, s.three_down, "Three lower closes, above 200 SMA", "2x ATR", "Close above 5 SMA, or after 7 candles")
add(20, "RSI-2 pullback", P, s.rsi2, "RSI(2) below 10, above 200 SMA", "8% below", "Close above 5 SMA or RSI(2) above 70")
add(21, "Support bounce", P, s.support_bounce, "Turn-up candle at a level that held twice or more", "1.5% below support", "Next resistance, at least 2R")
add(22, "RSI oversold bounce", M, s.rsi_bounce, "RSI(14) crosses back above 30", "10-candle low", "RSI above 55 or close above 20 SMA")
add(23, "Bollinger lower band", M, s.bollinger, "Close back inside the lower band (20, 2)", "Signal candle low", "Close at or above the middle band")
add(26, "Relative strength", MO, s.relative_strength, "Monthly check: 6-month return beats NIFTY 50 and is positive", "15% below", "Monthly check fails", tfs=DAILY, note="Adapted: one stock against NIFTY, not a ranked basket")
add(27, "Sector rotation", MO, s.sector_rotation, "Monthly check: stock's sector index in the top 3 and above its 200 SMA", "10% below", "Sector falls out of the top 4 or below 200 SMA", tfs=DAILY, note="Adapted: applied to this stock's sector")
add(29, "High-volume breakout", V, s.high_volume_breakout, "20-candle high on 2x average volume", "Breakout candle low, at most 8%", "Half at 2R, stop to entry, rest on a close below 20 EMA")
add(30, "CANSLIM", MO, s.canslim, "50-day breakout on volume, stronger than NIFTY, NIFTY in an uptrend", "8% below", "22% target or close below 50 SMA", tfs=DAILY, note="Price part only: earnings are not checked")
add(31, "Demand zone", PA, s.demand_zone, "First return to a demand zone with a bullish candle", "Below the zone", "Previous high (2R if closer than 1R)")
add(32, "Bullish engulfing", PA, s.engulfing, "Engulfing candle near a 20-candle low, buy above its high", "Pattern low", "2R target")
add(33, "Hammer", PA, s.hammer, "Hammer near a 20-candle low, buy above its high", "Hammer low", "2R target")
add(34, "Double bottom / top", PA, s.double_bottom, "Close above the middle peak of a double bottom", "Second bottom", "Pattern height, or a double top breaks down")
add(35, "Head and shoulders", PA, s.head_shoulders, "Close above the neckline of an inverse pattern", "Right shoulder", "Pattern height, or a normal pattern breaks down")
add(36, "Order block", SM, s.order_block, "Return to the last down candle before a strong rally, then turn up", "Below the block", "Previous high (2R if closer than 1R)")
add(37, "Fair value gap", SM, s.fair_value_gap, "Return into the gap, then turn up", "Below the first candle", "Previous high (2R if closer than 1R)")
add(38, "Liquidity sweep", SM, s.liquidity_sweep, "Dips below an old swing low but closes back above", "Below the sweep low", "Swing high (2R if closer than 1R)")
add(39, "Break of structure", SM, s.break_of_structure, "Higher low, close above swing high, then a retest that holds", "Last higher low", "2R target")
add(40, "Change of character", SM, s.change_of_character, "In a downtrend, close above the last lower high", "10-candle low", "Earlier swing high (2R if closer than 1R)")
add(41, "Results run-up", E, s.results_runup, "About 12 trading days before results, above 50 SMA", "7% below", "Day before results", tfs=DAILY, note="Needs a dates file")
add(42, "Dividend capture", E, s.dividend_capture, "Two trading days before the ex-date", "5% below", "Open of the ex-date (dividend counted)", tfs=DAILY)
add(43, "Index rebalancing", E, s.index_rebalancing, "Day after the inclusion announcement", "6% below", "Effective date", tfs=DAILY, note="Needs a dates file")

import families      # noqa: E402, F401  (registered after the classic numbers are taken)
import day_families  # noqa: E402, F401
import mirror        # noqa: E402

mirror.add_shorts()

STRATEGIES = [RULES[number] for number in sorted(RULES)]
BY_ID = {item["id"]: item for item in STRATEGIES}
