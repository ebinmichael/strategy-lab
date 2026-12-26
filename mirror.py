"""Short versions of the buy rules: the same rule, run on the mirrored chart.

Every price is negated (and high and low swap places), so "close above the 20-candle high"
on the mirrored chart is exactly "close below the 20-candle low" on the real one. The levels
that come out are negated back and the trade is marked as a short. Averages, highs, lows,
ATR and oscillators mirror exactly; percentages go through Stock.times and Stock.gain.
"""
from dataclasses import replace

import pandas as pd

from registry import RULES, add, next_number
from strategies import Stock
from words import flip

NOT_SHORTED = {41, 42, 43}      # results run-up, dividend capture, index inclusion: buy-only ideas

# Word-by-word turning is right for most of the original texts. These need their own words.
# Keys: n = name, b = short when, s = stop, c = cover / target.
OWN = {
    1: {"n": "VCP tightening breakdown"},
    5: {"n": "Bear flag", "c": "Height of the pole taken off the breakdown"},
    6: {"n": "Inverted cup and handle", "b": "Upside-down cup, shallow handle, close below the handle",
        "c": "Depth of the cup taken off the breakdown"},
    7: {"n": "Darvas box breakdown", "c": "Stop moves down with each new box"},
    11: {"n": "Death cross"},
    12: {"n": "Supertrend (10, 3) turns down"},
    13: {"n": "ADX downtrend strength", "b": "ADX above 25 and -DI above +DI", "c": "-DI below +DI, or ADX below 20"},
    18: {"b": "Strong fall, bounce into the 38-62% zone, turn-down candle"},
    20: {"n": "RSI-2 bounce", "b": "RSI(2) above 90, below 200 SMA", "c": "Close below 5 SMA or RSI(2) below 30"},
    21: {"n": "Resistance rejection"},
    22: {"n": "RSI overbought turn", "b": "RSI(14) crosses back below 70", "c": "RSI below 45 or close below 20 SMA"},
    26: {"n": "Relative weakness", "b": "Monthly check: 6-month return is worse than NIFTY 50 and negative"},
    28: {"n": "Gap down and go"},
    29: {"n": "High-volume breakdown"},
    30: {"n": "CANSLIM turned round", "b": "50-day breakdown on volume, weaker than NIFTY, NIFTY in a downtrend"},
    33: {"n": "Shooting star", "b": "Shooting star near a 20-candle high, short below its low", "s": "Shooting star high"},
    35: {"n": "Head and shoulders top", "b": "Close below the neckline of the pattern",
         "c": "Pattern height, or an inverse pattern breaks up"},
    36: {"n": "Bearish order block", "b": "Return to the last up candle before a strong sell-off, then turn down"},
    40: {"b": "In an uptrend, close below the last higher low"},
    47: {"n": "Descending triangle", "c": "Triangle height taken off the breakdown"},
    50: {"b": "Close below 20 EMA - 2 ATR"},
    53: {"b": "Close drops more than 1.5 ATR below the previous close"},
    55: {"b": "20%+ fall, then a 25-candle base under 12% deep, then a close below it"},
    63: {"b": "Aroon Down crosses above Aroon Up and is over 70", "c": "Aroon Up above Aroon Down"},
    70: {"n": "10 EMA pullback in a strong downtrend", "b": "ADX above 30, touches 10 EMA and closes red below it"},
    71: {"b": "ADX above 30 and rising, touch of 20 EMA; next candle crosses its low"},
    73: {"b": "Two-candle total of RSI(2) above 165, below 200 SMA", "c": "RSI(2) below 35"},
    74: {"n": "Internal bar strength bounce"},
    75: {"b": "%R (14) above -10, below 200 SMA", "c": "%R back below -70"},
    76: {"b": "%K crosses below %D above 75", "c": "%K below 20"},
    77: {"b": "CCI (20) crosses back below +100", "c": "CCI below -100"},
    80: {"b": "Close back below 20 EMA + 2 ATR"},
    85: {"n": "Volume dry-up breakdown", "b": "5 quiet candles, then a 5-candle low on above-average volume"},
    87: {"b": "CMF (20) crosses below -0.05, price below 50 SMA", "c": "CMF above 0.05"},
    88: {"n": "Money Flow Index turn", "b": "MFI (14) crosses back below 80", "c": "MFI below 40"},
    91: {"n": "Buying climax reversal"},
    93: {"n": "Three red candles, rising volume", "b": "3 red candles with lower closes and rising volume"},
    94: {"n": "RSI 40 momentum", "b": "RSI (14) crosses below 40, price below 50 SMA"},
    95: {"n": "Rate of change plunge"},
    100: {"n": "Dark cloud cover"},
    103: {"n": "Three black crows", "b": "Three strong red candles, each opening inside the one before"},
    105: {"n": "Hanging man"},
    106: {"n": "Gravestone doji"},
    108: {"n": "Triple top", "c": "Pattern height taken off"},
    110: {"b": "Pullback into 62-79% of a down leg, then a turn-down candle"},
    112: {"n": "Wyckoff upthrust", "b": "Pokes above a 30-candle range on volume and closes back inside",
          "s": "Above the upthrust"},
    114: {"n": "Short Monday to Friday", "b": "Short after Friday's close (Monday open)", "c": "Cover at Friday's open"},
    115: {"b": "Monday closes higher; short Tuesday's open"},
    126: {"b": "RSI (14) crosses back below 70 while over VWAP"},
    129: {"n": "Previous day high rejection", "b": "Pokes above yesterday's high and closes back below it, red"},
    132: {"n": "CPR resistance rejection"},
    133: {"n": "Pivot S1 breakdown", "b": "Opens above S1, then closes below it", "c": "S2 (2R if closer than 1R)"},
    134: {"n": "Pivot R1 rejection", "b": "Touches R1 and closes back below it, red"},
    135: {"n": "Camarilla L4 breakdown", "b": "Opens above L4, then closes below it", "s": "L3"},
    136: {"n": "Camarilla H3 rejection", "b": "Touches H3 and closes back below it, red", "s": "H4",
          "c": "L3 (2R if closer than 1R)"},
}


def mirrored(x):
    """The same candles upside down."""
    def make():
        df = pd.DataFrame({"o": -x.df["o"], "h": -x.df["l"], "l": -x.df["h"], "c": -x.df["c"], "v": x.df["v"]},
                          index=x.df.index)
        y = Stock(df, x.symbol, sector=x.sector, timeframe=x.timeframe)
        y.sign = -1
        y.nifty = None if x.nifty is None else -x.nifty
        y.sectors = {name: -series for name, series in x.sectors.items()}
        return y

    return x._memo("mirrored", make)


def short_of(fn):
    def run(x):
        sig = fn(mirrored(x))

        def back(levels):
            return None if levels is None else -levels

        return replace(sig, stop=-sig.stop, target=back(sig.target), trail=back(sig.trail),
                       trigger=back(sig.trigger), moving_target=back(sig.moving_target), side=-1)

    return run


def _own_texts(rule):
    """Short side texts for a strategy that was written for buying only."""
    own = OWN.get(rule["id"], {})
    name = own.get("n") or flip(rule["name"])
    return {
        "name": name, "family": name,
        "buy": own.get("b") or flip(rule["buy"]), "stop": own.get("s") or flip(rule["stop"]),
        "sell": own.get("c") or flip(rule["sell"]),
    }


def add_shorts():
    """Give every buy strategy its short twin (once)."""
    for rule in [RULES[number] for number in sorted(RULES)]:
        if rule["side"] != "buy" or rule["id"] in NOT_SHORTED:
            continue
        texts = dict(rule["short"] or _own_texts(rule))
        if texts["name"] == rule["name"]:         # the two sides must be told apart in the results
            texts["name"] += " (short)"
        add(next_number(), group=rule["group"], fn=short_of(rule["fn"]), tfs=rule["tfs"], note=rule["note"],
            side="short", variant=rule["variant"], base=rule["id"], **texts)
