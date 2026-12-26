"""Strategy texts are written once: words in [brackets] turn round for the short side.

"Close [above] the [high]" reads "Close below the low" when sold short. A pair such as
[30|70] gives the first for the buy side and the second for the short side.
"""
import re

_PAIRS = [
    ("above", "below"), ("high", "low"), ("highs", "lows"), ("highest", "lowest"), ("up", "down"),
    ("green", "red"), ("rising", "falling"), ("rises", "falls"), ("rise", "fall"), ("bullish", "bearish"),
    ("positive", "negative"), ("top", "bottom"), ("support", "resistance"), ("uptrend", "downtrend"),
    ("breakout", "breakdown"), ("crossover", "crossunder"), ("over", "under"), ("oversold", "overbought"),
    ("buy", "sell"), ("rally", "sell-off"), ("dip", "bounce"), ("strong", "weak"), ("strength", "weakness"),
]
OPPOSITE = {**{a: b for a, b in _PAIRS}, **{b: a for a, b in _PAIRS}, "higher": "lower", "lower": "higher"}


_MORE = [("peak", "trough"), ("demand", "supply"), ("accumulation", "distribution"), ("upward", "downward"),
         ("upwards", "downwards"), ("stronger", "weaker"), ("morning", "evening"), ("rose", "fell")]
FLIPPED = {**OPPOSITE, **{a: b for a, b in _MORE}, **{b: a for a, b in _MORE}, "upper": "lower"}
_EDGES = r"(?= (?:band|wick|shadow|half)\b)"


def flip(text):
    """Turn a plain sentence round, word by word (for the older texts written without brackets)."""
    def pick(match):
        word = match.group(0)
        other = FLIPPED.get(word.lower())
        if other is None:
            return word
        return other[0].upper() + other[1:] if word[0].isupper() else other

    text = re.sub(r"\b[Ll]ower\b" + _EDGES, lambda m: "\x01" if m.group(0)[0] == "l" else "\x02", text)
    text = re.sub(r"[A-Za-z]+", pick, text)
    return text.replace("\x01", "upper").replace("\x02", "Upper")


def say(text, side):
    """side 1 = as written, -1 = turned round."""
    def pick(match):
        word = match.group(1)
        if "|" in word:
            return word.split("|")[0 if side > 0 else 1]
        if side > 0:
            return word
        other = OPPOSITE[word.lower()]
        return other[0].upper() + other[1:] if word[0].isupper() else other

    return re.sub(r"\[([^\]]*)\]", pick, text)
