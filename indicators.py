"""Technical indicators. Every value at bar t uses only bars up to t (no hindsight)."""
import numpy as np
import pandas as pd


def wilder(series, n):
    return series.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def true_range(h, l, c):
    prev = c.shift(1)
    return pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)


def atr(h, l, c, n=14):
    return wilder(true_range(h, l, c), n)


def rsi(c, n=14):
    change = c.diff()
    up = wilder(change.clip(lower=0), n)
    down = wilder(-change.clip(upper=0), n)
    return (100 * up / (up + down)).where((up + down) != 0, 50).where(up.notna())


def adx(h, l, c, n=14):
    up, down = h.diff(), -l.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    rng = wilder(true_range(h, l, c), n)
    plus_di = 100 * wilder(plus, n) / rng
    minus_di = 100 * wilder(minus, n) / rng
    total = (plus_di + minus_di).replace(0, np.nan)
    return wilder(100 * (plus_di - minus_di).abs() / total, n), plus_di, minus_di


def supertrend(h, l, c, n=10, mult=3.0):
    """Returns (line, up) where up is True while price is in an uptrend."""
    rng = atr(h, l, c, n).to_numpy()
    mid = ((h + l) / 2).to_numpy()
    close = c.to_numpy()
    size = len(close)
    line = np.full(size, np.nan)
    up = np.zeros(size, dtype=bool)
    upper = lower = np.nan
    trend = False
    for t in range(size):
        if not np.isfinite(rng[t]):
            continue
        new_upper, new_lower = mid[t] + mult * rng[t], mid[t] - mult * rng[t]
        if not np.isfinite(upper):
            upper, lower = new_upper, new_lower
        else:
            upper = new_upper if new_upper < upper or close[t - 1] > upper else upper
            lower = new_lower if new_lower > lower or close[t - 1] < lower else lower
        if trend and close[t] < lower:
            trend = False
        elif not trend and close[t] > upper:
            trend = True
        up[t] = trend
        line[t] = lower if trend else upper
    return pd.Series(line, index=c.index), pd.Series(up, index=c.index)


def psar(h, l, step=0.02, limit=0.2):
    """Parabolic SAR. Returns (dot, up)."""
    high, low = h.to_numpy(), l.to_numpy()
    size = len(high)
    dot = np.full(size, np.nan)
    up = np.zeros(size, dtype=bool)
    if size < 2:
        return pd.Series(dot, index=h.index), pd.Series(up, index=h.index)
    rising, sar, extreme, factor = True, low[0], high[0], step
    for t in range(1, size):
        sar = sar + factor * (extreme - sar)
        if rising:
            sar = min(sar, low[t - 1], low[max(t - 2, 0)])
            if low[t] < sar:
                rising, sar, extreme, factor = False, extreme, low[t], step
            elif high[t] > extreme:
                extreme, factor = high[t], min(factor + step, limit)
        else:
            sar = max(sar, high[t - 1], high[max(t - 2, 0)])
            if high[t] > sar:
                rising, sar, extreme, factor = True, extreme, high[t], step
            elif low[t] < extreme:
                extreme, factor = low[t], min(factor + step, limit)
        dot[t], up[t] = sar, rising
    return pd.Series(dot, index=h.index), pd.Series(up, index=h.index)


def ema(series, n):
    return series.ewm(span=n, adjust=False, min_periods=n).mean()


def macd(c, fast=12, slow=26, signal=9):
    line = ema(c, fast) - ema(c, slow)
    return line, ema(line, signal)


def stochastic(h, l, c, n=14, smooth=3):
    low, high = l.rolling(n).min(), h.rolling(n).max()
    k = (100 * (c - low) / (high - low).replace(0, np.nan)).rolling(smooth).mean()
    return k, k.rolling(smooth).mean()


def rolling_rows(series, n, fn):
    """Apply fn to every n-candle window at once (one row of the table per window)."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        out[n - 1:] = fn(np.lib.stride_tricks.sliding_window_view(values, n))
    return pd.Series(out, index=series.index)


def cci(h, l, c, n=20):
    typical = (h + l + c) / 3
    mean = typical.rolling(n).mean()
    spread = rolling_rows(typical, n, lambda w: np.abs(w - w.mean(axis=1, keepdims=True)).mean(axis=1))
    return (typical - mean) / (0.015 * spread.replace(0, np.nan))


def williams_r(h, l, c, n=14):
    high, low = h.rolling(n).max(), l.rolling(n).min()
    return -100 * (high - c) / (high - low).replace(0, np.nan)


def mfi(h, l, c, v, n=14):
    typical = (h + l + c) / 3
    flow = typical * v
    change = typical.diff()
    up = flow.where(change > 0, 0.0).rolling(n).sum()
    down = flow.where(change < 0, 0.0).rolling(n).sum()
    return (100 * up / (up + down).replace(0, np.nan)).where(change.rolling(n).count() == n)


def obv(c, v):
    return (np.sign(c.diff()).fillna(0) * v).cumsum()


def money_flow_volume(h, l, c, v):
    return (((c - l) - (h - c)) / (h - l).replace(0, np.nan)).fillna(0) * v


def cmf(h, l, c, v, n=20):
    return money_flow_volume(h, l, c, v).rolling(n).sum() / v.rolling(n).sum().replace(0, np.nan)


def wma(series, n):
    weights = np.arange(1, n + 1, dtype=float)
    return rolling_rows(series, n, lambda w: w @ weights / weights.sum())


def hma(series, n=20):
    return wma(2 * wma(series, n // 2) - wma(series, n), int(round(n ** 0.5)))


def heikin_ashi(o, h, l, c):
    close = (o + h + l + c) / 4
    values = close.to_numpy()
    opens = np.empty(len(values))
    opens[0] = (o.iloc[0] + c.iloc[0]) / 2
    for t in range(1, len(values)):
        opens[t] = (opens[t - 1] + values[t - 1]) / 2
    opened = pd.Series(opens, index=c.index)
    low = pd.concat([l, opened, close], axis=1).min(axis=1)
    return opened, close, low


def aroon(h, l, n=25):
    up = rolling_rows(h, n + 1, lambda w: 100 * w.argmax(axis=1) / n)
    down = rolling_rows(l, n + 1, lambda w: 100 * w.argmin(axis=1) / n)
    return up, down


def vortex(h, l, c, n=14):
    total = true_range(h, l, c).rolling(n).sum()
    plus = (h - l.shift(1)).abs().rolling(n).sum() / total
    minus = (l - h.shift(1)).abs().rolling(n).sum() / total
    return plus, minus


def trix(c, n=15, signal=9):
    line = change(ema(ema(ema(c, n), n), n)) * 100
    return line, line.rolling(signal).mean()


def pivots(values, k, highs):
    """Swing points as (bar it became known, bar it happened, price).

    A swing needs k bars on each side, so it is only usable k bars after it happens.
    """
    out = []
    for i in range(k, len(values) - k):
        window = values[i - k:i + k + 1]
        if (window.argmax() if highs else window.argmin()) == k:
            out.append((i + k, i, float(values[i])))
    return out

# ---------------------------------------------------------------- used by the strategy families

def change(c, n=1):
    """Fraction moved over n candles. On mirrored (negative) prices a fall counts as a rise."""
    moved = c / c.shift(n) - 1
    return moved.where(~(c.shift(n) < 0), -moved)


def dema(c, n):
    one = ema(c, n)
    return 2 * one - ema(one, n)


def tema(c, n):
    one = ema(c, n)
    two = ema(one, n)
    return 3 * one - 3 * two + ema(two, n)


def zlema(c, n):
    return ema(c + (c - c.shift((n - 1) // 2)), n)


def vwma(c, v, n):
    return (c * v).rolling(n).sum() / v.rolling(n).sum().replace(0, np.nan)


def kama(c, n=10):
    """Kaufman's adaptive average: fast in a clean move, slow in noise."""
    moved = (c - c.shift(n)).abs()
    noise = c.diff().abs().rolling(n).sum().replace(0, np.nan)
    speed = ((moved / noise).fillna(0) * (2 / 3 - 2 / 31) + 2 / 31) ** 2
    values, rate = c.to_numpy(), speed.to_numpy()
    out = np.full(len(values), np.nan)
    if len(values) > n:
        level = values[n - 1]
        for t in range(n, len(values)):
            level += rate[t] * (values[t] - level)
            out[t] = level
    return pd.Series(out, index=c.index)


def linreg(c, n):
    """Least-squares line over the last n candles: (its value now, its slope)."""
    x = np.arange(n, dtype=float) - (n - 1) / 2
    slope = rolling_rows(c, n, lambda w: w @ x / (x @ x))
    return c.rolling(n).mean() + slope * (n - 1) / 2, slope


def stoch_rsi(c, n=14, smooth=3):
    value = rsi(c, n)
    low, high = value.rolling(n).min(), value.rolling(n).max()
    k = (100 * (value - low) / (high - low).replace(0, np.nan)).rolling(smooth).mean()
    return k, k.rolling(smooth).mean()


def cmo(c, n=14):
    change = c.diff()
    up, down = change.clip(lower=0).rolling(n).sum(), (-change.clip(upper=0)).rolling(n).sum()
    return 100 * (up - down) / (up + down).replace(0, np.nan)


def ultimate(h, l, c):
    before = c.shift(1)
    low = pd.concat([l, before], axis=1).min(axis=1)
    pressure = c - low
    span = pd.concat([h, before], axis=1).max(axis=1) - low
    a, b, d = (pressure.rolling(n).sum() / span.rolling(n).sum().replace(0, np.nan) for n in (7, 14, 28))
    return 100 * (4 * a + 2 * b + d) / 7


def awesome(h, l):
    mid = (h + l) / 2
    return mid.rolling(5).mean() - mid.rolling(34).mean()


def fisher(h, l, n=9):
    mid = (h + l) / 2
    low, high = mid.rolling(n).min(), mid.rolling(n).max()
    place = ((mid - low) / (high - low).replace(0, np.nan) - 0.5).to_numpy()
    out = np.full(len(place), np.nan)
    value = line = 0.0
    for t in range(n - 1, len(place)):
        step = place[t] if np.isfinite(place[t]) else 0.0
        value = min(max(0.66 * step + 0.67 * value, -0.999), 0.999)
        line = 0.5 * np.log((1 + value) / (1 - value)) + 0.5 * line
        out[t] = line
    return pd.Series(out, index=h.index)


def tsi(c, long=25, short=13):
    change = c.diff()
    top = ema(ema(change, long), short)
    bottom = ema(ema(change.abs(), long), short).replace(0, np.nan)
    return 100 * top / bottom


def kst(c):
    def part(period, smooth):
        return change(c, period).rolling(smooth).mean()

    line = 100 * (part(10, 10) + 2 * part(15, 10) + 3 * part(20, 10) + 4 * part(30, 15))
    return line, line.rolling(9).mean()


def coppock(c):
    return wma(change(c, 14) * 100 + change(c, 11) * 100, 10)


def dpo(c, n=20):
    return c - c.rolling(n).mean().shift(n // 2 + 1)


def connors_rsi(c):
    step = np.sign(c.diff().fillna(0).to_numpy())
    streak = np.zeros(len(step))
    for t in range(1, len(step)):
        if step[t]:
            streak[t] = streak[t - 1] + step[t] if streak[t - 1] * step[t] > 0 else step[t]
    rank = rolling_rows(change(c), 100, lambda w: 100 * (w[:, :-1] < w[:, -1:]).mean(axis=1))
    return (rsi(c, 3) + rsi(pd.Series(streak, index=c.index), 2) + rank) / 3


def vigor(o, h, l, c, n=10):
    def smooth(s):
        return (s + 2 * s.shift(1) + 2 * s.shift(2) + s.shift(3)) / 6

    line = smooth(c - o).rolling(n).sum() / smooth(h - l).rolling(n).sum().replace(0, np.nan)
    return line, smooth(line)


def ease_of_movement(h, l, v, n=14):
    moved = ((h + l) / 2).diff()
    box = v.replace(0, np.nan) / (h - l).replace(0, np.nan)
    return (moved / box).rolling(n, min_periods=n // 2).mean()


def klinger(h, l, c, v):
    total = h + l + c
    force = v * np.sign(total.diff()).fillna(0)
    line = ema(force, 34) - ema(force, 55)
    return line, ema(line, 13)


def negative_volume(c, v):
    """Price changes of quieter candles only."""
    moved = change(c).where(v < v.shift(1), 0.0).fillna(0)
    return (1 + moved).cumprod()
