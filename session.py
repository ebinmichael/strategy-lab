"""Intraday helpers: what a day trader knows at each candle (nothing from later candles)."""
from functools import cached_property

import numpy as np
import pandas as pd


class SessionHelpers:
    """Mixed into Stock. Needs self.dates, self.o/h/l/c/v (intraday candles)."""

    @cached_property
    def day(self):
        return pd.factorize(self.dates.normalize())[0]

    @cached_property
    def minute(self):
        """Minutes after 09:15 at which each candle starts."""
        return np.asarray(self.dates.hour * 60 + self.dates.minute) - 555

    def by_day(self, series):
        return series.groupby(self.day)

    @cached_property
    def bar_no(self):
        return pd.Series(1, index=self.dates).groupby(self.day).cumsum() - 1

    @cached_property
    def vwap(self):
        typical = (self.h + self.l + self.c) / 3
        traded = self.by_day(self.v).cumsum()
        return self.by_day(typical * self.v).cumsum() / traded.replace(0, np.nan)

    @cached_property
    def day_bars(self):
        """One row per day (index = day number)."""
        return self.df.groupby(self.day).agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"})

    def per_candle(self, daily):
        """Spread a per-day Series over that day's candles."""
        return pd.Series(daily.to_numpy()[self.day], index=self.dates)

    def yesterday(self, column):
        return self.per_candle(self.day_bars[column].shift(1))

    @cached_property
    def day_open(self):
        return self.by_day(self.o).transform("first")

    @cached_property
    def day_high_before(self):
        """Highest price earlier today, not counting this candle."""
        return self.by_day(self.by_day(self.h).cummax()).shift(1)

    @cached_property
    def day_low_so_far(self):
        return self.by_day(self.l).cummin()

    def opening(self, minutes):
        """High and low of the first `minutes`; empty until that range is complete."""
        def make():
            inside = pd.Series(self.minute < minutes, index=self.dates)
            high = self.by_day(self.h.where(inside)).transform("max")
            low = self.by_day(self.l.where(inside)).transform("min")
            return high.where(~inside), low.where(~inside)
        return self._memo(("opening", minutes), make)

    def opening_volume(self, minutes):
        """(today's volume in the first `minutes`, the average of the 10 days before)."""
        inside = pd.Series(self.minute < minutes, index=self.dates)
        per_day = self.by_day(self.v.where(inside, 0.0)).sum()
        usual = per_day.rolling(10, min_periods=3).mean().shift(1)
        return self.per_candle(per_day).where(~inside), self.per_candle(usual)

    def first_of_day(self, condition):
        """Keep only the first candle of each day where the condition is true."""
        condition = condition.fillna(False).astype(bool)
        return condition & (self.by_day(condition.astype(int)).cumsum() == 1)

    def after(self, minutes):
        return pd.Series(self.minute >= minutes, index=self.dates)

    def before(self, minutes):
        return pd.Series(self.minute < minutes, index=self.dates)
