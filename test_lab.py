"""Checks for the simulator and the strategies. Run:  python -m unittest test_lab -v"""
import unittest
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

import backtest
import data
import engine
import mirror
import upstox_feed
from catalog import BY_ID, STRATEGIES
from strategies import Stock

NEEDS_FILES = {41, 42, 43}


def candles(seed, index, drift=0.0006, move=0.02):
    rng = np.random.default_rng(seed)
    size = len(index)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, move, size)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, move / 3, size))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, move / 2, size)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, move / 2, size)))
    volume = rng.lognormal(12, 0.8, size)
    return pd.DataFrame({"o": open_, "h": high, "l": low, "c": close, "v": volume}, index=index)


def fake_market(seed, size=900):
    return candles(seed, pd.bdate_range("2019-01-01", periods=size))


def fake_intraday(seed, days=60, minutes=5):
    """Days of intraday candles with overnight gaps and busy openings."""
    rng = np.random.default_rng(seed)
    stamps = [day + pd.Timedelta(minutes=555 + minutes * i)
              for day in pd.bdate_range("2026-01-05", periods=days) for i in range(375 // minutes)]
    df = candles(seed, pd.DatetimeIndex(stamps), drift=0.0, move=0.0035)
    per_day = 375 // minutes
    for day in range(1, days):
        df.iloc[day * per_day:, :4] *= 1 + rng.normal(0, 0.018)
        df.iloc[day * per_day:day * per_day + 3, 4] *= 1 + 3 * rng.random()
    return df


def stock(df, timeframe="1d"):
    if timeframe != "1d":
        return Stock(df, "TEST.NS", timeframe=timeframe)
    market = fake_market(99)["c"].iloc[:len(df)]
    sectors = {f"S{i}": fake_market(100 + i)["c"].iloc[:len(df)] for i in range(6)}
    return Stock(df, "TEST.NS", "S0", market, sectors)


def session_for(df, timeframe="1d"):
    built = stock(df, timeframe)
    return SimpleNamespace(stock=lambda tf=timeframe: built, index_starts={})


def signals(entry_at, stop, size, **kw):
    entry = np.zeros(size, dtype=bool)
    entry[entry_at] = True
    return engine.Signals(entry, np.full(size, float(stop)), **kw)


class SimulatorTests(unittest.TestCase):
    def run_bars(self, bars, sig, **kw):
        o, h, l, c = (np.array(x, dtype=float) for x in zip(*bars))
        return engine.simulate(o, h, l, c, sig, cost=0.0, **kw)

    def test_buys_next_open_and_hits_target(self):
        trades = self.run_bars([(99, 101, 98, 100), (100, 103, 99, 102), (102, 111, 101, 108)],
                               signals(0, 95, 3, target_r=2))
        self.assertEqual(trades[0]["entry"], 100)
        self.assertEqual(trades[0]["exit"], 110)
        self.assertEqual(trades[0]["reason"], "Target")

    def test_stop_comes_first_when_both_are_touched(self):
        trades = self.run_bars([(99, 101, 98, 100), (100, 115, 94, 102)], signals(0, 95, 2, target_r=2))
        self.assertEqual((trades[0]["reason"], trades[0]["exit"]), ("Stop loss", 95))

    def test_gap_below_stop_exits_at_open(self):
        trades = self.run_bars([(99, 101, 98, 100), (100, 101, 99, 100), (90, 92, 88, 91)],
                               signals(0, 95, 3))
        self.assertEqual(trades[0]["exit"], 90)

    def test_half_booking_then_sell_signal(self):
        sell = np.array([False, False, True, False])
        trades = self.run_bars(
            [(99, 101, 98, 100), (100, 111, 99, 110), (110, 112, 108, 109), (108, 109, 107, 108)],
            signals(0, 95, 4, partial_r=2, exit=sell))
        self.assertEqual(trades[0]["exit"], 109)          # half at 110, half at 108
        self.assertEqual(trades[0]["reason"], "Sell signal")

    def test_trigger_not_reached_means_no_trade(self):
        trigger = np.full(2, 105.0)
        trades = self.run_bars([(99, 101, 98, 100), (100, 104, 99, 102)],
                               signals(0, 95, 2, trigger=trigger))
        self.assertEqual(trades, [])

    def test_cost_is_charged(self):
        o = h = l = c = np.array([100.0, 100.0, 100.0])
        trades = engine.simulate(o, h, l, c, signals(0, 90, 3, max_hold=1), cost=0.003)
        self.assertAlmostEqual(trades[0]["ret"], -0.003)

    def test_day_mode_sells_at_quarter_past_three(self):
        clock = (np.zeros(3, int), np.array([300, 305, 360]))
        trades = self.run_bars([(99, 101, 98, 100), (100, 102, 99, 101), (103, 104, 102, 103)],
                               signals(0, 95, 3), session=clock)
        self.assertEqual((trades[0]["reason"], trades[0]["exit"]), ("Square off", 103))

    def test_day_mode_never_carries_a_signal_overnight_or_buys_late(self):
        bars = [(100, 101, 99, 100)] * 3
        overnight = (np.array([0, 1, 1]), np.array([370, 0, 5]))
        late = (np.zeros(3, int), np.array([340, 345, 350]))
        for clock in (overnight, late):
            self.assertEqual(self.run_bars(bars, signals(0, 95, 3), session=clock), [])

    def test_moving_target_uses_the_previous_candle(self):
        level = np.array([104.0, 999.0, 999.0])
        trades = self.run_bars([(99, 101, 98, 100), (100, 105, 99, 102), (102, 103, 101, 102)],
                               signals(0, 95, 3, moving_target=level))
        self.assertEqual((trades[0]["reason"], trades[0]["exit"]), ("Target", 104))


class ShortSideTests(unittest.TestCase):
    """Selling first and buying back later."""

    def run_bars(self, bars, **kw):
        o, h, l, c = (np.array(x, dtype=float) for x in zip(*bars))
        return engine.simulate(o, h, l, c, signals(0, 105, len(c), side=-1, **kw), cost=0.0)

    def test_sells_next_open_and_covers_at_target(self):
        trade = self.run_bars([(101, 102, 99, 100), (100, 101, 97, 98), (98, 99, 89, 92)], target_r=2)[0]
        self.assertEqual((trade["side"], trade["entry"], trade["stop"], trade["exit"], trade["reason"]),
                         (-1, 100, 105, 90, "Target"))
        self.assertAlmostEqual(trade["ret"], 0.10)

    def test_stop_above_comes_first_and_a_gap_covers_at_the_open(self):
        both = self.run_bars([(101, 102, 99, 100), (100, 106, 85, 95)], target_r=2)[0]
        self.assertEqual((both["reason"], both["exit"]), ("Stop loss", 105))
        gap = self.run_bars([(101, 102, 99, 100), (100, 101, 99, 100), (110, 112, 108, 109)])[0]
        self.assertEqual(gap["exit"], 110)
        self.assertAlmostEqual(gap["ret"], -0.10)

    def test_the_twin_of_the_golden_cross_is_the_death_cross(self):
        df = fake_market(4)
        twin = next(s for s in STRATEGIES if s["base"] == 11 and s["side"] == "short")
        sig = twin["fn"](stock(df))
        fast, slow = df["c"].rolling(50).mean(), df["c"].rolling(200).mean()
        expected = (fast < slow) & (fast.shift(1) >= slow.shift(1))
        self.assertEqual(sig.side, -1)
        np.testing.assert_array_equal(sig.entry, expected.to_numpy())
        np.testing.assert_allclose(sig.stop[sig.entry], df["c"].to_numpy()[sig.entry] * 1.10)   # 10% above

    def test_percentages_turn_round_on_the_mirrored_chart(self):
        x = stock(fake_market(6))
        y = mirror.mirrored(x)
        np.testing.assert_allclose(-y.times(y.c, 1.05), x.c * 0.95)          # "5% higher" means 5% lower
        np.testing.assert_allclose(y.gain(y.c / y.c.shift(1)).dropna(), -(x.c / x.c.shift(1) - 1).dropna())
        np.testing.assert_allclose(-y.h, x.l)

    def test_every_buy_rule_has_one_twin(self):
        buys = {s["id"]: s for s in STRATEGIES if s["side"] == "buy"}
        shorts = [s for s in STRATEGIES if s["side"] == "short"]
        self.assertEqual(sorted(s["base"] for s in shorts), sorted(set(buys) - mirror.NOT_SHORTED))
        names = [s["name"] for s in STRATEGIES]
        self.assertEqual(len(names), len(set(names)))
        for s in shorts:
            self.assertEqual((s["group"], s["tfs"]), (buys[s["base"]]["group"], buys[s["base"]]["tfs"]), s["name"])
            self.assertNotIn("[", s["buy"] + s["stop"] + s["sell"] + s["name"])

    def test_return_chart_agrees_with_a_candle_by_candle_count(self):
        def slowly(c, trades, start, cost):
            curve, value, done = np.ones(len(c)), 1.0, start
            for t in trades:
                first, last = t["entry_i"], t["exit_i"]
                curve[done:first] = value
                for i in range(first, last):
                    worth = c[i] / t["entry"]
                    if t["booked"] and i >= t["booked"][0]:
                        worth = 0.5 * t["booked"][1] / t["entry"] + 0.5 * worth
                    if t["side"] < 0:
                        worth = 2 - worth
                    curve[i] = value * max(worth - cost / 2, 0)
                value *= 1 + t["ret"]
                curve[last], done = value, last + 1
            curve[done:] = value
            return curve[start:]

        x = stock(fake_market(7))
        o, h, l, c = x.arrays
        halves = 0
        for s in STRATEGIES:
            if "1d" not in s["tfs"] or s["id"] in NEEDS_FILES or s["id"] % 9:
                continue
            trades = engine.simulate(o, h, l, c, s["fn"](x), 0, 0.002)
            halves += sum(bool(t["booked"]) for t in trades)
            np.testing.assert_allclose(engine.equity_curve(c, trades, 20 if not trades else 0, 0.002),
                                       slowly(c, trades, 20 if not trades else 0, 0.002), err_msg=s["name"])

        sig = signals(0, 95, 4, partial_r=2)
        bars = [np.array(v, dtype=float) for v in ([99, 100, 110, 108], [101, 111, 112, 109], [98, 99, 108, 107],
                                                   [100, 110, 109, 108])]
        trades = engine.simulate(*bars, sig, cost=0.002)
        self.assertTrue(trades[0]["booked"])
        np.testing.assert_allclose(engine.equity_curve(bars[3], trades, 0, 0.002), slowly(bars[3], trades, 0, 0.002))


class NoHindsightTests(unittest.TestCase):
    """Signals for past candles must not change when future candles are added."""

    def compare(self, part, whole, cut):
        np.testing.assert_array_equal(part.entry, whole.entry[:cut])
        np.testing.assert_allclose(part.stop[part.entry], whole.stop[:cut][part.entry])
        for name in ("exit", "target", "trail", "trigger", "moving_target"):
            a, b = getattr(part, name), getattr(whole, name)
            if a is not None:
                np.testing.assert_allclose(a.astype(float), b[:cut].astype(float))

    def check(self, timeframe, make_data, cuts, seeds):
        total = {}
        for seed in seeds:
            df = make_data(seed)
            full = stock(df, timeframe)
            for s in STRATEGIES:
                if timeframe not in s["tfs"] or s["id"] in NEEDS_FILES:
                    continue
                whole = s["fn"](full)
                total[s["id"]] = total.get(s["id"], 0) + int(whole.entry.sum())
                for cut in cuts:
                    with self.subTest(strategy=s["name"], timeframe=timeframe, seed=seed, cut=cut):
                        self.compare(s["fn"](stock(df.iloc[:cut], timeframe)), whole, cut)
        print(f"\n{timeframe}: never triggered on fake data:", [n for n, count in total.items() if not count])

    def test_daily(self):
        self.check("1d", fake_market, (450, 701), (1, 2, 3))

    def test_five_minute(self):
        self.check("5m", fake_intraday, (1530, 1935, 3011), (1, 2, 3))  # cuts fall at different times of day

    def test_hourly(self):
        self.check("1h", lambda seed: fake_intraday(seed, days=130, minutes=60), (451, 702), (1, 2))

    def test_numbers_are_unique_and_described(self):
        numbers = [s["id"] for s in STRATEGIES]
        self.assertEqual(numbers, list(range(1, len(numbers) + 1)))
        for s in STRATEGIES:
            self.assertTrue(s["buy"] and s["stop"] and s["sell"] and s["group"], s["name"])


class DateRangeTests(unittest.TestCase):
    def test_range_limits_and_ignores_later_data(self):
        for timeframe, df, first, last in (("1d", fake_market(5), 300, 600),
                                           ("5m", fake_intraday(5), 750, 75 * 40 - 1)):
            since, until = df.index[first].normalize(), df.index[last].normalize()
            end = int(df.index.searchsorted(until + pd.Timedelta(days=1)))
            full, cut = session_for(df, timeframe), session_for(df.iloc[:end], timeframe)
            for s in STRATEGIES:
                if timeframe not in s["tfs"] or s["id"] in NEEDS_FILES:
                    continue
                _, raw = backtest.run(full, s, since, until, 0.001, timeframe)
                _, same = backtest.run(cut, s, since, None, 0.001, timeframe)
                with self.subTest(strategy=s["name"], timeframe=timeframe):
                    self.assertEqual((raw["dates"][0].normalize(), raw["dates"][-1].normalize()), (since, until))
                    self.assertTrue(all(since <= d.normalize() <= until for d in raw["signal_dates"]))
                    self.assertEqual([(t["entry_date"], t["ret"]) for t in raw["trades"]],
                                     [(t["entry_date"], t["ret"]) for t in same["trades"]])
                    if timeframe != "1d":                          # day mode: nothing is held overnight
                        for t in raw["trades"]:
                            self.assertEqual(t["entry_date"].date(), t["exit_date"].date())

    def test_day_rules_are_refused_on_daily_charts(self):
        result, raw = backtest.run(session_for(fake_market(1)), BY_ID[9], None, None, 0.001, "1d")
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(raw)

    def test_temporary_doubling_is_repaired(self):
        good = fake_market(3, 60)
        bad = good.copy()
        bad.iloc[20:27, 0:4] *= 2
        fixed, stretches = data.repair_spikes(bad)
        np.testing.assert_allclose(fixed[["o", "h", "l", "c"]], good[["o", "h", "l", "c"]])
        self.assertEqual(stretches, [(good.index[20], good.index[26])])
        halved = good.copy()                       # a lasting drop is left alone
        halved.iloc[30:, 0:4] /= 2
        self.assertEqual(data.repair_spikes(halved)[1], [])

    def test_empty_range_is_refused(self):
        dates = fake_market(1).index
        with self.assertRaises(data.DataError):
            backtest.window(dates, dates[10], dates[10])


class LongHistoryTests(unittest.TestCase):
    def test_requests_cover_every_day_once(self):
        for months in (1, 3):
            parts = list(upstox_feed.blocks(date(2022, 1, 1), date(2026, 12, 25), months))
            self.assertEqual(parts[0][0], date(2022, 1, 1))
            self.assertGreaterEqual(parts[-1][1], date(2026, 12, 25))
            for (_, end), (start, _) in zip(parts, parts[1:]):
                self.assertEqual((start - end).days, 1)
        self.assertEqual(len(list(upstox_feed.blocks(date(2025, 2, 10), date(2025, 5, 3), 3))), 2)

    def test_upstox_rows_become_ordered_india_time_candles(self):
        rows = [["2026-12-24T09:20:00+05:30", 10, 12, 9, 11, 500, 0],
                ["2026-12-24T09:15:00+05:30", 9, 10, 8, 10, 400, 0],
                ["2026-12-24T09:15:00+05:30", 9, 10, 8, 10, 400, 0],
                ["2026-12-24T15:30:00+05:30", 11, 11, 11, 11, 0, 0]]
        df = data.tidy(upstox_feed.frame(rows))
        self.assertEqual(list(df.index.strftime("%H:%M")), ["09:15", "09:20"])
        self.assertEqual(list(df.columns), list("ohlcv"))

    def test_detail_stays_small_on_long_histories(self):
        session = session_for(fake_intraday(2, days=80), "5m")
        result = backtest.detail(session, BY_ID[4], None, None, 0.001, "5m")
        self.assertLessEqual(len(result["series"]["dates"]), 2 * backtest.CHART_POINTS)
        self.assertEqual(len(result["price"]["dates"]), 300)
        self.assertEqual(result["trade_total"], len(result["trade_list"]))
        last = result["trade_list"][-1]
        self.assertIn(last["entry_date"], result["price"]["dates"])


if __name__ == "__main__":
    unittest.main()
