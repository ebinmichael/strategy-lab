# Strategy Lab

Backtests 1,569 day trading and swing strategies, buy and short, on an NSE (or BSE) stock and shows a live
dashboard.
For education only. It is not investment advice.

## Run

Double-click `start.bat`, or:

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:8765. It needs an internet connection for prices.

## On a server

`app.py` listens on 127.0.0.1 only, so put a web server such as nginx in front of it (turn response buffering
off for the live progress). These environment variables change the defaults:

| Variable | Meaning | Default |
|---|---|---|
| `STRATEGYLAB_HOSTS` | extra host names to answer to, comma separated | none |
| `STRATEGYLAB_PORT` | port | 8765 |
| `STRATEGYLAB_RUNS` | backtests computing at the same time; others wait | 4 |
| `STRATEGYLAB_SESSIONS` | stocks kept in memory | 4 |

Start it with `python app.py --no-browser`. The app has no login, so anyone who can reach it can use it.

## Using it

1. Pick a stock: type a letter and choose from the list (main board NSE stocks; for SME or BSE stocks
   type the full symbol or name).
2. Pick the candle size and the dates.
3. Pick strategies. The classic 146 are selected at the start. One button each selects all buy, all day
   trading, all swing or everything. Open a category to tick single ideas and settings (green = buy,
   red = short), or search by name or condition.
4. Run, and stop whenever you like. Results are summed up by category; click a category to see only its
   strategies, and click any result to see its rules, chart and trades.

## The strategies

| Category | What is in it |
|---|---|
| Breakouts, Moving averages, Trend following | highs and lows, squeezes, crossovers, trend indicators |
| Momentum, Pullbacks, Mean reversion | oscillators, dips in a trend, stretched prices |
| Volume, Candlestick patterns, Price action, Chart patterns, Smart money | volume signals, candle and chart shapes |
| Calendar & events | days of the week and month, results dates, dividends |
| Opening range, VWAP, Pivots & levels, Gaps & intraday momentum, Time of day | day trading only |

1,569 = 786 buy rules and 783 short rules. Many are the same idea with different settings (for example
several moving average lengths). A short rule is the buy rule turned upside down: a close above the 20-candle
high becomes a close below the 20-candle low.

How long a run takes depends on the number of candles. All daily strategies on 20 years take well under a
minute. All strategies on 5 years of 5 minute candles take several minutes.

## Data (free, no login)

Daily and weekly candles come from Yahoo Finance: full history (large stocks from 1996), adjusted for splits.

Intraday candles come from Upstox for NSE stocks, and from Yahoo for BSE stocks or if Upstox does not answer:

| Candles | Upstox | Yahoo |
|---|---|---|
| 1 minute | last 1 year | about 8 days |
| 5, 15, 30 minutes | since January 2022 | about 60 days |
| 1 hour | since January 2022 | about 2 years |

- The page shows which source and dates each test used.
- The first load of a stock takes a little longer. Downloads are cached in `.cache/`.
- Upstox needs `upstox-data/NSE.json.gz`, its public list of NSE stock codes. To refresh it (for newly
  listed or renamed stocks), download it again from
  https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz and replace the file.
- Upstox's documentation shows a login token in its examples. The candle feed answers without one today,
  and the app sends none. If that changes, the app says so and uses Yahoo.
- Yahoo's intraday data has holes (often no volume for the first candle of the day). Old daily data has
  errors: a few days shown at a multiple of the price (Reliance, late 1997) are corrected and reported.

## How trades are simulated

- Signal at the close, trade at the next open. Some patterns trade only if the next candle crosses a trigger price.
- One position at a time. A strategy either buys first or sells first (short).
- If stop and target are both touched in one candle, the stop is assumed first.
- A gap past the stop exits at the open.
- Cost per round trip is taken from every trade (default 0.3%, or 0.1% for day trading).
- A trade still open at the end is listed but not counted in win rate or averages.
- **Day trading** (always on for day trade strategies, a tick box for the others on intraday charts):
  no new trade from 3:00 pm, everything closed at 3:15 pm.
- On intraday charts, "20-day", "50 SMA" and so on count candles, and percentage limits written for daily
  candles are scaled down to suit the smaller candle.
- Trades happen only inside the chosen dates. Indicators still use earlier prices to warm up, and nothing
  after the To date is used.

## Verdict labels

- **Held up**: 20+ trades, positive average, profit factor 1.3+, and still positive in the last 30% of the period.
- **Slightly positive**: positive average but misses one of the above.
- **Lost money**: average trade is zero or negative.
- **Too few trades**: under 20, so the numbers say very little.

## Limits

- With this many strategies, many will look good by luck alone. Check the same one on other stocks and dates.
- In the NSE cash market a short cannot be held overnight. Swing short results assume you could; in practice
  that needs stock futures, whose costs, lot sizes and margins are not modelled.
- Some are simplified: Turtle uses one unit; Relative strength and Sector rotation are applied to one stock;
  CANSLIM checks price only, not earnings.
- Chart patterns are one exact definition each. A trader reading a chart by eye may disagree.
- Not covered, because this data cannot test them: futures and options strategies, pairs and other
  multi-stock strategies, news, fundamentals and order book strategies.
- Only stocks that exist today can be picked, which flatters results (survivorship bias).

## Optional event files

- `events/results_dates.csv` (strategy 41): `symbol,date`, for example `RELIANCE,2025-10-17`
- `events/index_changes.csv` (strategy 43): `symbol,announce_date,effective_date`

## Adding or changing a rule

| File | Strategies |
|---|---|
| `catalog.py`, `strategies.py` | the first 43: names and conditions, and their rules |
| `extra.py`, `daytrade.py` | numbers 44 to 146 |
| `families.py` | swing ideas, each with several settings |
| `day_families.py` | day trading ideas, each with several settings |
| `mirror.py` | makes the short version of every buy rule |
| `registry.py` | numbering |

In `families.py` and `day_families.py` one `@family` block is one idea: its texts (words in [brackets] turn
round for the short side), its rule and its list of settings. A new strategy gets its short version by itself.
Then run:

    python -m unittest test_lab -v

The full test run takes a while, because it checks every strategy for hindsight.
