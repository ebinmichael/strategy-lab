# Strategy Lab

Backtests 146 day trading and swing strategies on an NSE (or BSE) stock and shows a live dashboard.
For education only. It is not investment advice.

## Run

Double-click `start.bat`, or:

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:8765. It needs an internet connection for prices.

## Using it

1. Pick a stock: type a letter and choose from the list (main board NSE stocks; for SME or BSE stocks
   type the full symbol or name).
2. Pick the candle size and the dates.
3. Pick strategies: search by name or condition, filter by day trade / swing or category, tick what you want.
4. Run. Click any result to see its rules, chart and trades.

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

- Signal at the close, buy at the next open. Some patterns buy only if the next candle crosses a trigger price.
- Buy side only, one position at a time.
- If stop and target are both touched in one candle, the stop is assumed first.
- A gap below the stop exits at the open.
- Cost per round trip is taken from every trade (default 0.3%, or 0.1% for day trading).
- A trade still open at the end is listed but not counted in win rate or averages.
- **Day trading** (always on for day trade strategies, a tick box for the others on intraday charts):
  no new buy from 3:00 pm, everything sold at 3:15 pm.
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

- With this many strategies, some will look good by luck. Check the same one on other stocks.
- Some are simplified: Turtle uses one unit; Relative strength and Sector rotation are applied to one stock;
  CANSLIM checks price only, not earnings.
- Chart patterns are one exact definition each. A trader reading a chart by eye may disagree.
- No short selling, futures or options.
- Only stocks that exist today can be picked, which flatters results (survivorship bias).

## Optional event files

- `events/results_dates.csv` (strategy 41): `symbol,date`, for example `RELIANCE,2025-10-17`
- `events/index_changes.csv` (strategy 43): `symbol,announce_date,effective_date`

## Adding or changing a rule

| File | Strategies |
|---|---|
| `strategies.py` | the first 43 (swing) |
| `extra.py` | more swing rules that work on any candle size |
| `daytrade.py` | day trading rules |
| `catalog.py` | names and written conditions of the first 43 |

In `extra.py` and `daytrade.py` the written conditions sit just above each rule. Give a new rule the next
unused number, then run:

    python -m unittest test_lab -v
