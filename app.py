"""Strategy Lab web server. Run:  python app.py   then open http://127.0.0.1:8765"""
import json
import math
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

import backtest
import data
import upstox_feed
from catalog import BY_ID, STRATEGIES

PORT = 8765
WEB = Path(__file__).resolve().parent / "web"
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
SESSION_SECONDS = 10 * 60
MOST_SESSIONS = 4        # long intraday histories take memory
_sessions = {}
_lock = threading.Lock()


def get_session(symbol):
    symbol = data.check_symbol(symbol)
    with _lock:
        cached = _sessions.get(symbol)
    if cached and time.time() - cached[0] < SESSION_SECONDS:
        return cached[1]
    session = backtest.Session(symbol)
    with _lock:
        _sessions[symbol] = (time.time(), session)
        while len(_sessions) > MOST_SESSIONS:
            del _sessions[min(_sessions, key=lambda k: _sessions[k][0])]
    return session


def clean(value):
    """Make numpy values and NaN safe for JSON."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def stock_overview(session):
    live = session.live
    c = live["c"]
    year = live.iloc[-250:]
    change = c.diff()
    up = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-change.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    price = session.meta.get("regularMarketPrice") or c.iloc[-1]
    previous = c.iloc[-2]
    return {
        **session.profile,
        "price": float(price),
        "change": float((price / previous - 1) * 100),
        "as_of": live.index[-1].strftime("%Y-%m-%d"),
        "high52": float(year["h"].max()),
        "low52": float(year["l"].min()),
        "return1y": float((c.iloc[-1] / c.iloc[-min(250, len(c))] - 1) * 100),
        "rsi": float((100 * up / (up + down)).iloc[-1]),
        "volume": float(live["v"].iloc[-20:].mean()),
        "jumps": session.jumps(),
        "repaired": session.repaired,
        "dates": [d.strftime("%Y-%m-%d") for d in live.index],
        "close": [round(float(v), 2) for v in c],
        "sma50": [None if math.isnan(v) else round(float(v), 2) for v in c.rolling(50).mean()],
        "sma200": [None if math.isnan(v) else round(float(v), 2) for v in c.rolling(200).mean()],
    }


def date_range(session, timeframe):
    """Which dates have candles of this size."""
    stock = session.stock(timeframe)
    days = stock.dates.strftime("%Y-%m-%d").unique().tolist()
    return {"tf": timeframe, "days": days, "bars": stock.n, "source": session.source(timeframe),
            "note": session.data_note(timeframe)}


def parse_day(text, label):
    if not text:
        return None
    try:
        return pd.Timestamp(datetime.strptime(text, "%Y-%m-%d"))
    except ValueError:
        raise data.DataError(f"The {label} date is not valid.") from None


def read_timeframe(query):
    timeframe = query.get("tf", "1d")
    if timeframe not in data.TIMEFRAMES:
        raise data.DataError("Unknown chart timeframe.")
    return timeframe


def read_options(query):
    """Date range, cost, chart timeframe and whether to sell at the end of each day."""
    since, until = parse_day(query.get("from"), "From"), parse_day(query.get("to"), "To")
    if since is not None and until is not None and since > until:
        raise data.DataError("The From date is after the To date.")
    cost = max(0.0, min(float(query.get("cost", "0.3")), 5.0)) / 100
    return {"since": since, "until": until, "cost": cost, "timeframe": read_timeframe(query),
            "square_off": query.get("squareoff", "1") != "0"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, body, content_type="application/json; charset=utf-8", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(clean(body)).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            return self.send({"error": "Forbidden"}, status=403)
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in FILES:
                name, content_type = FILES[url.path]
                self.send((WEB / name).read_bytes(), content_type)
            elif url.path == "/api/strategies":
                keys = ("id", "name", "group", "note", "tfs", "style", "buy", "stop", "sell")
                self.send([{k: s[k] for k in keys} for s in STRATEGIES])
            elif url.path == "/api/timeframes":
                self.send([{"key": k, "label": v["label"], "history": data.history_label(k),
                            "intraday": bool(v["minutes"])}
                           for k, v in data.TIMEFRAMES.items()])
            elif url.path == "/api/symbols":
                self.send(upstox_feed.listing())
            elif url.path == "/api/search":
                self.send(data.search(query.get("q", "")[:40]))
            elif url.path == "/api/stock":
                self.send(stock_overview(get_session(query.get("symbol"))))
            elif url.path == "/api/range":
                timeframe = read_timeframe(query)
                self.send(date_range(get_session(query.get("symbol")), timeframe))
            elif url.path == "/api/run":
                self.stream(query)
            elif url.path == "/api/detail":
                options = read_options(query)
                strategy = BY_ID[int(query["id"])]
                self.send(backtest.detail(get_session(query.get("symbol")), strategy, **options))
            else:
                self.send({"error": "Not found"}, status=404)
        except (BrokenPipeError, ConnectionError):
            pass
        except data.DataError as exc:
            self.send({"error": str(exc)}, status=400)
        except (KeyError, ValueError):
            traceback.print_exc()
            self.send({"error": "That request was not understood."}, status=400)
        except Exception:
            traceback.print_exc()
            self.send({"error": "Something went wrong. See the server window."}, status=500)

    def stream(self, query):
        """Send each strategy's result as soon as it is ready."""
        ids = [int(i) for i in query.get("ids", "").split(",") if i]
        chosen = [BY_ID[i] for i in ids if i in BY_ID]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def emit(event, payload):
            self.wfile.write(f"event: {event}\ndata: {json.dumps(clean(payload))}\n\n".encode())
            self.wfile.flush()

        try:
            options = read_options(query)
            session = get_session(query.get("symbol"))
            stock = session.stock(options["timeframe"])
            start, end = backtest.window(stock.dates, options["since"], options["until"])
        except (data.DataError, ValueError) as exc:
            return emit("failed", {"error": str(exc)})
        first, last = (stock.dates[i].strftime("%Y-%m-%d") for i in (start, end))
        emit("period", {"from": first, "to": last, "bars": end - start + 1,
                        "note": session.data_note(options["timeframe"]),
                        "jumps": [d for d in session.jumps(options["timeframe"]) if first <= d <= last]})
        for number, strategy in enumerate(chosen, 1):
            emit("progress", {"done": number - 1, "total": len(chosen), "name": strategy["name"]})
            try:
                result, _ = backtest.run(session, strategy, **options)
            except Exception as exc:
                traceback.print_exc()
                result = {"id": strategy["id"], "name": strategy["name"], "group": strategy["group"],
                          "status": "unavailable",
                          "reason": str(exc) if isinstance(exc, data.DataError) else "This test failed."}
            emit("result", result)
        emit("done", {"total": len(chosen)})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    address = f"http://127.0.0.1:{PORT}"
    print(f"Strategy Lab is running at {address}  (close this window to stop)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
