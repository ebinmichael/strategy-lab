"""The list of every strategy: its number, written conditions and the charts it suits."""

INTRADAY = ("1m", "5m", "15m", "30m", "1h")
UPTO5, UPTO15, UPTO30 = INTRADAY[:2], INTRADAY[:3], INTRADAY[:4]
ANY = INTRADAY + ("1d", "1wk")
DAILY, LONG = ("1d",), ("1d", "1wk")

RULES = {}


def add(number, name, group, fn, buy, stop, sell, tfs=ANY, note=""):
    if number in RULES:
        raise ValueError(f"Strategy number {number} is used twice.")
    RULES[number] = {
        "id": number, "name": name, "group": group, "fn": fn, "buy": buy, "stop": stop,
        "sell": sell, "note": note, "tfs": list(tfs),
        "style": "day" if set(tfs) <= set(INTRADAY) else "swing",
    }


def rule(number, name, group, buy, stop, sell, tfs=ANY, note=""):
    def wrap(fn):
        add(number, name, group, fn, buy, stop, sell, tfs, note)
        return fn
    return wrap
