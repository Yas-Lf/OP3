"""Example of a separate program that trades through the RIT-style API, exactly as it would with RIT.

Start the simulator first (python -m op3sim), then: pip install requests; python examples/api_algo.py
It sells one straddle per week and keeps the RTM hedge at zero, only to show the calls.
"""
import time

import requests

API = "http://localhost:9999/v1"
s = requests.Session()
s.headers["X-API-Key"] = "anything"         # the simulator accepts every key


def get(path, **params):
    r = s.get(f"{API}/{path}", params=params)
    r.raise_for_status()
    return r.json()


def order(ticker, action, quantity):
    r = s.post(f"{API}/orders", params=dict(ticker=ticker, type="MARKET", action=action, quantity=quantity))
    if not r.ok:
        print("refused:", r.json()["message"])
    return r.ok


seen, week_done = None, None
while True:
    case = get("case")
    now = (case["status"], case["tick"])
    if case["status"] != "ACTIVE" or now == seen:
        time.sleep(0.02)                    # between runs, paused, or same tick as before
        continue
    if seen is None or case["tick"] < seen[1]:
        week_done = None                    # a new run has started
    seen = now
    book = {x["ticker"]: x for x in get("securities")}
    week = case["tick"] // 75
    if book["RTM"]["bid"] and week != week_done and case["tick"] < 290:
        if order("RTM50C", "SELL", 10) and order("RTM50P", "SELL", 10):
            week_done = week
            print(f"tick {case['tick']}: sold a straddle, P&L {get('trader')['nlv']:.2f}")
