"""The dashboard and an API that answers like the RIT client's, both on http://localhost:9999."""
import csv
import io
import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

from .engine import (LAST_OPTION_TICK, MAX_ORDER, OPTION_GROSS_LIMIT, OPTION_NET_LIMIT, OPTIONS, RTM_LIMIT, SHARES,
                     TICKERS, TICKS)
from .session import MAX, summary

HERE = Path(__file__).resolve().parent
STATIC = json.loads((HERE / "data" / "securities.json").read_text())


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


# ---- RIT views

def rit_status(session):
    return {"ACTIVE": "ACTIVE", "PAUSED": "PAUSED"}.get(session.status, "STOPPED")


def rit_security(sim, ticker):
    q, n, vwap = sim.quote(ticker), sim.positions[ticker], sim.vwap[ticker]
    size = MAX_ORDER[ticker] if q.ask else 0
    first = next(((b + a) / 200 for b, a, _ in (_row(sim, ticker, t) for t in (1, 2)) if a), 0.0) if sim.tick else 0.0
    return {**STATIC[ticker], "position": n, "vwap": vwap, "nlv": n * SHARES[ticker] * q.mid,
            "last": _row(sim, ticker, sim.tick)[2] / 100, "bid": q.bid, "bid_size": size, "ask": q.ask,
            "ask_size": size, "volume": 0, "total_volume": 0, "start_price": first,
            "realized": sim.realized[ticker], "unrealized": (q.mid - vwap) * n * SHARES[ticker]}


def _row(sim, ticker, tick):
    r = sim._run
    return r["rtm"][tick] if ticker == "RTM" else r["quotes"][tick][OPTIONS.index(ticker)]


def rit_order(o):
    return {"order_id": o.id, "period": 1, "tick": o.tick, "trader_id": "replay", "ticker": o.ticker, "type": o.type,
            "quantity": o.quantity, "action": o.action, "price": o.price, "quantity_filled": o.filled,
            "vwap": o.fill_price, "status": o.status}


def rit_limits(sim):
    rtm = abs(sim.positions["RTM"])
    fines = {"gross_fine": 0.0, "net_fine": 0.0}
    return [{"name": "Limit-ETF", "gross": rtm, "net": sim.positions["RTM"], "gross_limit": RTM_LIMIT,
             "net_limit": RTM_LIMIT, **fines},
            {"name": "Limit-OPT", "gross": sim.option_gross, "net": sim.option_net,
             "gross_limit": OPTION_GROSS_LIMIT, "net_limit": OPTION_NET_LIMIT, **fines}]


def ticker_of(q, required=False):
    t = q.get("ticker")
    if t is None and not required:
        return None
    if t not in SHARES:
        raise ApiError(404, "NOT_FOUND", f"Unknown ticker: {t}")
    return t


def number(q, name, default=None, kind=int):
    raw = q.get(name, default)
    if raw is None:
        raise ApiError(400, "BAD_REQUEST", f"Missing parameter: {name}")
    try:
        x = float(raw)
        if kind is int and x != int(x):
            raise ValueError
        return kind(x)
    except (TypeError, ValueError, OverflowError):
        raise ApiError(400, "BAD_REQUEST", f"{name} is not a valid number: {raw}") from None


def rit(session, method, path, q):
    """Answer one /v1 request."""
    sim = session.sim
    with sim.lock:
        if method == "GET":
            return rit_get(session, sim, path, q)
        if method == "POST" and path == "orders":
            ticker, kind = ticker_of(q, True), str(q.get("type", "")).upper()
            action = str(q.get("action", "")).upper()
            if kind not in ("MARKET", "LIMIT") or action not in ("BUY", "SELL"):
                raise ApiError(400, "BAD_REQUEST", "type must be MARKET or LIMIT, action must be BUY or SELL")
            o = sim.order(ticker, action, number(q, "quantity"),
                          number(q, "price", kind=float) if kind == "LIMIT" else None)
            if o.status == "REJECTED":
                raise ApiError(400, "ORDER_REJECTED", o.reason)
            return rit_order(o)
        if method == "POST" and path == "commands/cancel":
            if "ids" in q:
                ids = [int(i) for i in str(q["ids"]).split(",") if i.strip().isdigit()]
                done = [i for i in ids if sim.cancel(i)]
            elif "ticker" in q:
                done = sim.cancel_all(ticker_of(q))
            elif str(q.get("all", "")).lower() in ("1", "true"):
                done = sim.cancel_all()
            else:
                raise ApiError(400, "BAD_REQUEST", "Give all=1, ticker or ids")
            return {"cancelled_order_ids": done}
        if method == "DELETE" and path.startswith("orders/"):
            if not sim.cancel(_id(path)):
                raise ApiError(404, "NOT_FOUND", "No open order with this id")
            return {"success": True}
    raise ApiError(404, "NOT_FOUND", f"Not available in the replay simulator: {method} /v1/{path}")


def _id(path):
    tail = path.split("/")[-1]
    return int(tail) if tail.isdigit() else -1


def rit_get(session, sim, path, q):
    if path == "case":
        return {"name": "OP3 replay", "period": 1, "tick": sim.tick, "ticks_per_period": TICKS, "total_periods": 1,
                "status": rit_status(session), "is_enforce_trading_limits": True}
    if path == "trader":
        return {"trader_id": "replay", "first_name": "", "last_name": "", "nlv": sim.nlv}
    if path == "limits":
        return rit_limits(sim)
    if path == "news":
        items = [n for n in sim.news if n["news_id"] > number(q, "since", 0)]
        return [{"news_id": n["news_id"], "period": 1, "tick": n["tick"], "ticker": "", "headline": n["headline"],
                 "body": n["body"]} for n in reversed(items)][:number(q, "limit", 20)]
    if path == "securities":
        t = ticker_of(q)
        return [rit_security(sim, x) for x in ([t] if t else TICKERS)]
    if path == "securities/book":
        s = rit_security(sim, ticker_of(q, True))
        side = [[{"order_id": 0, "period": 1, "tick": sim.tick, "trader_id": "ANON", "ticker": s["ticker"],
                  "type": "LIMIT", "quantity": s[k + "_size"], "action": a, "price": s[k], "quantity_filled": 0,
                  "vwap": None, "status": "OPEN"}] if s[k] else [] for k, a in (("bid", "BUY"), ("ask", "SELL"))]
        return {"bids": side[0], "asks": side[1]}
    if path == "securities/history":
        t, rows = ticker_of(q, True), []
        for k in range(sim.tick, -1, -1):
            last = _row(sim, t, k)[2] / 100
            if last:
                rows.append({"tick": k, "open": last, "high": last, "low": last, "close": last})
        return rows[:number(q, "limit", TICKS)]
    if path == "orders":
        want = str(q.get("status", "OPEN")).upper()
        return [rit_order(o) for o in reversed(list(sim.orders.values())) if o.status == want]
    if path.startswith("orders/"):
        o = sim.orders.get(_id(path))
        if not o:
            raise ApiError(404, "NOT_FOUND", "No order with this id")
        return rit_order(o)
    if path in ("tenders", "leases", "assets"):
        return []                                   # OP3 has none
    raise ApiError(404, "NOT_FOUND", f"Not available in the replay simulator: GET /v1/{path}")


# ---- dashboard

def state(session):
    sim = session.sim
    with sim.lock:
        rows = []
        for t in TICKERS:
            q, n = sim.quote(t), sim.positions[t]
            rows.append({"ticker": t, "position": n, "mid": q.mid, "bid": q.bid, "ask": q.ask, "vwap": sim.vwap[t],
                         "unrealized": (q.mid - sim.vwap[t]) * n * SHARES[t],
                         "delta": n if t == "RTM" else n * 100 * sim.option_delta(t) if n else 0})
        now = sim.history[-1]
        return {"status": session.status, "speed": "max" if session.speed == MAX else session.speed,
                "run_id": sim.run_id, "quality": sim.quality, "number": session.number,
                "total": session.runs or session.pool, "seed": str(session.seed), "error": session.error,
                "strategy": bool(session.strategy), "tick": sim.tick, "ticks": TICKS,
                "price_recorded": sim._run["usable"][sim.tick], "nlv": now[0], "delta": now[1], "fees": sim.fees,
                "fines": sim.fines, "band": sim.delta_band, "fine_rate": sim.fine_rate, "delta_from": sim.delta_from,
                "breach_ticks": sim.breach_ticks, "excess": sim.excess, "announced_vol": sim.announced_vol,
                "next_week_vol": sim.next_week_vol, "holdings": rows, "gross": now[3], "net": now[4],
                "limits": {"rtm": RTM_LIMIT, "gross": OPTION_GROSS_LIMIT, "net": OPTION_NET_LIMIT},
                "open_orders": len(sim.open_orders), "history": [h[:2] for h in sim.history],
                "log": list(sim.log)[-40:][::-1], "results": session.results[-200:][::-1],
                "summary": summary(session.results), "last_option_tick": LAST_OPTION_TICK}


def history_csv(sim):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["tick", "pnl", "portfolio_delta", "rtm_position", "option_gross", "option_net"])
    w.writerows([i, *row] for i, row in enumerate(sim.history))
    return f.getvalue()


def control(session, name, q):
    if name == "speed":
        value = q.get("value", "")
        speed = MAX if value == "max" else number(q, "value", kind=float)
        if not (0 <= speed <= 100 or speed == MAX):
            raise ApiError(400, "BAD_REQUEST", "speed must be 0 (step), up to 100, or max")
        session.set_speed(speed)
    elif name in ("start", "pause", "step"):
        getattr(session, name)()
    elif name in ("next", "restart"):
        getattr(session, name + "_run")()
    else:
        raise ApiError(404, "NOT_FOUND", f"Unknown control: {name}")
    sim = session.sim
    return {"run_number": session.number, "run_id": sim.run_id, "tick": sim.tick, "status": rit_status(session),
            "finished": session.status == "FINISHED"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    wbufsize = -1                                   # headers and body leave in one packet
    session = None

    def log_message(self, *args):
        pass

    def _send(self, status, body, kind="application/json; charset=utf-8", extra=()):
        body = body if isinstance(body, bytes) else body.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _handle(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        url = urlsplit(self.path)
        path, q = unquote(url.path).strip("/"), dict(parse_qsl(url.query))
        try:
            if raw:                                 # RIT uses the query string; a form or JSON body works too
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = dict(parse_qsl(raw.decode("utf-8", "replace")))
                if isinstance(body, dict):
                    q = {**body, **q}
            if path == "v1" or path.startswith("v1/"):
                return self._send(200, json.dumps(rit(self.session, self.command, path[3:], q)))
            if self.command == "GET" and path == "":
                return self._send(200, (HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            if self.command == "GET" and path == "sim/state":
                return self._send(200, json.dumps(state(self.session)))
            if self.command == "GET" and path == "sim/history.csv":
                sim = self.session.sim
                name = f'attachment; filename="run_{sim.run_id[:8]}.csv"'
                return self._send(200, history_csv(sim), "text/csv", [("Content-Disposition", name)])
            if self.command == "POST" and path.startswith("sim/"):
                return self._send(200, json.dumps(control(self.session, path[4:], q)))
            raise ApiError(404, "NOT_FOUND", f"No such address: /{path}")
        except ApiError as e:
            self._send(e.status, json.dumps({"code": e.code, "message": str(e)}))
        except Exception as e:                      # a strategy error during a step, for example
            self.session.error = f"{type(e).__name__}: {e}"
            self._send(500, json.dumps({"code": "ERROR", "message": self.session.error}))

    do_GET = do_POST = do_DELETE = _handle


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    allow_reuse_address = os.name != "nt"           # on Windows, reuse would let two programs share the port


class Server6(Server):
    address_family = socket.AF_INET6


def serve(session, port):
    """Start answering in the background. Returns the address."""
    handler = type("BoundHandler", (Handler,), {"session": session})
    try:
        servers = [Server(("127.0.0.1", port), handler)]
    except OSError:
        raise SystemExit(f"Port {port} is already in use, probably by the RIT client or another simulator.\n"
                         f"Close it, or choose another port: python -m op3sim --port {port + 1}") from None
    port = servers[0].server_address[1]
    try:                                            # "localhost" is tried as ::1 first on Windows, which is slow if absent
        servers.append(Server6(("::1", port), handler))
    except OSError:
        pass
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://localhost:{port}"
