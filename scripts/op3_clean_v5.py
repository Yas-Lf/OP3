"""Clean raw OP3 recordings (.jsonl.gz, .sqlite and consolidated.zip) into Parquet + zstd tables and audit every run.

Run:      python scripts/op3_clean_v5.py --raw FOLDER
Options:  --out FOLDER  --days 240  --rebuild
Needs:    pip install numpy scipy pandas pyarrow

The raw folder is only ever read. Runs already cleaned are skipped, so the same
command can be repeated whenever new recordings appear.

Incomplete runs and recordings with known faults are left out of the tables and
listed in excluded.csv with the reason.

Since v4: also reads the team file consolidated.zip (or consolidated.sqlite).
Its runs that were already recorded elsewhere are recognised by their RTM price
path and skipped.
"""
import argparse
import gzip
import json
import re
import sqlite3
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

OUT = Path(__file__).resolve().parent.parent / "data" / "clean"
VERSION = "5"
TICKS, TICKS_PER_DAY = 300, 15
MIN_VEGA = 0.005      # below this, implied vol is mostly rounding noise
PARITY_TOL = 0.02     # dollars beyond the bid/ask before put-call parity is flagged
NAME = re.compile(r"OP3_(?:(\d{8}_\d{6}Z)_)?([0-9a-f]{32})")
OPTION = re.compile(r"RTM(\d+)([CP])$")
NEWS_TICKS = (1, 35, 74, 111, 149, 186, 224)     # ticks stamped on the news by RIT
LOCAL_TIME = "America/Toronto"                   # clock used in the CSV file names
TABLES = ("ticks", "options", "news", "runs")
CHANGING = {"bid", "ask", "last", "bid_size", "ask_size", "volume", "total_volume",
            "position", "vwap", "nlv", "realized", "unrealized", "start_price"}


FAULTY = {"/Nick runs/": "recorder saved some prices one tick early"}   # part of the source name


def read_sqlite(path):
    """Return (records, problem). Opened read-only and immutable: SQLite cannot write to it."""
    records, bad, db = [], 0, None
    try:
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        for (text,) in db.execute("SELECT raw_json FROM observations ORDER BY id"):
            try:
                records.append(json.loads(text))
            except (TypeError, ValueError):
                bad += 1
    except sqlite3.Error as e:
        return records, f"damaged sqlite ({e})"
    finally:
        if db:
            db.close()
    return records, f"{bad} unreadable lines" if bad else ""


def read_records(path):
    """Return (records, problem). A cut-off file still gives its readable lines."""
    if path.suffix == ".sqlite":
        return read_sqlite(path)
    data, problem = b"", ""
    d = zlib.decompressobj(31)
    try:
        data = d.decompress(path.read_bytes())
        if not d.eof:
            problem = "file cut off"
    except zlib.error:
        problem = "damaged gzip"
        try:                                    # recover what is readable
            with gzip.open(path) as f:
                for line in f:
                    data += line
        except (OSError, EOFError, zlib.error):
            pass
    records, bad = [], 0
    for line in data.splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            bad += 1
    if bad and not problem:
        problem = f"{bad} unreadable lines"
    return records, problem


def parse_news(item):
    """Return (kind, vol_low, vol_high) in decimals from a news item."""
    body = item.get("body", "")
    m = re.search(r"between (\d+(?:\.\d+)?)% and (\d+(?:\.\d+)?)%", body)
    if m:
        return "next_week_range", float(m[1]) / 100, float(m[2]) / 100
    m = re.search(r"volatility is (\d+(?:\.\d+)?)%|this week will be (\d+(?:\.\d+)?)%", body)
    if m:
        v = float(m[1] or m[2]) / 100
        return "current_week", v, v
    return "unparsed", np.nan, np.nan


def clean_run(path, run_id, started, static):
    records, problem = read_records(path)
    if not started:                              # .sqlite names carry no date
        sent = next((c["sent"] for r in records for c in r.get("calls", [])), "")
        started = re.sub(r"[-:]", "", sent[:19]).replace("T", "_") + "Z" if sent else ""
    samples, api_errors, crossed_samples = {}, 0, 0
    news_seen, start_prices, tickers, positions = {}, {}, set(), False
    n = 0
    for r in records:
        if r.get("state") != "sample":
            continue
        n += 1
        api_errors += sum(c.get("status") != 200 for c in r["calls"])
        ok = {c["endpoint"]: c for c in r["calls"] if c.get("status") == 200}
        if "securities" not in ok or "news" not in ok:
            continue
        lo, hi = r["tick_range"]
        crossed = lo != hi
        crossed_samples += crossed
        secs = ok["securities"]["data"]
        for item in ok["news"]["data"]:
            news_seen.setdefault(item["news_id"], (hi, item))
        for s in secs:
            tickers.add(s["ticker"])
            start_prices[s["ticker"]] = s["start_price"]
            positions |= s["position"] != 0
            static.setdefault(s["ticker"], {k: v for k, v in s.items() if k not in CHANGING})
        # one sample per tick: a clean one beats one whose tick changed midway
        if lo not in samples or (samples[lo][0] and not crossed):
            samples[lo] = (crossed, ok["securities"]["received"], secs, ok["news"]["data"])

    tick_rows, opt_rows = [], []
    for t in range(TICKS):
        row = {"run_id": run_id, "tick": t, "week": t // 75 + 1, "sampled": t in samples,
               "tick_crossed": False, "usable": False, "received": None,
               "rtm_bid": np.nan, "rtm_ask": np.nan, "rtm_mid": np.nan, "rtm_last": np.nan,
               "news_count": 0, "vol_announced": np.nan,
               "vol_next_low": np.nan, "vol_next_high": np.nan}
        if t in samples:
            crossed, received, secs, news = samples[t]
            by = {s["ticker"]: s for s in secs}
            quoted = all(0 < s["bid"] <= s["ask"] for s in secs)
            row.update(tick_crossed=crossed, received=received, news_count=len(news),
                       usable=quoted and not crossed and "RTM" in by)
            # latest value of each kind that the API was really showing at this tick
            for item in sorted(news, key=lambda x: x["news_id"]):
                kind, low, high = parse_news(item)
                if kind == "current_week":
                    row.update(vol_announced=low, vol_next_low=np.nan, vol_next_high=np.nan)
                elif kind == "next_week_range":
                    row.update(vol_next_low=low, vol_next_high=high)
            rtm = by.get("RTM")
            if rtm and 0 < rtm["bid"] <= rtm["ask"]:
                row.update(rtm_bid=rtm["bid"], rtm_ask=rtm["ask"], rtm_last=rtm["last"],
                           rtm_mid=(rtm["bid"] + rtm["ask"]) / 2)
            for ticker, s in by.items():
                m = OPTION.match(ticker)
                if m:
                    good = 0 < s["bid"] <= s["ask"]
                    opt_rows.append((run_id, t, ticker, int(m[1]), m[2],
                                     s["bid"] if good else np.nan, s["ask"] if good else np.nan,
                                     s["last"] if good else np.nan, row["rtm_bid"], row["rtm_ask"], row["rtm_mid"],
                                     row["vol_announced"], row["vol_next_low"],
                                     row["vol_next_high"], row["usable"]))
        tick_rows.append(row)

    first = min(samples) if samples else None
    news_rows = []
    for nid, (seen, item) in sorted(news_seen.items()):
        kind, low, high = parse_news(item)
        news_rows.append({"run_id": run_id, "news_id": nid, "stamped_tick": item["tick"],
                          "first_seen_tick": seen,
                          "seen_live": seen > first or item["tick"] >= first,
                          "kind": kind, "vol_low": low, "vol_high": high,
                          "headline": item["headline"], "body": item["body"]})
    missing = [t for t in range(TICKS) if t not in samples]
    usable = sum(r["usable"] for r in tick_rows)
    lost = [r["tick"] for r in tick_rows if r["tick"] >= 2 and not r["usable"]]
    expected = {"RTM"} | {f"RTM{k}{c}" for k in range(48, 53) for c in "CP"}
    notes = [problem] if problem else []
    if samples and tickers != expected:
        notes.append("unexpected tickers")
    if any(r["kind"] == "unparsed" for r in news_rows):
        notes.append("news not understood")
    if positions:
        notes.append("positions held while recording")
    if api_errors:
        notes.append(f"{api_errors} API errors")
    quality = "complete" if not lost else "minor_gaps" if len(lost) <= 5 else "incomplete"
    if problem or (samples and tickers != expected):
        quality = "incomplete"
    run = {"run_id": run_id, "started": started, "source_file": path.name,
           "source_bytes": path.stat().st_size, "quality": quality, "samples": n,
           "usable_ticks": usable, "missing_ticks": ",".join(map(str, missing)) if len(missing) <= 20
           else f"{len(missing)} ticks", "missing_count": len(missing),
           "repeated_samples": n - len(samples), "crossed_samples": crossed_samples,
           "api_errors": api_errors, "news_items": len(news_rows), "notes": "; ".join(notes),
           "start_prices": json.dumps(start_prices, sort_keys=True)}
    return tick_rows, opt_rows, news_rows, run


def find_consolidated(raw, folder):
    """Return the consolidated database, unzipped into a temporary folder if needed."""
    for p in sorted(raw.rglob("consolidated.sqlite")):
        return p
    for p in sorted(raw.rglob("consolidated.zip")):
        with zipfile.ZipFile(p) as z:
            for name in z.namelist():
                if name.endswith(".sqlite"):
                    target = Path(folder) / "consolidated.sqlite"
                    target.write_bytes(z.read(name))
                    return target
    return None


def load_consolidated(path):
    """Return (runs, {run_id: observations}). Opened read-only."""
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        runs = pd.read_sql("SELECT * FROM runs ORDER BY run_id", db)
        obs = pd.read_sql("SELECT * FROM observations ORDER BY run_id, tick, sample", db)
    finally:
        db.close()
    return runs, dict(tuple(obs.groupby("run_id", sort=False)))


def already_recorded(obs, grid):
    """True if this RTM price path is one of the rows of grid (runs x ticks 0-299)."""
    first = obs.drop_duplicates("tick").set_index("tick")
    x = ((first.RTM_bid + first.RTM_ask) / 2).reindex(range(TICKS)).to_numpy(float)
    both = ~np.isnan(x) & ~np.isnan(grid)
    n = both.sum(axis=1)
    equal = (both & (np.abs(grid - x) < 0.001)).sum(axis=1)
    return bool(((n >= 30) & (equal > n / 2)).any())


def clean_consolidated_run(meta, obs):
    """Same rows as clean_run, from one run of the consolidated database."""
    run_id = meta.path_sha256[:32]
    started, received = "", {}
    m = re.search(r"(\d{8})_(\d{6})\.csv$", meta.file)
    first = obs.drop_duplicates("tick").set_index("tick")      # first look at each tick
    if m:
        start = pd.Timestamp(f"{m[1]} {m[2]}").tz_localize(LOCAL_TIME)
        started = start.tz_convert("UTC").strftime("%Y%m%d_%H%M%SZ")
        for t, clock in first.wall_clock.dropna().items():
            at = pd.Timestamp(f"{m[1]} {clock}").tz_localize(LOCAL_TIME)
            if at < start - pd.Timedelta(hours=1):             # ran past midnight
                at += pd.Timedelta(days=1)
            received[t] = at.tz_convert("UTC").isoformat()

    # RIT shows a news item from the tick after its stamp. Some recorders wrote it on
    # the stamped tick itself, next to a price quoted before it: never use it that early.
    news_rows = []
    for i, r in enumerate(obs[obs.news_body.notna()].itertuples(), 1):
        stamp = r.tick if r.tick in NEWS_TICKS else r.tick - 1
        if stamp not in NEWS_TICKS:
            stamp = r.tick
        seen = 1 if stamp == 1 else max(stamp + 1, r.tick)
        kind, low, high = parse_news({"body": r.news_body})
        news_rows.append({"run_id": run_id, "news_id": i, "stamped_tick": stamp,
                          "first_seen_tick": seen, "seen_live": True, "kind": kind,
                          "vol_low": low, "vol_high": high,
                          "headline": r.news_headline, "body": r.news_body})

    names = sorted({c[:-4] for c in obs.columns if c.endswith("_bid")})
    options = [(n, OPTION.match(n)) for n in names if n != "RTM"]
    by_tick = first.to_dict("index")
    tick_rows, opt_rows = [], []
    now = low = high = np.nan
    shown = 0
    for t in range(TICKS):
        for item in news_rows:
            if item["first_seen_tick"] == t:
                shown += 1
                if item["kind"] == "current_week":
                    now, low, high = item["vol_low"], np.nan, np.nan
                elif item["kind"] == "next_week_range":
                    low, high = item["vol_low"], item["vol_high"]
        q = by_tick.get(t)
        row = {"run_id": run_id, "tick": t, "week": t // 75 + 1, "sampled": q is not None,
               "tick_crossed": False, "usable": False, "received": received.get(t),
               "rtm_bid": np.nan, "rtm_ask": np.nan, "rtm_mid": np.nan, "rtm_last": np.nan,
               "news_count": 0, "vol_announced": np.nan,
               "vol_next_low": np.nan, "vol_next_high": np.nan}
        if q is not None:
            fine = {n: 0 < q[n + "_bid"] <= q[n + "_ask"] for n in names}
            row.update(usable=all(fine.values()), news_count=shown, vol_announced=now,
                       vol_next_low=low, vol_next_high=high)
            if fine["RTM"]:
                row.update(rtm_bid=q["RTM_bid"], rtm_ask=q["RTM_ask"], rtm_last=q["RTM_last"],
                           rtm_mid=(q["RTM_bid"] + q["RTM_ask"]) / 2)
            for n, o in options:
                good = fine[n]
                opt_rows.append((run_id, t, n, int(o[1]), o[2],
                                 q[n + "_bid"] if good else np.nan, q[n + "_ask"] if good else np.nan,
                                 q[n + "_last"] if good else np.nan,
                                 row["rtm_bid"], row["rtm_ask"], row["rtm_mid"],
                                 now, low, high, row["usable"]))
        tick_rows.append(row)

    missing = [t for t in range(TICKS) if t not in by_tick]
    lost = [r["tick"] for r in tick_rows if r["tick"] >= 2 and not r["usable"]]
    expected = {"RTM"} | {f"RTM{k}{c}" for k in range(48, 53) for c in "CP"}
    notes = []
    if set(names) != expected:
        notes.append("unexpected tickers")
    if any(r["kind"] == "unparsed" for r in news_rows):
        notes.append("news not understood")
    if len(news_rows) != len(NEWS_TICKS):
        notes.append(f"{len(news_rows)} news items instead of {len(NEWS_TICKS)}")
    quality = "complete" if not lost else "minor_gaps" if len(lost) <= 5 else "incomplete"
    if notes:
        quality = "incomplete"
    run = {"run_id": run_id, "started": started,
           "source_file": f"consolidated:{meta.run_id}:{meta.source}:{meta.file}",
           "source_bytes": 0, "quality": quality, "samples": len(obs),
           "usable_ticks": sum(r["usable"] for r in tick_rows),
           "missing_ticks": ",".join(map(str, missing)) if len(missing) <= 20
           else f"{len(missing)} ticks", "missing_count": len(missing),
           "repeated_samples": len(obs) - len(first), "crossed_samples": 0,
           "api_errors": 0, "news_items": len(news_rows), "notes": "; ".join(notes),
           "start_prices": "{}"}
    return tick_rows, opt_rows, news_rows, run


def add_greeks(o, days):
    """Black-Scholes (r = 0). iv/greeks stay empty when the price holds no vol information."""
    s, k = o.rtm_mid.to_numpy(float), o.strike.to_numpy(float)
    call = (o.right == "C").to_numpy()
    mid = ((o.bid + o.ask) / 2).to_numpy(float)
    t = (TICKS - o.tick.to_numpy(float)) / TICKS_PER_DAY / days
    intrinsic = np.where(call, np.maximum(s - k, 0), np.maximum(k - s, 0))
    ok = o.usable.to_numpy(bool) & (mid - intrinsic > 0.0100001) & (mid > 0.0200001)
    out = {c: np.full(len(o), np.nan) for c in ("iv", "delta", "gamma", "vega", "theta")}
    if ok.any():
        S, K, T, C, P = s[ok], k[ok], t[ok], call[ok], mid[ok]
        root = np.sqrt(T)

        def price(v):
            d1 = np.log(S / K) / (v * root) + v * root / 2
            c = S * ndtr(d1) - K * ndtr(d1 - v * root)
            return np.where(C, c, c - S + K)
        low, high = np.full(len(S), 1e-3), np.full(len(S), 5.0)
        for _ in range(50):
            v = (low + high) / 2
            under = price(v) < P
            low, high = np.where(under, v, low), np.where(under, high, v)
        d1 = np.log(S / K) / (v * root) + v * root / 2
        pdf = np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi)
        good = np.abs(price(v) - P) < 1e-4
        vals = {"iv": v, "delta": np.where(C, ndtr(d1), ndtr(d1) - 1),
                "gamma": pdf / (S * v * root), "vega": S * pdf * root / 100,
                "theta": -S * pdf * v / (2 * root) / days}
        for name, x in vals.items():
            out[name][ok] = np.where(good, x, np.nan)
    o["mid"], o["years_left"] = mid, t
    for name, x in out.items():
        o[name] = x
    # one story: implied vol has a number exactly when the flag is True
    o["iv_reliable"] = (o.iv.notna() & (o.vega >= MIN_VEGA)).to_numpy(bool)
    o.loc[~o.iv_reliable, ["iv", "delta", "gamma", "vega", "theta"]] = np.nan

    # same greeks using the announced volatility instead of the market's implied vol
    vol = o.vol_announced.to_numpy(float)
    ok = o.usable.to_numpy(bool) & (vol > 0)
    news = {c: np.full(len(o), np.nan) for c in ("delta", "gamma", "vega", "theta")}
    S, K, V, root = s[ok], k[ok], vol[ok], np.sqrt(t[ok])
    d1 = np.log(S / K) / (V * root) + V * root / 2
    pdf = np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi)
    news["delta"][ok] = np.where(call[ok], ndtr(d1), ndtr(d1) - 1)
    news["gamma"][ok] = pdf / (S * V * root)
    news["vega"][ok] = S * pdf * root / 100
    news["theta"][ok] = -S * pdf * V / (2 * root) / days
    for name, x in news.items():
        o[name + "_news"] = x

    idx = ["run_id", "tick", "strike"]
    puts = o.loc[(o.right == "P") & o.usable, idx + ["bid", "ask"]]
    pair = o[(o.right == "C") & o.usable].merge(puts, on=idx, suffixes=("", "_p"))
    broken = pair[(pair.bid - pair.ask_p > pair.rtm_ask - pair.strike + PARITY_TOL)
                  | (pair.ask - pair.bid_p < pair.rtm_bid - pair.strike - PARITY_TOL)]
    o["parity_break"] = pd.MultiIndex.from_frame(o[idx]).isin(pd.MultiIndex.from_frame(broken[idx]))
    return o


RENAME = {"ticker": "option", "right": "call_put", "rtm_mid": "rtm_price", "iv": "implied_vol",
          "iv_reliable": "implied_vol_reliable", "vol_announced": "announced_vol",
          "vol_next_low": "next_week_vol_low", "vol_next_high": "next_week_vol_high",
          "delta_news": "delta_announced", "gamma_news": "gamma_announced",
          "vega_news": "vega_announced", "theta_news": "theta_announced"}
OPTION_COLUMNS = ["run_id", "run_quality", "week", "tick", "option", "strike", "call_put",
                  "bid", "ask", "mid", "last", "rtm_bid", "rtm_ask", "rtm_price",
                  "announced_vol", "next_week_vol_low", "next_week_vol_high",
                  "implied_vol", "implied_vol_reliable", "delta", "gamma", "vega", "theta",
                  "delta_announced", "gamma_announced", "vega_announced", "theta_announced",
                  "years_left", "parity_break", "usable"]


def simple_names(tables):
    quality = tables["runs"].set_index("run_id").quality
    o = tables["options"].rename(columns=RENAME)
    o["run_quality"], o["week"] = o.run_id.map(quality), o.tick // 75 + 1
    t = tables["ticks"].rename(columns=RENAME)
    t.insert(1, "run_quality", t.run_id.map(quality))
    return {**tables, "options": o[OPTION_COLUMNS], "ticks": t}


def check_story(o):
    """Stop rather than save data whose flag and implied vol disagree."""
    has = o.implied_vol.notna()
    if not (has == o.implied_vol_reliable).all() or not (o.delta.notna() == has).all():
        sys.exit("Stopped: implied_vol and implied_vol_reliable disagree, nothing was written.")


def same_paths(ticks):
    """Pairs of runs whose RTM price matches on most shared ticks (one case recorded twice)."""
    grid = ticks[ticks.usable].pivot(index="run_id", columns="tick", values="rtm_price")
    x, ids, pairs = grid.to_numpy(float), list(grid.index), []
    for i in range(len(ids) - 1):
        rest = x[i + 1:]
        both = ~np.isnan(x[i]) & ~np.isnan(rest)
        n = both.sum(axis=1)
        equal = (both & (np.abs(rest - x[i]) < 0.001)).sum(axis=1)
        for j in np.flatnonzero((n >= 30) & (equal > n / 2)):
            pairs.append((ids[i], ids[i + 1 + j]))
    return pairs


def markdown_audit(runs, news, options, ticks, days):
    q = runs.quality.value_counts()
    lag = (news.first_seen_tick - news.stamped_tick)[news.seen_live]
    lines = ["# OP3 audit", "", f"{len(runs)} runs, cleaning script v{VERSION}, {days} trading days per year.", "",
             "| Quality | Runs | Meaning |", "|---|---|---|",
             f"| complete | {q.get('complete', 0)} | every tick from 2 to 299 is usable |",
             f"| minor_gaps | {q.get('minor_gaps', 0)} | 1 to 5 ticks lost |",
             "", "Incomplete and faulty runs are not in the tables. They are listed in excluded.csv.", "",
             f"- Usable ticks: {runs.usable_ticks.sum():,}",
             f"- Repeated samples dropped: {runs.repeated_samples.sum():,}",
             f"- Samples whose tick changed midway: {runs.crossed_samples.sum():,}",
             f"- API errors: {runs.api_errors.sum():,}",
             "- Ticks between a news stamp and the news being visible: "
             + (", ".join(f"{k} ({v} items)" for k, v in lag.value_counts().sort_index().items()) or "n/a"),
             f"- Option rows with a reliable implied vol: {options.implied_vol.notna().sum():,} of {len(options):,}"]
    pairs = same_paths(ticks)
    lines.append(f"- Option rows breaking put-call parity: {options.parity_break.sum():,}")
    atm = options[options.implied_vol_reliable & ((options.strike - options.rtm_price).abs() <= 0.5)]
    late = atm[(atm.tick % 75).between(65, 73)]
    lines.append(f"- Late-week implied vol / announced vol (should be near 1): "
                 f"{(late.implied_vol / late.announced_vol).median():.3f}")
    lines.append("- Same case recorded twice: "
                 + (", ".join(f"{a[:8]} = {b[:8]}" for a, b in pairs) or "none"))
    bad = runs[(runs.quality != "complete") | (runs.notes != "")]
    lines += ["", "## Runs to know about", "",
              "| Started | Run | Quality | Usable ticks | Missing ticks | Changed midway | Notes |",
              "|---|---|---|---|---|---|---|"]
    for r in bad.sort_values("started").itertuples():
        lines.append(f"| {r.started} | {r.run_id[:8]} | {r.quality} | {r.usable_ticks} "
                     f"| {r.missing_ticks or '-'} | {r.crossed_samples} | {r.notes or '-'} |")
    return "\n".join(lines) + "\n"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--raw", required=True, help="folder with the raw OP3 recordings")
    a.add_argument("--out", default=str(OUT))
    a.add_argument("--days", type=int, default=240, help="trading days per year for the greeks")
    a.add_argument("--rebuild", action="store_true", help="clean every run again")
    a = a.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    if not raw.is_dir():
        sys.exit(f"Raw folder not found: {raw}\nIs Google Drive for desktop running?")
    out.mkdir(parents=True, exist_ok=True)

    files = {}                                   # one file per run; finished beats .part
    for p in sorted(raw.rglob("OP3_*")):
        m = NAME.match(p.name)
        if not p.is_file() or not m:
            continue
        if not p.name.endswith((".jsonl.gz", ".jsonl.gz.part", ".sqlite")):
            print(f"WARNING: unknown format, skipped: {p.name}")
            continue
        if (m[2] not in files or files[m[2]][0].suffix == ".part"):
            files[m[2]] = (p, m[1] or "")
    if not files:
        sys.exit(f"No OP3 recordings found in {raw}")

    old, settings = {}, {"version": VERSION, "days": a.days}
    meta = out / "settings.json"
    if not a.rebuild and meta.exists() and json.loads(meta.read_text()) == settings:
        old = {t: pd.read_parquet(out / f"{t}.parquet") for t in TABLES}
    skipped = out / "excluded.csv"
    gone = pd.read_csv(skipped, dtype=str, keep_default_na=False) if old and skipped.exists() else pd.DataFrame(
        columns=["run_id", "source_file", "source_bytes", "reason"])
    done = dict(zip(old["runs"].run_id, zip(old["runs"].source_file, old["runs"].source_bytes))) if old else {}
    done.update(zip(gone.run_id, zip(gone.source_file, gone.source_bytes.astype(int))))
    todo = {r: f for r, f in files.items() if done.get(r) != (f[0].name, f[0].stat().st_size)}
    temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    extra = find_consolidated(raw, temp.name)
    c_runs, c_obs = load_consolidated(extra) if extra else (pd.DataFrame(), {})
    c_todo = [r for r in c_runs.itertuples() if r.path_sha256[:32] not in done]
    lite = sum(p.suffix == ".sqlite" for p, _ in files.values())
    print(f"{len(files)} recordings found ({len(files) - lite} jsonl, {lite} sqlite), {len(todo)} to clean")
    if extra:
        print(f"{len(c_runs)} runs in the consolidated file")
    if not todo and not c_todo:
        print("Nothing new.")
        return

    ref = out / "securities.json"
    static = json.loads(ref.read_text()) if ref.exists() and old else {}
    ticks, opts, news, runs = [], [], [], []
    for i, (run_id, (path, started)) in enumerate(todo.items(), 1):
        t, o, nw, r = clean_run(path, run_id, started, static)
        ticks += t; opts += o; news += nw; runs.append(r)
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}")

    if c_todo:                                   # keep only paths not recorded elsewhere
        known = [pd.DataFrame(ticks, columns=["run_id", "tick", "usable", "rtm_mid"])]
        if old:
            known.append(old["ticks"].rename(columns={"rtm_price": "rtm_mid"})[known[0].columns])
        known = pd.concat([k for k in known if len(k)])
        known = known[known.usable].drop_duplicates(["run_id", "tick"])
        grid = known.pivot(index="run_id", columns="tick", values="rtm_mid")
        grid = grid.reindex(columns=range(TICKS)).to_numpy(float)
        c_todo = [r for r in c_todo if not any(k in r.file for k in FAULTY)]
        fresh = [r for r in c_todo if not already_recorded(c_obs[r.run_id], grid)]
        print(f"  consolidated: {len(c_todo) - len(fresh)} already recorded, {len(fresh)} new")
        for meta_row in fresh:
            t, o, nw, r = clean_consolidated_run(meta_row, c_obs[meta_row.run_id])
            ticks += t; opts += o; news += nw; runs.append(r)
        if not runs:
            print("Nothing new.")
            return
    replaced = {r["run_id"] for r in runs}

    o = pd.DataFrame(opts, columns=["run_id", "tick", "ticker", "strike", "right",
                                    "bid", "ask", "last", "rtm_bid", "rtm_ask", "rtm_mid",
                                    "vol_announced", "vol_next_low", "vol_next_high", "usable"])
    new = {"ticks": pd.DataFrame(ticks), "options": add_greeks(o, a.days),
           "news": pd.DataFrame(news, columns=["run_id", "news_id", "stamped_tick", "first_seen_tick",
                                               "seen_live", "kind", "vol_low", "vol_high",
                                               "headline", "body"]),
           "runs": pd.DataFrame(runs)}
    new["ticks"]["received"] = pd.to_datetime(new["ticks"]["received"], utc=True, format="ISO8601")
    new = simple_names(new)
    keys = {"ticks": ["run_id", "tick"], "options": ["run_id", "tick", "option"],
            "news": ["run_id", "news_id"], "runs": ["run_id"]}
    final = {}
    for name in TABLES:
        df = new[name]
        if old:
            kept = old[name][~old[name].run_id.isin(replaced)]
            df = pd.concat([kept, df], ignore_index=True) if len(kept) else df
        df = df.sort_values(keys[name], ignore_index=True)
        if df.duplicated(keys[name]).any():
            sys.exit(f"Stopped: duplicate rows in {name}, nothing was written.")
        final[name] = df
    check_story(final["options"])

    bad = final["runs"][final["runs"].quality == "incomplete"]
    dropped = [{"run_id": x.run_id, "source_file": x.source_file, "source_bytes": x.source_bytes,
                "reason": f"incomplete: {x.usable_ticks} usable ticks" + (f"; {x.notes}" if x.notes else "")}
               for x in bad.itertuples()]
    dropped += [{"run_id": x.path_sha256[:32], "source_file": f"consolidated:{x.run_id}:{x.source}:{x.file}",
                 "source_bytes": 0, "reason": why}
                for x in c_runs.itertuples() for k, why in FAULTY.items() if k in x.file]
    gone = pd.concat([gone[~gone.run_id.isin(replaced)], pd.DataFrame(dropped, columns=gone.columns)])
    gone = gone.drop_duplicates("run_id", keep="last").sort_values("run_id")
    final = {name: df[~df.run_id.isin(gone.run_id)].reset_index(drop=True) for name, df in final.items()}
    gone.to_csv(skipped, index=False)
    for name, df in final.items():
        tmp = out / f"{name}.tmp"
        df.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(out / f"{name}.parquet")
    ref.write_text(json.dumps(static, indent=1, sort_keys=True))
    (out / "AUDIT.md").write_text(markdown_audit(final["runs"], final["news"], final["options"], final["ticks"], a.days),
                                  encoding="utf-8")
    final["runs"].drop(columns=["start_prices"]).to_csv(out / "audit.csv", index=False)
    meta.write_text(json.dumps(settings))
    print(final["runs"].quality.value_counts().to_string())
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
