#!/usr/bin/env python3
"""MA200 reclaim study: S&P 500, QQQ and IWM all close back above their 200-day MA.

Event: the first day all three are above their MA200 after a period in which at least
20 of the previous 60 trading days had at least one index below its MA200.
Outcome: S&P 500 return over the next 126 (about 6 months) and 252 (about 12 months) trading days.
Baseline: the same return over all days, and over all days when all three are above.
Writes reclaim_results.json.
"""
import datetime
import json

import numpy as np
import pandas as pd
import yfinance as yf

SYMBOLS = {"spx": "^GSPC", "qqq": "QQQ", "iwm": "IWM"}
MA = 200
H6, H12 = 126, 252
LOOKBACK, MIN_BELOW = 60, 20
START = "1999-01-01"
OUT = "reclaim_results.json"


def build_frame(closes):
    """closes: dict name -> Series of closes. Returns aligned frame with closes and MAs."""
    cols = {}
    for k, s in closes.items():
        cols[k] = s
        cols[k + "_ma"] = s.rolling(MA).mean()
    return pd.DataFrame(cols).dropna()


def study(frame):
    keys = ["spx", "qqq", "iwm"]
    above = pd.DataFrame({k: frame[k] > frame[k + "_ma"] for k in keys})
    all_above = above.all(axis=1)
    not_all = ~all_above
    prior_below = not_all.shift(1).fillna(False).rolling(LOOKBACK).sum() >= MIN_BELOW
    event = all_above & ~all_above.shift(1, fill_value=False) & prior_below

    spx = frame["spx"]
    fwd6 = spx.shift(-H6) / spx - 1
    fwd12 = spx.shift(-H12) / spx - 1

    ev_idx = list(frame.index[event.values])
    events = []
    for d in ev_idx:
        f6, f12 = fwd6.loc[d], fwd12.loc[d]
        events.append({"date": d.strftime("%Y-%m-%d"),
                       "spx_6m": None if pd.isna(f6) else round(100 * float(f6), 2),
                       "spx_12m": None if pd.isna(f12) else round(100 * float(f12), 2)})
    return events, fwd6, fwd12, all_above


def stats(vals):
    v = [x for x in vals if x is not None and not pd.isna(x)]
    if not v:
        return {"n": 0, "median_pct": None, "mean_pct": None, "positive_pct": None}
    v = np.array(v, dtype=float)
    return {"n": int(len(v)), "median_pct": round(float(np.median(v)), 2),
            "mean_pct": round(float(v.mean()), 2), "positive_pct": round(100 * float((v > 0).mean()), 1)}


def episodes(events_dates):
    """Count separate episodes: events at least 60 trading days apart are different episodes."""
    if not events_dates:
        return 0
    n, last = 1, events_dates[0]
    for d in events_dates[1:]:
        if (d - last).days > 90:
            n += 1
        last = d
    return n


def main():
    closes = {}
    for k, sym in SYMBOLS.items():
        closes[k] = yf.Ticker(sym).history(start=START, auto_adjust=True)["Close"].dropna()
    frame = build_frame(closes)
    events, fwd6, fwd12, all_above = study(frame)

    ev_dates = [datetime.datetime.strptime(e["date"], "%Y-%m-%d") for e in events]
    fwd6_ev = [e["spx_6m"] for e in events]
    fwd12_ev = [e["spx_12m"] for e in events]
    base6 = fwd6.dropna()
    base12 = fwd12.dropna()
    ab6 = fwd6[all_above].dropna()
    ab12 = fwd12[all_above].dropna()

    result = {
        "updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "params": {"ma_days": MA, "lookback_days": LOOKBACK, "min_below_days": MIN_BELOW,
                   "horizons_trading_days": [H6, H12], "start": START},
        "episodes": episodes(ev_dates),
        "events": events,
        "summary": {
            "reclaim_6m": stats(fwd6_ev),
            "reclaim_12m": stats(fwd12_ev),
            "all_days_6m": stats([100 * float(x) for x in base6.values]),
            "all_days_12m": stats([100 * float(x) for x in base12.values]),
            "above_all_days_6m": stats([100 * float(x) for x in ab6.values]),
            "above_all_days_12m": stats([100 * float(x) for x in ab12.values]),
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result["summary"], indent=2))
    print(f"{len(events)} events in {result['episodes']} episodes. Saved {OUT}")


if __name__ == "__main__":
    main()
