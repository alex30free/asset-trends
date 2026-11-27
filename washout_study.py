#!/usr/bin/env python3
"""Washout study on the S&P 500 and VIX, using only the rules that can be defined from data.

Defined rules (daily):
  RSI(14) below 30; S&P 500 at least 10% below its 200-day MA; VIX at or above 30;
  5-day return at or below -2.5 "sigma", where sigma = VIX/100 * sqrt(5/252) (an assumed formula).
Signal: 4 of 4 rules true, first day of each episode.
"3030 club": a Friday with VIX above 30 and RSI(14) below 30.
Baseline: all valid days. Writes washout_results.json.
"""
import datetime
import json

import numpy as np
import pandas as pd
import yfinance as yf

START = "1990-01-01"
OUT = "washout_results.json"
HORIZONS = (5, 21, 63)


def rsi(close, n=14):
    d = close.diff()
    gain = d.clip(lower=0)
    loss = -d.clip(upper=0)
    ag = gain.ewm(alpha=1 / n, adjust=False).mean()
    al = loss.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ag / al)


def fwd(close, h):
    return (close.shift(-h) / close - 1) * 100


def stats(vals):
    v = [float(x) for x in vals if x is not None and not pd.isna(x)]
    if not v:
        return {"n": 0, "median_pct": None, "mean_pct": None, "positive_pct": None}
    a = np.array(v)
    return {"n": int(len(a)), "median_pct": round(float(np.median(a)), 2),
            "mean_pct": round(float(a.mean()), 2), "positive_pct": round(100 * float((a > 0).mean()), 1)}


def episodes(dates):
    if not dates:
        return 0
    n, last = 1, dates[0]
    for d in dates[1:]:
        if (d - last).days > 90:
            n += 1
        last = d
    return n


def main():
    spx = yf.Ticker("^GSPC").history(start=START, auto_adjust=False)["Close"].dropna()
    vix = yf.Ticker("^VIX").history(start=START)["Close"].dropna()
    df = pd.concat({"spx": spx, "vix": vix}, axis=1).dropna()
    c, v = df["spx"], df["vix"]

    ma = c.rolling(200).mean()
    valid = ma.notna()
    r = rsi(c)
    rules = pd.DataFrame({
        "rsi": r < 30,
        "below10": (c / ma - 1) <= -0.10,
        "vix30": v >= 30,
        "z5": np.log(c / c.shift(5)) / (v / 100 * np.sqrt(5 / 252)) <= -2.5,
    }).fillna(False) & valid.values[:, None]
    signal = rules.sum(axis=1) == 4
    episode_start = signal & ~signal.shift(1, fill_value=False)

    friday = pd.Series(c.index.dayofweek == 4, index=c.index)
    club = friday & (v >= 30) & (r < 30) & valid

    fw = {h: fwd(c, h) for h in HORIZONS}
    sig_dates = list(c.index[episode_start.values])
    club_dates = list(c.index[club.values])

    summary = {}
    for h in HORIZONS:
        summary[f"signal_{h}d"] = stats(fw[h][episode_start].values)
        summary[f"club_{h}d"] = stats(fw[h][club].values)
        summary[f"baseline_{h}d"] = stats(fw[h][valid].values)

    result = {
        "updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "params": {"rsi_days": 14, "rsi_below": 30, "below_ma_pct": -10, "vix_min": 30,
                   "z5_max": -2.5, "signal_rules_needed": 4, "horizons_trading_days": list(HORIZONS),
                   "start": START},
        "signal_episodes": episodes(sig_dates),
        "signal_dates": [d.strftime("%Y-%m-%d") for d in sig_dates],
        "club_fridays": len(club_dates),
        "club_episodes": episodes(club_dates),
        "summary": summary,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))
    print(f"Signal episodes: {result['signal_episodes']}. Saved {OUT}")


if __name__ == "__main__":
    main()
