#!/usr/bin/env python3
"""VisserLabs Washout Score on the S&P 500: six conditions, score 0 to 6.

Conditions, checked every day:
  1. RSI(14) at or below 30
  2. S&P 500 at least 10% below its 200-day MA
  3. VIX at or above 30
  4. 5-day cumulative sigma at or below -2.5
  5. VIX cluster: three or more days with sigma at or below -2 within the last 20 days
  6. "Fear exceeds movement": VIX at or above 30 while 20-day realised vol is at most 0.7 x VIX

Sigma (from the source footer): daily % change / (prior-day VIX / sqrt(252)).
Assumptions the source does not state:
  - 5-day cumulative sigma = sum of the last five daily sigmas
  - realised vol = standard deviation of the last 20 daily log returns, annualised, in VIX points

Buckets: 0, 1-2, 3, 4+ (as in the source table). Episodes = runs of consecutive days in a bucket;
forward returns use the first day of each episode. Score 0 uses all its days.
Also keeps the earlier "3030 club" (Friday, VIX >= 30, RSI < 30) for comparison.
Writes washout_results.json.
"""
import datetime
import json

import numpy as np
import pandas as pd
import yfinance as yf

START = "2001-11-01"   # window of the source table; use "1990-01-01" for longer history
OUT = "washout_results.json"
HORIZONS = (21, 63)
BUCKETS = [("0", 0, 0), ("1-2", 1, 2), ("3", 3, 3), ("4+", 4, 6)]


def rsi(close, n=14):
    d = close.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ag / al)


def stats(vals):
    v = np.array([float(x) for x in vals if x is not None and not pd.isna(x)])
    if v.size == 0:
        return {"n": 0, "median_pct": None, "positive_pct": None}
    return {"n": int(v.size), "median_pct": round(float(np.median(v)), 2),
            "positive_pct": round(100 * float((v > 0).mean()), 1)}


def clean(s):
    """Plain daily dates (no timezone, no time of day) so the two series align."""
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s = s.copy()
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def episode_starts(mask):
    return mask & ~mask.shift(1, fill_value=False)


def main():
    spx = clean(yf.Ticker("^GSPC").history(start=START, auto_adjust=False)["Close"].dropna())
    vix = clean(yf.Ticker("^VIX").history(start=START)["Close"].dropna())
    print(f"Downloaded: S&P 500 {len(spx)} rows, VIX {len(vix)} rows")
    df = pd.concat({"spx": spx, "vix": vix}, axis=1, sort=True).dropna()
    if df.empty:
        raise SystemExit("No overlapping S&P 500 and VIX data. Check the yfinance download above.")
    c, v = df["spx"], df["vix"]

    ma = c.rolling(200).mean()
    rsi_s = rsi(c)
    sig = 100 * c.pct_change() / (v.shift(1) / np.sqrt(252))
    sig5 = sig.rolling(5).sum()
    rv20 = np.log(c / c.shift(1)).rolling(20).std() * np.sqrt(252) * 100

    rules = pd.DataFrame({
        "c1_rsi_le_30": rsi_s <= 30,
        "c2_below_ma200_10pct": (c / ma - 1) <= -0.10,
        "c3_vix_ge_30": v >= 30,
        "c4_sigma5_le_-2_5": sig5 <= -2.5,
        "c5_vix_cluster": (sig <= -2).astype(int).rolling(20).sum() >= 3,
        "c6_fear_exceeds_move": (v >= 30) & (rv20 <= 0.7 * v),
    }).fillna(False)
    valid = pd.Series((ma.notna() & sig5.notna() & rv20.notna()).values, index=c.index)
    score = rules.sum(axis=1).where(valid)

    fwd = {h: 100 * (c.shift(-h) / c - 1) for h in HORIZONS}
    fmin = pd.concat([c.shift(-k) for k in range(1, 64)], axis=1).min(axis=1)
    dd63 = (100 * (fmin / c - 1)).where(c.shift(-63).notna())

    def summarise(mask, all_days=False):
        starts = mask if all_days else episode_starts(mask)
        out = {"days": int(mask.sum()), "episodes": int(episode_starts(mask).sum())}
        for h in HORIZONS:
            s = stats(fwd[h][starts].values)
            out[f"median_{h}d_pct"] = s["median_pct"]
            out[f"hit_{h}d_pct"] = s["positive_pct"]
            out[f"n_{h}d"] = s["n"]
        d = dd63[starts].dropna()
        out["median_drawdown_63d_pct"] = round(float(d.median()), 2) if len(d) else None
        return out

    buckets = {}
    for name, lo, hi in BUCKETS:
        mask = score.between(lo, hi).fillna(False)
        buckets[name] = summarise(mask, all_days=(name == "0"))

    fri = pd.Series(c.index.day_of_week == 4, index=c.index)
    club_mask = fri & valid & (v >= 30) & (rsi_s < 30)

    last = c.index[-1]
    latest = {"date": last.strftime("%Y-%m-%d"),
              "score": None if pd.isna(score.iloc[-1]) else int(score.iloc[-1]),
              "conditions": {k: bool(rules[k].iloc[-1]) for k in rules.columns}}

    result = {
        "updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "params": {"start": START, "horizons_trading_days": list(HORIZONS),
                   "sigma_formula": "pct_change / (prior_vix / sqrt(252))",
                   "cumulative_sigma": "sum of 5 daily sigmas (assumed)",
                   "realised_vol": "20-day std of log returns, annualised (assumed)"},
        "latest": latest,
        "buckets": buckets,
        "club_3030": summarise(club_mask),
        "baseline": summarise(valid, all_days=True),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"buckets": buckets, "club": result["club_3030"],
                      "baseline": result["baseline"], "latest": latest}, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
