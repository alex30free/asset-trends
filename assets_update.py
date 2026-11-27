#!/usr/bin/env python3
"""Daily asset trend data: close vs. 200-day moving average for four macro assets.

Writes assets_data.json with, per asset, daily dates, close, MA200 and distance to MA200 (%).
Yahoo tickers: DX-Y.NYB (US Dollar Index), ^GSPC (S&P 500), GC=F (gold futures),
^TNX (US 10-year yield; Yahoo quotes it x10, so it is divided by 10 here).
"""
import datetime
import json
import os

import pandas as pd
import yfinance as yf

ASSETS = [
    {"id": "usd",   "name": "US Dollar Index (DXY)",        "symbol": "DX-Y.NYB", "scale": 1.0, "unit": "index"},
    {"id": "spx",   "name": "S&P 500",                      "symbol": "^GSPC",    "scale": 1.0, "unit": "index"},
    {"id": "gold",  "name": "Gold (front-month futures)",   "symbol": "GC=F",     "scale": 1.0, "unit": "USD/oz"},
    {"id": "ust10", "name": "US 10-Year Treasury yield",    "symbol": "^TNX",     "scale": 0.1, "unit": "%"},
]
MA_DAYS = 200
YEARS = 5                    # history kept in the file
BAND_PCT = 20.0              # highlight threshold, +/- percent from MA200
OUT = "assets_data.json"


def build(asset):
    end = datetime.date.today() + datetime.timedelta(days=1)
    start = datetime.date.today() - datetime.timedelta(days=int(YEARS * 366 + MA_DAYS * 1.6))  # warm-up for MA200
    hist = yf.Ticker(asset["symbol"]).history(start=start.isoformat(), end=end.isoformat(), auto_adjust=False)
    close = hist["Close"].dropna() * asset["scale"]
    if len(close) < MA_DAYS + 5:
        raise RuntimeError(f"{asset['symbol']}: only {len(close)} bars")
    ma = close.rolling(MA_DAYS).mean()
    dist = (close / ma - 1) * 100
    cutoff = close.index[-1] - pd.DateOffset(years=YEARS)
    keep = (close.index >= cutoff) & ma.notna()
    c, m, d = close[keep], ma[keep], dist[keep]
    last = {"date": c.index[-1].strftime("%Y-%m-%d"), "close": round(float(c.iloc[-1]), 3),
            "ma200": round(float(m.iloc[-1]), 3), "dist_pct": round(float(d.iloc[-1]), 2)}
    beyond = d.abs() > BAND_PCT
    return {
        **{k: asset[k] for k in ("id", "name", "symbol", "unit")},
        "last": last,
        "days_beyond_band_5y": int(beyond.sum()),
        "series": {
            "dates": [t.strftime("%Y-%m-%d") for t in c.index],
            "close": [round(float(v), 3) for v in c.values],
            "ma200": [round(float(v), 3) for v in m.values],
            "dist_pct": [round(float(v), 2) for v in d.values],
        },
    }


def main():
    previous = {}
    if os.path.exists(OUT):
        previous = {a["id"]: a for a in json.load(open(OUT, encoding="utf-8")).get("assets", [])}
    assets = []
    for a in ASSETS:
        try:
            assets.append(build(a))
            print(f"OK   {a['symbol']}: {assets[-1]['last']}")
        except Exception as e:
            print(f"FAIL {a['symbol']}: {e}")
            if a["id"] in previous:               # keep last good data rather than dropping the asset
                assets.append(previous[a["id"]])
    out = {
        "updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "ma_days": MA_DAYS,
        "band_pct": BAND_PCT,
        "assets": assets,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Saved {OUT} with {len(assets)} assets")


if __name__ == "__main__":
    main()
