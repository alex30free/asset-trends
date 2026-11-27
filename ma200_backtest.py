#!/usr/bin/env python3
"""MA200 retest study on Stockholm stocks.

Event: close crosses above the 200-day MA after at least 20 bars below it.
Question: within the next 20 trading days, does the close first move at least 3% above MA200 and then
come back within 1% of it?
Events are split by the MA200 slope over the previous 20 days (rising or falling).
Writes backtest_results.json.
"""
import datetime
import json

import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = ['LUMI.ST', 'BOL.ST', 'NOKIA-SEK.ST', 'CANTA.ST', 'ORRON.ST', 'OVZON.ST', 'CLA-B.ST', 'SAND.ST', 'SVIK.ST', 'ATT.ST', 'ACAST.ST', 'FMM-B.ST', 'BERNER-B.ST', 'HANZA.ST', 'SSAB-B.ST', 'INISS-B.ST', 'PEAB-B.ST', 'MSON-B.ST', 'SOBI.ST', 'MAHA-A.ST', 'INSTAL.ST', 'MTRS.ST', 'RVRC.ST', 'ERIC-B.ST', 'SCST.ST', 'WISE.ST', 'ORX.ST', 'TELIA.ST', 'SAAB-B.ST', 'HTRO.ST', 'ENRO.ST', 'COOR.ST', 'LUG.ST', 'ELUX-B.ST', 'IPCO.ST', 'INFREA.ST', 'EKTA-B.ST', 'HM-B.ST', 'VBG-B.ST', 'VOLCAR-B.ST', 'EPI-B.ST', 'ABB.ST', 'VOLV-B.ST', 'ALLIGO-B.ST', 'MER.ST', 'BUFAB.ST', 'ALFA.ST', 'ATCO-A.ST', 'PREV-B.ST', 'AZN.ST', 'VISC.ST', 'SANION.ST', 'SVED-B.ST', 'BETCO.ST', 'SKA-B.ST', 'EG7.ST', 'GRNG.ST', 'TEL2-B.ST', 'BRAV.ST', 'TIETOS.ST', 'RUSTA.ST', 'NCC-B.ST', 'SYNSAM.ST', 'ASSA-B.ST', 'PACT.ST', 'ALLEI.ST', 'NORB-B.ST', 'NCAB.ST', 'XVIVO.ST', 'CLAS-B.ST', 'HUM.ST', 'SKIS-B.ST', 'DURC-B.ST', 'STE-R.ST', 'BILI-A.ST', 'BMAX.ST', 'SECU-B.ST', 'RAIL.ST', 'SDIP-B.ST', 'AXFO.ST', 'NOTE.ST', 'ESSITY-B.ST', 'CINPHA.ST', 'BIOG-B.ST', '8TRA.ST', 'LOOMIS.ST', 'MOB.ST', 'DUNI.ST', 'HNSA.ST', 'CTEK.ST', 'TREL-B.ST', 'CTM.ST', 'BORG.ST', 'XANO-B.ST', 'G2M.ST', 'AMBEA.ST', 'SKF-B.ST', 'BOOZT.ST', 'OEM-B.ST', 'AQ.ST', 'SYNACT.ST', 'BEIA-B.ST', 'MYCR.ST', 'FNM.ST', 'ADDT-B.ST', 'MSAB-B.ST', 'ACAD.ST', 'SAFETY-B.ST', 'ELTEL.ST', 'BEGR.ST', 'SYSR.ST', 'JM.ST', 'KNOW.ST', 'NIBE-B.ST', 'LAGR-B.ST', 'INDT.ST', 'NIL-B.ST', 'ATIC.ST', 'BHG.ST', 'HOLM-B.ST', 'HEXA-B.ST', 'KARNEL-B.ST', 'BONG.ST', 'VPLAY-B.ST', 'SHOT.ST', 'MEAB-B.ST', 'IVSO.ST', 'EGTX.ST', 'EPIS-B.ST', 'GETI-B.ST', 'BIOA-B.ST', 'EPRO-B.ST', 'SGG.ST', 'MOMENT.ST', 'SCA-B.ST', 'LIFCO-B.ST', 'SOF-B.ST', 'INWI.ST', 'HMS.ST', 'FOI-B.ST', 'AAK.ST', 'FLERIE.ST', 'CEVI.ST', 'NEWA-B.ST', 'HPOL-B.ST', 'FING-B.ST', 'ELON.ST', 'BILL.ST', 'DUST.ST', 'ALIV-SDB.ST', 'DEDI.ST', 'ELAN-B.ST', 'AFRY.ST', 'ENGCON-B.ST', 'ASMDEE-B.ST', 'HACK.ST', 'NOLA-B.ST', 'PION-B.ST', 'HUMBLE.ST', 'SWEC-B.ST', 'FPIP.ST', 'CARA.ST', 'NMAN.ST', 'MTG-B.ST', 'VIVA.ST', 'ARP.ST', 'ANOT.ST', 'TRAD.ST', 'MILDEF.ST', 'ISOFOL.ST', 'CNCJO-B.ST', 'BERG-B.ST', 'VICO.ST', 'EOLU-B.ST', 'THULE.ST', 'BEIJ-B.ST', 'ALIF-B.ST', 'KABE-B.ST', 'VIMIAN.ST', 'REJL-B.ST', 'ITAB.ST', 'MEKO.ST', 'SINCH.ST', 'LIAB.ST', 'SINT.ST', 'ALIG.ST', 'MCAP.ST', 'PCELL.ST', 'MMGR-B.ST', 'SIVE.ST', 'MCOV-B.ST', 'RAY-B.ST', 'EPEN.ST', 'NTEK-B.ST', 'BICO.ST', 'SF.ST', 'ENEA.ST', 'HUSQ-B.ST', 'CRAD-B.ST', 'ARJO-B.ST', 'BULTEN.ST', 'BINV.ST', 'ARPL.ST', 'LAMM-B.ST', 'CCC.ST', 'MVIR.ST', 'NELLY.ST', 'WTW-A.ST', 'PIERCE.ST', 'GREEN.ST', 'PREC.ST', 'EVO.ST', 'DOM.ST', 'DYVOX.ST', 'TROAX.ST', 'BTS-B.ST', 'FAG.ST', 'VITR.ST', 'RROS.ST', 'VIT-B.ST', 'ACE.ST', 'EQL.ST', 'SEZI.ST', 'BALCO.ST', 'BOUL.ST', 'IBT-B.ST', 'CAMX.ST', 'GARO.ST', 'B3.ST', 'ASKER.ST', 'SEDANA.ST', 'PROF-B.ST', 'FG.ST', 'KAR.ST', 'BONEX.ST', 'PRIC-B.ST', 'LIME.ST', 'ANOD-B.ST', 'IMMU.ST', 'CS.ST', 'BETS-B.ST', 'APOTEA.ST', 'CTT.ST', 'IRLAB-A.ST', 'EWRK.ST', 'MIPS.ST', 'SLEEP.ST', 'SECT-B.ST', 'BACTI-B.ST', 'EMBRAC-B.ST', 'G5EN.ST', 'XSPRAY.ST', 'PRFO.ST', 'CINT.ST', 'TOBII.ST', 'IS.ST', 'NOBI.ST', 'QLINEA.ST', 'NETI-B.ST', 'HEM.ST', 'STAR-B.ST', 'ALVO-SDB.ST', 'TRANS.ST', 'YUBICO.ST', 'NETEL.ST', 'VIVE.ST', 'ONCO.ST', 'NICA.ST', 'ACTI.ST', 'TRUE-B.ST', 'IMMNOV.ST', 'WBGR-B.ST', 'XBRANE.ST', 'ATORX.ST', 'VSURE.ST', 'CHEF.ST', 'BYGGP.ST', 'ALCA.ST', 'CLAV.ST', 'SNX.ST']

MA = 200            # moving average length (days)
BELOW_BARS = 20     # bars below MA required before a cross counts
LOOKAHEAD = 20      # trading days to look for a retest
BAND = 0.01         # "retest" = close within 1% of MA200 ...
UP_MOVE = 0.03       # ... after first moving at least 3% above it
SLOPE_DAYS = 20     # MA200 slope measured over this many days
START = "2005-01-01"
OUT = "backtest_results.json"


def events_for(c):
    ma = c.rolling(MA).mean()
    above = c > ma
    slope = ma - ma.shift(SLOPE_DAYS)
    out = []
    n = len(c)
    for i in range(MA + BELOW_BARS, n - LOOKAHEAD):
        if not (above.iloc[i] and not above.iloc[i - 1]):
            continue                                   # not a cross up
        if above.iloc[i - BELOW_BARS:i].any():
            continue                                   # was not below for the 20 bars before
        if pd.isna(slope.iloc[i]):
            continue
        days, moved_up = None, False
        for k in range(1, LOOKAHEAD + 1):
            dist = c.iloc[i + k] / ma.iloc[i + k] - 1
            if dist >= UP_MOVE:
                moved_up = True                        # the move away from the MA must be real first
            elif moved_up and abs(dist) <= BAND:
                days = k                               # then back within 1% of MA200
                break
        out.append({"slope": "rising" if slope.iloc[i] > 0 else "falling",
                    "retest": days is not None, "days": days})
    return out


def summarize(evts):
    res = {}
    for g in ("rising", "falling", "all"):
        sub = [e for e in evts if g == "all" or e["slope"] == g]
        hits = [e for e in sub if e["retest"]]
        days = [e["days"] for e in hits]
        res[g] = {
            "events": len(sub),
            "retest_rate_pct": round(100 * len(hits) / len(sub), 1) if sub else None,
            "median_days_to_retest": float(np.median(days)) if days else None,
        }
    return res


def main():
    all_events, used, failed = [], [], []
    for t in TICKERS:
        try:
            h = yf.Ticker(t).history(start=START, auto_adjust=True)
            c = h["Close"].dropna().astype(float)
            if len(c) < MA + BELOW_BARS + LOOKAHEAD + SLOPE_DAYS:
                failed.append(t)
                continue
            evts = events_for(c)
            all_events += evts
            used.append(t)
            print(f"OK   {t}: {len(evts)} events")
        except Exception as e:
            failed.append(t)
            print(f"FAIL {t}: {e}")

    result = {
        "updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "params": {"ma_days": MA, "below_bars": BELOW_BARS, "lookahead_days": LOOKAHEAD,
                   "band_pct": BAND * 100, "slope_days": SLOPE_DAYS, "start": START},
        "tickers_used": len(used),
        "tickers_failed": failed,
        "groups": summarize(all_events),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result["groups"], indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
