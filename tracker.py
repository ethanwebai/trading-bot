"""Paper-trades every idea the scanner publishes with the exact same rules, so you get a real
out-of-sample scorecard before (and while) risking money."""
import os
import numpy as np, pandas as pd
from strategies import PARAMS, NAMES, simulate, roundtrip_cost, trade_stats, MAX_GAP_CHASE

LOG = "picks_log.csv"
COLS = ["date", "ticker", "setup", "ref_close", "atr", "status", "entry", "exit_price", "exit_date", "exit_reason", "ret"]


def load():
    if os.path.exists(LOG):
        df = pd.read_csv(LOG, dtype={"date": str, "ticker": str, "setup": str, "status": str,
                                     "exit_date": str, "exit_reason": str})
        df["exit_date"] = df["exit_date"].fillna("").astype(object)
        df["exit_reason"] = df["exit_reason"].fillna("").astype(object)
        return df
    return pd.DataFrame(columns=COLS)


def log_picks(picks, date):
    df = load()
    new = [dict(date=str(date), ticker=p["ticker"], setup=p["key"], ref_close=p["entry"], atr=p["atr"],
                status="open", entry=np.nan, exit_price=np.nan, exit_date="", exit_reason="", ret=np.nan)
           for p in picks]
    if new:
        df = pd.concat([df, pd.DataFrame(new)], ignore_index=True)
        df = df.drop_duplicates(subset=["date", "ticker", "setup"], keep="first")
    df.to_csv(LOG, index=False)


def update(download):
    df = load()
    op = df[df.status == "open"]
    if op.empty:
        return
    data = download(sorted(op.ticker.unique()), "3mo", 100)
    for idx, row in op.iterrows():
        bars = data.get(row.ticker)
        if bars is None:
            continue
        bars = bars[bars.index > pd.Timestamp(row.date)]
        if len(bars) == 0:
            continue
        o, h, l, c = (bars[k].values for k in ("Open", "High", "Low", "Close"))
        if o[0] > row.ref_close * (1 + MAX_GAP_CHASE):
            df.at[idx, "status"] = "skipped"; continue
        sa, ta, mh = PARAMS[row.setup]
        j, px, why, closed = simulate(o, h, l, c, 0, row.atr, sa, ta, mh)
        if closed:
            df.at[idx, "status"] = "closed"
            df.at[idx, "entry"] = float(o[0])
            df.at[idx, "exit_price"] = float(px)
            df.at[idx, "exit_date"] = str(bars.index[j].date())
            df.at[idx, "exit_reason"] = why
            df.at[idx, "ret"] = float(px / o[0] - 1 - roundtrip_cost(row.atr, row.ref_close))
    df.to_csv(LOG, index=False)


def scorecard():
    df = load()
    lines = ["## Live paper-trade scorecard (every past idea, same rules, net of assumed costs)", ""]
    cl = df[df.status == "closed"]
    if cl.empty:
        return lines + ["No closed trades yet. Give it 3-4 weeks before trusting anything.", ""]
    lines += ["| Setup | Closed | Win rate | Avg trade | Profit factor |", "|---|---|---|---|---|"]
    for s, g in cl.groupby("setup"):
        st = trade_stats(g.ret.astype(float).values)
        lines.append(f"| {NAMES.get(s, s)} | {st['n']} | {st['win']*100:.0f}% | {st['avg']*100:.2f}% | {st['pf']:.2f} |")
    nopen = int((df.status == "open").sum())
    lines += ["", f"Open/pending ideas: {nopen}. Treat any setup with fewer than ~20 closed trades as unproven.", ""]
    return lines
