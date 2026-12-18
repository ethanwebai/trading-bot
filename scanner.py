"""Daily scanner. Finds short-term setups in US stocks under $30, writes report.md and logs ideas."""
import io, os, json, datetime as dt
import numpy as np, pandas as pd, requests, yfinance as yf
from strategies import (add_indicators, signals, PARAMS, LIVE, NAMES, roundtrip_cost)
import insider, tracker

MAX_PRICE = float(os.getenv("MAX_PRICE", "30"))
MIN_PRICE = float(os.getenv("MIN_PRICE", "2"))
MIN_DOLLAR_VOL = float(os.getenv("MIN_DOLLAR_VOL", "3000000"))
ACCOUNT = float(os.getenv("ACCOUNT_SIZE", "400"))
POSITION_USD = float(os.getenv("POSITION_USD", "30"))    # flat dollar size of every trade
FRACTIONAL = os.getenv("FRACTIONAL", "0") == "1"          # 1 = exact $ amount via fractional shares
PER_SETUP = int(os.getenv("TOP_PER_SETUP", "2"))
COLS = ["Open", "High", "Low", "Close", "Volume"]


def get_universe():
    sources = [("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", "Symbol"),
               ("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", "ACT Symbol")]
    syms = []
    for url, col in sources:
        df = pd.read_csv(io.StringIO(requests.get(url, timeout=30).text), sep="|", dtype=str)
        df = df[df[col].notna() & ~df[col].str.contains("File Creation", na=False)]
        df = df[(df["Test Issue"] == "N") & (df["ETF"] == "N")]
        syms += df[col].tolist()
    ok = lambda s: s.isalpha() and len(s) <= 5 and not (len(s) == 5 and s[-1] in "WRU")
    return sorted({s for s in syms if ok(s)})


def download(tickers, period, chunk=300):
    out = {}
    for k in range(0, len(tickers), chunk):
        part = tickers[k:k + chunk]
        try:
            data = yf.download(part, period=period, interval="1d", group_by="ticker",
                               auto_adjust=True, threads=True, progress=False)
        except Exception as e:
            print("download error:", e); continue
        if data is None or data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            top = set(data.columns.get_level_values(0))
            for t in part:
                if t in top:
                    df = data[t].dropna(subset=["Close"])
                    if len(df):
                        out[t] = df[COLS]
        else:
            out[part[0]] = data.dropna(subset=["Close"])[COLS]
    return out


def earnings_soon(ticker, days):
    """True / False, or None if unknown. Earnings gaps can jump straight past a stop-loss."""
    try:
        cal = yf.Ticker(ticker).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if not dates:
            return None
        today = dt.date.today()
        return any(0 <= (pd.Timestamp(x).date() - today).days <= int(days * 1.5) + 1 for x in dates)
    except Exception:
        return None


def make_plan(ticker, key, last, score, why):
    entry = float(last.Close)
    sa, ta, mh = PARAMS[key]
    atr = float(last.atr)
    risk_ps = sa * atr
    if not np.isfinite(risk_ps) or risk_ps <= 0:
        return None
    avg_shares = float(last.dollar_vol) / entry if np.isfinite(last.dollar_vol) else 0
    shares = POSITION_USD / entry
    shares = round(shares, 3) if FRACTIONAL else float(int(shares))
    shares = min(shares, 0.01 * avg_shares)                    # never be more than 1% of daily volume
    shares = round(shares, 3) if FRACTIONAL else float(int(shares))
    if shares <= 0:
        return None
    sell_by = np.busday_offset(dt.date.today(), mh + 1, roll="forward")
    return dict(ticker=ticker, key=key, setup=NAMES[key], score=float(score), entry=entry, atr=atr,
                stop=entry - risk_ps, target=entry + ta * atr, shares=shares, cost=shares * entry,
                max_loss=shares * risk_ps, max_buy=entry * 1.02, days=mh, sell_by=str(sell_by), why=why)


def load_gate():
    try:
        return json.load(open("backtest_results.json"))
    except Exception:
        return None


def main():
    today = dt.date.today()
    gate = load_gate()
    override = os.getenv("OVERRIDE_UNTESTED") == "1"
    enabled = [s for s in LIVE if override or (gate and gate["setups"].get(s, {}).get("enabled"))]

    uni = get_universe()
    print(f"{len(uni)} symbols")
    quick = download(uni, "1mo", 500)
    cands = [t for t, df in quick.items() if len(df) >= 10
             and MIN_PRICE <= float(df.Close.iloc[-1]) <= MAX_PRICE
             and float((df.Close * df.Volume).tail(10).mean()) >= MIN_DOLLAR_VOL]
    print(f"{len(cands)} pass price/liquidity filter")
    full = download(cands + ["SPY"], "2y", 150)
    spy = full.pop("SPY", None)
    spy_close = spy.Close if spy is not None else None
    bull = bool(spy_close is not None and spy_close.iloc[-1] > spy_close.rolling(50).mean().iloc[-1])

    picks = []
    for t, df in full.items():
        if len(df) < 300 or (pd.Timestamp(today) - df.index[-1].tz_localize(None)).days > 5:
            continue
        d = add_indicators(df, spy_close)
        last = d.iloc[-1]
        sg = signals(d)
        for key in enabled:
            if not bool(sg[key].iloc[-1]):
                continue
            if key == "reversal":
                why = f"fell {abs(float(last.ret3))*100:.0f}% in 3 days (more than the market), RSI(3) {float(last.rsi3):.0f}, still above 200-day avg, no news-style crash"
                score = (100 - float(last.rsi3)) + abs(float(last.ret3)) * 100
            elif key == "squeeze":
                why = f"broke out of a tight range on {float(last.relvol):.1f}x volume, within 10% of its 52-week high"
                score = float(last.relvol) * 10 + (1 - float(last.bb_rank_min5)) * 10
            else:
                why = f"gapped up {float(d.gap.shift(1).rolling(3).max().iloc[-1])*100:.0f}% on heavy volume and is holding the gain on quieter volume"
                score = float(d.gap.shift(1).rolling(3).max().iloc[-1]) * 100
            p = make_plan(t, key, last, score, why)
            if p:
                picks.append(p)

    # Insider cluster buying (EDGAR). Forward-tested only: it can't be historically backtested with free data.
    ins = insider.scan(cands) if os.getenv("SKIP_INSIDER") != "1" else {}
    for t, r in ins.items():
        df = full.get(t)
        if df is None or len(df) < 60:
            continue
        d = add_indicators(df, spy_close)
        last = d.iloc[-1]
        fb = d.Close[d.index >= pd.Timestamp(r["first_trade"])]
        ran = float(last.Close / fb.iloc[0] - 1) if len(fb) else 0
        if ran > 0.15 or float(last.Close) < float(last.sma20):     # want strength, but not already run away
            continue
        why = (f"{r['n_owners']} insider(s) bought ${r['total']:,.0f} on the open market (latest filing {r['latest']}); "
               f"stock is above its 20-day avg and up only {ran*100:.0f}% since the first buy")
        p = make_plan(t, "insider", last, r["total"] / 1e5 * r["n_owners"], why)
        if p:
            picks.append(p)

    # Pick best few per setup, drop anything reporting earnings inside the hold window
    final = []
    for key in enabled + ["insider"]:
        sel = sorted([p for p in picks if p["key"] == key], key=lambda p: -p["score"])
        kept = []
        for p in sel:
            e = earnings_soon(p["ticker"], p["days"])
            if e is True:
                continue
            p["earn"] = "unknown - check" if e is None else "none in window"
            kept.append(p)
            if len(kept) >= PER_SETUP:
                break
        final += kept

    tracker.update(download)
    L = [f"# Trade ideas - {today}", "",
         f"Each trade is a flat ~${POSITION_USD:,.0f} ({'fractional shares' if FRACTIONAL else 'whole shares, so real stop orders work'}); account ${ACCOUNT:,.0f}, so no more than ~{int(ACCOUNT // POSITION_USD)} open at once.",
         f"Market trend (SPY above 50-day avg): {'healthy' if bull else 'WEAK - breakout-style setups are switched off'}", ""]
    if gate is None and not override:
        L += ["**The backtest hasn't been run yet, so price-based setups are switched off.** "
              "Run the 'Backtest' workflow once (Actions tab). Insider ideas below are shown regardless, flagged as unproven.", ""]
    elif gate:
        L += ["Backtest gate (a setup only goes live if it beat random entries out-of-sample after costs): " +
              ", ".join(f"{NAMES[s]} {'ON' if gate['setups'].get(s,{}).get('enabled') else 'OFF'}" for s in LIVE), ""]
    if not final:
        L += ["**No qualifying ideas today. Doing nothing is a valid position.**", ""]
    for key in enabled + ["insider"]:
        sel = [p for p in final if p["key"] == key]
        if not sel:
            continue
        tag = " (UNPROVEN - judge by the scorecard)" if key == "insider" else ""
        L += [f"## {NAMES[key]}{tag}", ""]
        for p in sel:
            L += [f"### {p['ticker']}  - {p['why']}",
                  f"- Buy at next open with a LIMIT order; **do not pay more than ${p['max_buy']:.2f}** (signal close was ${p['entry']:.2f}). If it opens above that, skip it.",
                  f"- Stop-loss: **${p['stop']:.2f}** | Profit target: **${p['target']:.2f}** | Sell anyway by ~{p['sell_by']}",
                  f"- Size: **{p['shares']:g} share(s)** (~${p['cost']:.0f}); if the stop hits you lose about ${p['max_loss']:.0f}",
                  f"- Earnings in hold window: {p['earn']}", ""]
    L += tracker.scorecard()
    L += ["_Exit orders: if Schwab offers an OCO order, enter the stop and target together. Never move a stop further away. "
          "Not financial advice - every setup loses often; the edge, if any, is small and shows only over many trades._"]
    report = "\n".join(L)
    open("report.md", "w").write(report)
    print(report)
    tracker.log_picks(final, today)

    hook = os.getenv("DISCORD_WEBHOOK")
    if hook and final:
        msg = "\n".join(f"{p['ticker']} ({p['setup']}): buy <= ${p['max_buy']:.2f}, stop ${p['stop']:.2f}, "
                        f"target ${p['target']:.2f}, {p['shares']} sh" for p in final)
        try:
            requests.post(hook, json={"content": msg[:1900]}, timeout=20)
        except Exception as e:
            print("discord failed:", e)


if __name__ == "__main__":
    main()
