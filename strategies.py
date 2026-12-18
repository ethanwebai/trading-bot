"""Shared indicators, signals, trade simulation and cost model.
Used identically by the scanner, the backtest and the live tracker, so what is tested is what is traded.
NOTE: nothing here uses analyst ratings, price targets or news opinions. Only price, volume and insider filings."""
import numpy as np
import pandas as pd

# setup: (stop distance in ATRs, target distance in ATRs, max holding days)
PARAMS = {
    "reversal":     (2.0, 2.5, 8),
    "squeeze":      (2.0, 3.5, 15),
    "gaphold":      (2.0, 3.0, 8),
    "insider":      (2.5, 4.0, 20),
    "oversold_v1":  (2.0, 3.0, 10),   # baseline for comparison only
    "breakout_v1":  (2.0, 3.0, 15),   # baseline for comparison only
    "random_entry": (2.0, 3.0, 10),   # null model: what random entries earn with the same exits
}
LIVE = ["reversal", "squeeze", "gaphold"]     # price-based setups that must pass the backtest gate
NAMES = {"reversal": "Idiosyncratic reversal", "squeeze": "Volatility-squeeze breakout",
         "gaphold": "Gap-and-hold", "insider": "Insider cluster buying"}
MAX_GAP_CHASE = 0.02       # skip the trade if the next open is >2% above the signal close


def roundtrip_cost(atr, close):
    """Assumed all-in round-trip cost (spread + slippage). Higher for more volatile/illiquid names."""
    return 0.002 + 0.03 * atr / close


def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def add_indicators(df, spy=None):
    """df: OHLCV. spy: SPY close Series (same date index) for market-regime + relative moves."""
    d = df.copy()
    pc = d.Close.shift()
    tr = pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["atr_pct"] = d.atr / d.Close
    d["sma20"] = d.Close.rolling(20).mean()
    d["sma50"] = d.Close.rolling(50).mean()
    d["sma200"] = d.Close.rolling(200).mean()
    d["rsi3"] = rsi(d.Close, 3)
    d["ret1"] = d.Close.pct_change()
    d["ret3"] = d.Close.pct_change(3)
    d["gap"] = d.Open / pc - 1
    d["hi20"] = d.High.rolling(20).max().shift()
    d["hi252"] = d.High.rolling(252, min_periods=200).max()
    d["relvol"] = d.Volume / d.Volume.rolling(20).mean().shift()
    d["dollar_vol"] = (d.Close * d.Volume).rolling(20).mean()
    bbw = 4 * d.Close.rolling(20).std() / d.sma20            # Bollinger bandwidth
    d["bb_rank_min5"] = bbw.rolling(120).rank(pct=True).rolling(5).min()
    if spy is not None:
        ok = spy > spy.rolling(50).mean()
        d["spy_ok"] = ok.reindex(d.index).ffill().fillna(False).astype(bool)
        d["spy_ret3"] = spy.pct_change(3).reindex(d.index)
    else:
        d["spy_ok"] = True
        d["spy_ret3"] = 0.0
    return d


def signals(d):
    """Returns {setup: boolean Series}. Evaluate .iloc[-1] for 'today'."""
    mkt = d.spy_ok.astype(bool)
    idio3 = d.ret3 - d.spy_ret3.fillna(0)                       # drop beyond what the market did
    shock = ((d.relvol > 4) & (d.ret1 < -0.08)).astype(float).rolling(3).max() > 0   # news-style crash
    calm = d.atr_pct.between(0.02, 0.10)
    s = {}
    s["oversold_v1"] = (d.rsi3 < 15) & (d.Close > d.sma200) & (d.Close > d.sma50 * 0.9)
    s["breakout_v1"] = (d.Close > d.hi20) & (d.relvol > 2) & (d.Close > d.sma50) & (d.Close > d.Open) & mkt
    # Reversal only for stock-specific, non-news drops in long-term uptrends
    s["reversal"] = (d.rsi3 < 12) & (d.Close > d.sma200) & (idio3 < -0.08) & (~shock) & calm
    # Breakout out of a volatility squeeze, near 52-week highs, on rising volume, market healthy
    s["squeeze"] = ((d.bb_rank_min5 < 0.2) & (d.Close > d.hi20) & (d.relvol > 1.8) & (d.Close >= 0.9 * d.hi252)
                    & (d.Close > d.sma50) & calm & mkt)
    # Big high-volume gap up that is holding, on quieter volume 1-3 days later
    big = (d.gap >= 0.07) & (d.relvol >= 3) & (d.Close > d.Open)
    gh = pd.Series(False, index=d.index)
    for k in (1, 2, 3):
        gh = gh | (big.shift(k, fill_value=False) & (d.Close >= d.Close.shift(k)) & (d.Volume < d.Volume.shift(k)))
    s["gaphold"] = gh & mkt & d.atr_pct.between(0.02, 0.12)
    return s


def simulate(o, h, l, c, start, atr_val, stop_atr, target_atr, max_hold):
    """Enter at open of bar `start`. Returns (exit_index, exit_price, reason, closed).
    Stop is checked before target (conservative). Gaps through the stop exit at the open."""
    entry = o[start]
    stop, target = entry - stop_atr * atr_val, entry + target_atr * atr_val
    end = min(start + max_hold, len(o))
    for j in range(start, end):
        if l[j] <= stop:
            return j, (stop if j == start else min(stop, o[j])), "stop", True
        if h[j] >= target:
            return j, target, "target", True
    return end - 1, c[end - 1], "time", (start + max_hold <= len(o))


def trade_stats(rets):
    r = np.asarray(rets, dtype=float)
    if len(r) == 0:
        return dict(n=0, win=0.0, avg=0.0, pf=0.0, tstat=0.0, worst=0.0)
    w, lo = r[r > 0], r[r <= 0]
    pf = (w.sum() / abs(lo.sum())) if lo.sum() != 0 else 99.0
    sd = r.std(ddof=1) if len(r) > 1 else 0
    t = r.mean() / (sd / np.sqrt(len(r))) if sd > 0 else 0.0
    return dict(n=int(len(r)), win=float(len(w) / len(r)), avg=float(r.mean()), pf=float(pf),
                tstat=float(t), worst=float(r.min()))
