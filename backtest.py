"""Honest test of every setup: ~5 years, costs included, a random-entry null model, and a hold-out period.
A setup is only allowed to go live if it beats random entries OUT OF SAMPLE. Writes backtest_results.json."""
import json, random, datetime as dt
import numpy as np, pandas as pd
from scanner import get_universe, download, MAX_PRICE, MIN_PRICE, MIN_DOLLAR_VOL
from strategies import (PARAMS, LIVE, NAMES, add_indicators, signals, simulate, roundtrip_cost,
                        trade_stats, MAX_GAP_CHASE)

TESTED = [k for k in PARAMS if k != "insider"]


def sim_setup(flags, setup, o, h, l, c, a, dates):
    sa, ta, mh = PARAMS[setup]
    out, nxt = [], 0
    for i in np.flatnonzero(flags):
        if i < nxt or i >= len(o) - 1 or np.isnan(a[i]) or np.isnan(o[i + 1]):
            continue
        if o[i + 1] > c[i] * (1 + MAX_GAP_CHASE):
            continue
        j, px, why, closed = simulate(o, h, l, c, i + 1, a[i], sa, ta, mh)
        if not closed:
            continue
        out.append((str(dates[i + 1].date()), px / o[i + 1] - 1 - roundtrip_cost(a[i], c[i])))
        nxt = j + 1
    return out


def run(data, spy_close):
    trades = {k: [] for k in TESTED}
    for t, df in data.items():
        if len(df) < 400:
            continue
        d = add_indicators(df, spy_close)
        sg = signals(d)
        sg["random_entry"] = pd.Series(np.arange(len(d)) % 7 == 0, index=d.index)
        elig = (d.Close >= MIN_PRICE) & (d.Close <= MAX_PRICE) & (d.dollar_vol >= MIN_DOLLAR_VOL)
        o, h, l, c, a = (d[k].values for k in ("Open", "High", "Low", "Close", "atr"))
        for k in TESTED:
            trades[k] += sim_setup((sg[k] & elig).values, k, o, h, l, c, a, d.index)
    return trades


def evaluate(trades):
    alld = sorted(dt for v in trades.values() for dt, _ in v)
    cut = alld[int(len(alld) * 0.6)] if alld else "9999"
    rand_oos = trade_stats([r for d, r in trades["random_entry"] if d > cut])
    res = {}
    for k, v in trades.items():
        full = trade_stats([r for _, r in v])
        oos = trade_stats([r for d, r in v if d > cut])
        enabled = bool(k in LIVE and oos["n"] >= 30 and oos["pf"] >= 1.2
                       and oos["avg"] >= rand_oos["avg"] + 0.003 and full["tstat"] >= 1.5)
        res[k] = dict(enabled=enabled, all=full, oos=oos)
    return res, cut, rand_oos


def main():
    random.seed(7)
    uni = get_universe()
    sample = random.sample(uni, min(700, len(uni)))
    data = download(sample + ["SPY"], "5y", 100)
    spy = data.pop("SPY")
    print(f"Backtesting {len(data)} stocks, ~5 years, costs included\n")
    trades = run(data, spy.Close)
    res, cut, rand = evaluate(trades)
    f = lambda s: f"{s['n']:>5} trades | win {s['win']*100:4.0f}% | avg {s['avg']*100:+5.2f}% | PF {s['pf']:4.2f}"
    print(f"{'Setup':<30} {'ALL HISTORY':<48} HOLD-OUT (after {cut})")
    for k, r in res.items():
        name = NAMES.get(k, k)
        flag = "  <== LIVE" if r["enabled"] else ""
        print(f"{name:<30} {f(r['all']):<48} {f(r['oos'])}{flag}")
    print("\nRules to go live: 30+ hold-out trades, profit factor >= 1.2, beats random entries by 0.3%+ per trade, t-stat >= 1.5.")
    print("Caveats: delisted stocks are missing (flatters results); costs are assumed; past results do not guarantee future results.")
    json.dump(dict(generated=str(dt.date.today()), cutoff=cut, setups=res), open("backtest_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
