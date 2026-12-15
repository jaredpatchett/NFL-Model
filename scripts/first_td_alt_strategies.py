"""Alternative first-TD strategies, all walk-forward (each season only learns from earlier ones).

A) Market-anchored: per-game softmax on log(market consensus prob) + log(model prob) + position.
   Learns how much to trust the model vs the market from prior seasons only.
B) Stale-line: no model. Bet when a book's price beats the de-vigged cross-book consensus.
C) Anytime->first: price first-TD from the anytime-TD market (2024-25 only, where we have ATD odds),
   then add to (A) as a feature.

Writes results/first_td_alt_strategies.md
"""
import json, sys, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(__file__))
from backtest_first_td_roi import load_odds, match, norm, TEAM

MAX_PRICE = 26.0
preds = pd.read_csv("data/first_td_backtest_preds.csv")
m, _ = match(preds, load_odds())
m = m[m.pid.notna()].merge(preds[["game_id", "pid", "name", "team", "position", "season", "p", "y"]],
                           on=["game_id", "pid"])
m["imp"] = 1 / m.price
m["q_book"] = m.imp / m.groupby(["game_id", "book"]).imp.transform("sum")
# drop books with broken/partial boards (overround < 1.05 means missing players)
ovr = m.groupby(["game_id", "book"]).imp.transform("sum")
m = m[ovr >= 1.05]
P = m.groupby(["game_id", "pid"]).agg(q=("q_book", "median"), nb=("book", "nunique"),
                                      season=("season", "first"), position=("position", "first"),
                                      p=("p", "first"), y=("y", "first"), name=("name", "first")).reset_index()
# consensus renormalised to the market's total mass for listed players (~0.95)
P["q"] = P.q / P.groupby("game_id").q.transform("sum") * 0.95

# ---------- C: anytime-TD odds -> feature ----------
def am2dec(a): return 1 + (a / 100 if a > 0 else 100 / -a)
rows = []
for l in open("data/historical_td_odds_2024_2025.jsonl"):
    e = json.loads(l)
    for b in e["bookmakers"]:
        for mk in b["markets"]:
            for o in mk["outcomes"]:
                if o.get("name") == "Yes" and o.get("description"):
                    rows.append({"event_id": e["event_id"], "book": b["key"], "k_full": norm(o["description"]),
                                 "atd_imp": 1 / am2dec(o["price"])})
A = pd.DataFrame(rows).groupby(["event_id", "k_full"]).atd_imp.median().reset_index()
ev = m[["game_id", "event_id"]].drop_duplicates()
names = m[["game_id", "pid", "k_full"]].drop_duplicates(["game_id", "pid"])
A = A.merge(ev, on="event_id").merge(names, on=["game_id", "k_full"])[["game_id", "pid", "atd_imp"]]
P = P.merge(A, on=["game_id", "pid"], how="left")


def fit_softmax(d, cols):
    X = d[cols].values; gid = pd.factorize(d.game_id)[0]; n = gid.max() + 1; y = d.y.values
    has = np.bincount(gid, y, n) > 0  # only games where a listed player scored first
    keep = has[gid]; X, gid, y = X[keep], pd.factorize(gid[keep])[0], y[keep]; n = gid.max() + 1
    def f(w):
        u = X @ w; mx = np.full(n, -np.inf); np.maximum.at(mx, gid, u)
        e = np.exp(u - mx[gid]); s = np.bincount(gid, e, n); p = e / s[gid]
        return -(y * np.log(p + 1e-12)).sum() + 0.5 * 0.1 * (w ** 2).sum(), X.T @ (p - y) + 0.1 * w
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def predict_softmax(d, cols, w):
    u = d[cols].values @ w; e = np.exp(u - u.max())
    s = pd.Series(e, index=d.index).groupby(d.game_id).transform("sum")
    return e / s * d.groupby("game_id").q.transform("sum")  # keep market's total mass


def feats(d):
    d = d.copy()
    d["lq"] = np.log(d.q.clip(1e-4)); d["lp"] = np.log(d.p.clip(1e-4))
    for pos in ["RB", "WR", "TE"]: d[f"is_{pos}"] = (d.position == pos).astype(float)
    d["lp_te"] = d.lp * d.is_TE
    d["la"] = np.log(d.atd_imp.clip(1e-3)) if "atd_imp" in d else 0
    return d
P = feats(P)

variants = {"A_market+model": ["lq", "lp", "is_RB", "is_WR", "is_TE", "lp_te"],
            "market_only": ["lq", "is_RB", "is_WR", "is_TE"]}
weights = {}
for name, cols in variants.items():
    P[name] = np.nan
    for S in [2024, 2025, 2026]:
        tr = P[P.season < S]; w = fit_softmax(tr, cols); weights[(name, S)] = dict(zip(cols, w.round(2)))
        P.loc[P.season == S, name] = predict_softmax(P[P.season == S], cols, w)
# C: only 2025 can be tested out-of-sample (train on 2024 ATD games)
cC = ["lq", "lp", "la", "is_RB", "is_WR", "is_TE"]
PA = P[P.atd_imp.notna()]
P["C_with_anytime"] = np.nan
wC = fit_softmax(PA[PA.season == 2024], cC); weights[("C", 2025)] = dict(zip(cC, wC.round(2)))
ix = PA[PA.season == 2025].index
P.loc[ix, "C_with_anytime"] = predict_softmax(PA.loc[ix], cC, wC)


def ll(p, y): return -(y * np.log(p.clip(1e-4)) + (1 - y) * np.log((1 - p).clip(1e-4))).mean()
def grade(b):
    if len(b) == 0: return dict(bets=0, W=0, units=0.0, ROI=np.nan)
    u = b.y * (b.price - 1) - (1 - b.y)
    return dict(bets=len(b), W=int(b.y.sum()), units=round(u.sum(), 1), ROI=round(100 * u.mean(), 1))
def ci(b, n=3000):
    if len(b) < 20: return ""
    u = (b.y * (b.price - 1) - (1 - b.y)).values; s = np.random.default_rng(0).choice(u, (n, len(u))).mean(1)
    return f"[{100*np.percentile(s,2.5):+.0f}%, {100*np.percentile(s,97.5):+.0f}%]"

out = ["# First-TD alternative strategies (walk-forward)\n", "## Accuracy (log-loss, lower = better)\n",
       "| season | market | old model | A market+model | C +anytime |", "|---|---|---|---|---|"]
for S, d in P[P.season >= 2024].groupby("season"):
    c = d.C_with_anytime.dropna()
    out.append(f"| {S} | {ll(d.q, d.y):.4f} | {ll(d.p, d.y):.4f} | {ll(d['A_market+model'], d.y):.4f} | "
               f"{ll(c, d.y[c.index]) if len(c) else float('nan'):.4f} |")

# bets: per-book prices joined with each strategy's probability
B = m.merge(P[["game_id", "pid", "q", "A_market+model", "C_with_anytime"]], on=["game_id", "pid"])
B = B[B.price <= MAX_PRICE]
rec = []
for strat in ["A_market+model", "C_with_anytime"]:
    for books, lab in [(["draftkings"], "DraftKings"), (["fanduel"], "FanDuel"), (None, "best of 9")]:
        d = B[B.book.isin(books)] if books else B.loc[B.groupby(["game_id", "pid"]).price.idxmax()]
        d = d.dropna(subset=[strat])
        for thr in [0.05, 0.10, 0.20]:
            s = d[d[strat] * d.price - 1 >= thr]
            for S, x in list(s.groupby("season")) + [("ALL", s)]:
                rec.append({"strategy": strat, "book": lab, "minEV": f"{thr:.0%}", "season": S, **grade(x),
                            "95% CI": ci(x) if S == "ALL" else ""})
# B: stale lines vs consensus, no model
for thr in [0.10, 0.20, 0.35]:
    s = B[(B.q * B.price - 1 >= thr) & (B.season >= 2023)]
    s = s.loc[s.groupby(["game_id", "pid"]).price.idxmax()]
    for S, x in list(s.groupby("season")) + [("ALL", s)]:
        rec.append({"strategy": "B_stale_line", "book": "any", "minEV": f"{thr:.0%}", "season": S, **grade(x),
                    "95% CI": ci(x) if S == "ALL" else ""})
    for bk, x in s.groupby("book"):
        if len(x) >= 30:
            rec.append({"strategy": "B_stale_line", "book": bk, "minEV": f"{thr:.0%}", "season": "ALL", **grade(x),
                        "95% CI": ci(x)})
R = pd.DataFrame(rec)
out += ["\n## Units record\n", R.to_markdown(index=False), "\n## Learned weights\n"]
out += [f"- {k}: {v}" for k, v in weights.items()]
os.makedirs("results", exist_ok=True)
open("results/first_td_alt_strategies.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
