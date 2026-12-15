"""Does betting first-TD props EARLIER (morning of game day) beat betting 1 hour before kickoff?

Joins morning odds (history_morning.jsonl) with the 1-hour-before odds (history.jsonl) per book+player.
- Line movement / CLV: did morning prices beat the later price?
- Same strategies graded at morning prices: favorites by odds bucket, top favorite per game,
  market-anchored model (weights learned on prior seasons, from 1-hour lines).
Players listed in the morning but inactive at kickoff are treated as VOID (refunded) - they never
match the active-player candidate list.

Writes results/first_td_timing.md
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import backtest_first_td_roi as R

preds = pd.read_csv("data/first_td_backtest_preds.csv")


def load(path):
    R.ODDS = path
    o = R.load_odds()
    m, _ = R.match(preds, o)
    m = m[m.pid.notna()].merge(preds[["game_id", "pid", "season", "position", "p", "y"]], on=["game_id", "pid"])
    m["imp"] = 1 / m.price
    m = m[m.groupby(["game_id", "book"]).imp.transform("sum") >= 1.05]
    return m[["game_id", "pid", "book", "season", "position", "p", "y", "price", "imp"]]


early = load("data/first_td_odds/history_morning.jsonl")
late = load("data/first_td_odds/history.jsonl")
late = late[late.game_id.isin(early.game_id)]
both = early.merge(late[["game_id", "pid", "book", "price"]], on=["game_id", "pid", "book"], suffixes=("", "_late"))
both["clv"] = both.price / both.price_late - 1  # >0 = morning price was longer (better)


def g(b):
    if len(b) == 0:
        return "0 bets"
    u = b.y * (b.price - 1) - (1 - b.y)
    s = np.random.default_rng(0).choice(u.values, (3000, len(u))).mean(1) if len(u) > 20 else np.array([np.nan])
    return (f"{len(b)} bets, {int(b.y.sum())}-{len(b)-int(b.y.sum())}, {u.sum():+.1f}u, ROI {100*u.mean():+.1f}% "
            f"(95% CI {100*np.nanpercentile(s,2.5):+.0f}% to {100*np.nanpercentile(s,97.5):+.0f}%)")


out = ["# First-TD timing test: morning-of vs 1 hour before kickoff\n",
       f"Games with morning odds: {early.game_id.nunique()} | matched book-player prices in both snapshots: {len(both)}\n",
       "## Line movement (morning price vs 1-hour price, same book & player)\n",
       "| odds range (morning) | n | avg price change | % of time morning was better |", "|---|---|---|---|"]
bins = [1, 7, 11, 16, 26, 1000]; lab = ["< +600", "+600-1000", "+1000-1500", "+1500-2500", "+2500+"]
both["bucket"] = pd.cut(both.price, bins, labels=lab)
for b, x in both.groupby("bucket", observed=True):
    out.append(f"| {b} | {len(x)} | {100*x.clv.mean():+.1f}% | {100*(x.clv>0).mean():.0f}% (worse {100*(x.clv<0).mean():.0f}%) |")

out.append("\n## Same bets, morning price vs 1-hour price\n")
for lab_b, books in [("DraftKings", ["draftkings"]), ("FanDuel", ["fanduel"]), ("best of all books", None)]:
    for when, d0 in [("morning", early), ("1hr before", late)]:
        d = d0[d0.book.isin(books)] if books else d0.loc[d0.groupby(["game_id", "pid"]).price.idxmax()]
        d = d.assign(rank=d.groupby("game_id").price.rank(method="first"))
        out.append(f"**{lab_b}, {when}**\n")
        out.append(f"- Top favorite each game: {g(d[d['rank'] == 1])}")
        out.append(f"- Top 2 favorites each game: {g(d[d['rank'] <= 2])}")
        out.append(f"- Every player under +1000: {g(d[d.price < 11])}")
        out.append(f"- Every player +1000 to +2500: {g(d[(d.price >= 11) & (d.price <= 26)])}\n")

# market-anchored model at morning prices (weights from 1-hour lines on prior seasons)
from first_td_alt_strategies import fit_softmax, predict_softmax, feats, P as P_late  # noqa: E402
cols = ["lq", "lp", "is_RB", "is_WR", "is_TE", "lp_te"]
cons = early.assign(qb=early.imp / early.groupby(["game_id", "book"]).imp.transform("sum")) \
    .groupby(["game_id", "pid"]).agg(q=("qb", "median"), season=("season", "first"), position=("position", "first"),
                                     p=("p", "first"), y=("y", "first")).reset_index()
cons["q"] = cons.q / cons.groupby("game_id").q.transform("sum") * 0.95
cons = feats(cons)
cons["pA"] = np.nan
for S in sorted(cons.season.unique()):
    tr = P_late[P_late.season < S]
    if tr.game_id.nunique() < 100:
        continue
    w = fit_softmax(tr, cols)
    cons.loc[cons.season == S, "pA"] = predict_softmax(cons[cons.season == S], cols, w)
E = early.merge(cons[["game_id", "pid", "pA"]], on=["game_id", "pid"]).dropna(subset=["pA"])
E = E[E.price <= 26]
out.append("## Market-anchored model at morning prices\n")
for lab_b, books in [("DraftKings", ["draftkings"]), ("FanDuel", ["fanduel"]), ("best of all books", None)]:
    d = E[E.book.isin(books)] if books else E.loc[E.groupby(["game_id", "pid"]).price.idxmax()]
    for thr in [0.05, 0.10, 0.20]:
        s = d[d.pA * d.price - 1 >= thr]
        seas = ", ".join(f"{S}: {100*(x.y*(x.price-1)-(1-x.y)).mean():+.0f}%" for S, x in s.groupby("season"))
        out.append(f"- {lab_b}, EV >= {thr:.0%}: {g(s)} | by season {seas}")

os.makedirs("results", exist_ok=True)
open("results/first_td_timing.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
