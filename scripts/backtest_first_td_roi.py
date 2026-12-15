"""First-TD scorer ROI / units backtest.

Joins out-of-sample model probabilities (data/first_td_backtest_preds.csv, each
season predicted by a model trained only on earlier seasons) with real
pre-kickoff odds (data/first_td_odds/history.jsonl) and grades 1-unit flat bets.

Settlement: a bet wins only if that player scored the game's first TD.
Defensive/special-teams first TD or no TD = every player bet loses.

Writes results/first_td_roi.md and results/first_td_bets.csv
"""
import json, os, re, sys
import numpy as np
import pandas as pd

PREDS = "data/first_td_backtest_preds.csv"
ODDS = "data/first_td_odds/history.jsonl"
OUTDIR = "results"
MAX_PRICE = 26.0  # +2500; beyond this, edges are mostly model noise on tiny probabilities

TEAM = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
        "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
        "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
        "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
        "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
        "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
        "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
        "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS"}
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def norm(n):
    n = str(n).lower().replace(".", "").replace("'", "").replace("-", " ")
    n = SUFFIX.sub("", n)
    return re.sub(r"\s+", " ", n).strip()


def load_odds():
    rows = []
    with open(ODDS) as f:
        for line in f:
            e = json.loads(line)
            home, away = TEAM.get(e["home_team"]), TEAM.get(e["away_team"])
            date = e["commence_time"][:10]
            for b in e.get("bookmakers", []):
                for m in b.get("markets", []):
                    if m.get("key") != "player_1st_td":
                        continue
                    for o in m.get("outcomes", []):
                        if o.get("name") == "No":
                            continue
                        player = o.get("description") or o.get("name")
                        if player in ("Yes", None) or "no touchdown" in str(player).lower():
                            continue
                        rows.append({"event_id": e["event_id"], "commence": e["commence_time"], "date": date,
                                     "home": home, "away": away, "book": b["key"],
                                     "player": player, "price": float(o["price"])})
    return pd.DataFrame(rows)


def match(preds, odds):
    # game join: same home/away and kickoff within 1 day of nflverse game_date (UTC vs local)
    g = preds[["game_id", "game_date", "home", "away"]].drop_duplicates()
    ev = odds[["event_id", "date", "home", "away"]].drop_duplicates()
    j = ev.merge(g, on=["home", "away"])
    j = j[(pd.to_datetime(j.date) - pd.to_datetime(j.game_date)).dt.days.abs() <= 1]
    odds = odds.merge(j[["event_id", "game_id"]], on="event_id")
    # player join inside each game: full normalized name, then first-initial + last name
    preds = preds.copy()
    preds["k_full"] = preds.name.map(norm)
    preds["k_short"] = preds.k_full.str.split().map(lambda t: f"{t[0][0]} {t[-1]}" if len(t) > 1 else t[0])
    odds["k_full"] = odds.player.map(norm)
    odds["k_short"] = odds.k_full.str.split().map(lambda t: f"{t[0][0]} {t[-1]}" if len(t) > 1 else t[0])
    a = odds.merge(preds[["game_id", "k_full", "pid"]], on=["game_id", "k_full"], how="left")
    miss = a.pid.isna()
    short = preds.groupby(["game_id", "k_short"]).filter(lambda d: len(d) == 1)[["game_id", "k_short", "pid"]]
    b = a[miss].drop(columns="pid").merge(short, on=["game_id", "k_short"], how="left")
    a = pd.concat([a[~miss], b], ignore_index=True)
    return a, j


def grade(bets):
    n = len(bets)
    if n == 0:
        return {"bets": 0, "W": 0, "L": 0, "units": 0.0, "ROI%": np.nan, "avg_odds": np.nan}
    w = int(bets.y.sum())
    units = float((bets.y * (bets.price - 1) - (1 - bets.y)).sum())
    return {"bets": n, "W": w, "L": n - w, "units": round(units, 2), "ROI%": round(100 * units / n, 1),
            "avg_odds": round(bets.price.mean(), 2)}


def main():
    preds = pd.read_csv(PREDS)
    odds = load_odds()
    if odds.empty:
        sys.exit("no odds rows found - run fetch_first_td_odds.py first")
    m, games = match(preds, odds)
    match_rate = m.pid.notna().mean()
    m = m[m.pid.notna()].merge(preds[["game_id", "pid", "name", "team", "position", "season", "week", "p", "y"]],
                               on=["game_id", "pid"])

    # market: per book, de-vig across all listed players in that game
    m["imp"] = 1 / m.price
    m["book_overround"] = m.groupby(["game_id", "book"]).imp.transform("sum")
    m["p_mkt_book"] = m.imp / m.book_overround
    cons = m.groupby(["game_id", "pid"]).agg(p_mkt=("p_mkt_book", "median"), best=("price", "max"),
                                            nbooks=("book", "nunique")).reset_index()
    best = cons.merge(preds[["game_id", "pid", "name", "team", "position", "season", "week", "p", "y"]],
                      on=["game_id", "pid"])
    best = best.rename(columns={"best": "price"})

    # walk-forward blend of model with market (log-linear), weight fit on PRIOR seasons only
    def blend(d, wgt):
        lp = wgt * np.log(d.p.clip(1e-4)) + (1 - wgt) * np.log(d.p_mkt.clip(1e-4))
        e = np.exp(lp)
        return e / e.groupby(d.game_id).transform("sum") * d.groupby("game_id").p_mkt.transform("sum")

    def fit_w(d):
        ws = np.linspace(0, 1, 21)
        ll = [-(d.y * np.log(blend(d, w)) + (1 - d.y) * np.log(1 - blend(d, w))).mean() for w in ws]
        return ws[int(np.argmin(ll))]
    best["p_blend"] = np.nan
    wlog = {}
    for S in sorted(best.season.unique()):
        prior = best[best.season < S]
        if prior.game_id.nunique() < 100:
            continue
        w = fit_w(prior)
        wlog[S] = w
        idx = best.season == S
        best.loc[idx, "p_blend"] = blend(best[idx], w)

    lines = ["# First-TD Scorer Backtest: ROI & Units\n",
             f"Games with odds: {best.game_id.nunique()} | player-lines matched: {match_rate:.1%} | "
             f"avg book overround: {m.groupby(['game_id','book']).imp.sum().mean():.2f}\n",
             f"1u flat bets at best available price across US books, odds snapshot 60 min before kickoff. EV bets capped at decimal {MAX_PRICE:.0f} (+{(MAX_PRICE-1)*100:.0f}).\n"]

    # accuracy vs market on the same player set
    def ll(p, y): return -(y * np.log(p.clip(1e-4)) + (1 - y) * np.log((1 - p).clip(1e-4))).mean()
    lines.append("## Model vs market (log-loss, lower is better)\n")
    lines.append("| season | model | market (de-vigged) | blend | blend weight on model |\n|---|---|---|---|---|")
    for S, d in best.groupby("season"):
        b = d.p_blend.dropna()
        lines.append(f"| {S} | {ll(d.p, d.y):.4f} | {ll(d.p_mkt, d.y):.4f} | "
                     f"{ll(d.p_blend[b.index], d.y[b.index]) if len(b) else float('nan'):.4f} | {wlog.get(S, '-') if S not in wlog else round(wlog[S], 2)} |")

    rows = []
    for probcol, label in [("p", "model"), ("p_blend", "blend")]:
        d = best.dropna(subset=[probcol])
        d = d.assign(ev=d[probcol] * d.price - 1)
        for thr in [0.0, 0.10, 0.25, 0.50]:
            sel = d[(d.ev >= thr) & (d.price <= MAX_PRICE)]
            for S, ds in list(sel.groupby("season")) + [("ALL", sel)]:
                rows.append({"probs": label, "min EV": f"{thr:.0%}", "season": S, **grade(ds)})
        top = d.sort_values(probcol, ascending=False).groupby("game_id").head(1)
        for S, ds in list(top.groupby("season")) + [("ALL", top)]:
            rows.append({"probs": label, "min EV": "top pick/game", "season": S, **grade(ds)})
    R = pd.DataFrame(rows)
    lines.append("\n## Units record\n")
    lines.append(R.to_markdown(index=False))

    os.makedirs(OUTDIR, exist_ok=True)
    with open(f"{OUTDIR}/first_td_roi.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    best.assign(ev_model=best.p * best.price - 1, ev_blend=best.p_blend * best.price - 1) \
        .to_csv(f"{OUTDIR}/first_td_bets.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
