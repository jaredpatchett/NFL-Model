"""
backtest_td_clean.py -- LEAK-FREE anytime-TD backtest. Replaces
backtest_td_profitability.py, which had a look-ahead leak (see that file's
header): it only contained player-weeks where the player recorded a carry or
target IN THAT GAME, so every player it graded was already known to be
involved. In 2026 data, rows with such a feature row hit 23%; rows without
hit 0.6%.

This script instead:
  * Universe = every player the books priced, not every player who touched
    the ball:
      - 2024-25: data/historical_td_odds_2024_2025.jsonl (Tuesday snapshot,
        ~3 books). Graded at the BEST price and at the MEDIAN price across
        books (best price flatters ROI).
      - 2026+:   data/player_td_log.jsonl, last snapshot before each team's
        kickoff, at the logged live price (odds_api takes the best book).
  * Outcome from nflverse weekly stats (rushing + receiving TD). A priced
    player with no stat line who still played snaps = LOSS (suited up,
    never touched the ball). No snaps at all = void (inactive).
  * Features use PRIOR games only (role_spot.attach_role_ranks_asof), and
    game total / spread from nflverse schedule lines.

Reports: every-Yes baseline, RBs, the live model's positive-edge picks
(2026+ only -- the model has no clean historical probabilities), and the
"#2 option" spot from role_spot.py plus its mirror (#1 option, same games).

Usage:
    python backtest_td_clean.py
"""
from __future__ import annotations
import io
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import role_spot

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES_URL = f"{NFLVERSE}/schedules/games.csv"
HIST_TD_PATH = "../data/historical_td_odds_2024_2025.jsonl"
LIVE_LOG_PATH = "../data/player_td_log.jsonl"
POSITIONS = ("QB", "RB", "WR", "TE")


def _csv(url: str) -> pd.DataFrame | None:
    r = requests.get(url, timeout=120)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), low_memory=False)


def norm_name(s) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    return re.sub(r"[^a-z]", "", s)


def pay(p):
    p = np.asarray(p, dtype=float)
    return np.where(p > 0, p / 100, 100 / np.abs(p))


def implied(p):
    p = np.asarray(p, dtype=float)
    return np.where(p > 0, 100 / (p + 100), -p / (-p + 100))


def price_from_pay(x: float) -> float:
    return x * 100 if x >= 1 else -100 / x


def load_history(seasons):
    stats, snaps = [], []
    for s in seasons:
        st = _csv(f"{NFLVERSE}/stats_player/stats_player_week_{s}.csv")
        if st is not None:
            stats.append(st[st["season_type"] == "REG"])
        sn = _csv(f"{NFLVERSE}/snap_counts/snap_counts_{s}.csv")
        if sn is not None:
            snaps.append(sn[sn["game_type"] == "REG"])
    stats = pd.concat(stats, ignore_index=True)
    snaps = pd.concat(snaps, ignore_index=True) if snaps else pd.DataFrame()
    stats["td"] = stats["rushing_tds"].fillna(0) + stats["receiving_tds"].fillna(0)
    stats["nm"] = stats["player_display_name"].map(norm_name)
    return stats, snaps


def historical_universe(games: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    if not os.path.exists(HIST_TD_PATH):
        print(f"{HIST_TD_PATH} not found -- skipping 2024-25.")
        return pd.DataFrame()
    g = games.copy()
    g["kick"] = pd.to_datetime(g["gameday"])
    out = []
    for line in open(HIST_TD_PATH):
        e = json.loads(line)
        snap = pd.Timestamp(e["snapshot_iso"]).tz_localize(None)
        # Map to the real game by matchup + date (the file's own week tags
        # come from the fetch loop; don't trust them blindly).
        cand = g[(g["home_team"] == e["home_team"]) & (g["away_team"] == e["away_team"])
                 & (g["kick"] >= snap.normalize())].sort_values("kick")
        if cand.empty or (cand.iloc[0]["kick"] - snap).days > 8:
            continue
        gm = cand.iloc[0]
        prices = {}
        for bk in e.get("bookmakers", []):
            for m in bk.get("markets", []):
                if m["key"] != "player_anytime_td":
                    continue
                for o in m.get("outcomes", []):
                    if o.get("name") == "Yes" and o.get("description"):
                        prices.setdefault(o["description"], []).append(o["price"])
        for name, ps in prices.items():
            med = float(np.median(pay(ps)))
            out.append({"season": int(gm["season"]), "week": int(gm["week"]),
                        "home": gm["home_team"], "away": gm["away_team"], "nm": norm_name(name),
                        "price": max(ps), "med_price": price_from_pay(med)})
    h = pd.DataFrame(out).drop_duplicates(["season", "week", "nm"])
    ids = stats[["season", "nm", "player_id", "team", "position"]].drop_duplicates(["season", "nm", "team"])
    h = h.merge(ids, on=["season", "nm"], how="inner")
    h = h[(h["team"] == h["home"]) | (h["team"] == h["away"])]
    h = h.drop_duplicates(["season", "week", "nm"])
    h["opp"] = np.where(h["team"] == h["home"], h["away"], h["home"])
    h["model_prob"] = np.nan
    return h


def live_universe(games: pd.DataFrame) -> pd.DataFrame:
    if not os.path.exists(LIVE_LOG_PATH):
        return pd.DataFrame()
    L = pd.read_json(LIVE_LOG_PATH, lines=True)
    price_col = L["anytime_td_price"] if "anytime_td_price" in L else pd.Series(np.nan, index=L.index)
    if "live_anytime_td_price" in L:
        price_col = price_col.fillna(L["live_anytime_td_price"])
    L["price"] = price_col
    L = L[L["price"].notna()].copy()
    L["ts"] = pd.to_datetime(L["logged_at"], format="ISO8601", utc=True)
    g = games.copy()
    k = pd.to_datetime(g["gameday"] + " " + g["gametime"])
    # gametime is US Eastern; approximate DST (EDT through the first Sunday of Nov)
    edt = (k.dt.month < 11) | ((k.dt.month == 11) & (k.dt.day < 3))
    g["kick"] = (k + pd.to_timedelta(np.where(edt, 4, 5), unit="h")).dt.tz_localize("UTC")
    kick = {}
    for _, r in g.iterrows():
        kick[(r["season"], r["week"], r["home_team"])] = r["kick"]
        kick[(r["season"], r["week"], r["away_team"])] = r["kick"]
    L["kick"] = [kick.get((s, w, t)) for s, w, t in zip(L["season"], L["week"], L["team"])]
    L = L[L["kick"].notna()]
    L = L[L["ts"] < L["kick"]]
    L = L.sort_values("ts").groupby(["season", "week", "player_id"]).tail(1)
    L = L.rename(columns={"opponent": "opp", "anytime_td_prob": "model_prob"})
    L["med_price"] = np.nan
    return L[["season", "week", "player_id", "position", "team", "opp", "price", "med_price", "model_prob"]]


def grade(U: pd.DataFrame, stats: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    U = U.merge(stats[["player_id", "season", "week", "td", "nm"]].rename(columns={"nm": "stat_nm"}),
                on=["player_id", "season", "week"], how="left")
    # names for the snap-count check (snaps are keyed by name, not gsis id)
    names = stats[["player_id", "nm"]].drop_duplicates("player_id")
    U = U.drop(columns=[c for c in ("nm",) if c in U.columns]).merge(names, on="player_id", how="left")
    if len(snaps):
        sn = snaps.copy()
        sn["nm"] = sn["player"].map(norm_name)
        sn = sn[(sn["offense_snaps"].fillna(0) + sn["st_snaps"].fillna(0)) > 0]
        played = set(zip(sn["season"], sn["week"], sn["nm"]))
    else:
        played = set()
    on_field = np.array([(s, w, n) in played for s, w, n in zip(U["season"], U["week"], U["nm"])])
    U["y"] = np.where(U["td"].notna(), (U["td"] > 0).astype(float), np.where(on_field, 0.0, np.nan))
    return U[U["y"].notna()].copy()


def report(U: pd.DataFrame) -> None:
    U["pay"] = pay(U["price"])
    U["units"] = np.where(U["y"] == 1, U["pay"], -1.0)
    U["units_med"] = np.where(U["y"] == 1, pay(U["med_price"].fillna(U["price"])), -1.0)
    U["edge"] = U["model_prob"] - implied(U["price"])
    seasons = sorted(U["season"].unique())

    def line(mask, label):
        d = U[mask]
        if not len(d):
            print(f"  {label:44s} no bets")
            return
        parts = []
        for s in seasons:
            x = d[d["season"] == s]
            if len(x):
                w = int(x["y"].sum())
                parts.append(f"{s}: {w}-{len(x)-w} {x['units'].mean():+.1%}")
        w = int(d["y"].sum())
        hist = d[d["season"] <= 2025]
        med = f" | 2024-25 at median price {hist['units_med'].mean():+.1%}" if len(hist) else ""
        print(f"  {label:44s} {w}-{len(d)-w}  units {d['units'].sum():+7.1f}  ROI {d['units'].mean():+6.1%}  "
              f"[{' | '.join(parts)}]{med}")

    spot = np.array([role_spot.is_role_spot(r, t, s) for r, t, s in
                     zip(U["role_rank"], U["game_total"], U["team_spread"])])
    same_games = ((U["game_total"] <= role_spot.MAX_GAME_TOTAL) | (U["team_spread"] <= -role_spot.MIN_DOG_POINTS)).fillna(False).values
    print(f"\nGraded player-games: {len(U)}  (best price unless noted, 1u flat)")
    line(np.ones(len(U), bool), "Every priced Yes (baseline)")
    line((U["position"] == "RB").values, "RBs")
    line((U["edge"] > 0).values, "Live model, positive edge (2026+ only)")
    line(spot, "#2 OPTION SPOT (role_spot.py)")
    line(((U["role_rank"] == 1).values & same_games), "  mirror: #1 option in the same games")

    live = U[(U["season"] >= 2026) & spot]
    if len(live):
        print("\n#2 option spot, week by week (live seasons):")
        wk = live.groupby(["season", "week"]).agg(bets=("y", "size"), wins=("y", "sum"), units=("units", "sum"))
        wk["running"] = wk.groupby(level=0)["units"].cumsum()
        for (s, w), r in wk.iterrows():
            print(f"  {s} wk{w:>2}: {int(r.wins)}-{int(r.bets - r.wins)}  {r.units:+6.1f}u  running {r.running:+6.1f}u")


def main():
    games = _csv(GAMES_URL)
    games = games[(games["game_type"] == "REG") & (games["season"] >= 2024)]
    max_season = int(games.loc[games["home_score"].notna(), "season"].max())
    stats, snaps = load_history(list(range(2023, max_season + 1)))

    hist = historical_universe(games, stats)
    live = live_universe(games)
    U = pd.concat([hist, live], ignore_index=True)
    U = U[U["position"].isin(POSITIONS)]
    U = grade(U, stats, snaps)

    U = role_spot.attach_role_ranks_asof(U, role_spot.build_role_table(stats))
    ctx = role_spot.team_game_context(games)
    U = U.merge(ctx, on=["season", "week", "team"], how="left")
    report(U)


if __name__ == "__main__":
    main()
