"""
track_td_results.py -- automatic results tracker for the TD Props board.

Grades every TD play the dashboard showed this season against real box
scores, and writes data/td_tracker.json + .js for the Tracker tab:
  * #2 SPOT (role_spot.py)        -- the main thing being tracked
  * OFFICIAL / DEGEN (edge-based)  -- for comparison, same logic as the board

Grading rules (same as backtest_td_clean.py):
  * The play = the LAST logged snapshot before that team's kickoff, at the
    price logged then (odds_api takes the best book). 1 unit flat.
  * Win = rushing or receiving TD. A player with no stat line who still
    played snaps = loss (suited up, never touched the ball). No snaps at
    all = void (inactive) and not counted.
  * Only weeks whose games have final scores are graded.

#2 SPOT flags: weeks logged after the rule went live use the flag exactly as
shown on the board (role_spot field in player_td_log.jsonl). Earlier weeks
are BACKFILLED with the same rule computed from prior-game stats and the
schedule lines -- marked "backfilled" in the output so the two are never
confused.

Usage:
    python track_td_results.py
"""
from __future__ import annotations
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import role_spot
from backtest_td_clean import norm_name, pay
from nfl_data import load_schedules
from fetch_player_stats import fetch_player_stats, fetch_csv, SNAP_COUNTS_URL

LOG_PATH = "../data/player_td_log.jsonl"
CURRENT_PATH = "../data/player_td.json"
OUT_JSON = "../data/td_tracker.json"
OUT_JS = "../data/td_tracker.js"
OFFICIAL_EDGE = 0.06  # same thresholds as the board (index.html)

# Edge-split FORWARD TEST (added Dec 16, 2026). In weeks 1-14 of 2026, #2 SPOT
# plays with raw edge in [-5%, 0%) or [+3%, +6%) made +75u while the rest lost
# ~16u. That pattern was found by slicing the same data it's measured on, so
# only weeks >= EDGE_SPLIT_START_WEEK count as a real test.
EDGE_FOCUS_RANGES = [(-0.05, 0.0), (0.03, 0.06)]
EDGE_SPLIT_SEASON = 2026
EDGE_SPLIT_START_WEEK = 15


# Spot breakdowns (added Dec 19, 2026): the season's #2 SPOT record split
# by each dimension, so the dashboard can show which kinds of #2 SPOT plays
# have made the most money and attach the matching records to this week's
# open plays. Buckets are descriptive only -- they slice the same sample,
# so a hot bucket is a lead, not a proven sub-edge.
PRICE_BANDS = [(None, 200, "Under +200"), (200, 300, "+200 to +299"), (300, 400, "+300 to +399"),
               (400, 600, "+400 to +599"), (600, None, "+600 or longer")]
EDGE_BANDS = [(None, -0.05, "Edge below -5%"), (-0.05, 0.0, "Edge -5% to 0%"), (0.0, 0.03, "Edge 0% to +3%"),
              (0.03, 0.06, "Edge +3% to +6%"), (0.06, None, "Edge +6% or more")]


def _band(x, bands):
    if x is None or pd.isna(x):
        return None
    for lo, hi, label in bands:
        if (lo is None or x >= lo) and (hi is None or x < hi):
            return label
    return None


def spot_dims(position, price, role_rank, game_total, team_spread, edge) -> dict:
    """Which bucket a #2 SPOT play falls in, for each breakdown dimension."""
    low = pd.notna(game_total) and float(game_total) <= role_spot.MAX_GAME_TOTAL
    dog = pd.notna(team_spread) and float(team_spread) <= -role_spot.MIN_DOG_POINTS
    ctx = "Low total + big dog" if (low and dog) else "Low total" if low else "Big underdog" if dog else None
    return {
        "position": position if position in ("RB", "WR", "TE", "QB") else None,
        "price": _band(price, PRICE_BANDS),
        "rank": None if role_rank is None or pd.isna(role_rank) else f"#{int(role_rank)} option",
        "context": ctx,
        "edge": _band(edge, EDGE_BANDS),
    }


DIM_LABELS = {"position": "Position", "price": "Price", "rank": "Role", "context": "Game", "edge": "Model edge"}
DIM_ORDER = {
    "position": ["RB", "WR", "TE", "QB"],
    "price": [b[2] for b in PRICE_BANDS],
    "rank": ["#2 option", "#3 option"],
    "context": ["Low total", "Big underdog", "Low total + big dog"],
    "edge": [b[2] for b in EDGE_BANDS],
}


def in_edge_focus(edge) -> bool:
    if edge is None or pd.isna(edge):
        return False
    return any(lo <= float(edge) < hi for lo, hi in EDGE_FOCUS_RANGES)


def _kickoffs(sched: pd.DataFrame) -> dict:
    k = pd.to_datetime(sched["gameday"] + " " + sched["gametime"].fillna("13:00"))
    edt = (k.dt.month < 11) | ((k.dt.month == 11) & (k.dt.day < 3))   # ET -> UTC, approx DST
    utc = (k + pd.to_timedelta(np.where(edt, 4, 5), unit="h")).dt.tz_localize("UTC")
    out = {}
    for (_, g), t in zip(sched.iterrows(), utc):
        final = pd.notna(g.get("home_score"))
        for team in (g["home_team"], g["away_team"]):
            out[(int(g["season"]), int(g["week"]), team)] = (t, final)
    return out


def _record(d: pd.DataFrame) -> dict:
    n = len(d)
    w = int(d["y"].sum()) if n else 0
    units = float(d["units"].sum()) if n else 0.0
    return {"bets": n, "wins": w, "losses": n - w, "units": round(units, 2),
            "roi": round(units / n, 4) if n else None}


def main():
    if not os.path.exists(LOG_PATH):
        print("No TD log yet -- nothing to track.")
        return
    L = pd.read_json(LOG_PATH, lines=True)
    season = int(L["season"].max())
    if os.path.exists(CURRENT_PATH):
        season = int(json.load(open(CURRENT_PATH)).get("season", season))
    L = L[L["season"] == season].copy()

    price = L["anytime_td_price"] if "anytime_td_price" in L else pd.Series(np.nan, index=L.index)
    if "live_anytime_td_price" in L:
        price = price.fillna(L["live_anytime_td_price"])
    L["price"] = price
    L = L[L["price"].notna()]
    L["ts"] = pd.to_datetime(L["logged_at"], format="ISO8601", utc=True)

    sched = load_schedules([season - 1, season])
    sched = sched[sched["game_type"] == "REG"] if "game_type" in sched else sched
    kick = _kickoffs(sched)
    info = [kick.get((season, int(w), t), (None, False)) for w, t in zip(L["week"], L["team"])]
    L["kick"] = [i[0] for i in info]
    L["final"] = [i[1] for i in info]
    L = L[L["kick"].notna()]
    L = L[L["ts"] < L["kick"]]
    L = L.sort_values("ts").groupby(["week", "player_id"]).tail(1)
    G = L[L["final"]].copy()
    print(f"{season}: {len(G)} priced player-games in completed weeks.")

    # ---- outcomes ----
    frames = []
    for s in (season - 1, season):
        try:
            frames.append(fetch_player_stats(s))
        except Exception as e:
            print(f"  no weekly stats for {s}: {e}")
    stats = pd.concat(frames, ignore_index=True)
    stats["td"] = stats["rushing_tds"].fillna(0) + stats["receiving_tds"].fillna(0)
    cur = stats[stats["season"] == season][["player_id", "week", "td"]]
    G = G.merge(cur, on=["player_id", "week"], how="left")
    names = stats[["player_id", "player_display_name"]].drop_duplicates("player_id")
    G = G.merge(names, on="player_id", how="left")
    G["nm"] = G["player_display_name"].map(norm_name)
    try:
        sn = fetch_csv(SNAP_COUNTS_URL, season)
        sn = sn[(sn["offense_snaps"].fillna(0) + sn.get("st_snaps", 0).fillna(0)) > 0]
        played = set(zip(sn["week"], sn["player"].map(norm_name)))
    except Exception as e:
        print(f"  no snap counts ({e}) -- no-touch players will be void instead of losses.")
        played = set()
    on_field = [(w, n) in played for w, n in zip(G["week"], G["nm"])]
    G["y"] = np.where(G["td"].notna(), (G["td"] > 0).astype(float), np.where(on_field, 0.0, np.nan))
    G = G[G["y"].notna()].copy()
    G["units"] = np.where(G["y"] == 1, pay(G["price"]), -1.0)

    # ---- #2 SPOT: logged flag where present, otherwise backfilled ----
    G = G.drop(columns=[c for c in ("role_rank", "game_total", "team_spread", "l4_touches") if c in G.columns])
    G = role_spot.attach_role_ranks_asof(G.assign(season=season), role_spot.build_role_table(stats))
    G = G.merge(role_spot.team_game_context(sched), on=["season", "week", "team"], how="left")
    retro = np.array([role_spot.is_role_spot(r, t, s) for r, t, s in
                      zip(G["role_rank"], G["game_total"], G["team_spread"])])
    logged = G["role_spot"] if "role_spot" in G else pd.Series(np.nan, index=G.index)
    G["backfilled"] = logged.isna().values
    G["spot"] = np.where(G["backfilled"], retro, logged.fillna(False).astype(bool))

    # ---- board statuses, same logic as index.html ----
    tier = G.get("blueprint_tier", pd.Series("", index=G.index)).fillna("")
    edge = G["edge"].astype(float)
    eligible = ~tier.isin(["D", "T"])
    G["official"] = eligible & (edge >= OFFICIAL_EDGE)
    G["degen"] = eligible & (edge >= 0) & (edge < OFFICIAL_EDGE)

    S = G[G["spot"]].sort_values(["week", "price"])
    S["focus"] = [in_edge_focus(e) for e in S["edge"]]
    split_start = EDGE_SPLIT_START_WEEK if season == EDGE_SPLIT_SEASON else 1
    live = S["week"] >= split_start
    edge_split = {
        "start_week": split_start,
        "ranges": "raw edge -5% to 0% or +3% to +6%",
        "groups": [
            {"key": "focus", "label": "Edge -5–0% or +3–6%",
             "found": _record(S[S["focus"] & ~live]), "test": _record(S[S["focus"] & live])},
            {"key": "other", "label": "All other edges",
             "found": _record(S[~S["focus"] & ~live]), "test": _record(S[~S["focus"] & live])},
        ],
    }
    dims = [spot_dims(r["position"], r["price"], r.get("role_rank"), r.get("game_total"),
                      r.get("team_spread"), r.get("edge")) for _, r in S.iterrows()]
    for k in DIM_LABELS:
        S[f"dim_{k}"] = [d[k] for d in dims]
    breakdowns = []
    for k, label in DIM_LABELS.items():
        rows = []
        for b in DIM_ORDER[k]:
            rec = _record(S[S[f"dim_{k}"] == b])
            if rec["bets"]:
                rows.append({"bucket": b, **rec})
        breakdowns.append({"dim": k, "label": label, "rows": rows})
    lookup = {(k, row["bucket"]): row for bd in breakdowns for k in [bd["dim"]] for row in bd["rows"]}

    weeks = []
    running = 0.0
    for wk, d in S.groupby("week"):
        r = _record(d)
        running += r["units"]
        weeks.append({"week": int(wk), **r, "running": round(running, 2),
                      "backfilled": bool(d["backfilled"].all())})

    picks = [{
        "week": int(r["week"]), "player": r.get("player_display_name") or r["player_name"],
        "position": r["position"], "team": r["team"], "opponent": r["opponent"],
        "price": int(r["price"]), "result": "W" if r["y"] == 1 else "L",
        "units": round(float(r["units"]), 2), "role_rank": None if pd.isna(r.get("role_rank")) else int(r["role_rank"]),
        "backfilled": bool(r["backfilled"]),
        "edge": None if pd.isna(r.get("edge")) else round(float(r["edge"]), 4), "focus": bool(r["focus"]),
    } for _, r in S.sort_values(["week", "y"], ascending=[False, False]).iterrows()]

    open_spots = []
    if os.path.exists(CURRENT_PATH):
        cur_board = json.load(open(CURRENT_PATH))
        for p in cur_board.get("players", []):
            rs = p.get("role_spot") or {}
            if rs.get("flag"):
                m = p.get("market") or {}
                d = spot_dims(p["position"], m.get("anytime_td_price"), rs.get("role_rank"),
                              rs.get("game_total"), rs.get("team_spread"), m.get("edge"))
                spot_records = [{"dim": k, "label": DIM_LABELS[k], "bucket": d[k], **lookup[(k, d[k])]}
                                for k in DIM_LABELS if (k, d[k]) in lookup]
                open_spots.append({"week": cur_board.get("week"), "player": p["player_name"], "position": p["position"],
                                   "team": p["team"], "opponent": p["opponent"],
                                   "price": m.get("anytime_td_price"), "role_rank": rs.get("role_rank"),
                                   "game_total": rs.get("game_total"), "team_spread": rs.get("team_spread"),
                                   "model_prob": (p.get("model") or {}).get("anytime_td_prob"),
                                   "edge": m.get("edge"), "focus": in_edge_focus(m.get("edge")),
                                   "spot_records": spot_records})

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "season": season,
        "through_week": int(G["week"].max()) if len(G) else None,
        "statuses": {
            "spot": _record(S),
            "official": _record(G[G["official"]]),
            "degen": _record(G[G["degen"]]),
        },
        "spot_weeks": weeks,
        "edge_split": edge_split,
        "spot_picks": picks,
        "spot_breakdowns": breakdowns,
        "open_spots": open_spots,
        "notes": "1 unit flat at the last price logged before kickoff (best book). Inactive players void; "
                 "players who suited up but never touched the ball count as losses. Weeks marked backfilled "
                 "were graded with the #2 SPOT rule applied after the fact (the rule went live Dec 15, 2026).",
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    with open(OUT_JS, "w") as f:
        f.write("// Auto-generated by scripts/track_td_results.py -- do not edit by hand.\n")
        f.write(f"const TD_TRACKER_DATA = {json.dumps(out, indent=2)};\n")
    s = out["statuses"]["spot"]
    roi = "n/a" if s["roi"] is None else f"{s['roi']:+.1%}"
    print(f"#2 SPOT {season}: {s['wins']}-{s['losses']}, {s['units']:+.1f}u, ROI {roi} | open this week: {len(open_spots)}")
    print(f"Wrote {OUT_JSON} and {OUT_JS}")


if __name__ == "__main__":
    main()
