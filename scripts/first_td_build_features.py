"""Build first-TD-scorer training data from nflverse play-by-play.

Output: ftd_candidates.parquet  one row per (game, team, candidate player)
        ftd_games.parquet       one row per game (first TD team/player, lines)
All player features use ONLY games before the one being predicted.
"""
import sys, glob
import numpy as np
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/nflverse"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/first_td"
HALFLIFE = 6  # games, exponential decay for usage shares

cols = ["game_id", "season", "week", "season_type", "game_date", "play_id", "qtr",
        "game_seconds_remaining", "posteam", "defteam", "home_team", "away_team",
        "touchdown", "td_team", "td_player_id", "td_player_name", "rusher_player_id",
        "rusher_player_name", "receiver_player_id", "receiver_player_name",
        "passer_player_id", "passer_player_name", "yardline_100", "spread_line",
        "total_line", "rush_attempt", "pass_attempt", "sack", "two_point_attempt"]
pbp = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(f"{DATA}/pbp_*.parquet"))])
pbp = pbp.sort_values(["game_id", "play_id"])

# ---------- games: first TD of each game ----------
tds = pbp[(pbp.touchdown == 1) & pbp.td_team.notna()]
first = tds.groupby("game_id").head(1).set_index("game_id")
g = pbp.groupby("game_id").agg(season=("season", "first"), week=("week", "first"),
                               season_type=("season_type", "first"), game_date=("game_date", "first"),
                               home=("home_team", "first"), away=("away_team", "first"),
                               spread=("spread_line", "first"), total=("total_line", "first"))
g["ftd_team"] = first.td_team
g["ftd_player"] = first.td_player_id
g["ftd_name"] = first.td_player_name
# offensive TD = scored by the team that had the ball
g["ftd_offense"] = (first.td_team == first.posteam)
g = g.reset_index()
g["any_td"] = g.ftd_team.notna()

# ---------- player usage per team-game ----------
p = pbp[(pbp.two_point_attempt != 1)].copy()
p["rz"] = p.yardline_100 <= 20
p["i10"] = p.yardline_100 <= 10
p["i5"] = p.yardline_100 <= 5
off_td = p[(p.touchdown == 1) & (p.td_team == p.posteam)]

def usage(idcol, namecol, mask, prefix):
    x = p[mask & p[idcol].notna()]
    out = x.groupby(["game_id", "posteam", idcol]).agg(
        **{f"{prefix}": ("play_id", "size"), f"{prefix}_rz": ("rz", "sum"),
           f"{prefix}_i10": ("i10", "sum"), f"{prefix}_i5": ("i5", "sum"),
           f"{prefix}_name": (namecol, "first")})
    out.index = out.index.set_names(["game_id", "team", "pid"])
    return out

car = usage("rusher_player_id", "rusher_player_name", p.rush_attempt == 1, "car")
tgt = usage("receiver_player_id", "receiver_player_name", p.pass_attempt == 1, "tgt")
pas = usage("passer_player_id", "passer_player_name", (p.pass_attempt == 1) | (p.sack == 1), "pas")
tdc = off_td.groupby(["game_id", "posteam", "td_player_id"]).size().rename("tds")
tdc.index = tdc.index.set_names(["game_id", "team", "pid"])

u = car.join(tgt, how="outer").join(pas[["pas", "pas_name"]], how="outer").join(tdc, how="left")
u["name"] = u.car_name.fillna(u.tgt_name).fillna(u.pas_name)
u = u.drop(columns=["car_name", "tgt_name", "pas_name"]).fillna(0).reset_index()

num = [c for c in u.columns if c not in ("game_id", "team", "pid", "name")]
team_tot = u.groupby(["game_id", "team"])[num].sum()
team_tds = off_td.groupby(["game_id", "posteam"]).size()
team_tds.index = team_tds.index.set_names(["game_id", "team"])
u = u.merge(team_tot.add_prefix("T_"), left_on=["game_id", "team"], right_index=True)
u["T_tds"] = u.set_index(["game_id", "team"]).index.map(team_tds).fillna(0).values

share_specs = {"s_car": ("car", "T_car"), "s_tgt": ("tgt", "T_tgt"),
               "s_car_rz": ("car_rz", "T_car_rz"), "s_tgt_rz": ("tgt_rz", "T_tgt_rz"),
               "s_car_i10": ("car_i10", "T_car_i10"), "s_tgt_i10": ("tgt_i10", "T_tgt_i10"),
               "s_car_i5": ("car_i5", "T_car_i5"), "s_pas": ("pas", "T_pas")}
for s, (a, b) in share_specs.items():
    u[s] = np.where(u[b] > 0, u[a] / u[b].replace(0, np.nan), 0.0)
# TD counts as raw volume (shares of 1-3 TDs are too noisy); also rz touches
u["rz_touch"] = u.car_rz + u.tgt_rz
u["i5_touch"] = u.car_i5 + u.tgt_i5

u = u.merge(g[["game_id", "season", "week", "game_date"]], on="game_id")
u = u.sort_values(["pid", "game_date", "game_id"])

feat_src = list(share_specs) + ["tds", "rz_touch", "i5_touch"]
# ---------- candidates = gameday ACTIVE QB/RB/WR/TE/FB from weekly rosters ----------
# (public ~90 min before kickoff, so no result leakage)
ros = pd.concat([pd.read_parquet(f, columns=["season", "week", "team", "position", "status", "gsis_id", "full_name"])
                 for f in sorted(glob.glob(f"{DATA}/roster_*.parquet"))])
ros = ros[(ros.status == "ACT") & ros.position.isin(["QB", "RB", "WR", "TE", "FB"]) & ros.gsis_id.notna()]
ros = ros.drop_duplicates(["season", "week", "team", "gsis_id"])
gt = pd.concat([g[["game_id", "season", "week", "game_date", "home"]].rename(columns={"home": "team"}),
                g[["game_id", "season", "week", "game_date", "away"]].rename(columns={"away": "team"})])
cand = gt.merge(ros, on=["season", "week", "team"]).rename(columns={"gsis_id": "pid", "full_name": "name"})
unmatched = gt.merge(ros[["season", "week", "team"]].drop_duplicates(), how="left", indicator=True)
print("team-games without roster:", (unmatched._merge == "left_only").sum())

# player state as of BEFORE each game: post-game EWMA from his most recent prior game
grp = u.groupby("pid")
for c in feat_src:
    u[f"f_{c}"] = grp[c].transform(lambda s: s.ewm(halflife=HALFLIFE, min_periods=1).mean())
u["f_ngames"] = grp.cumcount() + 1
for c in ["s_car", "s_tgt", "s_car_rz", "s_tgt_rz"]:
    u[f"l1_{c}"] = u[c]
u["last_team"] = u.team
fcols = [c for c in u.columns if c.startswith(("f_", "l1_"))]
state = u[["pid", "game_date", "game_id", "last_team"] + fcols].copy()
state["state_date"] = pd.to_datetime(state.game_date)
cand["gd"] = pd.to_datetime(cand.game_date)
cand = cand.sort_values("gd")
state = state.sort_values("state_date")
cand = pd.merge_asof(cand, state.drop(columns=["game_date", "game_id"]), left_on="gd", right_on="state_date",
                     by="pid", allow_exact_matches=False)
cand["days_since"] = (cand.gd - cand.state_date).dt.days.fillna(999)
cand["new_team"] = ((cand.last_team.notna()) & (cand.last_team != cand.team)).astype(float)
cand[fcols] = cand[fcols].fillna(0)
cand["is_qb"] = (cand.position == "QB").astype(float)
cand["is_rb"] = cand.position.isin(["RB", "FB"]).astype(float)
cand["is_te"] = (cand.position == "TE").astype(float)
cand["new_player"] = (cand.f_ngames == 0).astype(float)
cand["long_absence"] = (cand.days_since > 21).astype(float)
cand = cand.drop(columns=["gd", "state_date", "last_team", "status"])
cand = cand.merge(g[["game_id", "ftd_player", "ftd_team", "ftd_offense"]], on="game_id")
cand["y"] = (cand.pid == cand.ftd_player).astype(int)

g.to_parquet(f"{OUT}/ftd_games.parquet")
cand.to_parquet(f"{OUT}/ftd_candidates.parquet")
print(f"games={len(g)} candidates={len(cand)} per team-game={len(cand)/len(gt):.1f}")
print("first TD scored by an active candidate:", cand.groupby("game_id").y.max().mean().round(3))
