"""
role_spot.py -- the "#2 option" anytime-TD spot.

RULE: bet the anytime TD on a player who is his team's #2 or #3 option by
touches (carries + targets) over his last 4 games played, when his game is
expected to be low-scoring (game total <= 41) OR his team is a 7+ point
underdog.

WHY: in bad-offense / blowout-risk games the market concentrates TD
probability on the team's #1 option and underprices the #2. The #1 option in
the same games lost ~20% every season tested; the #2/#3 option won.

EVIDENCE (leak-free rebuild, Dec 2026 -- see scripts/backtest_td_clean.py):
    2024  15-34  +12% ROI   (historical odds, ~3 books)
    2025  29-40  +45% ROI
    2026  65-153 +28% ROI   (live logged prices, weeks 1-14)
    all   109-227 (32.4% hit vs 26.4% breakeven), +28.9% ROI, 95% CI +7%..+54%
Found by searching ~1,275 candidate rules, so expect the true edge to be
smaller than the backtest number. Treat as a small-stakes forward test.

Everything here uses PRIOR games only (no current-week information), and
the game total / spread come from the nflverse schedule lines, the same
source the backtest used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROLE_RANKS = (2, 3)        # team's #2 or #3 option by last-4-games touches
MAX_GAME_TOTAL = 41.0      # "low-scoring game" cutoff (inclusive)
MIN_DOG_POINTS = 7.0       # team is an underdog by at least this many points
TOUCH_WINDOW = 4           # last N games played


def build_role_table(weekly: pd.DataFrame) -> pd.DataFrame:
    """One row per player-game (regular season) with that player's touches
    over his last TOUCH_WINDOW games played (INCLUDING that game) and his
    rank among teammates who played the same game. Pass any number of
    seasons; rows are ordered by (season, week).

    `weekly` needs: player_id, season, week, team, carries, targets
    (nflverse stats_player_week columns)."""
    w = weekly.copy()
    if "season_type" in w.columns:
        w = w[w["season_type"] == "REG"]
    for c in ("carries", "targets"):
        w[c] = pd.to_numeric(w[c], errors="coerce").fillna(0)
    w["touches"] = w["carries"] + w["targets"]
    w["ord"] = w["season"].astype(int) * 100 + w["week"].astype(int)
    w = w.sort_values(["player_id", "ord"])
    w["l4_touches"] = w.groupby("player_id")["touches"].transform(
        lambda s: s.rolling(TOUCH_WINDOW, min_periods=1).sum()
    )
    w["role_rank"] = w.groupby(["season", "week", "team"])["l4_touches"].rank(
        ascending=False, method="first"
    )
    return w[["player_id", "season", "week", "ord", "team", "l4_touches", "role_rank"]].reset_index(drop=True)


def role_ranks_before(role_table: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """Each player's role rank as of his most recent game STRICTLY BEFORE
    (season, week). Returns player_id, role_rank, l4_touches, rank_team."""
    cutoff = season * 100 + week
    prior = role_table[role_table["ord"] < cutoff]
    last = prior.sort_values("ord").groupby("player_id").tail(1)
    return last.rename(columns={"team": "rank_team"})[
        ["player_id", "role_rank", "l4_touches", "rank_team"]
    ].reset_index(drop=True)


def attach_role_ranks_asof(rows: pd.DataFrame, role_table: pd.DataFrame) -> pd.DataFrame:
    """Backtest helper: for many (player_id, season, week) rows at once,
    attach role rank from each player's last game strictly before that week."""
    r = rows.copy()
    r["ord"] = r["season"].astype(int) * 100 + r["week"].astype(int)
    t = role_table.rename(columns={"ord": "rank_ord", "team": "rank_team"})[
        ["player_id", "rank_ord", "role_rank", "l4_touches", "rank_team"]
    ].sort_values("rank_ord")
    r = r.reset_index().sort_values("ord")
    out = pd.merge_asof(r, t, left_on="ord", right_on="rank_ord", by="player_id",
                        allow_exact_matches=False)
    return out.sort_values("index").set_index("index").rename_axis(None).drop(columns=["rank_ord"])


def team_game_context(sched: pd.DataFrame) -> pd.DataFrame:
    """Team-perspective game total and spread from nflverse schedule rows.
    team_spread > 0 means the team is FAVORED by that many points (nflverse
    spread_line is home-favored-positive)."""
    rows = []
    for _, g in sched.iterrows():
        for is_home, team in ((True, g["home_team"]), (False, g["away_team"])):
            sl = g.get("spread_line")
            spread = (sl if is_home else -sl) if pd.notna(sl) else np.nan
            rows.append({"season": g["season"], "week": g["week"], "team": team,
                         "game_total": g.get("total_line"), "team_spread": spread})
    return pd.DataFrame(rows)


def is_role_spot(role_rank, game_total, team_spread) -> bool:
    """The rule itself. Missing inputs -> False (never flag on a guess)."""
    if role_rank is None or pd.isna(role_rank):
        return False
    if int(role_rank) not in ROLE_RANKS:
        return False
    low_total = pd.notna(game_total) and float(game_total) <= MAX_GAME_TOTAL
    big_dog = pd.notna(team_spread) and float(team_spread) <= -MIN_DOG_POINTS
    return bool(low_total or big_dog)
