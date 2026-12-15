"""
test_role_spot.py -- checks the "#2 option" TD spot (scripts/role_spot.py):
the rule's boundaries, that role ranks use PRIOR games only (no look-ahead),
that the spread sign is team-perspective, and that missing inputs never flag.

Run: python test_role_spot.py   (also works under pytest)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

import pandas as pd
import role_spot as rs


def _weekly():
    # Team KC: A is the clear #1, B #2, C #3, D #4 by touches.
    rows = []
    for wk in (1, 2, 3, 4, 5):
        for pid, carries, targets in (("A", 20, 5), ("B", 8, 6), ("C", 0, 9), ("D", 1, 2)):
            rows.append({"player_id": pid, "season": 2026, "week": wk, "team": "KC",
                         "season_type": "REG", "carries": carries, "targets": targets})
    # Week 5 only: D explodes for 40 touches. Must NOT affect week-5 ranks
    # (prior games only), only week 6+.
    for r in rows:
        if r["player_id"] == "D" and r["week"] == 5:
            r["carries"], r["targets"] = 30, 10
    return pd.DataFrame(rows)


def test_rule_boundaries():
    assert rs.is_role_spot(2, 41.0, 3.0)            # total exactly at cutoff
    assert not rs.is_role_spot(2, 41.5, 3.0)        # total just above, not a dog
    assert rs.is_role_spot(3, 47.0, -7.0)           # dog exactly at cutoff
    assert not rs.is_role_spot(3, 47.0, -6.5)
    assert not rs.is_role_spot(1, 38.0, -10.0)      # #1 option never flags
    assert not rs.is_role_spot(4, 38.0, -10.0)      # #4+ never flags
    assert not rs.is_role_spot(None, 38.0, -10.0)   # missing rank -> no flag
    assert not rs.is_role_spot(2, None, None)       # missing game context -> no flag


def test_prior_games_only():
    table = rs.build_role_table(_weekly())
    wk5 = rs.role_ranks_before(table, 2026, 5).set_index("player_id")["role_rank"]
    assert wk5["A"] == 1 and wk5["B"] == 2 and wk5["C"] == 3 and wk5["D"] == 4
    wk6 = rs.role_ranks_before(table, 2026, 6).set_index("player_id")["role_rank"]
    assert wk6["D"] < 4, "week-5 explosion should only show up from week 6 on"


def test_asof_matches_single_week_helper():
    table = rs.build_role_table(_weekly())
    rows = pd.DataFrame({"player_id": ["A", "B", "C", "D"], "season": 2026, "week": 5})
    out = rs.attach_role_ranks_asof(rows, table).set_index("player_id")["role_rank"]
    single = rs.role_ranks_before(table, 2026, 5).set_index("player_id")["role_rank"]
    assert (out.sort_index() == single.sort_index()).all()


def test_spread_is_team_perspective():
    sched = pd.DataFrame([{"season": 2026, "week": 15, "home_team": "NYJ", "away_team": "BUF",
                           "spread_line": -9.5, "total_line": 40.5}])   # nflverse: + = home favored
    ctx = rs.team_game_context(sched).set_index("team")
    assert ctx.loc["NYJ", "team_spread"] == -9.5   # home team is a 9.5-pt dog
    assert ctx.loc["BUF", "team_spread"] == 9.5
    assert ctx.loc["NYJ", "game_total"] == 40.5


def main():
    tests = [test_rule_boundaries, test_prior_games_only, test_asof_matches_single_week_helper,
             test_spread_is_team_perspective]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
