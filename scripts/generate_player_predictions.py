"""
generate_player_predictions.py — Production entrypoint for Track A (anytime
TD player probabilities). Same pattern as generate_predictions.py (Track B):
trains on all played history, predicts the upcoming week, writes a current
snapshot (overwritten) + appends to a persistent log (never overwritten).

LIVE ODDS: fetches real anytime-TD prices via The Odds API when
ODDS_API_KEY is set (falls back to model-only output otherwise -- see
odds_api.py). NAME MATCHING is the tricky part: our internal player_name is
abbreviated ("S.Barkley", from nflverse weekly data) but the Odds API
returns full names ("Saquon Barkley"). Matched via the ID crosswalk's
`merge_name` field (gsis_id -> normalized full name) against the same
normalization applied to the Odds API's player names -- NOT via player_name
directly, which would never match.

ODDS FETCHED BEFORE THE CANDIDATE POOL IS BUILT (changed after a real Week 1
gap was found -- see player_td_features.py's module docstring): live odds
used to be fetched AFTER build_player_td_table() had already finalized the
candidate list, purely to price players already in it. That meant a real,
established player with a live sportsbook price (e.g. Jahmyr Gibbs, Derrick
Henry) who happened to fall through a gap in the usage-based candidate
heuristic was invisible to the ENTIRE rest of the pipeline -- there was no
odds-driven path back in. Odds are now fetched first, resolved to player_ids,
and passed into build_player_td_table() as additional_candidate_ids, so a
real live price is its own, independent path to being considered -- not
contingent on our own usage heuristic being bug-free.

QUALIFICATION / TIER: `tier` (and the new `qualification` block) come from
blueprint_qualification.py, which implements the eligibility screen and
A/B/C/D framework from the user's uploaded blueprint PDF -- snap share,
red-zone role, projection-vs-market, and recent-TD-regression checks, not
just a probability bucket. See that module's docstring for exactly what's
implemented vs. still needs more specification (matchup rating, HEAT
windows). Tier "U" means unrated (no live price to evaluate edge/EV against
-- not "D", which means it actively failed a hard filter).

ROSTER FRESHNESS CAVEAT: see player_td_features.py's module docstring --
the candidate pool is last season's active players, corrected against a
frequently-updated ID crosswalk for offseason trades/signings, but true
rookies with zero prior NFL usage and any retirements the crosswalk hasn't
caught yet won't be reflected. Gets corrected automatically once real
current-season game data exists.

Usage:
    python generate_player_predictions.py
"""

from __future__ import annotations
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from player_td_features import build_player_td_table
from player_td_model import FEATURE_COLS, POSITIONS, MIN_GAMES_PRIOR, _prep
from game_lines_model import prob_to_fair_moneyline  # reused as-is from Track B -- same conversion, not reimplemented
from nfl_data import load_pbp, load_snaps, load_id_crosswalk, load_schedules
from features import build_player_week_features
from blueprint_qualification import qualify
import odds_api
import manual_odds
import role_spot

ALL_SEASONS = list(range(2021, 2028))

OUT_JSON = "../data/player_td.json"
OUT_JS = "../data/player_td.js"
OUT_LOG = "../data/player_td_log.jsonl"

# Fallback ONLY: used for the model.tier field when there's no live price to
# evaluate the real blueprint tier against (see qualification.tier for the
# actual PDF-based A/B/C/D/U tier). This bucket is model CONFIDENCE only --
# how likely, not how much value -- kept distinct so nothing downstream
# confuses the two.
TIER_BOUNDS = [(0.40, "A"), (0.25, "B"), (0.15, "C"), (0.0, "D")]


def _tier(p: float) -> str:
    for bound, label in TIER_BOUNDS:
        if p >= bound:
            return label
    return "D"


def load_role_spot_inputs(sched: pd.DataFrame, season: int, week: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inputs for the "#2 option" spot (see role_spot.py): each player's role
    rank as of his last game before this week, and this week's team-level
    game total / spread. Never raises -- if nflverse stats can't be fetched
    (e.g. a season file not published yet), the affected players simply
    aren't flagged, and the reason is printed."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from fetch_player_stats import fetch_player_stats
    frames = []
    for s in (season - 1, season):
        try:
            frames.append(fetch_player_stats(s))
        except Exception as e:
            print(f"  role spot: no weekly stats for {s} ({e}) -- continuing without them.")
    if frames:
        ranks = role_spot.role_ranks_before(role_spot.build_role_table(pd.concat(frames, ignore_index=True)), season, week)
    else:
        ranks = pd.DataFrame(columns=["player_id", "role_rank", "l4_touches", "rank_team"])
    ctx = role_spot.team_game_context(sched[(sched["season"] == season) & (sched["week"] == week)])
    return ranks, ctx[["team", "game_total", "team_spread"]]


def find_upcoming_week(sched: pd.DataFrame) -> tuple[int, int] | None:
    unplayed = sched[sched["home_score"].isna()]
    if unplayed.empty:
        return None
    row = unplayed[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).iloc[0]
    return int(row["season"]), int(row["week"])


def load_id_crosswalk_names() -> pd.DataFrame:
    """player_id -> merge_name (normalized full name), for matching against
    The Odds API's free-text player names. See module docstring.

    CONFIRMED REAL BUG (Week 1 2026, second instance -- see
    player_td_features.py's xwalk_teams fix for the first one, same root
    cause): load_id_crosswalk() only deduplicates by pfr_id, not by the
    actual player identity. This function's merge onto `upcoming` later in
    main() was fanning candidate rows out into duplicates the SAME way
    xwalk_teams was, just in this file instead of player_td_features.py --
    missed the first time because it's a separate function in a separate
    file. Deduplicating here, at the source, same fix pattern as before.
    """
    xwalk = load_id_crosswalk()
    names = xwalk[["gsis_id", "merge_name"]].rename(columns={"gsis_id": "player_id"}).dropna()
    return names.drop_duplicates(subset=["player_id"], keep="first")


def _resolve_odds_player_ids(live_props: pd.DataFrame | None, xwalk_names: pd.DataFrame) -> set[str]:
    """
    Turns the raw live-odds player list into a set of real player_ids, via
    the SAME merge_name matching already used for the final odds-to-
    candidate merge later in main() -- not a second, different matching
    scheme. Returns an empty set (not None) when there are no live odds,
    so callers don't need a separate None-check.
    """
    if live_props is None or live_props.empty:
        return set()
    matched = live_props.rename(columns={"player_name_norm": "merge_name"}).merge(
        xwalk_names, on="merge_name", how="inner"
    )
    return set(matched["player_id"].dropna().unique())


def main():
    sched = load_schedules(ALL_SEASONS)
    target = find_upcoming_week(sched)
    if target is None:
        print("No upcoming week found. Nothing to predict.")
        return
    season, week = target
    print(f"Predicting: season={season} week={week}")

    # ---- Live odds fetched FIRST -- see module docstring for why this
    # moved ahead of build_player_td_table(). Reused later for the final
    # price merge too, so this is the only place odds get fetched. ----
    print("Fetching live odds (The Odds API)...")
    live_games = odds_api.fetch_game_odds()
    live_props = None
    if live_games is not None:
        this_week_sched = sched[(sched["season"] == season) & (sched["week"] == week)]
        our_matchups = set(zip(this_week_sched["home_team"], this_week_sched["away_team"])) | \
                       set(zip(this_week_sched["away_team"], this_week_sched["home_team"]))
        relevant_events = live_games[
            live_games.apply(lambda r: (r["home_team"], r["away_team"]) in our_matchups
                              or (r["away_team"], r["home_team"]) in our_matchups, axis=1)
        ]
        print(f"  {len(relevant_events)} of {len(live_games)} live games match this week's schedule.")
        live_props = odds_api.fetch_player_td_odds(relevant_events)
    if live_props is not None:
        print(f"  Got anytime-TD prices for {len(live_props)} player-lines.")
    else:
        print("  No live player-prop odds available -- candidate pool will be usage-based only.")

    xwalk_names = load_id_crosswalk_names()
    odds_candidate_ids = _resolve_odds_player_ids(live_props, xwalk_names)
    print(f"  {len(odds_candidate_ids)} of those resolved to a real player_id via the ID crosswalk "
          f"(these are eligible to be added as candidates even if the usage heuristic misses them).")

    print("Building player-week table (all available seasons)...")
    full = build_player_td_table(ALL_SEASONS, upcoming_season=season, upcoming_week=week,
                                  additional_candidate_ids=odds_candidate_ids)

    # ---- Training set: real played rows only, with the real target merged in ----
    played_seasons = [
        s for s in ALL_SEASONS
        if sched.loc[sched["season"] == s, "home_score"].notna().any()
    ]
    pbp = load_pbp(played_seasons)
    snaps = load_snaps(played_seasons)
    xwalk = load_id_crosswalk()
    raw = build_player_week_features(pbp, snaps, id_crosswalk=xwalk)
    target_col = raw[["season", "week", "player_id", "scored_td"]]

    train = full.merge(target_col, on=["season", "week", "player_id"], how="inner")
    train = _prep(train)
    print(f"Training rows (all played history, cold-start-filtered): {len(train)}")

    X_train, y_train = train[FEATURE_COLS], train["scored_td"]
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(X_train_s, y_train)

    # ---- Predict the upcoming week ----
    upcoming = full[(full["season"] == season) & (full["week"] == week)].copy()
    for p in POSITIONS:
        upcoming[f"pos_{p}"] = (upcoming["position"] == p).astype(float)
    upcoming["implied_team_total"] = upcoming["implied_team_total"].fillna(
        upcoming["implied_team_total"].median()
    )
    upcoming["is_home"] = upcoming["is_home"].fillna(0.5)

    missing = upcoming[FEATURE_COLS].isna().any(axis=1)
    if missing.any():
        print(f"Dropping {missing.sum()} candidates with incomplete trailing features "
              f"(true rookies / insufficient prior-season usage -- this now legitimately means "
              f"'no real trailing history in either source', not a silent pipeline gap):")
        print(upcoming.loc[missing, ["player_name", "position", "posteam"]].to_string(index=False))
    upcoming = upcoming[~missing].reset_index(drop=True)

    X_up = scaler.transform(upcoming[FEATURE_COLS])
    upcoming["model_prob"] = model.predict_proba(X_up)[:, 1]
    upcoming["tier"] = upcoming["model_prob"].apply(_tier)
    # MODEL ODDS: what price this probability would be fair at, using the
    # exact same prob->odds conversion Track B already relies on for game
    # moneylines -- reused here, not a second implementation of the same
    # math. Purely informational (a way to compare the model's confidence
    # against the market's price on the same odds scale); anytime_td_prob
    # remains the number everything else (edge, EV, qualification) is
    # actually computed from.
    upcoming["model_fair_moneyline"] = upcoming["model_prob"].apply(prob_to_fair_moneyline)

    # ---- Merge the ALREADY-FETCHED live odds onto final candidates (no
    # second fetch -- live_props/xwalk_names came from earlier in this
    # function) ----
    upcoming = upcoming.merge(xwalk_names, on="player_id", how="left")
    if live_props is not None:
        live_props_renamed = live_props.rename(columns={"player_name_norm": "merge_name"})
        upcoming = upcoming.merge(
            live_props_renamed[["merge_name", "live_anytime_td_price"]].drop_duplicates(subset=["merge_name"]),
            on="merge_name", how="left",
        )
        # This is the number that actually matters and was previously
        # invisible: "Got anytime-TD prices for X player-lines" (above)
        # only proves the ODDS API RETURNED data -- it says nothing about
        # whether those names actually matched anything in our own table.
        # A paid key can be returning plenty of real lines while this merge
        # silently drops almost all of them on a name-normalization
        # mismatch, and the log would have looked identical either way
        # until now. Print the real number so "the fetch is broken" and
        # "the merge is broken" are no longer indistinguishable from the
        # log alone.
        matched = int(upcoming["live_anytime_td_price"].notna().sum())
        print(f"  Of those {len(live_props)} fetched player-lines, {matched} of "
              f"{len(upcoming)} candidates in OUR table actually matched one by name.")
        if len(live_props) > 0 and matched < len(live_props) * 0.3:
            unmatched_sample = live_props_renamed[
                ~live_props_renamed["merge_name"].isin(upcoming["merge_name"])
            ]["merge_name"].head(10).tolist()
            print(f"  LOW MATCH RATE -- likely a name-normalization mismatch, not a missing-odds "
                  f"problem. Sample of fetched names that did NOT match anyone in our table: "
                  f"{unmatched_sample}")
    else:
        upcoming["live_anytime_td_price"] = np.nan

    # ---- Manual odds: free, hand-maintained alternative/supplement to the
    # live API -- see manual_odds.py's docstring. Same merge_name matching
    # as live odds, so either full names or the dashboard's abbreviated
    # names work in the CSV. Live API price wins if both exist for a
    # player (it's fresher); manual fills in anyone the API missed, or
    # everyone if no ODDS_API_KEY is set at all.
    manual = manual_odds.load_manual_odds()
    if manual is not None:
        print(f"\nLoaded {len(manual)} manual odds entries from data/manual_odds.csv.")
        manual = manual.rename(columns={"player_name_norm": "merge_name"})
        upcoming = upcoming.merge(manual, on="merge_name", how="left")
    else:
        upcoming["manual_price"] = np.nan

    upcoming["final_price"] = upcoming["live_anytime_td_price"].where(
        upcoming["live_anytime_td_price"].notna(), upcoming["manual_price"]
    )
    upcoming["price_source"] = np.where(
        upcoming["live_anytime_td_price"].notna(), "live_api",
        np.where(upcoming["manual_price"].notna(), "manual", None),
    )

    # ---- FINAL GUARANTEE, not a targeted patch: no matter which upstream
    # step is responsible (two separate instances of the same crosswalk-
    # duplication bug have now been found and fixed in two different
    # files -- see load_id_crosswalk_names() and player_td_features.py's
    # xwalk_teams fix), the output the user actually sees must never have
    # more than one row per player. This is deliberately the LAST possible
    # place this could happen, after every merge in this function. Highest
    # model_prob wins the tiebreak -- deterministic, and after both real
    # fixes above, duplicates reaching this point should be rare or zero;
    # if they aren't, the printed count below is the signal something else
    # upstream still needs to be found, not a silent catch.
    before_dedup = len(upcoming)
    upcoming = upcoming.sort_values("model_prob", ascending=False).drop_duplicates(subset=["player_id"], keep="first")
    if before_dedup != len(upcoming):
        print(f"WARNING: caught {before_dedup - len(upcoming)} duplicate player_id row(s) at the "
              f"final output stage that shouldn't have existed after the upstream fixes -- this "
              f"means there's still an unidentified duplication source somewhere in the pipeline. "
              f"Output is safe (one row per player, highest model_prob kept), but this is worth "
              f"investigating, not just relying on this catch every run.")

    # ---- "#2 option" spot inputs (role_spot.py) -- prior games only ----
    print("Computing #2-option spot (role rank + game total/spread)...")
    ranks, ctx = load_role_spot_inputs(sched, season, week)
    upcoming = upcoming.merge(ranks, on="player_id", how="left")
    upcoming = upcoming.merge(ctx, left_on="posteam", right_on="team", how="left", suffixes=("", "_ctx"))

    # ---- Build output ----
    players = []
    for _, r in upcoming.iterrows():
        price = r.get("final_price")
        market = None
        if pd.notna(price):
            implied = odds_api.american_to_implied_prob(price)
            p = float(r["model_prob"])
            profit = price / 100 if price > 0 else 100 / -price
            ev = round(p * profit - (1 - p), 4)
            market = {
                "anytime_td_price": int(price),
                "implied_prob": round(implied, 4),
                "edge": round(p - implied, 4),
                "ev": ev,
                "source": r["price_source"],  # "live_api" or "manual"
            }

        qual = qualify(r, model_prob=float(r["model_prob"]), market=market)

        players.append({
            "player_id": r["player_id"],
            "player_name": r["player_name"],
            "position": r["position"],
            "team": r["posteam"],
            "opponent": r["opponent"],
            "matchup": f"{r['posteam']} vs {r['opponent']}" if r["is_home"] == 1 else f"{r['posteam']} @ {r['opponent']}",
            # Vegas-implied team total for THIS game -- legitimate, un-lagged
            # market context (set before kickoff, unlike trailing player
            # stats), already computed in player_td_features.py and merged
            # onto every candidate row; just wasn't surfaced in the output
            # before. Team-level, not player-specific, so it lives at the
            # top level alongside `matchup` rather than inside `usage`.
            "team_implied_total": round(float(r["implied_team_total"]), 1) if pd.notna(r["implied_team_total"]) else None,
            "usage": {
                "snap_share": round(float(r["asof_roll4_snap_share"]), 3) if pd.notna(r["asof_roll4_snap_share"]) else None,
                "rz_target_share": round(float(r["asof_roll4_rz_target_share"]), 3) if pd.notna(r["asof_roll4_rz_target_share"]) else None,
                "inside5_carry_share": round(float(r["asof_roll4_inside5_carry_share"]), 3) if pd.notna(r["asof_roll4_inside5_carry_share"]) else None,
                "xtd_per_game": round(float(r["asof_roll4_expected_tds"]), 3) if pd.notna(r["asof_roll4_expected_tds"]) else None,
                "matchup_rating": round(float(r["matchup_rating"]), 3) if pd.notna(r["matchup_rating"]) else None,
            },
            "model": {
                "anytime_td_prob": round(float(r["model_prob"]), 4),
                "fair_moneyline": round(float(r["model_fair_moneyline"]), 1) if pd.notna(r["model_fair_moneyline"]) else None,
                "tier": r["tier"],  # model-confidence-only fallback bucket, see module docstring
            },
            "market": market,  # None if no live odds or no name match found
            "qualification": qual,  # the real blueprint-based tier -- see blueprint_qualification.py
            # "#2 option" spot -- see role_spot.py for the rule and its backtest.
            "role_spot": {
                "flag": role_spot.is_role_spot(r.get("role_rank"), r.get("game_total"), r.get("team_spread")),
                "role_rank": int(r["role_rank"]) if pd.notna(r.get("role_rank")) else None,
                "l4_touches": int(r["l4_touches"]) if pd.notna(r.get("l4_touches")) else None,
                "game_total": float(r["game_total"]) if pd.notna(r.get("game_total")) else None,
                "team_spread": float(r["team_spread"]) if pd.notna(r.get("team_spread")) else None,
            },
        })

    from blueprint_qualification import flag_top_unpriced_pick
    flag_top_unpriced_pick(players)

    live_matched = int((upcoming["price_source"] == "live_api").sum())
    manual_matched = int((upcoming["price_source"] == "manual").sum())
    total_priced = live_matched + manual_matched
    qualifying_count = sum(1 for p in players if p["qualification"]["qualifies"])
    blueprint_note = (
        f"{qualifying_count} of {len(players)} players clear the blueprint's qualification screen "
        f"(Tier A/B). Screen implements the PDF's stated snap share/TD projection/red-zone role/"
        f"regression checks and edge/EV tiers; matchup rating is implemented but informational only "
        f"(see README); HEAT-window thresholds are named in the PDF but not formulaically defined, "
        f"so not enforced."
    )
    if total_priced > 0:
        source_bits = []
        if live_matched:
            source_bits.append(f"{live_matched} from live API")
        if manual_matched:
            source_bits.append(f"{manual_matched} from data/manual_odds.csv (hand-maintained -- "
                                f"keep it updated with current lines before a run, it doesn't refresh itself)")
        caveat = (
            f"{total_priced} of {len(upcoming)} players matched to a real anytime-TD price this run "
            f"({', '.join(source_bits)}; unmatched players show usage/model only, either no line "
            f"posted for that player or a name-matching miss). {blueprint_note} Candidate pool is "
            f"last season's active players corrected for known offseason trades, PLUS any player "
            f"with a live anytime-TD price this week that the usage heuristic alone would have "
            f"missed (see player_td_features.py). True rookies and any very recent retirements the "
            f"crosswalk hasn't caught are still not included unless they have real trailing history."
        )
    else:
        caveat = (
            "No sportsbook odds this run -- ODDS_API_KEY not set and data/manual_odds.csv is either "
            "missing or empty. Model probability and usage shares only, no price/edge/EV, so no "
            "player can clear the qualification screen this run (all show Tier U). Add prices to "
            "data/manual_odds.csv (player_name,price -- see manual_odds.py) or set ODDS_API_KEY to "
            "get real edges. Candidate pool is last season's active players corrected for known "
            "offseason trades; true rookies and any very recent retirements the crosswalk hasn't "
            "caught are not included yet."
        )

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "season": season,
        "week": week,
        "model_notes": {
            "training_rows": len(train),
            "caveat": caveat,
        },
        "players": players,
    }

    out_dir = os.path.dirname(os.path.abspath(OUT_JSON))
    os.makedirs(out_dir, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2, default=odds_api.json_default)
    with open(OUT_JS, "w") as f:
        f.write("// Auto-generated by scripts/generate_player_predictions.py -- do not edit by hand.\n")
        f.write(f"const PLAYER_TD_DATA = {json.dumps(output, indent=2, default=odds_api.json_default)};\n")

    # ---- Append-only history, same pattern as Track B's predictions_log.jsonl ----
    logged_at = output["generated_at"]
    with open(OUT_LOG, "a") as f:
        for p in players:
            m = p["market"]
            q = p["qualification"]
            f.write(json.dumps({
                "logged_at": logged_at, "season": season, "week": week,
                "player_id": p["player_id"], "player_name": p["player_name"],
                "position": p["position"], "team": p["team"], "opponent": p["opponent"],
                "anytime_td_prob": p["model"]["anytime_td_prob"], "tier": p["model"]["tier"],
                "anytime_td_price": m["anytime_td_price"] if m else None,
                "price_source": m["source"] if m else None,
                "market_implied_prob": m["implied_prob"] if m else None,
                "edge": m["edge"] if m else None,
                "ev": m["ev"] if m else None,
                "qualifies": q["qualifies"], "blueprint_tier": q["tier"],
                "regression_ratio": q.get("regression_ratio"),  # real actual/expected TD ratio for
                    # EVERY candidate with data available, regardless of whether they passed --
                    # see blueprint_qualification.py's REGRESSION_RATIO comment. Logging this now
                    # (not just the boolean reason code) is what lets a different cutoff be checked
                    # against real outcomes later, instead of only ever knowing what happened under
                    # whichever value was live at prediction time.
                "reason_codes": q["reason_codes"],
                "role_spot": p["role_spot"]["flag"],
                "role_rank": p["role_spot"]["role_rank"],
                "game_total": p["role_spot"]["game_total"],
                "team_spread": p["role_spot"]["team_spread"],
            }, default=odds_api.json_default) + "\n")

    n_spot = sum(1 for p in players if p["role_spot"]["flag"])
    print(f"#2-option spot: {n_spot} players flagged this week "
          f"({sum(1 for p in players if p['role_spot']['flag'] and p['market'])} with a live price).")
    print(f"Wrote {len(players)} players to {OUT_JSON} and {OUT_JS}")
    print(f"Appended {len(players)} rows to {OUT_LOG}")


if __name__ == "__main__":
    main()
