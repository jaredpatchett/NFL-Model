"""Fetch HISTORICAL NFL first-TD-scorer odds from The Odds API (paid plan).

Snapshot taken 60 min before each kickoff (after inactives are announced).
Resumable: events already in the output file are skipped, so re-running only
fetches what's missing. Stops before dipping under a credit reserve.

Cost: ~10 credits per game (1 market x 1 region) + 1 credit per weekly event list.
      2023-2026 seasons ~= 1,070 games ~= 11,000 credits.

Usage: ODDS_API_KEY=... python scripts/fetch_first_td_odds.py --seasons 2023 2024 2025 2026
"""
import argparse, json, os, sys, time
import requests
from datetime import datetime, timedelta, timezone

BASE = "https://api.the-odds-api.com/v4/historical/sports/americanfootball_nfl"
OUT = "data/first_td_odds/history.jsonl"


def get(url, params):
    for attempt in range(4):
        r = requests.get(url, params=params, timeout=30)
        remaining = r.headers.get("x-requests-remaining")
        remaining = float(remaining) if remaining else None
        if r.status_code == 200:
            return r.json(), remaining
        if r.status_code in (404, 422):  # expired/unknown event or no snapshot -> treat as empty
            print(f"  422 (no data) for {url.split('/v4/')[-1]}: {r.text[:200]}")
            return {"data": None}, remaining
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        sys.exit(f"Odds API error {r.status_code} on {url.split('/v4/')[-1]}: {r.text[:300]}")
    raise RuntimeError(f"failed after retries: {url}")


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    ap.add_argument("--reserve", type=float, default=1000, help="stop if credits remaining drop below this")
    ap.add_argument("--regions", default="us")
    args = ap.parse_args()
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        sys.exit("ODDS_API_KEY not set")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            for line in f:
                done.add(json.loads(line)["event_id"])
    print(f"already have {len(done)} games")

    now = datetime.now(timezone.utc)
    remaining = None
    fetched = 0
    for season in args.seasons:
        # weekly windows from Sept 1 through mid-Feb (covers playoffs + Super Bowl)
        t = datetime(season, 9, 1, 12, tzinfo=timezone.utc)
        end = min(datetime(season + 1, 2, 16, tzinfo=timezone.utc), now - timedelta(hours=6))
        while t < end:
            t2 = t + timedelta(days=7)
            ev, remaining = get(f"{BASE}/events", {
                "apiKey": key, "date": iso(t),
                "commenceTimeFrom": iso(t), "commenceTimeTo": iso(t2)})
            evs = ev.get("data") or []
            print(f"week of {iso(t)[:10]}: {len(evs)} events, credits remaining {remaining}")
            for e in evs:
                if e["id"] in done:
                    continue
                ko = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
                if ko > now:
                    continue
                if remaining is not None and remaining < args.reserve:
                    print(f"stopping: {remaining:.0f} credits left (reserve {args.reserve:.0f}). Re-run later to resume.")
                    return
                snap = ko - timedelta(minutes=60)
                od, remaining = get(f"{BASE}/events/{e['id']}/odds", {
                    "apiKey": key, "date": iso(snap), "regions": args.regions,
                    "markets": "player_1st_td", "oddsFormat": "decimal"})
                rec = {"event_id": e["id"], "season": season, "commence_time": e["commence_time"],
                       "home_team": e["home_team"], "away_team": e["away_team"],
                       "snapshot": od.get("timestamp"), "bookmakers": (od.get("data") or {}).get("bookmakers", [])}
                with open(OUT, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                done.add(e["id"])
                fetched += 1
                if fetched % 25 == 0:
                    print(f"  fetched {fetched} games, credits remaining {remaining}")
            t = t2
    print(f"done: fetched {fetched} new games, total {len(done)}, credits remaining {remaining}")


if __name__ == "__main__":
    main()
