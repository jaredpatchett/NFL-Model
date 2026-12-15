"""Fetch EARLIER first-TD odds snapshots for games already in data/first_td_odds/history.jsonl.

Default snapshot: 13:00 UTC on game day (9am ET in-season / 8am ET after DST ends).
Reuses event ids from the 1-hour-before file, so no event-list calls are needed.
Newest seasons first, so if credits run low the most relevant data is already in.
Resumable: skips events already in the output file.

Usage: ODDS_API_KEY=... python scripts/fetch_first_td_odds_morning.py --reserve 4000
"""
import argparse, json, os, sys, time
from datetime import datetime, timedelta, timezone
import requests

SRC = "data/first_td_odds/history.jsonl"
URL = "https://api.the-odds-api.com/v4/historical/sports/americanfootball_nfl/events/{}/odds"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--utc-hour", type=int, default=13)
    ap.add_argument("--reserve", type=float, default=4000)
    ap.add_argument("--out", default="data/first_td_odds/history_morning.jsonl")
    a = ap.parse_args()
    key = os.environ.get("ODDS_API_KEY") or sys.exit("ODDS_API_KEY not set")

    games = [json.loads(l) for l in open(SRC)]
    games.sort(key=lambda e: e["commence_time"], reverse=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["event_id"] for l in open(a.out)}
    print(f"{len(games)} games, already have {len(done)}")

    remaining, n = None, 0
    for e in games:
        if e["event_id"] in done:
            continue
        ko = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
        snap = ko.replace(hour=a.utc_hour, minute=0, second=0)
        if snap >= ko - timedelta(hours=1):  # early kickoffs (London etc.): go back a day
            snap -= timedelta(days=1)
        if remaining is not None and remaining < a.reserve:
            print(f"stopping at reserve: {remaining:.0f} credits left. Re-run to resume.")
            break
        for attempt in range(4):
            r = requests.get(URL.format(e["event_id"]), params={
                "apiKey": key, "date": snap.strftime("%Y-%m-%dT%H:%M:%SZ"), "regions": "us",
                "markets": "player_1st_td", "oddsFormat": "decimal"}, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt); continue
            break
        rem = r.headers.get("x-requests-remaining")
        remaining = float(rem) if rem else remaining
        if r.status_code in (404, 422):
            books = []
        elif r.status_code != 200:
            sys.exit(f"Odds API error {r.status_code}: {r.text[:300]}")
        else:
            books = (r.json().get("data") or {}).get("bookmakers", [])
        rec = {k: e[k] for k in ("event_id", "season", "commence_time", "home_team", "away_team")}
        rec.update(snapshot=snap.isoformat(), bookmakers=books)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        n += 1
        if n % 50 == 0:
            print(f"  {n} games, credits remaining {remaining}")
    print(f"done: {n} new games, credits remaining {remaining}")


if __name__ == "__main__":
    main()
