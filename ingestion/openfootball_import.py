"""OpenFootball - community fixture/result archive, as a redundancy source.

Honest positioning: this is the least valuable of the sources wired up here, and
it is built last for that reason. The platform already holds ~238,000 finished
matches, and football-data.co.uk supplies the same European fixtures WITH
corners, cards, shots and referee attached, none of which OpenFootball has.

What it does add:

- **Independence.** Every other bulk historical source here is one provider.
  If Bzzoiro changes direction - which was already flagged as a live risk - this
  is a second archive of the same results, and results already ingested cannot
  be taken back.
- **Clean names.** It writes full official club names ("Manchester City FC",
  "FC Bayern München", "FC Internazionale Milano") rather than the broadcast
  short forms football-data.co.uk uses, so it matches the registry directly
  instead of through an abbreviation matcher.

Read over plain HTTP from the football.json repo. Deliberately NOT `git clone`:
cloning five repositories to disk on a schedule, to read a few JSON files that
are individually fetchable, is the wrong shape for a scheduled job and would
need gitpython for no gain.
"""

import json
import logging
import urllib.error
import urllib.request

from core.db import get_connection
from ingestion.common import resolve_team, upsert_match
from ingestion.football_data_import import resolve_division_league

logger = logging.getLogger(__name__)

PROVIDER = "openfootball"
BASE_URL = "https://raw.githubusercontent.com/openfootball/football.json/master"

# OpenFootball's own file codes, mapped onto the same league keys
# config/football_data_uk.yaml pins - so a match imported here lands in the
# league row football-data.co.uk already writes to, and upsert_match can
# recognise the two as the same fixture rather than creating a duplicate.
DIVISIONS = {
    "en.1": {"key": "england|premier league", "country": "England", "league": "Premier League", "tier": 1},
    "en.2": {"key": "unknown|championship", "country": "England", "league": "Championship", "tier": 2},
    "de.1": {"key": "unknown|bundesliga", "country": "Germany", "league": "Bundesliga", "tier": 1},
    "de.2": {"key": "germany|bundesliga 2", "country": "Germany", "league": "Bundesliga 2", "tier": 2},
    "es.1": {"key": "spain|la liga", "country": "Spain", "league": "La Liga", "tier": 1},
    "it.1": {"key": "unknown|serie a", "country": "Italy", "league": "Serie A", "tier": 1},
    "fr.1": {"key": "france|ligue 1", "country": "France", "league": "Ligue 1", "tier": 1},
}


def _fetch(season: str, code: str) -> dict | None:
    url = f"{BASE_URL}/{season}/{code}.json"
    request = urllib.request.Request(url, headers={
        "User-Agent": "football-ai-platform/1.0 (local research project) python-urllib",
    })
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError, TimeoutError) as exc:
        logger.info("openfootball: %s/%s unavailable (%s)", season, code, type(exc).__name__)
        return None


def _full_time(score: dict | None) -> tuple[int | None, int | None]:
    if not isinstance(score, dict):
        return None, None
    full = score.get("ft")
    if isinstance(full, list) and len(full) == 2:
        return full[0], full[1]
    return None, None


def import_season(season: str, code: str) -> dict:
    """One season of one division. `season` is OpenFootball's form, "2023-24"."""
    spec = DIVISIONS.get(code)
    if spec is None:
        return {"error": f"unknown division {code!r}"}
    payload = _fetch(season, code)
    if not payload:
        return {"season": season, "code": code, "matches": 0, "reason": "unavailable"}

    stats = {"season": season, "code": code, "rows": 0, "matches": 0, "skipped": 0}
    label = f"20{season[:2]}/20{season[-2:]}" if len(season) == 5 else season
    conn = get_connection()
    try:
        league_id = resolve_division_league(conn, code, spec)
        conn.commit()
        for match in payload.get("matches", []):
            stats["rows"] += 1
            home_name, away_name = match.get("team1"), match.get("team2")
            match_date = (match.get("date") or "").strip()
            home_score, away_score = _full_time(match.get("score"))
            if not home_name or not away_name or not match_date or home_score is None:
                # A fixture with no full-time score has not been played. It is
                # not a result, and storing it as FINISHED 0-0 would be a lie
                # the corner/goals models would train on.
                stats["skipped"] += 1
                continue

            home_id = resolve_team(conn, home_name, league_id, PROVIDER)
            away_id = resolve_team(conn, away_name, league_id, PROVIDER)
            if home_id == away_id:
                logger.warning("openfootball %s %s: %r and %r resolved alike",
                               season, code, home_name, away_name)
                stats["skipped"] += 1
                continue

            upsert_match(
                conn, league_id, home_id, away_id, f"{match_date}T00:00:00", "FINISHED",
                PROVIDER, f"{code}:{season}:{home_name}:{away_name}",
                season=label, home_score=home_score, away_score=away_score,
            )
            stats["matches"] += 1
        conn.commit()
    finally:
        conn.close()
    return stats


def recent_seasons(count: int = 5) -> list[str]:
    from datetime import date
    today = date.today()
    start = today.year if today.month >= 7 else today.year - 1
    return [f"{year}-{(year + 1) % 100:02d}" for year in range(start, start - count, -1)]


def sync(seasons: list[str] | None = None, codes: list[str] | None = None) -> dict:
    seasons = seasons or recent_seasons()
    codes = codes or list(DIVISIONS)
    totals = {"files": 0, "unavailable": 0, "matches": 0, "skipped": 0}
    for season in seasons:
        for code in codes:
            result = import_season(season, code)
            if result.get("error") or result.get("reason"):
                totals["unavailable"] += 1
                continue
            totals["files"] += 1
            totals["matches"] += result["matches"]
            totals["skipped"] += result["skipped"]
    return totals


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(sync())
