"""Squad ingestion - feeds the anytime-goalscorer model. Structured only:
API-Football (real player IDs, usable for stats) -> TheSportsDB rosters,
resolving the team by name first when no provider mapping exists yet.

There used to be a third tier that scraped names out of web-search snippets
with the regex `[A-Z][a-z]+ [A-Z][a-z]+`. It has been removed. That pattern
matches any two capitalised words, so a live run over 12 teams produced
"League History", "Recent Fixtures", "Norwegian Eliteserien", "Motor Lublin
Arena", "Stadion Widzewa" and rival CLUBS like "Legia Warszawa" - filed as
players. It also truncated real names on non-ASCII letters ("Magnus Smelhus
Sjovold" -> "Magnus Smelhus Sj"). goalscorer_model.py already refuses to score
web_search-sourced players, so none of it could ever be used; it was pure
pollution of the players table, and writing nothing is strictly better.
"""

import logging
import re

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.player_identity import upsert_player
from ingestion.common import normalize

logger = logging.getLogger(__name__)

# TheSportsDB rosters mix coaching staff in with players. They can't score, so
# they must not become goalscorer candidates.
NON_PLAYING_ROLE_RE = re.compile(r"coach|manager|physio|analyst|director|scout|staff", re.I)

# Club-name affixes, stripped only when comparing a team we hold against a
# provider's spelling of the same club (Lillestrom SK vs Lillestrom).
_TEAM_AFFIXES = {
    "fc", "afc", "cf", "sc", "sk", "if", "bk", "ac", "as", "ss", "ssc", "cd", "ud",
    "rc", "sv", "vfl", "vfb", "fk", "nk", "hk", "gk", "club", "de", "futbol", "football",
    # German and central-European club prefixes. Without these, "1. FSV Mainz
    # 05" could not match TheSportsDB's "Mainz" - a Bundesliga club it
    # certainly holds - because every token had to survive into the core.
    "fsv", "tsg", "tsv", "bsc", "msv", "ssv", "vfr", "spvgg", "kfc", "fsc",
}
# Deliberately NOT stripped: "Borussia", "Eintracht", "Sportfreunde" and the
# like. They look like prefixes but are part of the distinguishing name, and
# removing them would let genuinely different clubs collapse together. The
# entries above are all generic club-type abbreviations that carry no
# identifying information on their own.


def _team_core(name: str) -> str:
    """Normalized club name with common affixes removed, for cross-provider
    comparison only - never used to merge rows in the database.

    Purely numeric tokens are dropped too: German clubs routinely carry a
    founding year or an ordinal ("1. FSV Mainz 05", "TSV 1860"), and providers
    disagree about whether to include them.
    """
    tokens = [
        t for t in normalize(name).split()
        if t and t not in _TEAM_AFFIXES and not t.isdigit()
    ]
    return " ".join(tokens)


def _upsert_player(conn, name: str, team_id: int, position: str | None, source_provider: str,
                    provider_player_id: str | None = None, dob: str | None = None,
                    nationality: str | None = None) -> int | None:
    """Delegates to ingestion/player_identity.py. Returns None if ambiguous.

    This used to look a player up by (team_id, normalized_name), which cannot
    match a man who has changed club - so a transfer produced a second row
    instead of a move, and 1,036 of 7,375 player rows ended up being the same
    person under more than one badge. Identity must not involve the team; see
    that module's docstring for the Harry Kane case in full.
    """
    return upsert_player(conn, name, team_id, source_provider=source_provider,
                         position=position, provider_player_id=provider_player_id,
                         dob=dob, nationality=nationality)


def _resolve_thesportsdb_team_id(conn, team_id: int, team_name: str) -> str | None:
    """Find (and cache) this team's TheSportsDB id by searching its name.

    Without this, a team only ever reaches a squad source if some fixtures
    provider happened to record a mapping for it. Measured on the live table:
    of the 12 teams with fixtures in the next 48h, 10 had ONLY a bzzoiro
    mapping, and bzzoiro publishes no squads - so every one of them fell
    through to the old web-search tier and produced nothing usable.
    """
    existing = conn.execute(
        "SELECT provider_team_id FROM team_provider_map WHERE team_id=? AND provider_name='thesportsdb'",
        (team_id,),
    ).fetchone()
    if existing:
        return existing["provider_team_id"]

    from core.orchestrator import _clients  # search_team isn't a declared capability
    client = _clients.get("thesportsdb")
    if client is None:
        return None

    # Try the name as-is, then with punctuation flattened. TheSportsDB's search
    # returns nothing for "Bodo/Glimt" but finds the club for "Bodo Glimt".
    queries = [team_name]
    flattened = re.sub(r"[/\-_.]+", " ", team_name).strip()
    if flattened != team_name:
        queries.append(flattened)

    candidates = []
    for query in queries:
        try:
            candidates = client.search_team(query) or []
        except Exception as e:
            logger.info(f"thesportsdb team search failed for {query}: {e}")
            continue
        if candidates:
            break

    # Accept only an unambiguous name match. A loose match here would attach
    # another club's entire roster to this team, which is far worse than
    # having no squad at all - and the risk is real, not theoretical: searching
    # "Leeds" returns only "Leeds Force", a BASKETBALL team, and "Wisla Plock"
    # returns a club of that exact name in the Polish HANDBALL Superliga.
    wanted = _team_core(team_name)
    if not wanted:
        return None
    for cand in candidates:
        cand_name = cand.get("strTeam") or ""
        sport = (cand.get("strSport") or "").strip().lower()
        if sport and sport != "soccer":
            logger.info(f"rejected {cand_name!r} for {team_name!r} - sport is {cand.get('strSport')}")
            continue
        if _team_core(cand_name) == wanted and cand.get("idTeam"):
            provider_id = str(cand["idTeam"])
            conn.execute(
                "INSERT OR IGNORE INTO team_provider_map (team_id, provider_name, provider_team_id) "
                "VALUES (?,?,?)",
                (team_id, "thesportsdb", provider_id),
            )
            conn.commit()
            logger.info(f"mapped {team_name} -> thesportsdb {provider_id} ({cand_name})")
            return provider_id

    logger.info(f"no confident thesportsdb match for {team_name!r} among {len(candidates)} candidates")
    return None


def ingest_squad_for_team(conn, team_id: int, team_name: str) -> tuple[int, str]:
    """Returns (players_added, source_confidence) - source_confidence is one of
    'structured' (has stats-ready player IDs) or 'search_only' (names only, no
    stats history - the goalscorer model cannot use these)."""
    af_map = conn.execute(
        "SELECT provider_team_id FROM team_provider_map WHERE team_id=? AND provider_name='api_football'", (team_id,)
    ).fetchone()
    if af_map:
        r = call_specific("api_football", "squads", team_id=af_map["provider_team_id"])
        if r.ok and r.data:
            count = 0
            for entry in r.data:
                for p in entry.get("players", []):
                    # None means the name was too ambiguous to attach to a
                    # person, and a player nobody could identify must not be
                    # counted as one that was added.
                    if _upsert_player(conn, p.get("name", "Unknown"), team_id,
                                      p.get("position"), "api_football", p.get("id")):
                        count += 1
            if count:
                conn.commit()
                return count, "structured"

    tsdb_id = _resolve_thesportsdb_team_id(conn, team_id, team_name)
    if tsdb_id:
        r = call_specific("thesportsdb", "squads", team_id=tsdb_id)
        if r.ok and r.data:
            count = skipped_staff = 0
            for p in r.data:
                name, position = p.get("strPlayer"), p.get("strPosition")
                if not name:
                    continue
                # Rosters include coaching staff, who obviously cannot score.
                if position and NON_PLAYING_ROLE_RE.search(position):
                    skipped_staff += 1
                    continue
                if _upsert_player(
                    conn, name, team_id, position, "thesportsdb",
                    p.get("idPlayer"), p.get("dateBorn"), p.get("strNationality"),
                ):
                    count += 1
            if count:
                conn.commit()
                if skipped_staff:
                    logger.info(f"{team_name}: skipped {skipped_staff} non-playing staff")
                return count, "structured"

    # No web-search tier on purpose - see the module docstring. An honest zero
    # beats filling the players table with league names and stadiums.
    return 0, "none"


def ingest_squads_for_upcoming_teams(hours_ahead: int = 336, max_teams: int = 25) -> dict:
    """Squads for teams with a fixture coming up, soonest first.

    Was restricted to `l.tier <= 2` within 48 hours, which selected 12 teams
    and left squads covering only 3% of fixtures inside the prediction window.
    Since the goalscorer model cannot rate a player it has never seen, that
    ceiling was also the ceiling on /goalscorers.

    The tier gate is gone: tier is a coverage-priority signal for FIXTURE
    ingestion, not a statement about whether a league's players matter. The
    window now matches the 14-day prediction horizon.

    Teams that already have players are skipped, so a run spends its budget on
    genuinely new squads instead of re-fetching ones it already has -
    previously every run re-processed the same 12 teams.

    `max_teams` is sized against TheSportsDB's 100/hour ceiling: a new team
    costs about two calls (one search to resolve the id, one for the roster),
    so 25 leaves headroom for the job's other work. Set to 45 during testing
    and the quota tracker correctly refused every call for the whole batch -
    the run returned zero squads in 13 seconds without touching the network,
    which is the guard behaving properly rather than a failure.
    """
    conn = get_connection()
    results = {}
    try:
        teams = conn.execute(
            """
            SELECT t.id, t.name, MIN(m.match_date) AS next_match
            FROM teams t
            JOIN matches m ON m.home_team_id = t.id OR m.away_team_id = t.id
            WHERE m.status = 'SCHEDULED'
              AND datetime(m.match_date) BETWEEN datetime('now') AND datetime('now', ?)
              AND NOT EXISTS (SELECT 1 FROM players p WHERE p.team_id = t.id AND p.is_active = 1)
            GROUP BY t.id
            ORDER BY next_match ASC
            LIMIT ?
            """,
            (f"+{hours_ahead} hours", max_teams),
        ).fetchall()
        for team in teams:
            try:
                count, confidence = ingest_squad_for_team(conn, team["id"], team["name"])
                results[team["name"]] = f"{count} players ({confidence})"
            except Exception as e:
                logger.warning(f"Squad ingestion failed for {team['name']}: {e}")
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print(ingest_squads_for_upcoming_teams())
