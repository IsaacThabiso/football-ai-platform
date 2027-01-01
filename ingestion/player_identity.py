"""One player is one row, and he is at one club at a time.

Five different ingesters write to `players` - squads, top scorers, per-match
stats, the Bzzoiro player feed and the monthly Kaggle dump - and each of them
used to decide for itself whether it had seen a player before. squads_ingestion
looked a player up by (team_id, normalized_name), which cannot match a man who
has moved, so every transfer produced a SECOND ROW rather than a move.

Measured 2026-08-20: 1,036 of 7,375 player rows were the same person under more
than one club. Harry Kane existed twice - id 193 at Bayern from football-data.org
and id 943 at Tottenham from the Kaggle dump written four days later - so the
goalscorer page offered him as a Spurs candidate, and his scoring record was
split across two ids, meaning neither one saw his real rate.

Two rules, and they are separate on purpose:

  WHO IS THIS?     resolve_player() - identity, never involving the team. A
                   player who moves is the same player.

  WHERE IS HE NOW? set_current_team() - the club, with a trust rule, because a
                   historical dataset must never overwrite a live squad sheet
                   just by being written later.

Ambiguity is recorded rather than guessed. There really are several footballers
called Nico González - this database holds one under five different clubs - so
where the evidence cannot separate them, the question goes to
entity_resolutions for a human instead of being answered by whichever row
happened to sort first.
"""

import json
import logging

from ingestion.common import normalize

logger = logging.getLogger(__name__)

# Sources that describe the PAST. Their squad lists are historically true and
# currently wrong, which is exactly the shape of the Harry Kane bug: the Kaggle
# dump is not incorrect that Kane once played for Tottenham, it is incorrect
# that he plays there now.
HISTORICAL_SOURCES = frozenset({"kaggle", "openfootball", "football_data_uk"})

# How much a provider's claim about a player's CURRENT club is worth. Only used
# to arbitrate disagreements; a source absent from here is treated as live and
# ordinary, because a new live provider should not need a code change to be
# believed over a historical dump.
CURRENT_TEAM_TRUST = {
    "bzzoiro": 0.90,
    "api_football": 0.90,
    "football_data_org": 0.85,
    "thesportsdb": 0.75,
    "kaggle": 0.20,
    "openfootball": 0.25,
    "football_data_uk": 0.25,
}
DEFAULT_TRUST = 0.70


def trust_for(source_provider: str | None) -> float:
    return CURRENT_TEAM_TRUST.get(source_provider or "", DEFAULT_TRUST)


def _external_ids(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _merge_external_id(raw: str | None, provider: str, provider_player_id: str | None) -> str | None:
    """Add this provider's id to the row's map, keeping every other provider's.

    The old code wrote a fresh single-entry object each time, so a player seen
    by three providers kept only whichever wrote last - and cross-provider
    identity, the one thing that could have linked the two Harry Kanes, was
    thrown away on every write.
    """
    if not provider_player_id:
        return raw
    ids = _external_ids(raw)
    ids[provider] = str(provider_player_id)
    return json.dumps(ids)


def resolve_player(conn, name: str, *, source_provider: str,
                   provider_player_id: str | None = None,
                   dob: str | None = None) -> tuple[int | None, str]:
    """Find the existing row for this person. Returns (player_id, how).

    Never considers the team. That is the whole point: a player at a new club is
    the same player, and keying identity on the club is what generated 1,036
    duplicates.

    Ordered strongest evidence first:

      external_id  The same provider using the same id for the same person.
                   As close to certain as this data gets.
      name+dob     Two sources agreeing on both. Only 16% of rows carry a date
                   of birth, so this resolves less than it looks like it should.
      name         Accepted ONLY when exactly one row bears that name. Two rows
                   sharing a name may be two people, and this function will not
                   pick one - see the caller's handling of "ambiguous".
    """
    if provider_player_id:
        wanted = str(provider_player_id)
        for row in conn.execute(
                "SELECT id, external_ids FROM players WHERE external_ids IS NOT NULL"):
            if _external_ids(row["external_ids"]).get(source_provider) == wanted:
                return row["id"], "external_id"

    norm = normalize(name)
    if dob:
        row = conn.execute(
            "SELECT id FROM players WHERE normalized_name=? AND date_of_birth=?", (norm, dob)
        ).fetchone()
        if row:
            return row["id"], "name+dob"

    rows = conn.execute(
        "SELECT id FROM players WHERE normalized_name=?", (norm,)).fetchall()
    if len(rows) == 1:
        return rows[0]["id"], "name"
    if len(rows) > 1:
        return None, "ambiguous"
    return None, "new"


def record_ambiguity(conn, name: str, source_provider: str, candidates: list[int]) -> None:
    """Log an identity this module refused to guess at, for a human to settle.

    entity_resolutions already exists for exactly this - it is where league and
    team identity questions go - so player identity joins them rather than
    getting a table of its own.
    """
    conn.execute(
        "INSERT INTO entity_resolutions (kind, query, context, resolved_value, confidence, "
        "evidence, source_provider) VALUES ('player_identity', ?, ?, NULL, NULL, ?, ?)",
        (name, f"{len(candidates)} existing rows share this name",
         f"candidate player ids: {', '.join(str(c) for c in sorted(candidates))}",
         source_provider),
    )


def set_current_team(conn, player_id: int, team_id: int, source_provider: str) -> str:
    """Point a player at his club now, keeping the history of where he was.

    Returns what happened: "unchanged", "moved", "first", or "refused".

    THE TRUST RULE. A historical source may not overwrite a club that a live
    source has already claimed. Without it the monthly Kaggle job would move
    Harry Kane back to Tottenham every month simply by running after the squad
    sweep - the same wrong answer, arriving later and therefore winning.

    A historical source may still fill in a club nobody has claimed yet, because
    a stale club is better than none for a player who would otherwise be
    invisible to the goalscorer page.
    """
    row = conn.execute(
        "SELECT team_id, source_provider FROM players WHERE id=?", (player_id,)).fetchone()
    if row is None:
        return "unchanged"
    current_team, current_source = row["team_id"], row["source_provider"]

    if current_team == team_id:
        _ensure_open_spell(conn, player_id, team_id, source_provider)
        return "unchanged"

    if current_team is not None and source_provider in HISTORICAL_SOURCES \
            and current_source not in HISTORICAL_SOURCES:
        logger.debug("refusing to move player %s to %s on %s's historical say-so "
                     "(currently %s from %s)",
                     player_id, team_id, source_provider, current_team, current_source)
        return "refused"

    if current_team is not None:
        conn.execute(
            "UPDATE player_team_history SET to_date=datetime('now') "
            "WHERE player_id=? AND to_date IS NULL", (player_id,))
    conn.execute(
        "UPDATE players SET team_id=?, source_provider=?, updated_at=datetime('now') WHERE id=?",
        (team_id, source_provider, player_id))
    _ensure_open_spell(conn, player_id, team_id, source_provider)
    return "moved" if current_team is not None else "first"


def _ensure_open_spell(conn, player_id: int, team_id: int, source_provider: str) -> None:
    """One open row per player, for the club he is at now."""
    row = conn.execute(
        "SELECT id, team_id FROM player_team_history WHERE player_id=? AND to_date IS NULL",
        (player_id,)).fetchone()
    if row and row["team_id"] == team_id:
        return
    if row:
        conn.execute("UPDATE player_team_history SET to_date=datetime('now') WHERE id=?",
                     (row["id"],))
    conn.execute(
        "INSERT OR IGNORE INTO player_team_history (player_id, team_id, source_provider, confidence) "
        "VALUES (?,?,?,?)", (player_id, team_id, source_provider, trust_for(source_provider)))


def upsert_player(conn, name: str, team_id: int | None, *, source_provider: str,
                  position: str | None = None, provider_player_id: str | None = None,
                  dob: str | None = None, nationality: str | None = None) -> int | None:
    """The single way a player row is created or updated. Returns the id, or
    None when identity was too ambiguous to act on.

    Every ingester goes through here so that "have I seen this person before" is
    answered the same way regardless of which feed is asking.
    """
    player_id, how = resolve_player(
        conn, name, source_provider=source_provider,
        provider_player_id=provider_player_id, dob=dob)

    if how == "ambiguous":
        candidates = [r["id"] for r in conn.execute(
            "SELECT id FROM players WHERE normalized_name=?", (normalize(name),))]
        record_ambiguity(conn, name, source_provider, candidates)
        return None

    if player_id is None:
        cur = conn.execute(
            "INSERT INTO players (name, normalized_name, team_id, position, date_of_birth, "
            "nationality, source_provider, external_ids) VALUES (?,?,?,?,?,?,?,?)",
            (name, normalize(name), team_id, position, dob, nationality, source_provider,
             _merge_external_id(None, source_provider, provider_player_id)))
        player_id = cur.lastrowid
        if team_id is not None:
            _ensure_open_spell(conn, player_id, team_id, source_provider)
        return player_id

    existing = conn.execute(
        "SELECT external_ids FROM players WHERE id=?", (player_id,)).fetchone()
    conn.execute(
        "UPDATE players SET position=COALESCE(?, position), "
        "date_of_birth=COALESCE(?, date_of_birth), nationality=COALESCE(?, nationality), "
        "external_ids=?, updated_at=datetime('now') WHERE id=?",
        (position, dob, nationality,
         _merge_external_id(existing["external_ids"] if existing else None,
                            source_provider, provider_player_id),
         player_id))
    if team_id is not None:
        set_current_team(conn, player_id, team_id, source_provider)
    return player_id
