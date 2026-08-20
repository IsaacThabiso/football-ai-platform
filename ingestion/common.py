"""Shared entity-resolution helpers used by every ingestion pipeline.

Centralizes team/league identity resolution (fuzzy match against the canonical
registries, falling back to inserting a new best-effort tier-3 league/team
when nothing matches) and match upserting, so this logic - and its cross-
provider dedup behaviour via match_provider_map - lives in exactly one place.
"""

import re
import sqlite3
import unicodedata

from core.db import get_connection


# Latin letters NFKD does NOT decompose, because the stroke or the ligature is
# part of the glyph rather than a combining mark sitting on top of one. NFKD
# leaves them intact, the regex below then sees a non-ASCII character and
# replaces it with a SPACE - so "Bodø" became "bod " and "Zagłębie" became
# "zag ebie", which match nothing and split a word in half besides.
#
# Measured on the live database before this map existed: 97 club names and 98
# player names normalized to something containing a hole, and six pairs that
# are plainly the same entity could never collide -
#
#     Bodø/Glimt / Bodo/Glimt          two club rows, one club
#     FC Nordsjælland / FC Nordsjaelland
#     Þróttur Vogar / Thróttur Vogar
#     Zagłębie Sosnowiec / Zaglebie Sosnowiec
#     Bartłomiej Wdowik / Bartlomiej Wdowik      two player rows, one player
#     Filip Jørgensen / Filip Jörgensen
#
# A duplicate club splits its own match history, so its form is computed from
# half its results (CLAUDE.md). This is that failure, reached through the
# alphabet.
#
# ß -> ss and æ -> ae rather than dropping a letter, because that is how the
# languages themselves transliterate: providers spell Großaspach either way.
_UNDECOMPOSED = {
    "ł": "l", "ø": "o", "đ": "d", "ħ": "h", "ð": "d", "þ": "th",
    "æ": "ae", "œ": "oe", "ß": "ss", "ı": "i", "ŋ": "n", "ŧ": "t",
    "Ł": "l", "Ø": "o", "Đ": "d", "Ħ": "h", "Ð": "d", "Þ": "th",
    "Æ": "ae", "Œ": "oe", "İ": "i", "Ŋ": "n", "Ŧ": "t",
}


def normalize(text: str) -> str:
    """Lowercase, transliterate accents, collapse everything else to spaces.

    The NFKD pass matters: without it accented characters were stripped to
    whitespace instead of folded to their base letter, so "Série A" became
    "s rie a" and could never match "serie a". That alone kept
    "Brazil: Campeonato Brasileiro Série A" and "Brazil: Serie A" as separate
    leagues, splitting one real fixture into two rows with different
    predictions.

    NFKD is not enough on its own, though - see _UNDECOMPOSED above for the
    letters it cannot take apart, and the six duplicate clubs and players that
    survived because of it.
    """
    folded = "".join(_UNDECOMPOSED.get(ch, ch) for ch in (text or ""))
    decomposed = unicodedata.normalize("NFKD", folded)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", ascii_only.lower()).strip()


def resolve_league(
    conn: sqlite3.Connection,
    country: str | None,
    name: str,
    provider_name: str,
    provider_league_id: str | None = None,
) -> int:
    if provider_league_id:
        row = conn.execute(
            "SELECT league_id FROM league_provider_map WHERE provider_name=? AND provider_league_id=?",
            (provider_name, str(provider_league_id)),
        ).fetchone()
        if row:
            return row["league_id"]

    norm_name = normalize(name)
    norm_country = normalize(country) if country else None

    # Country is a TIEBREAKER, not a gate. Filtering candidates by exact
    # country first - as this did - meant the name was never even compared
    # whenever two providers disagreed on the region taxonomy, which they
    # routinely do: API-Football files continental competitions under "World",
    # football-data.org under "Europe", Bzzoiro under "South America". The
    # result was a separate leagues row per provider for the same real
    # competition, and one fixture appearing 2-3 times on the dashboard with
    # different numbers. Some provider `country` values aren't countries at
    # all ("Group A", "Super League"), so gating on them is doubly unsafe.
    matched = _best_league_match(conn, norm_name, norm_country)
    if matched is not None:
        _remember_league_mapping(conn, matched, provider_name, provider_league_id)
        return matched

    # No confident match - register a new best-effort league entry (tier 3,
    # discovered via ingestion rather than the initial pasted-list parse).
    display_country = country or "Unknown"
    key = f"{norm_country or 'unknown'}|{norm_name}"
    existing = conn.execute("SELECT id FROM leagues WHERE normalized_key=?", (key,)).fetchone()
    if existing:
        league_id = existing["id"]
    else:
        cur = conn.execute(
            "INSERT INTO leagues (raw_name, country, name, display_name, normalized_key, tier, "
            "is_active, notes) VALUES (?,?,?,?,?,?,1,?)",
            (name, display_country, name, f"{display_country}: {name}", key, 3,
             f"discovered via {provider_name} ingestion"),
        )
        league_id = cur.lastrowid
        conn.execute(
            "INSERT OR IGNORE INTO league_refresh_state (league_id, coverage_status) VALUES (?, 'covered')",
            (league_id,),
        )
    _remember_league_mapping(conn, league_id, provider_name, provider_league_id)
    return league_id


# Words that make a competition a DIFFERENT competition, not a spelling
# variant. Without these, "UEFA women's Champions League", "Nasjonal U19
# Champions League" and the men's Champions League all collapse into one -
# caught by the merge script's dry run before any data was touched.
_QUALIFIER_WORDS = frozenset({
    "women", "womens", "w", "female", "feminine", "feminina",
    "u15", "u16", "u17", "u18", "u19", "u20", "u21", "u23", "youth", "junior", "juniores",
    "reserve", "reserves", "res", "ii", "b",
    "qualification", "qualifying", "qualifiers", "preliminary", "playoff", "playoffs",
})


def _qualifiers(norm_name: str) -> frozenset[str]:
    return frozenset(w for w in norm_name.split() if w in _QUALIFIER_WORDS)


def _canonical_alias(norm_name: str) -> str:
    """Fold provider-specific spellings of one competition onto a shared key.

    Providers name the same tournament differently ("UEFA Europa Conference
    League" / "Conference League", "CONMEBOL Sudamericana" / "Copa
    Sudamericana"). Substring matching alone can't equate those - neither
    contains the other - so the known families are declared explicitly rather
    than guessed by fuzzy distance, which would merge genuinely different
    competitions.

    Markers match WHOLE WORDS. Matching substrings folded a Swiss "super
    league championship group" into the Champions League, because
    "championship" contains "champions".
    """
    words = set(norm_name.split())
    for canonical, markers in _LEAGUE_ALIASES:
        if all(m in words for m in markers):
            # Carry qualifiers into the key so a women's or U19 edition of a
            # competition never folds onto the senior men's one.
            suffix = "".join(f" {q}" for q in sorted(_qualifiers(norm_name)))
            return canonical + suffix
    return norm_name


# (canonical key, all marker WORDS that must appear in the normalized name).
# Ordered most specific first - "europa conference" must win before "europa".
_LEAGUE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("uefa conference league", ("conference", "league")),
    ("uefa europa league", ("europa", "league")),
    ("uefa champions league", ("champions", "league")),
    ("copa sudamericana", ("sudamericana",)),
    ("copa libertadores", ("libertadores",)),
    ("club friendlies", ("friendlies",)),
)


def _best_league_match(conn: sqlite3.Connection, norm_name: str, norm_country: str | None) -> int | None:
    """Best existing league for this name, or None.

    Country no longer GATES the name comparison (that was the duplication bug),
    but a country conflict still vetoes anything short of a continental-alias
    match. Without that veto the containment rule over-merges: "Bhutan Premier
    League Reserve Cup" contains "Premier League" and would silently become
    England's top flight. Continental competitions are exempt precisely because
    providers file them under irreconcilable regions ("World"/"Europe"/"South
    America"), so there is no country to agree on.
    """
    alias = _canonical_alias(norm_name)
    is_continental = alias != norm_name
    qualifiers = _qualifiers(norm_name)
    best_id, best_score = None, 0

    for row in conn.execute("SELECT id, name, country FROM leagues").fetchall():
        candidate = normalize(row["name"])
        candidate_alias = _canonical_alias(candidate)
        candidate_country = normalize(row["country"] or "")

        # A women's, youth or reserve edition is a different competition, not a
        # spelling variant - this guard applies to every match type, so
        # "Serie A Women" can never fold onto "Serie A".
        if _qualifiers(candidate) != qualifiers:
            continue

        # "unknown" is this module's own placeholder for a league discovered
        # without a country (see the insert below), not a real country - so it
        # must not veto a match the way a genuine mismatch does. Otherwise the
        # placeholder row we created ourselves blocks the properly-attributed
        # version arriving later from another provider.
        countries_known = bool(
            norm_country and candidate_country
            and norm_country != "unknown" and candidate_country != "unknown"
        )
        countries_conflict = countries_known and norm_country != candidate_country

        if candidate_alias == alias and (is_continental or candidate_alias != candidate):
            score = 4          # same competition family, different spellings
        elif countries_conflict:
            continue           # domestic leagues must agree on country
        elif candidate == norm_name:
            score = 3          # identical name
        elif norm_name and (norm_name in candidate or candidate in norm_name):
            score = 2          # one contains the other
        else:
            continue

        if countries_known and not countries_conflict:
            score += 1         # corroboration, not a requirement

        if score > best_score:
            best_id, best_score = row["id"], score

    return best_id


def _remember_league_mapping(conn, league_id, provider_name, provider_league_id):
    if provider_league_id is None:
        return
    conn.execute(
        "INSERT INTO league_provider_map (league_id, provider_name, provider_league_id, confidence, last_verified_at) "
        "VALUES (?,?,?,?,datetime('now')) "
        "ON CONFLICT(league_id, provider_name) DO UPDATE SET last_verified_at=datetime('now')",
        (league_id, provider_name, str(provider_league_id), "guessed"),
    )


# Names that describe a SLOT in a draw rather than a club. Providers publish a
# cup bracket before the ties are decided - "Winner Match 16 vs Winner Match 14"
# - and those strings arrived here as team names like any other.
#
# The cost was not the seven junk rows. It was that the provider later attached
# a RESULT to the stub instead of replacing the names, so the database held
# "Winner Match 16 0-1 Winner Match 14" as a finished match, and the platform
# spent real work on it: 90 odds rows, 128 predictions and 151 research
# findings, on a fixture whose participants were unknown. Those scores are
# unattributable - no club can be credited with them - so they are not thin
# data, they are no data wearing a match's clothes.
#
# Matched on the whole normalized name, never a substring: "Winners FC" and
# "Racing Club de Lens" are real clubs, and a loose rule here silently discards
# fixtures that matter.
# `\s*\d+` rather than a word boundary after the round marker: brackets are
# written "QF1" as often as "QF 1", and normalize() does not split letters from
# digits, so `qf\b` cannot match "qf1" - the digit is a word character. The
# number is required, which is also what keeps "Winners FC" out: that has no
# round to point at.
_PLACEHOLDER_TEAM_RE = re.compile(
    r"^(?:"
    r"(?:winner|loser|runner up|runners up)(?:\s+of)?\s+(?:match|game|tie|qf|sf|r)\s*\d+.*"
    r"|(?:winner|loser)\s+(?:group|grp)\s+\w+"
    r"|match\s*\d+|qualifier\s*\d+|winner\s*\d+|loser\s*\d+"
    r"|tbd|tba|to be (?:decided|confirmed|announced)|bye|unknown|n a"
    r")$"
)


def is_placeholder_team(name: str) -> bool:
    """Whether this names a bracket slot rather than a club."""
    return bool(_PLACEHOLDER_TEAM_RE.match(normalize(name)))


class PlaceholderTeam(ValueError):
    """Raised rather than returned, so a caller cannot mistake it for an id.

    Returning None would make every call site responsible for remembering to
    check, and the failure of forgetting is silent - a match row pointing at
    team 0, or at whatever the next statement inserted.
    """


def resolve_team(
    conn: sqlite3.Connection,
    name: str,
    league_id: int | None,
    provider_name: str,
    provider_team_id: str | None = None,
) -> int:
    if is_placeholder_team(name):
        raise PlaceholderTeam(f"{name!r} names a draw slot, not a club")
    if provider_team_id:
        row = conn.execute(
            "SELECT team_id FROM team_provider_map WHERE provider_name=? AND provider_team_id=?",
            (provider_name, str(provider_team_id)),
        ).fetchone()
        if row:
            return row["team_id"]

    norm_name = normalize(name)

    # League is a PREFERENCE, not a filter. Restricting candidates to
    # `WHERE league_id=?` meant a club that already existed under a different
    # competition could never be found - so Bayern München accumulated four
    # separate rows (Bundesliga, Champions League, cup, friendlies), each
    # holding a slice of its history. ~30% of the teams table was duplicates,
    # which is why recent-form lookups came back empty for clubs that plainly
    # had recent matches.
    #
    # The old fallback was also dead code: it compared lower(name) against an
    # already-NORMALIZED string, so "fc bayern münchen" never equalled
    # "fc bayern munchen", and it only ran when the league had no teams at all.
    qualifiers = _qualifiers(norm_name)
    best_id = None
    for c in conn.execute("SELECT id, name, league_id FROM teams").fetchall():
        if normalize(c["name"]) != norm_name:
            continue
        # A women's/youth/reserve side is a different team, not a spelling of
        # the senior one - "Barcelona W" must never fold onto "Barcelona".
        if _qualifiers(normalize(c["name"])) != qualifiers:
            continue
        if league_id and c["league_id"] == league_id:
            best_id = c["id"]
            break          # same league is the strongest signal - take it
        if best_id is None:
            best_id = c["id"]

    if best_id is not None:
        _remember_team_mapping(conn, best_id, provider_name, provider_team_id)
        return best_id

    cur = conn.execute("INSERT INTO teams (name, league_id) VALUES (?,?)", (name, league_id))
    team_id = cur.lastrowid
    _remember_team_mapping(conn, team_id, provider_name, provider_team_id)
    return team_id


def _remember_team_mapping(conn, team_id, provider_name, provider_team_id):
    if provider_team_id is None:
        return
    conn.execute(
        "INSERT INTO team_provider_map (team_id, provider_name, provider_team_id, confidence, last_verified_at) "
        "VALUES (?,?,?,?,datetime('now')) "
        "ON CONFLICT(team_id, provider_name) DO UPDATE SET last_verified_at=datetime('now')",
        (team_id, provider_name, str(provider_team_id), "guessed"),
    )


def upsert_match(
    conn: sqlite3.Connection,
    league_id: int,
    home_team_id: int,
    away_team_id: int,
    match_date: str,
    status: str,
    provider_name: str,
    provider_match_id: str,
    season: str | None = None,
    home_score: int | None = None,
    away_score: int | None = None,
    home_score_ht: int | None = None,
    away_score_ht: int | None = None,
    raw_data: str | None = None,
) -> int:
    existing = conn.execute(
        "SELECT match_id FROM match_provider_map WHERE provider_name=? AND provider_match_id=?",
        (provider_name, str(provider_match_id)),
    ).fetchone()

    if existing:
        match_id = existing["match_id"]
        conn.execute(
            "UPDATE matches SET status=?, home_score=?, away_score=?, home_score_ht=?, away_score_ht=?, "
            "raw_data=?, updated_at=datetime('now') WHERE id=?",
            (status, home_score, away_score, home_score_ht, away_score_ht, raw_data, match_id),
        )
        return match_id

    # Fuzzy fallback: same league/teams/date (+-1 day) already ingested by a
    # different provider - update that row and add this provider's mapping,
    # rather than creating a duplicate match.
    fuzzy = conn.execute(
        "SELECT id FROM matches WHERE league_id=? AND home_team_id=? AND away_team_id=? "
        "AND date(match_date) BETWEEN date(?, '-1 day') AND date(?, '+1 day')",
        (league_id, home_team_id, away_team_id, match_date, match_date),
    ).fetchone()

    if fuzzy:
        match_id = fuzzy["id"]
        conn.execute(
            "UPDATE matches SET status=?, home_score=?, away_score=?, home_score_ht=?, away_score_ht=?, "
            "updated_at=datetime('now') WHERE id=?",
            (status, home_score, away_score, home_score_ht, away_score_ht, match_id),
        )
    else:
        cur = conn.execute(
            "INSERT INTO matches (league_id, season, home_team_id, away_team_id, match_date, status, "
            "home_score, away_score, home_score_ht, away_score_ht, primary_source, raw_data) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (league_id, season, home_team_id, away_team_id, match_date, status,
             home_score, away_score, home_score_ht, away_score_ht, provider_name, raw_data),
        )
        match_id = cur.lastrowid

    conn.execute(
        "INSERT OR IGNORE INTO match_provider_map (match_id, provider_name, provider_match_id) VALUES (?,?,?)",
        (match_id, provider_name, str(provider_match_id)),
    )
    return match_id
