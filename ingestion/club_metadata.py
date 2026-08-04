"""Stadium and club reference data from Wikidata.

Why: no football provider configured here supplies stadium coordinates, and
without them a travel-distance feature and a weather lookup are both impossible.
Capacity and surface come along in the same query.

The risk is not the fetch, it is picking the wrong entity. A search for
"Liverpool F.C." returns the Montevideo club, the reserves side and an amateur
club of the same name alongside the one we want, so this reuses the matcher
built for football-data.co.uk - every distinctive word must be accounted for,
qualifiers must agree, and a tie is refused rather than guessed. A wrong stadium
is low-harm compared with a wrong result, but it would still put a match 9,000km
from where it is played.

Everything written records how confidently it was matched, so a loose match is
distinguishable from an exact one instead of silently looking equally good.
"""

import logging

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.common import _qualifiers, normalize
from ingestion.football_data_import import _config as _fduk_config
from ingestion.football_data_import import _pair_match, _tokens

logger = logging.getLogger(__name__)

PROVIDER = "wikidata"

# Wikidata labels carry markers the registry's qualifier list does not know
# about, and every one of them denotes a DIFFERENT side of the same club.
_REJECT_LABEL_MARKERS = (
    "reserves", "academy", "youth", "women", "ladies", "feminine",
    "u21", "u23", "u19", "u18", "b team", "ii", "futsal", "esports",
)


def _looks_like_another_side(label: str) -> bool:
    lowered = (label or "").lower()
    return any(marker in lowered for marker in _REJECT_LABEL_MARKERS)


# Values in leagues.country that name no country at all. `teams.league_id` points
# at whichever league first created the team, and for a great many clubs that is
# "Club Friendlies" - whose country is 'World'. Filtering Wikidata on that
# rejected every candidate: measured on the first live pass, 'Norwich City',
# 'Ipswich Town', 'Bristol City' and 'Paris Saint-Germain' all carried 'World'
# and all four were discarded. Only 'unknown' and '' were being skipped here.
_NON_COUNTRIES = frozenset({"unknown", "world", "international", "europe", "africa",
                            "asia", "south america", "north america", "n/a", ""})

# Wikidata's P17 country for a British club is the sovereign state, so every
# English, Scottish, Welsh and Northern Irish club answers 'United Kingdom'
# while the league registry - correctly, for football - says 'England'. Compared
# directly, that mismatch silently rejected all 19 English leagues plus the
# Scottish ones, which is most of the clubs this project actually predicts.
_COUNTRY_ALIASES = {
    "england": "united kingdom", "scotland": "united kingdom",
    "wales": "united kingdom", "northern ireland": "united kingdom",
    "great britain": "united kingdom", "uk": "united kingdom",
    "usa": "united states of america", "united states": "united states of america",
}


def _country_key(value: str | None) -> str | None:
    """A comparable country, or None when the value names no country.

    None means "do not filter on this" rather than "filter for nothing" - the
    distinction the previous check lost.
    """
    normalized = normalize(value or "")
    if normalized in _NON_COUNTRIES:
        return None
    return _COUNTRY_ALIASES.get(normalized, normalized)


def _to_int(value):
    try:
        return int(float(str(value).replace(",", "").strip()))
    except (TypeError, ValueError):
        return None


def _to_float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def choose_entity(team_name: str, country: str | None, candidates: list[dict]) -> tuple[dict | None, str]:
    """Best Wikidata candidate for a registry team, or (None, reason).

    Country is a strong filter here in a way it is not elsewhere in this
    codebase: Wikidata's country is authoritative, unlike the provider-supplied
    values that made country unusable for league matching.
    """
    cfg = _fduk_config()
    noise = frozenset(cfg.get("noise_tokens") or [])
    aliases = cfg.get("token_aliases") or {}

    query_tokens = _tokens(team_name, noise, aliases)
    query_quals = _qualifiers(normalize(team_name))
    if not query_tokens:
        return None, "team name has no distinctive tokens"

    query_country = _country_key(country)

    scored = []
    # Which filter discarded each candidate, so a rejection says what actually
    # happened. Every one of these used to report "no candidate accounted for
    # every distinctive word", which sent the first investigation of this
    # straight at the token matcher when the real cause was the country check.
    rejected: dict[str, int] = {}
    for candidate in candidates:
        label = candidate.get("club_label") or ""
        if _looks_like_another_side(label) and not _looks_like_another_side(team_name):
            rejected["a different side of the club"] = rejected.get("a different side of the club", 0) + 1
            continue
        if _qualifiers(normalize(label)) != query_quals:
            rejected["qualifiers disagree"] = rejected.get("qualifiers disagree", 0) + 1
            continue
        cand_country = _country_key(candidate.get("country"))
        if query_country and cand_country and cand_country != query_country:
            key = f"country {candidate.get('country')!r} != {country!r}"
            rejected[key] = rejected.get(key, 0) + 1
            continue
        cand_tokens = _tokens(label, noise, aliases)
        score, unmatched = _pair_match(query_tokens, cand_tokens)
        # Same rule as the football-data.co.uk matcher: a distinctive word left
        # unaccounted for means these are different clubs.
        if not score or unmatched:
            rejected["unmatched words"] = rejected.get("unmatched words", 0) + 1
            continue
        # Prefer a candidate that actually carries a venue - an entity with no
        # stadium tells us nothing, so between two equal names take the useful one.
        scored.append((score, 1 if candidate.get("venue_name") else 0,
                       -abs(len(cand_tokens) - len(query_tokens)), candidate))

    if not scored:
        detail = ", ".join(f"{n}x {why}" for why, n in sorted(rejected.items(), key=lambda kv: -kv[1]))
        return None, f"no candidate survived ({detail})" if detail else "no candidates returned"
    scored.sort(key=lambda row: row[:3], reverse=True)
    if len(scored) > 1 and scored[0][:3] == scored[1][:3]:
        return None, (f"tie between {scored[0][3].get('club_label')!r} and "
                      f"{scored[1][3].get('club_label')!r}")
    return scored[0][3], "matched"


def _store_venue(conn, candidate: dict) -> int | None:
    if not candidate.get("venue_name"):
        return None
    conn.execute(
        "INSERT INTO venues (name, city, country, capacity, surface, latitude, longitude, "
        "opened, wikidata_id, source_provider, source_confidence) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(wikidata_id) DO UPDATE SET "
        "  name=excluded.name, city=excluded.city, country=excluded.country, "
        "  capacity=excluded.capacity, surface=excluded.surface, "
        "  latitude=excluded.latitude, longitude=excluded.longitude, "
        "  fetched_at=datetime('now')",
        (candidate["venue_name"], candidate.get("city"), candidate.get("country"),
         _to_int(candidate.get("capacity")), candidate.get("surface"),
         _to_float(candidate.get("latitude")), _to_float(candidate.get("longitude")),
         (candidate.get("opened") or "")[:10] or None,
         candidate.get("venue_wikidata_id"), PROVIDER, "matched"),
    )
    row = conn.execute("SELECT id FROM venues WHERE wikidata_id=?",
                       (candidate.get("venue_wikidata_id"),)).fetchone()
    return row["id"] if row else None


def refresh_club_metadata(limit: int = 60, only_missing: bool = True) -> dict:
    """Attach venue data to teams that play in the prediction window.

    Bounded per run and ordered by how much the club actually matters (fixture
    count), so a single pass spends its budget on clubs we predict rather than
    on the long tail of historical opponents.
    """
    conn = get_connection()
    stats = {"considered": 0, "matched": 0, "venues": 0, "ambiguous": 0, "no_candidates": 0}
    try:
        where = "AND t.venue_id IS NULL" if only_missing else ""
        teams = conn.execute(
            f"""SELECT t.id, t.name, l.country,
                       (SELECT COUNT(*) FROM matches m
                        WHERE m.home_team_id=t.id OR m.away_team_id=t.id) AS n
                FROM teams t LEFT JOIN leagues l ON l.id = t.league_id
                WHERE 1=1 {where}
                ORDER BY n DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    finally:
        conn.close()

    for team in teams:
        stats["considered"] += 1
        result = call_specific(PROVIDER, "reference_info", club_name=team["name"])
        if not result.ok or not result.data:
            stats["no_candidates"] += 1
            continue
        candidate, reason = choose_entity(team["name"], team["country"], result.data)
        if candidate is None:
            stats["ambiguous"] += 1
            logger.info("wikidata: %r not resolved - %s", team["name"], reason)
            continue

        # Connection opened per team, AFTER the network call. Holding a write
        # transaction across a request is what produced "database is locked"
        # five separate times in this codebase.
        conn = get_connection()
        try:
            venue_id = _store_venue(conn, candidate)
            conn.execute("UPDATE teams SET wikidata_id=?, venue_id=COALESCE(?, venue_id) WHERE id=?",
                         (candidate.get("wikidata_id"), venue_id, team["id"]))
            conn.commit()
        finally:
            conn.close()
        stats["matched"] += 1
        if venue_id:
            stats["venues"] += 1
    return stats


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    logging.basicConfig(level=logging.INFO)
    print(refresh_club_metadata(limit=10))
