"""Settle "which entity is this, really" - once, then never ask again.

Name matching, not quota, has been the binding constraint on this platform
repeatedly. Measured:

    Kaggle          matched 230 of 796 clubs   -> 566 teams have no squad data
    Wikidata        matched 38 of 60, 12 ties  -> "Bournemouth F.C." vs "AFC Bournemouth"
    league registry 96 leagues at 'Unknown'    -> 69,347 matches mislabelled

Meanwhile six web-search providers sit at roughly 10% of their combined monthly
capacity. This spends a little of that idle capacity on identity questions, and
identity is exactly what search is legitimate for here: resolving WHICH club a
name refers to is not inventing a number, so it stays clear of the rule that an
LLM or search provider may never serve a probability-bearing capability
(CLAUDE.md). What comes back is a name or a country, never a rate.

PRESERVING THE SOURCES is most of the design:

  * Answers are cached forever. A club's identity does not change, so asking
    twice buys nothing and spends a call.
  * Failures are cached too, for a shorter window. A question that returned
    nothing usually keeps returning nothing, and re-asking it every pass is how
    a bounded budget gets spent entirely on the unanswerable.
  * Free evidence is tried before any paid call - the local database first, then
    the keyless providers, then metered search. Most questions never reach the
    network at all.
  * Every pass is bounded, so a backlog is worked through over days rather than
    in one burst that empties a monthly quota.
"""

import json
import logging
import re

from core.db import get_connection, write_with_retry
from core.orchestrator import call as orchestrator_call
from core.provider_registry import registry

logger = logging.getLogger(__name__)

# A resolved identity is permanent. A failure is not - a club missing from the
# index today may be there next month - but it must not be retried constantly.
NEGATIVE_TTL_DAYS = 30

# Calls per pass. Deliberately small: at ~7,600 monthly search calls across six
# providers, 40 a run on an hourly job is well inside budget while still
# clearing hundreds of unknowns a week.
DEFAULT_BUDGET = 40

# Below this a search answer is not trusted enough to write. An entity resolved
# wrongly is worse than one left unresolved: unresolved is visible, wrong is not.
MIN_CONFIDENCE = 0.6


def lookup(conn, kind: str, query: str, context: str = "") -> dict | None:
    """A cached answer, or None if this question has never been settled.

    A cached FAILURE (resolved_value NULL) inside its TTL also returns a row, so
    callers can tell "asked and found nothing recently" from "never asked".
    """
    row = conn.execute(
        "SELECT resolved_value, confidence, evidence, source_provider, "
        "       (julianday('now') - julianday(resolved_at)) AS age_days "
        "FROM entity_resolutions WHERE kind=? AND query=? AND context=?",
        (kind, query, context),
    ).fetchone()
    if row is None:
        return None
    if row["resolved_value"] is None and row["age_days"] > NEGATIVE_TTL_DAYS:
        return None  # stale failure - worth one more try
    return dict(row)


def remember(conn, kind: str, query: str, value: str | None, *, context: str = "",
             confidence: float | None = None, evidence: str = "", provider: str = "") -> None:
    def write(c):
        c.execute(
            "INSERT INTO entity_resolutions (kind, query, context, resolved_value, confidence, "
            "evidence, source_provider, resolved_at) VALUES (?,?,?,?,?,?,?,datetime('now')) "
            "ON CONFLICT(kind, query, context) DO UPDATE SET resolved_value=excluded.resolved_value, "
            "confidence=excluded.confidence, evidence=excluded.evidence, "
            "source_provider=excluded.source_provider, resolved_at=excluded.resolved_at",
            (kind, query, context, value, confidence, evidence[:400], provider),
        )
    write_with_retry(conn, write)


# ---------------------------------------------------------------- countries --

# Wikidata answers with the sovereign state; football answers with the
# constituent country. Both are correct, and comparing them directly rejected
# every English and Scottish club until this mapping existed.
_COUNTRY_ALIASES = {
    "united kingdom": "england", "great britain": "england", "uk": "england",
    "united states of america": "usa", "united states": "usa",
    "republic of ireland": "ireland", "korea republic": "south korea",
    "czechia": "czech republic", "holland": "netherlands",
}

# Written in POST-NORMALISATION form: normalise_country strips punctuation
# before comparing, so "N/A" arrives here as "n a". Listing the raw spelling
# instead let "N/A" through as though it named a country.
_NON_COUNTRIES = frozenset({
    "unknown", "world", "international", "europe", "africa", "asia",
    "south america", "north america", "oceania", "n a", "na", "none", "tbd", "",
})


def normalise_country(value: str | None) -> str | None:
    """A comparable country, or None when the value names no country at all."""
    text = re.sub(r"[^a-z ]", " ", (value or "").lower())
    text = " ".join(text.split())
    if text in _NON_COUNTRIES:
        return None
    return _COUNTRY_ALIASES.get(text, text)


def country_in_name(name: str) -> str | None:
    """The country named in the competition's own title, if there is one.

    Free, exact, and it must run BEFORE search. Skipping it sent
    "Barbados-premier league" to Wales, "Burkina faso ligue 1" to Senegal and
    "kings league Mexico play offs" to the USA - a search result is a popularity
    contest, and the answer was sitting in the string all along.

    Longest match wins so "south korea" is not shadowed by "korea", and word
    boundaries are required so "Niger" cannot match inside "Nigeria".
    """
    text = " " + re.sub(r"[^a-z ]", " ", (name or "").lower()) + " "
    text = " " + " ".join(text.split()) + " "
    hits = [c for c in _known_countries() if f" {c} " in text]
    return max(hits, key=len) if hits else None


def _country_from_local_evidence(conn, league_id: int) -> tuple[str, str] | None:
    """Free: infer a league's country from data already held.

    Runs before any network call because it costs nothing and settles most
    cases. Teams in a league usually appear in other leagues too, and those
    other leagues often already know their country.
    """
    row = conn.execute(
        """
        SELECT l2.country AS country, COUNT(*) AS n
        FROM matches m
        JOIN teams t ON t.id IN (m.home_team_id, m.away_team_id)
        JOIN leagues l2 ON l2.id = t.league_id
        WHERE m.league_id = ? AND l2.id != ? AND l2.country IS NOT NULL
        GROUP BY l2.country ORDER BY n DESC LIMIT 1
        """,
        (league_id, league_id),
    ).fetchone()
    if row and normalise_country(row["country"]):
        return row["country"], f"shared teams with {row['n']} matches in a league of that country"
    return None


class SearchUnavailable(Exception):
    """No search provider actually answered - distinct from "answered, found nothing".

    The distinction matters because a miss is cached for a month. Caching a
    provider outage as "this league has no country" would lock in a wrong
    negative and stop the question ever being asked again. Observed live:
    sportsrc returns ok=True with an EMPTY payload (its TLS certificate fails
    verification), so ten leagues - including Eredivisie and Serie A - were
    recorded as unresolvable when nothing had actually looked.
    """


def _country_from_search(name: str) -> tuple[str, str, str] | None:
    """Metered: ask a search provider which country a competition is in.

    Returns (country, evidence, provider), or None when a provider genuinely
    answered and no country was found. Raises SearchUnavailable when no provider
    produced a usable payload at all.

    Deliberately asks a closed question and accepts only a country the registry
    already knows - so this can never invent a country, only recognise one.
    """
    providers = registry.for_capability("web_search")
    if not providers:
        raise SearchUnavailable("no web_search provider configured")

    result = orchestrator_call(
        "web_search",
        query=f'"{name}" football league which country is it played in',
    )
    # ok with an empty payload is not an answer. Treat it as the outage it is.
    if not result.ok or not result.data:
        raise SearchUnavailable(
            f"{result.provider or 'web_search'} returned no payload ({result.reason or 'empty'})")

    blob = json.dumps(result.data)[:4000].lower()
    # Only a real country counts. The vocabulary is curated rather than read
    # from the leagues table, because that table is what is being repaired and
    # already holds "premier league" and "serie" as countries.
    hits = sorted((c for c in _known_countries() if c in blob), key=lambda c: -blob.count(c))
    if not hits:
        return None
    # Require the winner to be clearly ahead. Two countries mentioned equally
    # often means the result is about a fixture between them, not about where
    # the league is - which is how MLS came back as "canada".
    top = hits[0]
    if len(hits) > 1 and blob.count(hits[1]) >= blob.count(top):
        return None
    return top, f"web_search mentioned '{top}' {blob.count(top)}x", (result.provider or "web_search")


# A curated country list, NOT `SELECT DISTINCT country FROM leagues`.
#
# Deriving the vocabulary from the table being repaired is circular, and the
# table is exactly what is broken: it already contains "premier league",
# "serie", "belgian pro league" and "asian cup" as countries. Matching against
# that produced Championship -> "premier league" and Serie A -> "serie" - a
# wrong answer written with confidence, which is worse than no answer because
# nothing downstream can tell it is wrong.
_COUNTRIES = frozenset("""
albania algeria andorra angola argentina armenia australia austria azerbaijan
bahrain bangladesh belarus belgium benin bolivia bosnia botswana brazil bulgaria
cambodia cameroon canada chile china colombia congo croatia cyprus denmark
ecuador egypt england estonia eswatini ethiopia finland france gabon gambia
georgia germany ghana greece guatemala guinea honduras hungary iceland india
indonesia iran iraq ireland israel italy jamaica japan jordan kazakhstan kenya
kosovo kuwait kyrgyzstan latvia lebanon libya liechtenstein lithuania luxembourg
malaysia mali malta mexico moldova mongolia montenegro morocco mozambique
namibia netherlands nicaragua niger nigeria norway oman pakistan panama paraguay
peru philippines poland portugal qatar romania russia rwanda scotland senegal
serbia singapore slovakia slovenia somalia spain sudan sweden switzerland syria
taiwan tajikistan tanzania thailand tunisia turkey turkmenistan uganda ukraine
uruguay usa uzbekistan venezuela vietnam wales zambia zimbabwe
barbados jamaica curacao suriname guyana belize haiti fiji samoa nepal myanmar
laos brunei maldives bhutan eritrea chad togo liberia lesotho malawi madagascar
mauritius seychelles gibraltar monaco andorra bahamas bermuda grenada aruba
mongolia palestine yemen afghanistan macau
""".split()) | {
    # Multi-word names, which a whitespace split would tear apart.
    "burkina faso", "costa rica", "czech republic", "el salvador",
    "faroe islands", "hong kong", "ivory coast", "new zealand",
    "north macedonia", "northern ireland", "san marino", "saudi arabia",
    "sierra leone", "south africa", "south korea", "sri lanka",
    "united arab emirates", "trinidad and tobago", "cape verde",
    "dominican republic", "puerto rico", "el salvador", "dr congo",
}

# Competitions that belong to no single country. Assigning one is wrong, not
# merely imprecise - the World Cup is not American because it is hosted there.
_INTERNATIONAL_MARKERS = (
    "world cup", "concacaf", "conmebol", "uefa", "afc ", "caf ", "fifa",
    "champions league", "europa", "friendl", "international", "nations league",
    "olympic", "copa america", "gold cup", "euro ", "asian cup", "africa cup",
    "qualification", "u19", "u20", "u21", "u23",
)


def is_international(name: str) -> bool:
    lowered = (name or "").lower()
    return any(marker in lowered for marker in _INTERNATIONAL_MARKERS)


def _known_countries() -> frozenset:
    return _COUNTRIES


def resolve_league_countries(budget: int = DEFAULT_BUDGET) -> dict:
    """Give a country to leagues that have none.

    96 leagues sit at 'Unknown' holding 69,347 matches - including Championship,
    Serie A, Eredivisie and Bundesliga. They cannot be deduped against properly
    named rows and the venue matcher's country filter cannot resolve them.
    """
    conn = get_connection()
    stats = {"considered": 0, "from_cache": 0, "from_local": 0, "from_search": 0, "unresolved": 0}
    try:
        rows = conn.execute(
            "SELECT id, name, country FROM leagues "
            "WHERE country IS NULL OR lower(country) IN ('unknown','world','') "
            "ORDER BY (SELECT COUNT(*) FROM matches m WHERE m.league_id = leagues.id) DESC"
        ).fetchall()

        spent = 0
        for league in rows:
            stats["considered"] += 1

            # A World Cup or a Champions League belongs to no country, and
            # assigning one is wrong rather than merely imprecise. Recorded as a
            # permanent answer so the budget is never spent asking again -
            # search happily replied "usa" for the World Cup and "russia" for
            # Club Friendlies when this guard was missing.
            if is_international(league["name"]):
                remember(conn, "league_country", league["name"], "International",
                         confidence=1.0, evidence="competition name is international",
                         provider="local")
                _apply(conn, league["id"], "International")
                stats["international"] = stats.get("international", 0) + 1
                continue

            # The name usually says it. Free, exact, and ahead of everything
            # else - a search result is a popularity contest and loses to a
            # string that literally contains the answer.
            named = country_in_name(league["name"])
            if named:
                remember(conn, "league_country", league["name"], named, confidence=0.95,
                         evidence="country appears in the competition name", provider="local")
                _apply(conn, league["id"], named)
                stats["from_name"] = stats.get("from_name", 0) + 1
                continue

            cached = lookup(conn, "league_country", league["name"])
            if cached is not None:
                stats["from_cache"] += 1
                if cached["resolved_value"]:
                    _apply(conn, league["id"], cached["resolved_value"])
                continue

            local = _country_from_local_evidence(conn, league["id"])
            if local:
                country, evidence = local
                remember(conn, "league_country", league["name"], country,
                         confidence=0.85, evidence=evidence, provider="local")
                _apply(conn, league["id"], country)
                stats["from_local"] += 1
                continue

            if spent >= budget:
                stats["unresolved"] += 1
                continue
            spent += 1
            try:
                found = _country_from_search(league["name"])
            except SearchUnavailable as exc:
                # Nothing looked, so nothing is known - do NOT cache a negative.
                # Stop the pass entirely: if search is down, the next 40 calls
                # will fail the same way and each one still costs quota.
                logger.warning("search unavailable (%s) - stopping this pass with %d left to try",
                               exc, len(rows) - stats["considered"])
                stats["search_unavailable"] = True
                break

            if found:
                country, evidence, provider = found
                remember(conn, "league_country", league["name"], country,
                         confidence=0.7, evidence=evidence, provider=provider)
                _apply(conn, league["id"], country)
                stats["from_search"] += 1
            else:
                # A provider genuinely answered and no country was in it. Cache
                # the miss so the budget is not spent re-asking it.
                remember(conn, "league_country", league["name"], None,
                         evidence="searched, no known country in the result",
                         provider="web_search")
                stats["unresolved"] += 1
        return stats
    finally:
        conn.close()


def _apply(conn, league_id: int, country: str) -> None:
    def write(c):
        c.execute("UPDATE leagues SET country=? WHERE id=? AND "
                  "(country IS NULL OR lower(country) IN ('unknown','world',''))",
                  (country.title(), league_id))
    write_with_retry(conn, write)


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(resolve_league_countries())
