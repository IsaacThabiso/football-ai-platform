"""League Discovery: find the competitions we hold no data for, and work out
who can actually supply them.

The gap, measured 2026-08-06: of 405 active leagues, **250 hold no matches at
all** and only 145 have any provider mapping. A league with no provider mapping
cannot be refreshed by anything - `fixture_discovery` targets leagues through
`league_provider_map`, so a league missing from that table is invisible to it
forever. This agent exists to fill that table.

What it can actually reach, checked live rather than assumed:

    bzzoiro        77 leagues in its catalogue, 74 already mapped - exhausted
    api_football   1,000+ leagues, and the ONLY realistic catalogue - but the
                   account is currently suspended (see below)
    thesportsdb    free `123` key caps every query at 5 alphabetical results;
                   an England query returns Isthmian League divisions and not
                   the Premier League

So this agent is honest about being supply-limited. It maps what the reachable
catalogues can match, and for everything else it records WHY, which is the
difference between "we tried and nobody carries this" and silence.

Search providers are used for IDENTIFICATION ONLY - to learn a league's real
name, country and whether it is currently running. They never create a fixture
or a result. That is the CLAUDE.md hard rule: an `llm_narrative` or `web_search`
provider may never serve a probability-bearing capability, and `fixtures` is one.
A league confirmed by search still needs a real data provider before a single
match is stored, and this agent will say so rather than quietly inventing one.
"""

import logging

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection
from core.orchestrator import call, call_specific
from ingestion.common import normalize

logger = logging.getLogger(__name__)

# Countries examined per run. Each costs one catalogue call per provider, and
# the unmapped leagues are grouped by country so one call can resolve several.
MAX_COUNTRIES_PER_RUN = 8

# Search lookups per run. Metered providers, and identification is the least
# urgent thing here - a name is worth far less than a mapping.
MAX_SEARCHES_PER_RUN = 5

# A wrong mapping is far worse than no mapping: it files one competition's
# fixtures under another, and nothing downstream can tell. The first version of
# this matcher produced exactly that, and the failures are why every rule below
# exists:
#
#   England: league 1        -> bzzoiro "Ligue 1"                   100%
#   Norway: 1.division       -> bzzoiro "Ligue 1"                   100%
#   Npl south Australia      -> "Australia New South Wales NPL"     100%
#   NPL Queensland Women     -> "NPL Queensland"                     67%
#   FNL 2 - Division B - Gp2 -> "Russia FNL 2 Division A Gold Gp 2"  75%
#
# Nothing there is a near miss to be tuned away; each is a different missing
# constraint. Four now apply, and a candidate must satisfy all of them.

# 1. How much of OUR name the candidate must cover. Asymmetric, because
#    provider names are more decorated ("Brazilian Campeonato Acreano" for our
#    "Acreano") and should not be punished for the extra words.
MIN_TOKEN_OVERLAP = 0.6

# 2. ...but extra words cannot be free either, or "NPL south Australia" matches
#    "Australia New South Wales NPL" - every one of our tokens is present and
#    the two extra tokens are what make it a different competition. Jaccard
#    counts those against the candidate.
MIN_JACCARD = 0.6

# Words too generic to identify a competition on their own. Removed from the
# similarity score - but see _discriminators(): what makes "League One" and
# "Ligue 1" different is the number, not the word, and the number is kept.
_STOPWORDS = {"league", "liga", "ligue", "championship", "campeonato", "division",
              "divisjon", "football", "soccer", "cup", "copa", "serie", "the",
              "of", "de", "da", "do", "group", "grupo", "torneo", "primera"}

# 3. Parts that MUST match exactly rather than merely overlap: tier numbers and
#    letters, gender, age group, and compass qualifiers. These are usually the
#    only difference between two real, separate competitions.
_GENDER_AGE = {"women", "womens", "female", "feminine", "feminino", "ladies",
               "u15", "u16", "u17", "u18", "u19", "u20", "u21", "u23", "youth",
               "reserve", "reserves", "b"}
_COMPASS = {"north", "northern", "south", "southern", "east", "eastern",
            "west", "western", "central"}


def _tokens(name: str) -> set[str]:
    """Distinctive words only - no stopwords, no discriminators."""
    return {t for t in normalize(name).split()
            if t and t not in _STOPWORDS and t not in _discriminators(name)}


def _discriminators(name: str) -> set[str]:
    """The parts that must be identical for two names to be the same league.

    Tier markers ("1", "2", "a", "b"), gender and age ("women", "u20"), and
    compass qualifiers ("north"). A difference in any of these is a different
    competition, however similar the rest of the name reads.
    """
    out = set()
    for token in normalize(name).split():
        if token.isdigit() or (len(token) == 1 and token.isalpha()):
            out.add(token)
        elif token in _GENDER_AGE or token in _COMPASS:
            out.add(token)
    return out


def _without_country(tokens: set[str], country: str | None) -> set[str]:
    """Drop the country from a name's tokens before scoring it.

    Catalogues prefix the country - "Russia FNL 2 Division B", "Norwegian 1.
    Divisjon", "Australia ACT NPL" - while our own names do not, because the
    country is already its own column. Counting it made the candidate look
    padded and sank the Jaccard score: "FNL 2 Division B Group 2" against
    "Russia FNL 2 Division B Group 2" scored 0.5 and was rejected.

    Matched on a four-character prefix so adjectival forms go too (Norway ->
    Norwegian, Brazil -> Brazilian, England -> English). Ambiguous prefixes like
    Australia/Austria are harmless here because _same_country() has already
    established the two names refer to the same country.
    """
    if not country:
        return tokens
    stem = normalize(country)[:4]
    if len(stem) < 4:
        return tokens
    return {t for t in tokens if not t.startswith(stem)}


def name_similarity(ours: str, theirs: str, country: str | None = None,
                    country_confirmed: bool = False) -> float:
    """0.0 unless every constraint holds, otherwise the coverage score.

    Returns a single number so callers stay simple, but it is a gate rather
    than a gradient: anything that fails a constraint scores zero and can never
    be the best match.
    """
    if _discriminators(ours) != _discriminators(theirs):
        return 0.0

    mine = _without_country(_tokens(ours), country)
    yours = _without_country(_tokens(theirs), country)

    # 4. At least one distinctive word - OR a country both sides state and
    #    agree on. Plenty of real league names carry no distinctive word at all
    #    ("1. Divisjon", "Serie B"); what identifies those is the country, not
    #    the name. So a generic name may match only when the country is
    #    positively confirmed on both sides, never when one side is silent.
    #
    #    Without this clause "league 1" reduces to a bare tier number and
    #    matches any first division on the planet, which is exactly how
    #    England's League One became France's Ligue 1.
    if not mine or not yours:
        return 1.0 if (country_confirmed and _discriminators(ours)) else 0.0

    coverage = len(mine & yours) / len(mine)
    jaccard = len(mine & yours) / len(mine | yours)
    if coverage < MIN_TOKEN_OVERLAP or jaccard < MIN_JACCARD:
        return 0.0
    return coverage


def _same_country(ours: str | None, theirs: str | None) -> bool:
    """Countries must agree when the catalogue states one.

    An entry with no country is allowed through - Bzzoiro files continental
    competitions under "Africa" or "Europe" - but two DIFFERENT countries is an
    immediate no, which alone would have stopped the England/France match.
    """
    if not ours or not theirs:
        return True
    a, b = normalize(ours), normalize(theirs)
    return a == b or a in b or b in a


def unmapped_leagues(conn, limit_countries: int = MAX_COUNTRIES_PER_RUN) -> dict[str, list[dict]]:
    """Active leagues with no provider mapping, grouped by country.

    Ordered by how many leagues a country is missing, so one catalogue call
    resolves as many as possible. Leagues with no country are excluded: a
    catalogue is searched BY country, so without one there is nothing to ask.
    """
    rows = conn.execute(
        """
        SELECT l.id, l.display_name, l.name, l.country,
               (SELECT COUNT(*) FROM matches m WHERE m.league_id = l.id) AS matches
        FROM leagues l
        WHERE l.is_active = 1
          AND l.country IS NOT NULL AND l.country != ''
          AND LOWER(l.country) NOT IN ('unknown', 'world', 'international')
          AND NOT EXISTS (SELECT 1 FROM league_provider_map p WHERE p.league_id = l.id)
        ORDER BY l.country
        """
    ).fetchall()

    by_country: dict[str, list[dict]] = {}
    for r in rows:
        by_country.setdefault(r["country"], []).append(dict(r))

    ranked = sorted(by_country.items(), key=lambda kv: len(kv[1]), reverse=True)
    return dict(ranked[:limit_countries])


def _bzzoiro_catalogue() -> list[dict]:
    """Every league Bzzoiro publishes. One call, reused for all countries."""
    r = call_specific("bzzoiro", "leagues", limit=500)
    if not r.ok or not r.data:
        return []
    data = r.data
    entries = data.get("results", []) if isinstance(data, dict) else data
    return [{"id": e.get("id"), "name": e.get("name"), "country": e.get("country")}
            for e in entries if e.get("id") and e.get("name")]


def _thesportsdb_catalogue(country: str) -> list[dict]:
    """Soccer leagues TheSportsDB lists for one country.

    Includes `strLeagueAlternate`, which is what makes a match possible at all -
    our "Catarinense 2" will never equal "Brazil Serie D" but may well equal an
    alternate spelling.
    """
    from core.orchestrator import _clients

    client = _clients.get("thesportsdb")
    if client is None:
        return []
    try:
        data = client._request(
            "GET", client._key_path(f"/search_all_leagues.php?c={country}&s=Soccer"))
    except Exception as e:  # noqa: BLE001 - a catalogue miss must not kill the run
        logger.debug("thesportsdb catalogue failed for %s: %s", country, e)
        return []

    out = []
    for e in (data or {}).get("countries") or []:
        if not e.get("idLeague") or not e.get("strLeague"):
            continue
        out.append({"id": e["idLeague"], "name": e["strLeague"],
                    "alternates": e.get("strLeagueAlternate") or "", "country": country})
    return out


def is_strong(ours: str, theirs: str, country: str | None) -> bool:
    """Did the two names agree on a real word, rather than only on a country?

    Only a strong match is written automatically. The country-confirmed path in
    name_similarity() accepts names that reduce to nothing distinctive, and two
    live examples show why that must not be trusted with a write:

      "Division 2 - Group 2" matched "Norwegian Second Division Group 1",
      because its alternate spelling is "2. divisjon" - which drops the group
      number, the only thing distinguishing the two competitions.

      "Primera B" matched "Argentina Primera B Metropolitana", when Argentina
      also runs Primera B Nacional. Same country, same tier letter, different
      league.

    Those are still reported, as proposals for a human to confirm. They are not
    written.
    """
    return bool(_without_country(_tokens(ours), country)
                & _without_country(_tokens(theirs), country))


def best_match(league: dict, catalogue: list[dict]) -> tuple[dict | None, float, str, bool]:
    """Closest catalogue entry, its score, the exact string that matched, and
    whether the match is strong enough to write.

    Returns (None, 0.0, "", False) when nothing clears every constraint. There
    is no "closest anyway" fallback on purpose: an unmapped league costs us one
    league's data, a wrongly mapped one silently corrupts two.

    The matched STRING is returned separately from the entry because a match is
    often made against an alternate spelling, and reporting the entry's primary
    name hid that - "OBOS-ligaen" matching "Norwegian 1. Divisjon" reads as a
    mistake until you can see it matched the alternate.
    """
    best, best_score, best_name, best_strong = None, 0.0, "", False
    for entry in catalogue:
        if not _same_country(league.get("country"), entry.get("country")):
            continue
        candidates = [entry["name"]]
        if entry.get("alternates"):
            candidates += [a.strip() for a in str(entry["alternates"]).split(",") if a.strip()]
        # Confirmed means BOTH sides name a country and they agree - not merely
        # that the country gate let the entry through, which it also does when
        # the catalogue states no country at all.
        confirmed = bool(league.get("country")) and bool(entry.get("country"))
        for candidate in candidates:
            score = name_similarity(league["name"], candidate, league.get("country"), confirmed)
            if score > best_score:
                best, best_score, best_name = entry, score, candidate
                best_strong = is_strong(league["name"], candidate, league.get("country"))
    return best, best_score, best_name, best_strong


def _identify_by_search(league: dict) -> Finding | None:
    """Ask the search providers what this competition actually is.

    Identification only. Nothing returned here becomes a fixture, a result or a
    probability - see the module docstring and CLAUDE.md. The value is that a
    league confirmed to be defunct can be retired, and one confirmed active
    under a different name can be matched on the next pass.
    """
    query = (f"{league['country']} {league['name']} football league "
             f"current season fixtures official name")
    r = call("web_search", query=query)
    if not r.ok or not r.data:
        return None

    snippets = []
    source_url = None
    for item in (r.data or [])[:3]:
        if not isinstance(item, dict):
            continue
        body = (item.get("text") or item.get("content") or item.get("snippet")
                or item.get("description") or "")
        source_url = source_url or item.get("url") or item.get("id") or item.get("link")
        if body:
            snippets.append(body[:300])
    if not snippets:
        return None

    return Finding(
        kind="league_identity",
        title=f"{league['display_name']}: identified by search",
        content=(" … ".join(snippets)
                 + "  [Identification only - no fixture, result or probability is "
                   "derived from this. A data provider is still required.]"),
        source_provider="web_search",
        source_url=source_url,
        confidence=0.3,
    )


class LeagueDiscoveryAgent(Agent):
    name = "league_discovery"
    description = ("Finds competitions holding no data, matches them against every reachable "
                   "provider catalogue, and writes the provider mapping that lets fixture "
                   "discovery reach them. Falls back to search for identification only.")

    requires_capabilities: tuple = ()

    def should_run(self, context: dict) -> bool:
        return True

    def run(self, context: dict) -> AgentResult:
        max_countries = context.get("max_countries", MAX_COUNTRIES_PER_RUN)
        max_searches = context.get("max_searches", MAX_SEARCHES_PER_RUN)
        allow_search = context.get("allow_search", True)

        conn = context.get("conn") or get_connection()
        close_after = "conn" not in context
        try:
            targets = unmapped_leagues(conn, max_countries)
            if not targets:
                return self._skip("every active league already has a provider mapping")

            bzzoiro = _bzzoiro_catalogue()
            bzzoiro_ids = {id(e) for e in bzzoiro}
            mapped, proposed, unresolved, findings = [], [], [], []
            searches = 0

            for country, leagues in targets.items():
                catalogue = bzzoiro + _thesportsdb_catalogue(country)
                if not catalogue:
                    unresolved += [
                        {"league": lg["display_name"], "reason": "no catalogue reachable"}
                        for lg in leagues]
                    continue

                for league in leagues:
                    entry, score, matched_name, strong = best_match(league, catalogue)
                    provider = ("bzzoiro" if entry and id(entry) in bzzoiro_ids
                                else "thesportsdb")

                    if entry and score >= MIN_TOKEN_OVERLAP and strong:
                        conn.execute(
                            "INSERT OR IGNORE INTO league_provider_map "
                            "(league_id, provider_name, provider_league_id, confidence) "
                            "VALUES (?,?,?,?)",
                            (league["id"], provider, str(entry["id"]), round(score, 2)),
                        )
                        conn.commit()
                        mapped.append({"league": league["display_name"], "provider": provider,
                                       "matched": matched_name, "score": round(score, 2)})
                        continue

                    if entry and score >= MIN_TOKEN_OVERLAP:
                        # Country agreed and nothing contradicted it, but the
                        # names share no real word - see is_strong(). Reported
                        # for confirmation, deliberately not written.
                        proposed.append({"league": league["display_name"], "provider": provider,
                                         "provider_league_id": str(entry["id"]),
                                         "matched": matched_name,
                                         "why": "country matches but names share no distinctive word"})
                        continue

                    # Named, not silent. "no catalogue carries it" and "we never
                    # looked" are different problems and only one is fixable by
                    # configuring another provider.
                    reason = (f"closest was {matched_name!r}, rejected" if entry
                              else "no catalogue entry for this country")
                    unresolved.append({"league": league["display_name"], "reason": reason})

                    if allow_search and searches < max_searches:
                        searches += 1
                        finding = _identify_by_search(league)
                        if finding:
                            findings.append(finding)

            summary = (f"{len(mapped)} mapped, {len(proposed)} proposed for review, "
                       f"{len(unresolved)} unresolved, {len(findings)} identified by search")
            logger.info("league_discovery: %s", summary)
            return AgentResult(
                agent=self.name, ok=True, summary=summary, findings=findings,
                data={"mapped": mapped, "proposed": proposed, "unresolved": unresolved[:40],
                      "countries_examined": list(targets)},
            )
        finally:
            if close_after:
                conn.close()


agent = LeagueDiscoveryAgent()


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO)
    import ingestion.providers  # noqa: F401

    print(json.dumps(agent.run({}).data, indent=2, default=str))
