"""Wikidata SPARQL - keyless club and stadium reference data.

Supplies the one thing no football provider configured here does: stadium
COORDINATES. Those are what a travel-distance calculation and a weather lookup
both need, and without them neither agent can do anything but guess.

No SPARQLWrapper dependency - the endpoint is a GET with a `query` parameter and
a JSON accept header, which is a dozen lines. This project runs without pandas;
adding a library for URL encoding would be out of character.

Returns raw bindings. Deciding WHICH entity is our club is not the adapter's
job: a name search for "Liverpool F.C." also returns a Montevideo club, a
reserves side and an amateur club of the same name, and choosing between them
needs the registry context that ingestion/club_metadata.py has.
"""

import logging

from ingestion.providers.base import BaseProviderAdapter

logger = logging.getLogger(__name__)

# Q476028 = association football club. Restricting to it (and its subclasses)
# keeps national teams, stadiums and supporters' trusts out of the results.
FOOTBALL_CLUB = "wd:Q476028"

_CLUB_QUERY = """
SELECT ?club ?clubLabel ?countryLabel ?venue ?venueLabel ?capacity ?lat ?lon ?surfaceLabel ?opened ?cityLabel
WHERE {
  ?club wdt:P31/wdt:P279* %(kind)s ;
        rdfs:label ?clubLabel .
  FILTER(LANG(?clubLabel) = "en")
  FILTER(CONTAINS(LCASE(?clubLabel), LCASE("%(needle)s")))
  OPTIONAL { ?club wdt:P17 ?country . ?country rdfs:label ?countryLabel FILTER(LANG(?countryLabel)="en") }
  OPTIONAL {
    ?club wdt:P115 ?venue .
    ?venue rdfs:label ?venueLabel FILTER(LANG(?venueLabel) = "en")
    OPTIONAL { ?venue wdt:P1083 ?capacity }
    OPTIONAL { ?venue wdt:P131 ?city . ?city rdfs:label ?cityLabel FILTER(LANG(?cityLabel)="en") }
    OPTIONAL { ?venue wdt:P2586 ?surface . ?surface rdfs:label ?surfaceLabel FILTER(LANG(?surfaceLabel)="en") }
    OPTIONAL { ?venue wdt:P1619 ?opened }
    OPTIONAL { ?venue p:P625/psv:P625 ?coord .
               ?coord wikibase:geoLatitude ?lat ; wikibase:geoLongitude ?lon }
  }
}
LIMIT %(limit)d
"""


def _value(binding: dict, key: str):
    entry = binding.get(key)
    return entry.get("value") if entry else None


class WikidataAdapter(BaseProviderAdapter):
    provider_name = "wikidata"

    def fetch_reference_info(self, club_name: str, limit: int = 25, **_) -> list[dict]:
        """Candidate club entities whose English label contains `club_name`.

        Deliberately a CONTAINS filter rather than an exact label match: the
        registry stores "FC Bayern München" where Wikidata has "FC Bayern
        Munich", and demanding equality would return nothing for most clubs.
        The cost is extra candidates, which the caller is expected to
        disambiguate rather than trust.
        """
        # A quote or backslash in a club name would terminate the SPARQL string
        # literal early; the endpoint would either error or, worse, run a
        # different query than intended.
        needle = club_name.replace("\\", "").replace('"', "").strip()
        if len(needle) < 3:
            return []
        query = _CLUB_QUERY % {"kind": FOOTBALL_CLUB, "needle": needle, "limit": limit}
        payload = self._request(
            "GET", "/sparql",
            params={"query": query, "format": "json"},
            headers={"Accept": "application/sparql-results+json"},
            timeout=60,
        )
        if not isinstance(payload, dict):
            return []
        out = []
        for binding in payload.get("results", {}).get("bindings", []):
            entity = _value(binding, "club") or ""
            out.append({
                "wikidata_id": entity.rsplit("/", 1)[-1] if entity else None,
                "club_label": _value(binding, "clubLabel"),
                "country": _value(binding, "countryLabel"),
                "venue_name": _value(binding, "venueLabel"),
                "venue_wikidata_id": (_value(binding, "venue") or "").rsplit("/", 1)[-1] or None,
                "capacity": _value(binding, "capacity"),
                "latitude": _value(binding, "lat"),
                "longitude": _value(binding, "lon"),
                "surface": _value(binding, "surfaceLabel"),
                "opened": _value(binding, "opened"),
                "city": _value(binding, "cityLabel"),
            })
        return out
