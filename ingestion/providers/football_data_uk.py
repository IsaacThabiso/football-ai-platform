"""football-data.co.uk - keyless bulk CSV archive of European league results.

This is the only configured source carrying corners, cards, shots and referee
for matches older than mid-2025: Bzzoiro's per-match stats endpoint was measured
on 2026-08-01 to return nothing before 2025-06 (0/15 sampled in every month from
2024-01 to 2025-05, 100% from 2025-09), which left the corners models training
on 2,087 rows and all five of them blocked below the AUC gate.

Unlike every other adapter here this fetches whole-season files, not per-match
records, so one request yields ~300-550 matches. There is no key and no stated
rate limit, but the files are static and large, so ingestion.football_data_import
caches each one under data/raw/football_data/ and only re-downloads the current
season.
"""

import csv
import io

from ingestion.providers.base import BaseProviderAdapter, repair_mojibake

# Rows for fixtures not yet played are present in the current-season file with
# empty result columns; they are not results and must not reach the importer.
_REQUIRED_FIELDS = ("HomeTeam", "AwayTeam", "FTHG", "FTAG")


class FootballDataUKAdapter(BaseProviderAdapter):
    provider_name = "football_data_uk"

    def fetch_historical_csv(self, season: str, division: str, **_) -> list[dict]:
        """One season of one division. `season` is the 4-digit form, e.g. "2526"."""
        # _request returns resp.text unchanged when the body isn't JSON, which is
        # exactly what a CSV endpoint gives us.
        text = self._request("GET", f"/mmz4281/{season}/{division}.csv", timeout=60)
        if not isinstance(text, str):
            return []
        return self._parse(text)

    @staticmethod
    def _parse(text: str) -> list[dict]:
        # These files are UTF-8 but served as text/csv with no charset, so
        # requests decodes them as ISO-8859-1 per RFC 2616 and every accented
        # club name arrives doubly-decoded ("Preußen Münster" as
        # "PreuÃen MÃ¼nster"). Round-tripping through latin-1 recovers the
        # original bytes; if the text was in fact decoded correctly, the encode
        # raises and the original is kept.
        text = repair_mojibake(text)
        # The 2025/26 files begin with a BOM, which otherwise ends up glued to
        # the first header ("﻿Div") and makes that column unreadable.
        text = text.lstrip("﻿")
        rows = []
        for row in csv.DictReader(io.StringIO(text)):
            # Older files pad to a fixed width with fully blank trailing lines.
            if not all((row.get(f) or "").strip() for f in _REQUIRED_FIELDS):
                continue
            rows.append({k: v for k, v in row.items() if k})
        return rows
