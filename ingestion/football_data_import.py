"""Load football-data.co.uk season CSVs into matches/corners/match_stats/odds.

Why this exists: corners were the one market group where every model sat below
the AUC gate, and the cause was sample size - 2,087 training rows against 57,163
for the goals markets. Bzzoiro, the only other corners source, was measured on
2026-08-01 to have no per-match stats before 2025-06. This archive carries
corners, cards, shots, fouls and referee back to the 1990s for 22 European
divisions, which is the only way to move that number.

The hard part is not the download, it is TEAM IDENTITY. This source writes
broadcast short forms ("Man United", "Nott'm Forest", "Ath Madrid") while the
registry holds full official names ("Manchester United", "Atlético Madrid").
Exact normalized matching hits only 55% of names, and ingestion.common.resolve_team
creates a new team whenever it cannot match - the exact path that once made ~30%
of the teams table duplicates. So this module does its own conservative
resolution (see _resolve_team) and, once a name is resolved, records it in
team_provider_map so the fuzzy path runs once per club rather than once per row.
"""

import json
import logging
from pathlib import Path

import yaml

from core.db import get_connection
from core.orchestrator import call_specific
from typing import NamedTuple

from ingestion.common import _qualifiers, normalize, upsert_match

logger = logging.getLogger(__name__)

PROVIDER = "football_data_uk"
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "football_data_uk.yaml"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "football_data"

# A match row is only worth storing if it has a result. Fixtures not yet played
# sit in the current-season file with empty score columns.
_RESULT_FIELDS = ("FTHG", "FTAG")

# Corners are only trusted when the match finished and the reading is not 0-0
# (CLAUDE.md: legacy corner data had silent 0-0 corruption). A genuine 0-0
# corner match effectively does not occur, so the rule costs nothing real.
_CORNER_FIELDS = ("HC", "AC")


def _config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _to_int(value) -> int | None:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def _to_float(value) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def parse_date(raw: str, time_raw: str | None = None) -> str | None:
    """football-data.co.uk dates are dd/mm/yy in old files and dd/mm/yyyy in new ones.

    The two-digit form is the trap: "19/08/00" is 2000, not 1900, and naive
    %y handling in some tools pivots at 68. Seasons here start in 1993, so a
    two-digit year below 93 is 2000s and 93-99 is 1990s.
    """
    raw = (raw or "").strip()
    if not raw:
        return None
    parts = raw.split("/")
    if len(parts) != 3:
        return None
    day, month, year = (p.strip() for p in parts)
    if len(year) == 2:
        year = f"19{year}" if int(year) >= 93 else f"20{year}"
    try:
        stamp = f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    except ValueError:
        return None
    clock = (time_raw or "").strip()
    return f"{stamp}T{clock}:00" if clock and ":" in clock else f"{stamp}T00:00:00"


def season_label(season_code: str) -> str:
    """"2526" -> "2025/2026" - the form the rest of the schema stores."""
    start, end = season_code[:2], season_code[2:]
    start_year = 1900 + int(start) if int(start) >= 93 else 2000 + int(start)
    end_year = 1900 + int(end) if int(end) >= 93 else 2000 + int(end)
    return f"{start_year}/{end_year}"


# --------------------------------------------------------------------------
# Team resolution
# --------------------------------------------------------------------------

def resolve_division_league(conn, division: str, spec: dict) -> int:
    """League id for a division, looked up by EXACT normalized_key.

    Deliberately does NOT use ingestion.common.resolve_league. That function
    matches on name containment, which is right for provider feeds that spell
    the same competition differently but wrong here: on a dry run it sent
    "Bundesliga" to `germany|bundesliga 2` and both England's and Scotland's
    "Championship" to a single row. Division codes are a fixed, closed set, so
    pinning them in config is both safer and simpler than fuzzy matching.
    """
    key = spec["key"]
    row = conn.execute("SELECT id FROM leagues WHERE normalized_key=?", (key,)).fetchone()
    if row:
        return row["id"]
    cur = conn.execute(
        "INSERT INTO leagues (raw_name, country, name, display_name, normalized_key, tier, "
        "is_active, notes) VALUES (?,?,?,?,?,?,1,?)",
        (spec["league"], spec["country"], spec["league"],
         f"{spec['country']}: {spec['league']}", key, spec["tier"],
         f"created for football-data.co.uk division {division}"),
    )
    league_id = cur.lastrowid
    conn.execute(
        "INSERT OR IGNORE INTO league_refresh_state (league_id, coverage_status) VALUES (?, 'covered')",
        (league_id,),
    )
    return league_id


def _tokens(name: str, noise: frozenset[str], aliases: dict[str, str]) -> list[str]:
    out = []
    for token in normalize(name).split():
        token = aliases.get(token, token)
        if token in noise or len(token) < 2 or token.isdigit():
            continue
        out.append(token)
    return out


# A token this long carries real identifying information, so leaving it
# unmatched means the two names are describing different clubs.
DISTINCTIVE_TOKEN_LENGTH = 4


def _pair_match(query: list[str], candidate: list[str]) -> tuple[int, int]:
    """(score, unmatched distinctive query tokens) for one candidate name.

    Each query token may consume at most one candidate token. Exact hits score
    highest, then prefix hits in either direction ("man" -> "manchester",
    "hamburg" -> "hamburger"), then containment for tokens long enough that a
    coincidental substring is implausible ("gladbach" in "monchengladbach").
    """
    score = 0
    unmatched = 0
    used: set[int] = set()
    for q in query:
        hit = False
        for i, c in enumerate(candidate):
            if i in used:
                continue
            if q == c:
                score += 3
            elif len(q) >= 3 and c.startswith(q):
                score += 2
            elif len(c) >= 3 and q.startswith(c):
                score += 2
            elif len(q) >= 5 and q in c:
                score += 2
            elif len(c) >= 5 and c in q:
                score += 2
            else:
                continue
            used.add(i)
            hit = True
            break
        if not hit and len(q) >= DISTINCTIVE_TOKEN_LENGTH:
            unmatched += 1
    return score, unmatched


def _pair_score(query: list[str], candidate: list[str]) -> int:
    return _pair_match(query, candidate)[0]


def _candidate_pool(conn, league_id: int) -> list[tuple[int, str]]:
    """Every team registered to, or seen playing in, this league.

    Scoped by LEAGUE rather than by country, for two measured reasons. First,
    leagues.country is 'Unknown' for a large share of the registry (the
    Eredivisie, the Belgian and Portuguese top flights among them), so a country
    pool comes back empty and every Dutch club would be created fresh. Second,
    the registry already contains duplicate rows for the same club under
    different competitions - "FC Barcelona" in La Liga and "Fútbol Club
    Barcelona" under an Unknown league, "Real Sociedad de Fútbol" in La Liga and
    "Real Sociedad" under friendlies. A country-wide pool makes those tie, and a
    tie is refused, so every big Spanish club fell through to being created
    again. The league pool contains exactly one row per club.

    The cost is that a club relegated out of this division in some historical
    season is not in the pool and gets created. That is the safer failure: a
    surplus team row is inert, whereas attaching a season of results to the
    wrong club corrupts every form feature computed from it.
    """
    rows = conn.execute(
        """
        SELECT DISTINCT t.id, t.name FROM teams t WHERE t.league_id = ?
        UNION
        SELECT DISTINCT t.id, t.name FROM teams t
        JOIN matches m ON m.home_team_id = t.id OR m.away_team_id = t.id
        WHERE m.league_id = ?
        """,
        (league_id, league_id),
    ).fetchall()
    return [(r["id"], r["name"]) for r in rows]


class Resolution(NamedTuple):
    team_id: int
    how: str
    # How closely the registry name matched, for breaking a tie between two
    # source names that landed on the same club: (resolution rank, surplus
    # tokens in the registry name). Lower is a better claim.
    closeness: tuple[int, int]


_RESOLUTION_RANK = {"mapped": 0, "override": 1, "exact": 2, "fuzzy_dedup": 3, "fuzzy": 4, "created": 5}


def _resolve_team(conn, raw_name: str, country: str, league_id: int, cfg: dict, cache: dict,
                  exclude: frozenset[int] = frozenset(),
                  pool: list[tuple[int, str]] | None = None) -> Resolution:
    """Resolution for a football-data.co.uk team name. Never returns None - an
    unmatched club is a real new team (promoted, relegated, or from a season
    older than anything else we hold), so it is created rather than dropped.

    `exclude` drops candidate ids from consideration, which is how
    _resolve_division_teams re-resolves the loser of a collision.
    """
    key = (country, raw_name)
    if key in cache and not exclude:
        return cache[key]

    mapped = conn.execute(
        "SELECT team_id FROM team_provider_map WHERE provider_name=? AND provider_team_id=?",
        (PROVIDER, f"{country}:{raw_name}"),
    ).fetchone()
    if mapped:
        cache[key] = Resolution(mapped["team_id"], "mapped", (_RESOLUTION_RANK["mapped"], 0))
        return cache[key]

    noise = frozenset(cfg.get("noise_tokens") or [])
    aliases = cfg.get("token_aliases") or {}
    overrides = cfg.get("name_overrides") or {}

    override = overrides.get(normalize(raw_name))
    # A caller resolving a whole division passes one snapshot for every name:
    # the pool query joins matches without a usable index and dominated runtime
    # when re-run per club. A fixed snapshot is also more correct - a team
    # created for one name must not then be matchable by the next one.
    if pool is None:
        pool = _candidate_pool(conn, league_id)

    result = None
    if override:
        target = normalize(override)
        for tid, name in pool:
            if normalize(name) == target and tid not in exclude:
                result = Resolution(tid, "override", (_RESOLUTION_RANK["override"], 0))
                break

    if result is None:
        norm = normalize(raw_name)
        for tid, name in pool:
            if normalize(name) == norm and tid not in exclude:
                result = Resolution(tid, "exact", (_RESOLUTION_RANK["exact"], 0))
                break

    if result is None:
        query = _tokens(raw_name, noise, aliases)
        query_quals = _qualifiers(normalize(raw_name))
        scored: list[tuple[int, int, int, tuple[str, ...]]] = []
        for tid, name in pool:
            # A women's/youth/reserve side is a different club, not a spelling
            # variant - the same guard ingestion.common applies.
            if _qualifiers(normalize(name)) != query_quals or tid in exclude:
                continue
            cand_tokens = _tokens(name, noise, aliases)
            score, unmatched = _pair_match(query, cand_tokens)
            # Every distinctive word in the source name must be accounted for.
            # Without this a single weak partial match wins unopposed and merges
            # two different clubs: "Club Brugge" shares only "Brugge" with
            # "Cercle Brugge", and "St Truiden" shares only "St" with
            # "St. Gilloise" - both were observed resolving to the wrong club,
            # which is the one failure here that silently corrupts history.
            if score and not unmatched:
                # Extra tokens the query did not account for are evidence
                # AGAINST the match: "Barcelona" scores 3 against both
                # "FC Barcelona" and "RCD Espanyol de Barcelona", but the latter
                # carries a distinctive token the query never mentioned.
                scored.append((score, -max(len(cand_tokens) - len(query), 0), tid, tuple(cand_tokens)))
        scored.sort(reverse=True)

        if scored:
            top = scored[0]
            rivals = [s for s in scored[1:] if (s[0], s[1]) == (top[0], top[1])]
            if not rivals:
                result = Resolution(top[2], "fuzzy", (_RESOLUTION_RANK["fuzzy"], -top[1]))
            elif all(s[3] == top[3] for s in rivals):
                # Every tied candidate reduces to the SAME distinctive tokens, so
                # they are duplicate rows for one club rather than rival clubs -
                # the registry holds both "Brighton & Hove Albion FC" and
                # "Brighton & Hove Albion". Refusing here would create a third.
                # Prefer whichever row already carries the most history, which is
                # the one the rest of the platform is actually using.
                ids = [top[2]] + [s[2] for s in rivals]
                marks = ",".join("?" for _ in ids)
                row = conn.execute(
                    f"SELECT t.id FROM teams t LEFT JOIN matches m "
                    f"ON m.home_team_id = t.id OR m.away_team_id = t.id "
                    f"WHERE t.id IN ({marks}) GROUP BY t.id ORDER BY COUNT(m.id) DESC, t.id ASC",
                    ids,
                ).fetchone()
                result = Resolution(row["id"] if row else top[2], "fuzzy_dedup",
                                    (_RESOLUTION_RANK["fuzzy_dedup"], -top[1]))
            # Otherwise two genuinely different clubs match equally well
            # ("Dundee" against both Dundee FC and Dundee United), and guessing
            # would silently attach a season of results to the wrong one.

    if result is None:
        cur = conn.execute("INSERT INTO teams (name, country, league_id) VALUES (?,?,?)",
                           (raw_name, country, league_id))
        result = Resolution(cur.lastrowid, "created", (_RESOLUTION_RANK["created"], 0))

    conn.execute(
        "INSERT INTO team_provider_map (team_id, provider_name, provider_team_id, confidence, last_verified_at) "
        "VALUES (?,?,?,?,datetime('now')) ON CONFLICT(team_id, provider_name) DO NOTHING",
        (result.team_id, PROVIDER, f"{country}:{raw_name}", result.how),
    )
    cache[key] = result
    return result


def _resolve_division_teams(conn, names: list[str], country: str, league_id: int,
                            cfg: dict, cache: dict) -> dict[str, Resolution]:
    """Resolve every club in one division, guaranteeing distinct source names
    get distinct team ids.

    Within a single division file, two different names are always two different
    clubs - there is no season where a club plays itself. So a collision is
    proof that one of the two resolutions is wrong, which is exactly the signal
    the per-name matcher lacks: "Paris FC" and "Paris SG" both reduced to a
    "Paris" that matched Paris Saint-Germain, and nothing in either lookup on
    its own could tell that one of them had to be someone else.

    The stronger claim keeps the club (an exact or mapped hit outranks a fuzzy
    one; between two fuzzy hits the name that left fewer registry tokens
    unaccounted for wins), and the loser is resolved again with that id removed
    from the pool - normally creating the club it actually refers to.
    """
    pool = _candidate_pool(conn, league_id)
    resolved = {name: _resolve_team(conn, name, country, league_id, cfg, cache, pool=pool)
                for name in names}

    for _ in range(len(names)):
        claims: dict[int, list[str]] = {}
        for name, res in resolved.items():
            claims.setdefault(res.team_id, []).append(name)
        contested = {tid: ns for tid, ns in claims.items() if len(ns) > 1}
        if not contested:
            break
        for team_id, contenders in contested.items():
            contenders.sort(key=lambda n: (resolved[n].closeness, n))
            for loser in contenders[1:]:
                logger.info("fduk %s: %r and %r both resolved to team %d; re-resolving %r",
                            country, contenders[0], loser, team_id, loser)
                cache.pop((country, loser), None)
                conn.execute(
                    "DELETE FROM team_provider_map WHERE provider_name=? AND provider_team_id=?",
                    (PROVIDER, f"{country}:{loser}"),
                )
                excluded = frozenset(r.team_id for n, r in resolved.items() if n != loser)
                resolved[loser] = _resolve_team(conn, loser, country, league_id, cfg,
                                                cache, exclude=excluded, pool=pool)
    return resolved


# --------------------------------------------------------------------------
# Per-row writers
# --------------------------------------------------------------------------

def _store_corners(conn, match_id: int, row: dict) -> bool:
    home, away = _to_int(row.get("HC")), _to_int(row.get("AC"))
    if home is None or away is None:
        return False
    valid = not (home == 0 and away == 0)
    note = None if valid else "rejected: 0-0 corners on a FINISHED match (known corruption pattern)"
    conn.execute(
        "INSERT INTO corners (match_id, home_corners, away_corners, source_provider, is_validated, validation_notes) "
        "VALUES (?,?,?,?,?,?) ON CONFLICT(match_id, source_provider) DO UPDATE SET "
        "home_corners=excluded.home_corners, away_corners=excluded.away_corners, "
        "is_validated=excluded.is_validated, validation_notes=excluded.validation_notes",
        (match_id, home, away, PROVIDER, int(valid), note),
    )
    return valid


def _store_stats(conn, match_id: int, row: dict) -> bool:
    fields = {
        "shots_home": _to_int(row.get("HS")), "shots_away": _to_int(row.get("AS")),
        "shots_on_target_home": _to_int(row.get("HST")), "shots_on_target_away": _to_int(row.get("AST")),
        "fouls_home": _to_int(row.get("HF")), "fouls_away": _to_int(row.get("AF")),
        "yellow_cards_home": _to_int(row.get("HY")), "yellow_cards_away": _to_int(row.get("AY")),
        "red_cards_home": _to_int(row.get("HR")), "red_cards_away": _to_int(row.get("AR")),
    }
    if all(v is None for v in fields.values()):
        return False
    cols = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    updates = ", ".join(f"{c}=excluded.{c}" for c in fields)
    conn.execute(
        f"INSERT INTO match_stats (match_id, {cols}, source_provider) VALUES (?, {marks}, ?) "
        f"ON CONFLICT(match_id) DO UPDATE SET {updates}, source_provider=excluded.source_provider",
        (match_id, *fields.values(), PROVIDER),
    )
    return True


# Closing odds, by preference: the average across bookmakers where the file has
# it (Avg*/BbAv* depending on file vintage), else Bet365. Average is a better
# consensus than any single book and is what the de-vigging maths in
# models/odds_math.py expects to be fed.
_ODDS_COLUMNS = (
    ("1x2", "1", ("AvgH", "BbAvH", "B365H")),
    ("1x2", "X", ("AvgD", "BbAvD", "B365D")),
    ("1x2", "2", ("AvgA", "BbAvA", "B365A")),
    ("totals", "Over 2.5", ("Avg>2.5", "BbAv>2.5", "B365>2.5")),
    ("totals", "Under 2.5", ("Avg<2.5", "BbAv<2.5", "B365<2.5")),
)


def _store_odds(conn, match_id: int, row: dict) -> int:
    """Replace this provider's closing prices for one match.

    1,812 byte-identical odds rows came from here - the largest single source of
    duplicate prices in the database. import_season() promises in its own
    docstring that it is "safe to re-run - every write is an upsert", and every
    write was, except this one: it was a bare INSERT, so the weekly refresh of
    the current season appended the same closing prices again on every pass.

    Deleting this provider's rows for the match first makes the promise true.
    These are CLOSING prices from a season file, so the file is the authority
    for that match and replacing them is the correct semantics - unlike live
    odds, where successive rows are a genuine price history worth keeping.

    Scoped by match_id and source_provider so it can never touch a live
    provider's rows, and cheap: idx_odds_match_market already covers match_id.

    A UNIQUE index would also prevent this, but a six-column index over 1.37M
    rows costs real disk and slows every insert on the biggest table in the
    database, to prevent 0.1% of its rows. A scoped delete costs one indexed
    lookup per match.
    """
    conn.execute(
        "DELETE FROM odds WHERE match_id=? AND source_provider=?", (match_id, PROVIDER))
    written = 0
    for market, selection, columns in _ODDS_COLUMNS:
        price = next((p for p in (_to_float(row.get(c)) for c in columns) if p and p > 1.0), None)
        if price is None:
            continue
        conn.execute(
            "INSERT INTO odds (match_id, bookmaker, market, selection, odds_value, source_provider) "
            "VALUES (?,?,?,?,?,?)",
            (match_id, "closing_consensus", market, selection, price, PROVIDER),
        )
        written += 1
    return written


# --------------------------------------------------------------------------
# Import
# --------------------------------------------------------------------------

def _cached_csv(season: str, division: str, refresh: bool) -> list[dict] | None:
    """Season files are static once the season ends, so they are fetched once and
    kept on disk. Only the in-progress season is re-downloaded."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{season}_{division}.json"
    if path.exists() and not refresh:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass

    result = call_specific(PROVIDER, "historical_csv", season=season, division=division)
    if not result.ok or not result.data:
        return None
    path.write_text(json.dumps(result.data), encoding="utf-8")
    return result.data


def import_season(season: str, division: str, refresh: bool = False) -> dict:
    """One (season, division) file. Safe to re-run - every write is an upsert."""
    cfg = _config()
    spec = (cfg.get("divisions") or {}).get(division)
    if spec is None:
        return {"error": f"unknown division {division!r}"}

    rows = _cached_csv(season, division, refresh)
    if rows is None:
        return {"season": season, "division": division, "error": "fetch failed"}

    stats = {"season": season, "division": division, "rows": len(rows), "matches": 0,
             "corners": 0, "stats": 0, "odds": 0, "referees": 0, "skipped": 0,
             "teams_created": 0, "teams_fuzzy": 0}
    label = season_label(season)
    conn = get_connection()
    try:
        league_id = resolve_division_league(conn, division, spec)
        conn.commit()
        cache: dict = {}

        # Resolve the whole division's clubs up front. Doing it per row cannot
        # see that two names collided, which is the only evidence available that
        # one of the two resolutions is wrong.
        club_names = sorted({(r.get(side) or "").strip() for r in rows for side in ("HomeTeam", "AwayTeam")} - {""})
        teams = _resolve_division_teams(conn, club_names, spec["country"], league_id, cfg, cache)
        for res in teams.values():
            if res.how == "created":
                stats["teams_created"] += 1
            elif res.how in ("fuzzy", "fuzzy_dedup"):
                stats["teams_fuzzy"] += 1
        conn.commit()

        for row in rows:
            home_raw = (row.get("HomeTeam") or "").strip()
            away_raw = (row.get("AwayTeam") or "").strip()
            match_date = parse_date(row.get("Date"), row.get("Time"))
            home_score, away_score = _to_int(row.get("FTHG")), _to_int(row.get("FTAG"))
            if not home_raw or not away_raw or not match_date or home_score is None or away_score is None:
                stats["skipped"] += 1
                continue

            home_id, away_id = teams[home_raw].team_id, teams[away_raw].team_id
            if home_id == away_id:
                # _resolve_division_teams should have made this impossible; if it
                # somehow did not, dropping the row is still right - storing a
                # self-play match corrupts every form feature computed from it.
                logger.warning("fduk %s %s: %r and %r both resolved to team %d",
                               season, division, home_raw, away_raw, home_id)
                stats["skipped"] += 1
                continue

            match_id = upsert_match(
                conn, league_id, home_id, away_id, match_date, "FINISHED",
                PROVIDER, f"{division}:{season}:{home_raw}:{away_raw}",
                season=label, home_score=home_score, away_score=away_score,
                home_score_ht=_to_int(row.get("HTHG")), away_score_ht=_to_int(row.get("HTAG")),
            )
            stats["matches"] += 1

            referee = (row.get("Referee") or "").strip()
            if referee:
                conn.execute("UPDATE matches SET referee=? WHERE id=? AND referee IS NULL",
                             (referee, match_id))
                stats["referees"] += 1
            if _store_corners(conn, match_id, row):
                stats["corners"] += 1
            if _store_stats(conn, match_id, row):
                stats["stats"] += 1
            stats["odds"] += _store_odds(conn, match_id, row)

        conn.commit()
    finally:
        conn.close()
    return stats


def backfill(seasons: list[str], divisions: list[str] | None = None, refresh: bool = False) -> dict:
    cfg = _config()
    divisions = divisions or list((cfg.get("divisions") or {}).keys())
    totals = {"files": 0, "failed": 0, "matches": 0, "corners": 0, "stats": 0,
              "odds": 0, "referees": 0, "teams_created": 0, "teams_fuzzy": 0}
    for season in seasons:
        for division in divisions:
            result = import_season(season, division, refresh=refresh)
            if result.get("error"):
                totals["failed"] += 1
                continue
            totals["files"] += 1
            for key in ("matches", "corners", "stats", "odds", "referees",
                        "teams_created", "teams_fuzzy"):
                totals[key] += result.get(key, 0)
            logger.info("fduk %s %s: %d matches, %d corners", season, division,
                        result["matches"], result["corners"])
    return totals


def recent_seasons(count: int = 25) -> list[str]:
    """Season codes ending at the current one, most recent first."""
    from datetime import date
    today = date.today()
    # A season is labelled by the year it starts, and starts in July.
    start = today.year if today.month >= 7 else today.year - 1
    out = []
    for year in range(start, start - count, -1):
        out.append(f"{year % 100:02d}{(year + 1) % 100:02d}")
    return out


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    logging.basicConfig(level=logging.INFO)
    print(backfill(recent_seasons(3)))
