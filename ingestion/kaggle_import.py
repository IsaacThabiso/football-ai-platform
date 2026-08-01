"""Kaggle: squad market values and real per-appearance player minutes.

Two things this supplies that nothing else configured here does.

**Squad market value.** Every feature the models currently use is derived from
results, so they all say the same thing in slightly different ways. A squad's
transfer-market valuation is priced by people outside this system, from
information the match history does not contain, which is what makes it worth
having rather than just another form average.

**Player minutes.** The goalscorer model was capped at ~2% fixture coverage
because the scoring rate had almost nothing behind it - 857 players and 181
season rows. appearances.csv carries per-match minutes and goals for tens of
thousands of players, which turns an assumed-90-minutes approximation into a
measured per-90 rate.

Parsed with the stdlib csv module, streaming. NOT pandas: it is installed here
but cannot load - "DLL load failed ... An Application Control policy has blocked
this file" - so the KaggleDatasetAdapter.PANDAS path in Kaggle's own examples
cannot run on this machine. Streaming a 149MB csv row by row also keeps peak
memory flat, which pandas would not.

Club identity reuses the football-data.co.uk matcher, injectivity rule included.
Kaggle's club names collide exactly the way that source's did.
"""

import csv
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

from core.db import get_connection
from core.settings import settings
from ingestion.common import _qualifiers, normalize
from ingestion.football_data_import import _config as _fduk_config
from ingestion.football_data_import import _pair_match, _tokens

logger = logging.getLogger(__name__)

PROVIDER = "kaggle"
DATASET = "davidcariboo/player-scores"

# Appearances older than this are not worth the rows. A striker's rate five
# years ago says little about this season's, and the file is 1.7M rows.
SEASONS_BACK = 3

# Below this a per-90 rate is noise rather than a rate - the same threshold
# ingestion/bzzoiro_player_ingestion.py applies for the same reason.
MIN_MINUTES_FOR_RATE = 270

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def _download() -> Path | None:
    """Dataset directory, downloaded on first use and cached by kagglehub."""
    token = settings.env_key_for("KAGGLE_API_TOKEN")
    if not token:
        logger.warning("kaggle: KAGGLE_API_TOKEN not set - skipping")
        return None
    os.environ["KAGGLE_API_TOKEN"] = token
    try:
        import kagglehub
    except ImportError:
        logger.warning("kaggle: kagglehub not installed - skipping")
        return None
    try:
        return Path(kagglehub.dataset_download(DATASET))
    except Exception as exc:
        logger.warning("kaggle: download failed - %s", exc)
        return None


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


def _read(path: Path):
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        yield from csv.DictReader(fh)


def _match_clubs(conn, clubs: list[dict], competitions: dict) -> dict[str, int]:
    """Kaggle club_id -> our team id, for clubs we can identify confidently.

    Scoped by the club's domestic competition country, which competitions.csv
    gives authoritatively. Unmatched clubs are SKIPPED, never created: this
    source exists to enrich clubs we already predict, and inventing new teams
    from it would only re-fragment a registry that was just de-duplicated.
    """
    cfg = _fduk_config()
    noise = frozenset(cfg.get("noise_tokens") or [])
    aliases = cfg.get("token_aliases") or {}

    registry = conn.execute(
        "SELECT t.id, t.name, l.country FROM teams t LEFT JOIN leagues l ON l.id = t.league_id"
    ).fetchall()
    by_country: dict[str, list] = defaultdict(list)
    for row in registry:
        by_country[normalize(row["country"] or "")].append((row["id"], row["name"]))

    mapping: dict[str, int] = {}
    claimed: set[int] = set()
    for club in clubs:
        name = (club.get("name") or "").strip()
        if not name:
            continue
        country = normalize(competitions.get(club.get("domestic_competition_id"), ""))
        pool = by_country.get(country) or []
        if not pool:
            continue
        query = _tokens(name, noise, aliases)
        quals = _qualifiers(normalize(name))
        if not query:
            continue
        scored = []
        for team_id, team_name in pool:
            if _qualifiers(normalize(team_name)) != quals:
                continue
            cand = _tokens(team_name, noise, aliases)
            score, unmatched = _pair_match(query, cand)
            if not score or unmatched:
                continue
            scored.append((score, -abs(len(cand) - len(query)), team_id))
        if not scored:
            continue
        scored.sort(reverse=True)
        # Same injectivity rule as football-data.co.uk: two Kaggle clubs cannot
        # be the same registry team, and a tie is refused rather than guessed.
        if len(scored) > 1 and scored[0][:2] == scored[1][:2]:
            continue
        if scored[0][2] in claimed:
            continue
        claimed.add(scored[0][2])
        mapping[club["club_id"]] = scored[0][2]
    return mapping


def import_club_strength(base: Path) -> dict:
    """Squad market value, size and average age onto matched teams."""
    competitions = {c["competition_id"]: c.get("country_name", "")
                    for c in _read(base / "competitions.csv")}
    clubs = list(_read(base / "clubs.csv"))

    conn = get_connection()
    try:
        mapping = _match_clubs(conn, clubs, competitions)
        updated = 0
        for club in clubs:
            team_id = mapping.get(club["club_id"])
            if team_id is None:
                continue
            value = _to_int(club.get("total_market_value"))
            size = _to_int(club.get("squad_size"))
            age = _to_float(club.get("average_age"))
            if value is None and size is None:
                continue
            conn.execute(
                "UPDATE teams SET squad_market_value_eur=?, squad_size=?, average_age=?, "
                "strength_source=?, strength_fetched_at=datetime('now') WHERE id=?",
                (value, size, age, PROVIDER, team_id),
            )
            updated += 1
        conn.commit()
    finally:
        conn.close()
    return {"kaggle_clubs": len(clubs), "matched": len(mapping), "updated": updated}


def import_player_rates(base: Path, seasons_back: int = SEASONS_BACK) -> dict:
    """Aggregate appearances into player_season_stats with REAL minutes."""
    from datetime import date
    cutoff = f"{date.today().year - seasons_back}-01-01"

    competitions = {c["competition_id"]: c.get("country_name", "")
                    for c in _read(base / "competitions.csv")}
    clubs = list(_read(base / "clubs.csv"))
    conn = get_connection()
    try:
        club_map = _match_clubs(conn, clubs, competitions)
    finally:
        conn.close()
    if not club_map:
        return {"error": "no clubs matched - refusing to import players with no team"}

    # (player_id, season, club) -> totals. Streamed so a 149MB file never lands
    # in memory whole.
    totals: dict[tuple, dict] = defaultdict(
        lambda: {"goals": 0, "assists": 0, "minutes": 0, "matches": 0, "name": ""})
    for row in _read(base / "appearances.csv"):
        played_on = (row.get("date") or "")[:10]
        if played_on < cutoff:
            continue
        team_id = club_map.get(row.get("player_club_id"))
        if team_id is None:
            continue
        season = played_on[:4]
        key = (row.get("player_id"), season, team_id)
        entry = totals[key]
        entry["goals"] += _to_int(row.get("goals")) or 0
        entry["assists"] += _to_int(row.get("assists")) or 0
        entry["minutes"] += _to_int(row.get("minutes_played")) or 0
        entry["matches"] += 1
        entry["name"] = row.get("player_name") or entry["name"]

    conn = get_connection()
    stats = {"aggregates": len(totals), "players": 0, "season_rows": 0, "skipped_thin": 0}
    try:
        for (kaggle_player_id, season, team_id), entry in totals.items():
            if entry["minutes"] < MIN_MINUTES_FOR_RATE:
                stats["skipped_thin"] += 1
                continue
            name = (entry["name"] or "").strip()
            if not name:
                continue
            norm = normalize(name)
            row = conn.execute(
                "SELECT id FROM players WHERE normalized_name=? AND team_id=?", (norm, team_id)
            ).fetchone()
            if row:
                player_id = row["id"]
            else:
                player_id = conn.execute(
                    "INSERT INTO players (name, normalized_name, team_id, source_provider, external_ids) "
                    "VALUES (?,?,?,?,?)",
                    (name, norm, team_id, PROVIDER, f'{{"kaggle": "{kaggle_player_id}"}}'),
                ).lastrowid
                stats["players"] += 1
            conn.execute(
                "INSERT INTO player_season_stats (player_id, team_id, league_id, season, goals, "
                "assists, played_matches, minutes_played, source_provider) "
                "VALUES (?,?,(SELECT league_id FROM teams WHERE id=?),?,?,?,?,?,?) "
                "ON CONFLICT(player_id, league_id, season, source_provider) DO UPDATE SET "
                "  goals=excluded.goals, assists=excluded.assists, "
                "  played_matches=excluded.played_matches, minutes_played=excluded.minutes_played",
                (player_id, team_id, team_id, season, entry["goals"], entry["assists"],
                 entry["matches"], entry["minutes"], PROVIDER),
            )
            stats["season_rows"] += 1
            if stats["season_rows"] % 2000 == 0:
                conn.commit()
        conn.commit()
    finally:
        conn.close()
    return stats


def refresh_all(seasons_back: int = SEASONS_BACK) -> dict:
    base = _download()
    if base is None:
        return {"error": "dataset unavailable"}
    out = {"dataset": DATASET}
    out.update(import_club_strength(base))
    out.update(import_player_rates(base, seasons_back=seasons_back))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(refresh_all())
