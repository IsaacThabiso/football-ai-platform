"""Shared entity-resolution helpers used by every ingestion pipeline.

Centralizes team/league identity resolution (fuzzy match against the canonical
registries, falling back to inserting a new best-effort tier-3 league/team
when nothing matches) and match upserting, so this logic - and its cross-
provider dedup behaviour via match_provider_map - lives in exactly one place.
"""

import re
import sqlite3

from core.db import get_connection


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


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
    if norm_country:
        candidates = conn.execute(
            "SELECT id, name FROM leagues WHERE lower(country)=?", (norm_country,)
        ).fetchall()
        for c in candidates:
            c_norm = normalize(c["name"])
            if c_norm == norm_name or norm_name in c_norm or c_norm in norm_name:
                _remember_league_mapping(conn, c["id"], provider_name, provider_league_id)
                return c["id"]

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


def _remember_league_mapping(conn, league_id, provider_name, provider_league_id):
    if provider_league_id is None:
        return
    conn.execute(
        "INSERT INTO league_provider_map (league_id, provider_name, provider_league_id, confidence, last_verified_at) "
        "VALUES (?,?,?,?,datetime('now')) "
        "ON CONFLICT(league_id, provider_name) DO UPDATE SET last_verified_at=datetime('now')",
        (league_id, provider_name, str(provider_league_id), "guessed"),
    )


def resolve_team(
    conn: sqlite3.Connection,
    name: str,
    league_id: int | None,
    provider_name: str,
    provider_team_id: str | None = None,
) -> int:
    if provider_team_id:
        row = conn.execute(
            "SELECT team_id FROM team_provider_map WHERE provider_name=? AND provider_team_id=?",
            (provider_name, str(provider_team_id)),
        ).fetchone()
        if row:
            return row["team_id"]

    norm_name = normalize(name)
    candidates = conn.execute("SELECT id, name FROM teams WHERE league_id=?", (league_id,)).fetchall() \
        if league_id else []
    if not candidates:
        candidates = conn.execute("SELECT id, name FROM teams WHERE lower(name)=?", (norm_name,)).fetchall()
    for c in candidates:
        if normalize(c["name"]) == norm_name:
            _remember_team_mapping(conn, c["id"], provider_name, provider_team_id)
            return c["id"]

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
