"""One-time cleanup for leagues (and their fixtures) that the old
resolve_league() split across providers.

Before the fix in ingestion/common.py, league matching filtered candidates by
exact `country` string before ever comparing names. Providers disagree on that
taxonomy - API-Football files continental competitions under "World",
football-data.org under "Europe", Bzzoiro under "South America" - so the same
real competition got a separate leagues row per provider, and accented names
("Serie A") never matched their unaccented twin. The visible symptom was one
fixture appearing 2-3 times on the dashboard with different predictions.

New ingestion no longer creates these. This repairs what already exists.

Run with no arguments for a dry run (prints what WOULD change, writes nothing):

    python -m scripts.merge_duplicate_leagues

Add --apply to perform the merge. It backs the database up first and refuses
to proceed if the backup fails.
"""

import argparse
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.db import DB_PATH, get_connection
from ingestion.common import _canonical_alias, normalize


def _group_key(country: str | None, name: str) -> str:
    """Leagues sharing this key are the same real competition.

    Continental competitions key on the alias alone (their country genuinely
    differs between providers). Everything else keys on country+name, so two
    countries' "Premier League" stay separate.

    The alias branch is chosen by asking whether the name belongs to an alias
    FAMILY, not by whether _canonical_alias changed it. Testing `alias !=
    norm_name` silently excluded any name that was already in canonical form:
    "Champions League" folded to "uefa champions league" and took the alias
    path, while "UEFA Champions League" was already equal to its own alias and
    fell through to "unknown|uefa champions league". The two rows therefore
    never grouped, which is why 2,195 and 532 matches for one competition
    survived the first cleanup as separate leagues.
    """
    norm_name = normalize(name)
    alias = _canonical_alias(norm_name)
    if alias != norm_name or _is_alias_family(norm_name):
        return alias
    return f"{normalize(country or '')}|{norm_name}"


def _is_alias_family(norm_name: str) -> bool:
    from ingestion.common import _LEAGUE_ALIASES

    words = set(norm_name.split())
    return any(all(marker in words for marker in markers) for _canonical, markers in _LEAGUE_ALIASES)


def find_duplicate_groups(conn) -> dict[str, list]:
    groups: dict[str, list] = defaultdict(list)
    for row in conn.execute("SELECT id, name, country, display_name, tier FROM leagues ORDER BY id"):
        groups[_group_key(row["country"], row["name"])].append(row)
    return {k: v for k, v in groups.items() if len(v) > 1}


def _canonical_of(members: list, conn) -> int:
    """Keep the row carrying the most matches - it has the most history
    attached, so merging into it moves the least data and preserves the
    fixtures other tables already reference."""
    counts = {
        m["id"]: conn.execute("SELECT COUNT(*) c FROM matches WHERE league_id=?", (m["id"],)).fetchone()["c"]
        for m in members
    }
    return max(members, key=lambda m: (counts[m["id"]], -m["id"]))["id"]


def find_duplicate_teams(conn) -> list[tuple[int, list[int]]]:
    """Teams whose normalized names are IDENTICAL. Returns (keeper, [dupes]).

    Deliberately exact-match-only, not affix-stripping: "Bayern München" x4 is
    unambiguous, whereas deciding that "Bahia" and "EC Bahia" are the same club
    is a judgement call that could merge genuinely different sides. Women's,
    youth and reserve teams are separated by the qualifier guard.
    """
    from ingestion.common import _qualifiers

    buckets: dict[tuple, list] = defaultdict(list)
    for row in conn.execute(
        "SELECT t.id, t.name, "
        "  (SELECT COUNT(*) FROM matches m WHERE m.home_team_id=t.id OR m.away_team_id=t.id) AS n_matches "
        "FROM teams t"
    ).fetchall():
        norm = normalize(row["name"])
        if not norm:
            continue
        buckets[(norm, _qualifiers(norm))].append(row)

    out = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Keep the row carrying the most history so the least data moves.
        keeper = max(members, key=lambda m: (m["n_matches"], -m["id"]))
        out.append((keeper["id"], [m["id"] for m in members if m["id"] != keeper["id"]]))
    return out


# --------------------------------------------------------------------------
# Shadow rows left by the ORIGINAL resolve_league/resolve_team
# --------------------------------------------------------------------------
#
# The group key above is `country|name`, so it never sees the largest remaining
# family of duplicates: a row whose country is "Unknown" shadowing the same
# competition under its real country. Those came from `legacy_import` on
# 2026-07-28, which called resolve_league with country=None - and in the code of
# that day (see git show b2e5090:ingestion/common.py) the whole matching block
# sat under `if norm_country:`, so a missing country skipped matching entirely
# and went straight to creating `unknown|<name>`. 100 leagues carry that stamp.
#
# Name equality alone CANNOT authorise these merges: "Bhutan: Premier League"
# and "England: Premier league" share a name and are different competitions,
# and "Unknown: Premier League" carries 380 matches that may belong to neither.
# So a merge is only proposed when the two rows demonstrably share clubs.

MIN_LEAGUE_OVERLAP = 0.50
MIN_SHARED_CLUBS = 4

# Below this, a row's history is too thin to tell "same club spelled differently"
# from "different club we have barely seen".
MIN_MATCHES_TO_AUTO_MERGE = 10


# Trailing markers that make a row a SECOND side of the same club rather than a
# spelling of the first. ingestion.common._QUALIFIER_WORDS covers "b", "ii" and
# the age groups; these are the ones it does not, and they matter here because
# _tokens() discards bare digits - so "Colorado Rapids 2" reduces to exactly the
# tokens of "Colorado Rapids", and "CF Villarreal C" to those of "Villarreal".
_RESERVE_MARKERS = frozenset({"c", "d", "2", "3", "ii", "iii", "iv"})


def _reserve_marker(name: str) -> str | None:
    parts = normalize(name).split()
    return parts[-1] if parts and parts[-1] in _RESERVE_MARKERS else None


def _unmatched_any(query: list[str], candidate: list[str]) -> int:
    """Query tokens with no partner in candidate, counting tokens of ANY length.

    ingestion.football_data_import._pair_match ignores tokens under four
    characters when deciding whether a name is fully accounted for, which is
    correct for expanding "Man United" but wrong for deciding two registry rows
    are one club: it treats the "-PB" in "Botafogo-PB" as noise.
    """
    used: set[int] = set()
    missing = 0
    for q in query:
        for i, c in enumerate(candidate):
            if i in used:
                continue
            if q == c or (len(q) >= 3 and c.startswith(q)) or (len(c) >= 3 and q.startswith(c)) \
                    or (len(q) >= 5 and q in c) or (len(c) >= 5 and c in q):
                used.add(i)
                break
        else:
            missing += 1
    return missing


def _league_club_sets(conn) -> dict[int, set[int]]:
    sets: dict[int, set[int]] = defaultdict(set)
    for row in conn.execute(
        "SELECT league_id, home_team_id AS t FROM matches "
        "UNION SELECT league_id, away_team_id FROM matches"
    ):
        if row["league_id"] is not None:
            sets[row["league_id"]].add(row["t"])
    return sets


def find_shadow_leagues(conn) -> list[dict]:
    """Unknown-country league rows that duplicate a properly attributed one.

    Requires the same normalized name, the same qualifiers (so a women's or U23
    edition never folds onto the senior competition - "Allsvenskan Women" and
    "allsvenskan" share every club and are still different leagues), and
    corroboration that the two rows actually describe the same competition:
    either they share most of their clubs, or the shadow row has no matches at
    all and merging it away moves nothing.
    """
    from ingestion.common import _qualifiers

    rows = conn.execute("SELECT id, name, country, display_name FROM leagues").fetchall()
    clubs = _league_club_sets(conn)
    by_name: dict[tuple, list] = defaultdict(list)
    for row in rows:
        norm = normalize(row["name"])
        by_name[(norm, _qualifiers(norm))].append(row)

    proposals = []
    for members in by_name.values():
        if len(members) < 2:
            continue
        named = [m for m in members if (m["country"] or "Unknown") not in ("Unknown", "")]
        shadows = [m for m in members if (m["country"] or "Unknown") in ("Unknown", "")]
        if not named or not shadows:
            continue
        for shadow in shadows:
            shadow_clubs = clubs.get(shadow["id"], set())
            best, best_overlap, best_shared = None, 0.0, 0
            for candidate in named:
                cand_clubs = clubs.get(candidate["id"], set())
                if not shadow_clubs or not cand_clubs:
                    continue
                shared = len(shadow_clubs & cand_clubs)
                overlap = shared / len(shadow_clubs | cand_clubs)
                if overlap > best_overlap:
                    best, best_overlap, best_shared = candidate, overlap, shared
            if best is not None and best_overlap >= MIN_LEAGUE_OVERLAP and best_shared >= MIN_SHARED_CLUBS:
                reason = f"shares {best_shared} clubs, overlap {best_overlap:.2f}"
            elif not shadow_clubs and len(named) == 1:
                best, reason = named[0], "shadow row has no matches"
            else:
                continue
            proposals.append({
                "keep": best["id"], "keep_name": best["display_name"],
                "drop": shadow["id"], "drop_name": shadow["display_name"],
                "n_keep": len(clubs.get(best["id"], set())),
                "n_drop": len(shadow_clubs), "reason": reason,
            })
    return proposals


def find_variant_teams(conn) -> list[dict]:
    """Same club stored under two different names ("PSV" / "PSV Eindhoven").

    find_duplicate_teams above only merges IDENTICAL normalized names, which is
    why these survived. The extra evidence required here is behavioural, not
    textual: two rows for one club can never appear in the same match, and must
    have been seen in the same competition. The name test reuses the matcher
    from ingestion/football_data_import (tested there), which requires every
    distinctive word to be accounted for - so "Club Brugge" cannot absorb
    "Cercle Brugge".
    """
    from ingestion.common import _qualifiers
    from ingestion.football_data_import import _config, _pair_match, _tokens

    cfg = _config()
    noise = frozenset(cfg.get("noise_tokens") or [])
    aliases = cfg.get("token_aliases") or {}

    teams = conn.execute(
        "SELECT t.id, t.name, "
        "  (SELECT COUNT(*) FROM matches m WHERE m.home_team_id=t.id OR m.away_team_id=t.id) n "
        "FROM teams t"
    ).fetchall()

    leagues_of: dict[int, set[int]] = defaultdict(set)
    for row in conn.execute(
        "SELECT home_team_id AS t, league_id FROM matches "
        "UNION SELECT away_team_id, league_id FROM matches"
    ):
        leagues_of[row["t"]].add(row["league_id"])

    # Two rows that ever met in one match are definitively different clubs.
    opponents: dict[int, set[int]] = defaultdict(set)
    for row in conn.execute("SELECT home_team_id h, away_team_id a FROM matches"):
        opponents[row["h"]].add(row["a"])
        opponents[row["a"]].add(row["h"])

    tokens = {t["id"]: _tokens(t["name"], noise, aliases) for t in teams}
    by_first: dict[str, list] = defaultdict(list)
    for t in teams:
        if tokens[t["id"]]:
            by_first[tokens[t["id"]][0]].append(t)

    proposals, review = [], []
    for bucket in by_first.values():
        for i, a in enumerate(bucket):
            for b in bucket[i + 1:]:
                if b["id"] in opponents.get(a["id"], set()):
                    continue
                if _qualifiers(normalize(a["name"])) != _qualifiers(normalize(b["name"])):
                    continue
                if _reserve_marker(a["name"]) != _reserve_marker(b["name"]):
                    continue
                ta, tb = tokens[a["id"]], tokens[b["id"]]
                # EVERY token must be accounted for in both directions, at any
                # length. _pair_match's own threshold ignores tokens under four
                # characters, which is right when expanding a broadcast
                # abbreviation but wrong here: the two-letter state suffix is the
                # whole of what separates Botafogo-PB from Botafogo and
                # Fluminense-PI from Fluminense. Using that threshold proposed
                # both of those merges.
                if _unmatched_any(ta, tb) or _unmatched_any(tb, ta):
                    continue
                if not _pair_match(ta, tb)[0]:
                    continue
                shared_leagues = leagues_of.get(a["id"], set()) & leagues_of.get(b["id"], set())
                if not shared_leagues and a["n"] and b["n"]:
                    continue
                keep, drop = (a, b) if (a["n"], -a["id"]) >= (b["n"], -b["id"]) else (b, a)
                entry = {
                    "keep": keep["id"], "keep_name": keep["name"], "n_keep": keep["n"],
                    "drop": drop["id"], "drop_name": drop["name"], "n_drop": drop["n"],
                    "reason": (f"never met; {len(shared_leagues)} shared league(s)"
                               if shared_leagues else "never met; one side has no matches"),
                }
                # A row with almost no history is not evidence of anything - it
                # is as likely to be a different club that we have barely seen
                # ("FC Hertha 03" against "Hertha BSC", one match). Those are
                # reported for a human to judge, never merged automatically.
                if min(keep["n"], drop["n"]) < MIN_MATCHES_TO_AUTO_MERGE:
                    entry["reason"] += f"; only {min(keep['n'], drop['n'])} matches on the thinner row"
                    review.append(entry)
                else:
                    proposals.append(entry)
    return proposals, review


# Every table with a league_id foreign key. Missing one leaves a row pointing at
# a league that is about to be deleted, and SQLite raises IntegrityError on the
# DELETE - which is how the first --apply run aborted, having handled only
# matches/teams/standings/league_provider_map and not the other three.
_LEAGUE_REFERENCING_TABLES = (
    "matches", "teams", "standings", "league_provider_map",
    "standings_mismatches", "player_season_stats",
)


def _repoint_league(conn, keep: int, drop: int) -> None:
    """Move every reference off `drop` and onto `keep`, then remove `drop`.

    UPDATE OR IGNORE alone is not enough: where the target already holds the row
    that a uniqueness constraint protects (league_provider_map is UNIQUE on
    league_id+provider_name), the update is silently skipped and the original
    row survives still pointing at the doomed league. So anything left behind
    after the update is deleted rather than assumed to have moved.
    """
    for table in _LEAGUE_REFERENCING_TABLES:
        try:
            conn.execute(f"UPDATE OR IGNORE {table} SET league_id=? WHERE league_id=?", (keep, drop))
            conn.execute(f"DELETE FROM {table} WHERE league_id=?", (drop,))
        except Exception:
            pass  # table may not exist in an older database
    # PRIMARY KEY on league_id, so the surviving league usually already has one.
    conn.execute("DELETE FROM league_refresh_state WHERE league_id=?", (drop,))
    conn.execute("DELETE FROM leagues WHERE id=?", (drop,))


# Every (table, column) with a teams(id) foreign key. The original merge covered
# standings, players and team_provider_map only, so the four added later -
# player_match_stats, player_goal_predictions, standings_mismatches (which has
# TWO team columns) and player_season_stats - were left pointing at a team about
# to be deleted, and the DELETE raised IntegrityError.
# Every column pointing at teams(id). A table missing from here is not a
# cosmetic omission: _repoint_team deletes the losing row at the end, and the
# foreign key then refuses, aborting the whole merge. player_team_history was
# added to the schema without being added here and did exactly that -
# tests/test_merge_references.py now fails if the two drift apart again, which
# is cheaper than finding out mid-merge.
_TEAM_REFERENCING_COLUMNS = (
    ("standings", "team_id"), ("players", "team_id"), ("team_provider_map", "team_id"),
    ("player_match_stats", "team_id"), ("player_goal_predictions", "team_id"),
    ("player_season_stats", "team_id"), ("player_team_history", "team_id"),
    ("standings_mismatches", "top_team_id"), ("standings_mismatches", "bottom_team_id"),
)


# --- Affix-only club-name variants -----------------------------------------
#
# find_variant_teams reports 144 pairs it will not act on, and they are not one
# kind of thing. Three kinds share that list:
#
#   punctuation      "FC Barcelona" / "Barcelona", "Bolton Wanderers FC" /
#                    "Bolton Wanderers". One club, one club-type abbreviation.
#   ambiguous        "UD Logroñés" / "SD Logroñés" are TWO CLUBS in one city.
#                    "Gimnasia L.P." / "Gimnasia M." are La Plata and Mendoza.
#   not clubs        "Winner Match 16" / "Winner Match 19" - cup-bracket
#                    placeholders that became team rows.
#
# This finds the first kind and nothing else, by requiring one name to be the
# other PLUS club-type affixes. A SUPERSET test, not affix-stripping, and the
# difference is the whole safety argument: stripping reduces both "UD Logroñés"
# and "SD Logroñés" to "logrones" and merges two real clubs, whereas neither is
# a superset of the other so this refuses them. It refuses "Wolverhampton" /
# "Wolves" too, which IS one club - accepting a miss to avoid that class of hit.
_CLUB_TYPE_AFFIXES = {
    "fc", "afc", "cf", "sc", "ac", "as", "ss", "ssc", "cd", "ud", "sd", "rc",
    "sv", "vfl", "vfb", "fk", "nk", "hk", "gk", "if", "bk", "sk", "ck", "ks",
    "cs", "us", "ad", "ca", "club", "cp", "sp", "spvgg", "fsv", "tsg", "tsv",
    "bsc", "msv", "ssv", "vfr", "kfc", "fsc", "de", "futbol", "football",
}

# A stray with real history is not a punctuation artefact - it is a row
# something has been writing to, and merging it moves matches that may not
# belong. Two is the ceiling seen on the genuine artefacts in this data.
MAX_STRAY_MATCHES = 2


def find_affix_only_variants(conn) -> tuple[list[dict], list[dict]]:
    """(safe, rejected) - pairs differing ONLY by club-type affixes.

    Reads find_variant_teams' review list rather than re-deriving it, so this
    can only ever narrow what that function already found.
    """
    _, review = find_variant_teams(conn)
    safe, rejected = [], []
    for p in review:
        a, b = set(normalize(p["keep_name"]).split()), set(normalize(p["drop_name"]).split())
        if a == b:
            rejected.append({**p, "why": "identical once normalized - the exact pass owns this"})
            continue
        extra = (a - b) if a > b else (b - a) if b > a else None
        if extra is None:
            rejected.append({**p, "why": "neither name contains the other - may be two clubs"})
        elif not extra <= _CLUB_TYPE_AFFIXES:
            rejected.append({**p, "why": f"differs by {sorted(extra)}, not a club-type affix"})
        elif p["n_drop"] > MAX_STRAY_MATCHES:
            rejected.append({**p, "why": f"stray carries {p['n_drop']} matches, not an artefact"})
        else:
            safe.append({**p, "extra": sorted(extra)})
    return safe, rejected


def find_placeholder_teams(conn) -> list[dict]:
    """Team rows that name a slot in a draw rather than a club.

    DELETED, not merged, and that is the only honest option: "Winner Match 16"
    cannot be folded into any club, because nothing records which club it turned
    out to be. ingestion/common.py::is_placeholder_team now refuses to create
    them; this removes the seven already here.

    What makes them worth removing rather than tolerating is what got attached.
    The provider published the bracket, then later hung a RESULT on the stub
    instead of replacing the names, so the database holds "Winner Match 16 0-1
    Winner Match 14" as a finished match - and the platform spent 90 odds rows,
    128 predictions and 151 research findings on fixtures whose participants
    were unknown. An unattributable score is not thin data; no club can be
    credited with it, so it can never inform anything.
    """
    from ingestion.common import is_placeholder_team

    out = []
    for row in conn.execute(
            "SELECT t.id, t.name, "
            "  (SELECT COUNT(*) FROM matches m WHERE m.home_team_id=t.id OR m.away_team_id=t.id) n "
            "FROM teams t"):
        if is_placeholder_team(row["name"]):
            out.append({"id": row["id"], "name": row["name"], "n_matches": row["n"]})
    return out


def resolve_variant_chains(pairs: list[dict]) -> list[tuple[int, list[int], dict]]:
    """Collapse overlapping pairs into (canonical, [drops], names) per club.

    Pairs are proposed independently, so one club can appear in several of them
    pointing at DIFFERENT survivors. Académico Viseu is three rows and three
    pairs: #1143 into #1817, #6615 into #1143, and #6615 into #1817. Applied in
    the order they arrive, the first deletes #1143 and the second then repoints
    a row onto a team that no longer exists.

    So the pairs are treated as edges of a graph and each connected component is
    merged onto ONE survivor - the row carrying the most matches, so the least
    history moves. Union-find rather than a special case for Viseu, because the
    next chain will not be Viseu.
    """
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    matches: dict[int, int] = {}
    names: dict[int, str] = {}
    for p in pairs:
        union(p["keep"], p["drop"])
        matches[p["keep"]] = max(matches.get(p["keep"], 0), p["n_keep"])
        matches[p["drop"]] = max(matches.get(p["drop"], 0), p["n_drop"])
        names[p["keep"]], names[p["drop"]] = p["keep_name"], p["drop_name"]

    components: dict[int, list[int]] = defaultdict(list)
    for team_id in parent:
        components[find(team_id)].append(team_id)

    out = []
    for members in components.values():
        canonical = max(members, key=lambda t: (matches.get(t, 0), -t))
        drops = sorted(t for t in members if t != canonical)
        if drops:
            out.append((canonical, drops, names))
    return out


def _repoint_team(conn, keep: int, drop: int) -> None:
    """Move every reference off `drop` onto `keep`, then remove `drop`.

    Matches are repointed outright; everything else is updated with OR IGNORE
    and then swept, because a uniqueness constraint can silently skip the update
    and leave the row behind (see _repoint_league for the same trap).
    """
    conn.execute("UPDATE matches SET home_team_id=? WHERE home_team_id=?", (keep, drop))
    conn.execute("UPDATE matches SET away_team_id=? WHERE away_team_id=?", (keep, drop))
    for table, column in _TEAM_REFERENCING_COLUMNS:
        try:
            conn.execute(f"UPDATE OR IGNORE {table} SET {column}=? WHERE {column}=?", (keep, drop))
            conn.execute(f"DELETE FROM {table} WHERE {column}=?", (drop,))
        except Exception:
            pass  # table may not exist in an older database
    conn.execute("DELETE FROM teams WHERE id=?", (drop,))


def find_self_play_matches(conn) -> list[dict]:
    """Matches where one team is recorded as playing itself.

    A club never plays itself, so every one of these is the fingerprint of the
    old resolve_team collapsing two different clubs onto a single row at
    ingestion time. They are not recoverable - the identity of the other side is
    gone - and they poison form features, which read the row as both a home and
    an away fixture for the same club.
    """
    return [dict(r) for r in conn.execute(
        "SELECT m.id, m.match_date, m.primary_source, t.name "
        "FROM matches m JOIN teams t ON t.id = m.home_team_id "
        "WHERE m.home_team_id = m.away_team_id ORDER BY m.id"
    )]


# Every table keyed on match_id. Children go first so the parent delete has
# nothing left to cascade-check.
#
# match_features was missing from this list, and the 2026-08-06 run left 8,243
# orphaned feature rows behind - rows the trainer would read for matches that no
# longer exist. Nothing else was affected: every other table here was repointed
# correctly. Any table gaining a match_id column must be added, which is what
# the completeness test in tests/test_merge_entities.py now enforces rather than
# leaving to memory.
_MATCH_REFERENCING_TABLES = (
    "predictions", "odds", "corners", "match_stats", "match_provider_map",
    "match_research", "player_goal_predictions", "standings_mismatches",
    "live_scores", "player_match_stats", "match_features", "agent_runs",
)


def _delete_matches(conn, match_ids: list[int]) -> int:
    """Delete matches and everything hanging off them, in one pass per table.

    Batched through a temp table rather than looping per id: ten statements per
    match across ~17,600 duplicates is 176,000 round trips, and each one of them
    is a full scan because no child table indexes match_id.
    """
    if not match_ids:
        return 0
    conn.execute("DROP TABLE IF EXISTS temp.doomed_matches")
    conn.execute("CREATE TEMP TABLE doomed_matches (id INTEGER PRIMARY KEY)")
    conn.executemany("INSERT OR IGNORE INTO doomed_matches (id) VALUES (?)",
                     [(m,) for m in match_ids])
    for table in _MATCH_REFERENCING_TABLES:
        try:
            conn.execute(f"DELETE FROM {table} WHERE match_id IN (SELECT id FROM doomed_matches)")
        except Exception:
            pass  # table may not exist, or may not key on match_id
    conn.execute("DELETE FROM matches WHERE id IN (SELECT id FROM doomed_matches)")
    conn.execute("DROP TABLE temp.doomed_matches")
    return len(match_ids)


def find_duplicate_matches(conn) -> list[tuple[int, list[int]]]:
    """Fixtures that are the same real match: same normalized team names on the
    same calendar day. Returns (keeper_id, [duplicate_ids])."""
    rows = conn.execute(
        "SELECT m.id, substr(m.match_date,1,10) AS day, ht.name AS home, at.name AS away, "
        "       (SELECT COUNT(*) FROM predictions p WHERE p.match_id=m.id) AS n_preds "
        "FROM matches m JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id"
    ).fetchall()

    buckets: dict[tuple, list] = defaultdict(list)
    for r in rows:
        buckets[(r["day"], normalize(r["home"]), normalize(r["away"]))].append(r)

    out = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Keep whichever already carries the most predictions, then the oldest id.
        keeper = max(members, key=lambda m: (m["n_preds"], -m["id"]))
        out.append((keeper["id"], [m["id"] for m in members if m["id"] != keeper["id"]]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="actually write changes (default is a dry run)")
    # Scoping exists because the phases have very different blast radii. The
    # full run rewrites leagues, shadow leagues, club-name variants, teams,
    # fixtures and self-play rows in one pass - correct when all of those are
    # wanted, and far more than is wanted when the only thing that changed is
    # that four clubs became visible as duplicates.
    #
    # `teams` is the exact-name merge ONLY (find_duplicate_teams). It excludes
    # find_variant_teams, which is the judgement-call tier - "VfL Bochum 1848"
    # against "Bochum" - and belongs to a decision someone has actually made.
    parser.add_argument("--merge-team-ids", action="append", default=[], metavar="A,B[,C]",
                        help="merge these team ids into one, because a HUMAN confirmed they are "
                             "one club. Repeatable. Explicit ids rather than names, so the "
                             "judgement lives in the command instead of in a rule that would "
                             "also catch clubs sharing a word.")
    parser.add_argument("--only", choices=("all", "teams", "affix-variants", "placeholders"), default="all",
                        help="limit which merges run (default: all)")
    args = parser.parse_args()

    # Club names carry characters outside the Windows console's cp1252 default
    # ("Žalgiris", "Preußen Münster"), and an unencodable one raised
    # UnicodeEncodeError mid-report - which, since the report runs before the
    # backup, aborted the whole run rather than corrupting anything.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    conn = get_connection()
    try:
        if args.merge_team_ids:
            for spec in args.merge_team_ids:
                ids = [int(x) for x in spec.replace(" ", "").split(",") if x]
                rows = conn.execute(
                    "SELECT t.id, t.name, (SELECT COUNT(*) FROM matches m "
                    "  WHERE m.home_team_id=t.id OR m.away_team_id=t.id) n "
                    f"FROM teams t WHERE t.id IN ({','.join('?'*len(ids))})", ids).fetchall()
                missing = set(ids) - {r["id"] for r in rows}
                if missing:
                    print(f"  no such team id(s): {sorted(missing)} - skipping {spec}")
                    continue
                # A club never plays itself, so a fixture between two of these
                # rows would prove they are not one club - and this is the one
                # path with no automatic evidence behind it, so it checks.
                holes = ",".join("?" * len(ids))
                met = conn.execute(
                    f"SELECT count(*) FROM matches WHERE home_team_id IN ({holes}) "
                    f"AND away_team_id IN ({holes})", ids + ids).fetchone()[0]
                if met:
                    print(f"  REFUSED {spec}: these rows have played each other {met} time(s) "
                          f"- they are not one club")
                    continue
                keeper = max(rows, key=lambda r: (r["n"], -r["id"]))
                losers = [r for r in rows if r["id"] != keeper["id"]]
                total = keeper["n"] + sum(r["n"] for r in losers)
                print(f"  {keeper['name']} (#{keeper['id']}, {keeper['n']} matches) <- "
                      + ", ".join(f"{r['name']} (#{r['id']}, {r['n']})" for r in losers)
                      + f"   -> {total} matches")
                if not args.apply:
                    continue
                for loser in losers:
                    _repoint_team(conn, keeper["id"], loser["id"])
            if args.apply:
                conn.commit()
                print("\nmerged. Duplicate FIXTURES may now be visible that were hidden "
                      "behind separate team ids - run a dry run to see them.")
            else:
                print("\nreport only - re-run with --apply.")
            return 0

        league_groups = find_duplicate_groups(conn)
        dup_teams = find_duplicate_teams(conn)
        dup_matches = find_duplicate_matches(conn)
        shadow_leagues = find_shadow_leagues(conn)
        variant_teams, variant_review = find_variant_teams(conn)
        n_dup_leagues = sum(len(v) - 1 for v in league_groups.values())
        n_dup_teams = sum(len(d) for _, d in dup_teams)
        n_dup_matches = sum(len(d) for _, d in dup_matches)

        print(f"duplicate league groups : {len(league_groups)}  ({n_dup_leagues} rows would be merged away)")
        print(f"duplicate teams         : {n_dup_teams}")
        print(f"duplicate fixtures      : {n_dup_matches}  (recomputed after team merge when applying)")
        self_play = find_self_play_matches(conn)
        print(f"shadow 'Unknown' leagues: {len(shadow_leagues)}")
        print(f"team playing itself     : {len(self_play)}  (deleted, not merged - unrecoverable)")
        print(f"same club, two names    : {len(variant_teams)}  ({len(variant_review)} more need a human)")
        print()
        for key, members in list(league_groups.items())[:12]:
            canonical = _canonical_of(members, conn)
            print(f"  [{key}]")
            for m in members:
                mark = "KEEP  " if m["id"] == canonical else "merge "
                print(f"    {mark} #{m['id']:<5} {m['country'] or '?':<16} {m['name']}")
        if len(league_groups) > 12:
            print(f"  ... and {len(league_groups) - 12} more groups")

        if shadow_leagues:
            print(f"\n=== SHADOW LEAGUES ({len(shadow_leagues)}) - each needs the evidence to stand up ===")
            for p in shadow_leagues:
                print(f"  KEEP  #{p['keep']:<5} {p['keep_name'][:44]:46s} {p['n_keep']:3d} clubs")
                print(f"  merge #{p['drop']:<5} {p['drop_name'][:44]:46s} {p['n_drop']:3d} clubs   [{p['reason']}]")

        if variant_teams:
            print(f"\n=== SAME CLUB, TWO NAMES ({len(variant_teams)}) ===")
            for p in variant_teams:
                print(f"  KEEP  #{p['keep']:<5} {p['keep_name'][:36]:38s} {p['n_keep']:4d} matches")
                print(f"  merge #{p['drop']:<5} {p['drop_name'][:36]:38s} {p['n_drop']:4d} matches   [{p['reason']}]")

        if variant_review:
            print(f"\n=== NOT MERGED - too little history to be sure ({len(variant_review)}) ===")
            print("    Reported only, never applied. Decide these by hand if any are real.")
            for p in variant_review[:25]:
                print(f"  #{p['keep']:<5} {p['keep_name'][:30]:32s} {p['n_keep']:4d}  vs  "
                      f"#{p['drop']:<5} {p['drop_name'][:30]:32s} {p['n_drop']:4d}")
            if len(variant_review) > 25:
                print(f"  ... and {len(variant_review) - 25} more")

        if not args.apply:
            print("\nDRY RUN - nothing written. Re-run with --apply to perform the merge.")
            return 0

        backup = DB_PATH.with_name(f"{DB_PATH.stem}.pre-merge-{datetime.now():%Y%m%d-%H%M%S}.db")
        print(f"\nbacking up to {backup.name} ...")
        conn.close()
        shutil.copy2(DB_PATH, backup)
        conn = get_connection()
        print("backup complete")

        if args.only == "placeholders":
            ghosts = find_placeholder_teams(conn)
            ids = [g["id"] for g in ghosts]
            if not ids:
                print("no placeholder team rows found")
                return 0
            q = ",".join("?" * len(ids))
            doomed = [r["id"] for r in conn.execute(
                f"SELECT id FROM matches WHERE home_team_id IN ({q}) OR away_team_id IN ({q})",
                ids + ids)]
            # Children before parents, and foreign keys off for the sweep - the
            # same reasoning as the fixture pass below: none of these FK columns
            # is indexed, so an ON delete re-scans 1.3M odds rows per match.
            conn.execute("PRAGMA foreign_keys=OFF")
            removed = {}
            if doomed:
                mq = ",".join("?" * len(doomed))
                for table in ("predictions", "odds", "player_goal_predictions", "match_stats",
                              "corners", "match_provider_map", "match_research",
                              "player_match_stats", "standings_mismatches"):
                    try:
                        removed[table] = conn.execute(
                            f"DELETE FROM {table} WHERE match_id IN ({mq})", doomed).rowcount
                    except Exception:
                        pass
                removed["matches"] = conn.execute(
                    f"DELETE FROM matches WHERE id IN ({mq})", doomed).rowcount
            for table, column in _TEAM_REFERENCING_COLUMNS:
                try:
                    conn.execute(f"DELETE FROM {table} WHERE {column} IN ({q})", ids)
                except Exception:
                    pass
            removed["teams"] = conn.execute(
                f"DELETE FROM teams WHERE id IN ({q})", ids).rowcount
            conn.execute("PRAGMA foreign_keys=ON")
            conn.commit()
            for t, n in removed.items():
                if n:
                    print(f"  deleted {n:>4} from {t}")
            print(f"\nremoved {len(ids)} placeholder team rows and "
                  f"{len(doomed)} unattributable match(es)")
            return 0

        if args.only == "affix-variants":
            # One survivor per club, chains resolved first - see
            # resolve_variant_chains for why sequential pairs corrupt.
            safe, _rejected = find_affix_only_variants(conn)
            merged = 0
            for canonical, drops, names in resolve_variant_chains(safe):
                for drop in drops:
                    _repoint_team(conn, canonical, drop)
                    merged += 1
                if len(drops) > 1:
                    print(f"  chain: {names.get(canonical, canonical)} <- "
                          f"{', '.join(str(names.get(d, d)) for d in drops)}")
            conn.commit()
            print(f"merged {merged} affix-only club-name variants")
            print("\naffix variants only - leagues, fixtures, ambiguous name pairs "
                  "and self-play rows were left alone.")
            return 0

        if args.only == "teams":
            # Exact-name duplicates only, and deliberately NOT the fixture pass
            # that normally follows. Repointing a club's matches does expose
            # fixture duplicates - that is why the full run re-derives them
            # afterwards - but acting on those is a separate decision about a
            # different table, and running it unasked is exactly the wider blast
            # radius this flag exists to avoid. `--only all` still does both.
            merged_teams = 0
            for keeper, dups in find_duplicate_teams(conn):
                for dup in dups:
                    _repoint_team(conn, keeper, dup)
                    merged_teams += 1
            conn.commit()
            print(f"merged {merged_teams} duplicate teams")
            print("\nteams only - leagues, club-name variants, fixtures and self-play rows "
                  "were left alone.")
            return 0

        merged_leagues = merged_matches = 0
        for members in league_groups.values():
            canonical = _canonical_of(members, conn)
            for m in members:
                if m["id"] == canonical:
                    continue
                _repoint_league(conn, canonical, m["id"])
                merged_leagues += 1
        conn.commit()

        # Shadow rows are re-derived rather than reused: the group merge above
        # may already have removed one side of a pair found before it ran.
        merged_shadows = 0
        for p in find_shadow_leagues(conn):
            _repoint_league(conn, p["keep"], p["drop"])
            merged_shadows += 1
        conn.commit()
        print(f"merged {merged_shadows} shadow 'Unknown' leagues")

        # Looped: one club can hold three rows ("VfL Bochum 1848", "VfL Bochum",
        # "Bochum") and each pass collapses only one pair of them.
        merged_variants = 0
        for _ in range(5):
            batch, _review = find_variant_teams(conn)
            if not batch:
                break
            for p in batch:
                _repoint_team(conn, p["keep"], p["drop"])
                merged_variants += 1
            conn.commit()
        conn.commit()
        print(f"merged {merged_variants} same-club-different-name teams")

        # Teams before fixtures: repointing a club's matches onto one row is
        # what exposes the fixture duplicates that were previously hidden
        # behind different team ids for the same club.
        merged_teams = 0
        for keeper, dups in find_duplicate_teams(conn):
            for dup in dups:
                _repoint_team(conn, keeper, dup)
                merged_teams += 1
        conn.commit()
        print(f"merged {merged_teams} duplicate teams")

        # Re-derive after the league and team merges - both can expose further
        # fixture duplicates that were previously distinct by league or team id.
        #
        # Foreign keys are turned OFF for this phase, and that is not a shortcut.
        # With them on, each `DELETE FROM matches` re-scans every child table
        # looking for orphans, and none of those FK columns is indexed - against
        # 1.28M odds rows and ~17,600 duplicates that is quadratic, and a first
        # attempt ran for over an hour without finishing. The same delete with
        # children removed first took 18 seconds. Every child row is repointed or
        # deleted below before the parent goes, so there is nothing left for the
        # constraint to protect.
        conn.execute("PRAGMA foreign_keys=OFF")
        doomed: list[int] = []
        for keeper, dups in find_duplicate_matches(conn):
            for dup in dups:
                # Move anything worth keeping onto the survivor. OR IGNORE
                # respects the existing uniqueness constraints rather than
                # fighting them; whatever it skips is deleted with the parent.
                #
                # match_stats and the referee arrived with football-data.co.uk,
                # after this script was written. Both ride on the row being
                # dropped, and a duplicate fixture is exactly where they live -
                # that source supplies stats for matches another provider had
                # already recorded. Without them the merge discards them silently.
                conn.execute("UPDATE OR IGNORE odds SET match_id=? WHERE match_id=?", (keeper, dup))
                conn.execute("UPDATE OR IGNORE corners SET match_id=? WHERE match_id=?", (keeper, dup))
                conn.execute("UPDATE OR IGNORE match_stats SET match_id=? WHERE match_id=?", (keeper, dup))
                conn.execute(
                    "UPDATE matches SET referee = COALESCE(referee, "
                    "  (SELECT referee FROM matches d WHERE d.id=?)) WHERE id=?", (dup, keeper))
                conn.execute("UPDATE OR IGNORE match_provider_map SET match_id=? WHERE match_id=?", (keeper, dup))
                doomed.append(dup)
                merged_matches += 1
            if len(doomed) >= 2000:
                _delete_matches(conn, doomed)
                conn.commit()
                doomed = []
                print(f"  ... {merged_matches} duplicate fixtures collapsed")
        _delete_matches(conn, doomed)
        conn.commit()
        conn.execute("PRAGMA foreign_keys=ON")

        # Last, so it also catches any row the merges above turned into a
        # self-play fixture. find_variant_teams refuses to merge two rows that
        # ever met, so it should not create any - this is the belt to that brace.
        removed_self_play = _delete_matches(conn, [m["id"] for m in find_self_play_matches(conn)])
        conn.commit()
        print(f"deleted {removed_self_play} matches where a team played itself")

        print(f"\nmerged {merged_leagues} duplicate leagues and {merged_matches} duplicate fixtures")
        print(f"leagues now: {conn.execute('SELECT COUNT(*) c FROM leagues').fetchone()['c']}")
        print(f"matches now: {conn.execute('SELECT COUNT(*) c FROM matches').fetchone()['c']}")
        print(f"\nbackup kept at {backup}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
