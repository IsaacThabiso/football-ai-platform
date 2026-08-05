"""Full per-match statistics for matches that have been played.

The gap this closes, measured against finished matches:

                        last 7 days   all time
    final score            100.0%       99.9%
    match_stats              4.3%       54.8%
    corners                 16.5%       53.6%

The all-time figures come from football-data.co.uk's season CSVs, which cover
the major English and European divisions and publish after the fact. Nothing was
collecting detailed statistics for matches as they finished, so the RECENT end -
the only end that can inform a fixture being predicted this week - was nearly
empty. A model trained on cards and shots had those columns for one recent match
in twenty.

Bzzoiro's per-event stats endpoint carries all of it: shots, shots on target,
fouls, cards, possession, and team expected goals. It is already being called -
`corners_ingestion` requests this exact URL and keeps `corner_kicks`, throwing
the rest away. So this reads corners from the same response rather than fetching
twice, and the corners validation rule is reused rather than reimplemented: a
0-0 corner reading on a finished match is the known corruption pattern and is
still rejected here.

xG deserves its own note. `expected_goals` is the strongest single public
predictor of future scoring, the registry lists SportMonks as its only `xg`
provider, and no SportMonks key is configured - so this is the only team-level
xG the platform has ever had, and it arrives at no additional quota cost.
"""

import logging

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.corners_ingestion import _store as store_corners

logger = logging.getLogger(__name__)

# Bzzoiro reports several statistics as {"value", "total", "pct"} rather than a
# bare number. Only the flat ones are read here; a dict where an int is expected
# is skipped rather than coerced, so a shape change shows up as a missing column
# instead of a plausible wrong number.
def _num(block: dict, key: str):
    value = block.get(key)
    return value if isinstance(value, (int, float)) else None


# Provider key -> (home column, away column). Named explicitly rather than
# derived, so a renamed provider field fails loudly at review instead of
# silently writing NULLs forever.
_COLUMNS = {
    "ball_possession": ("possession_home", "possession_away"),
    "total_shots": ("shots_home", "shots_away"),
    "shots_on_target": ("shots_on_target_home", "shots_on_target_away"),
    "fouls": ("fouls_home", "fouls_away"),
    "yellow_cards": ("yellow_cards_home", "yellow_cards_away"),
    "red_cards": ("red_cards_home", "red_cards_away"),
    "expected_goals": ("expected_goals_home", "expected_goals_away"),
    "big_chances": ("big_chances_home", "big_chances_away"),
}


def extract_stats(payload: dict) -> dict:
    """Flatten one event's stats block into match_stats columns.

    Returns {} when the event carries no statistics. That is common and not an
    error: Bzzoiro publishes an event as soon as it finishes and fills the
    statistics in later, so a match played an hour ago legitimately has an empty
    block and should be retried, not recorded as having zero shots.
    """
    stats = (payload or {}).get("stats") or {}
    home, away = stats.get("home") or {}, stats.get("away") or {}
    if not home or not away:
        return {}

    out: dict = {}
    for key, (home_col, away_col) in _COLUMNS.items():
        home_value, away_value = _num(home, key), _num(away, key)
        if home_value is not None or away_value is not None:
            out[home_col], out[away_col] = home_value, away_value

    # Lower-profile matches get a reduced block: `total_shots` and
    # `expected_goals` are absent, while the parts they are made of are present.
    # Measured on a real event, the thin block still carried shots_on_target,
    # shots_off_target and a nested xg - so deriving these lifts shots and xG
    # coverage from "major fixtures only" to nearly everything Bzzoiro reports.
    if out.get("shots_home") is None and out.get("shots_away") is None:
        derived_home, derived_away = _total_shots(home), _total_shots(away)
        if derived_home is not None or derived_away is not None:
            out["shots_home"], out["shots_away"] = derived_home, derived_away

    if out.get("expected_goals_home") is None and out.get("expected_goals_away") is None:
        # {"xg": {"actual": 1.79}} - present on events that omit the flat key.
        home_xg, away_xg = _num(home.get("xg") or {}, "actual"), _num(away.get("xg") or {}, "actual")
        if home_xg is not None or away_xg is not None:
            out["expected_goals_home"], out["expected_goals_away"] = home_xg, away_xg

    return out


def _total_shots(block: dict):
    """On target + off target, when the provider omits the total.

    Blocked shots are deliberately NOT added: some events report them and some
    do not, so including them would make the column mean different things on
    different rows - worse than a slight undercount that is at least consistent.
    """
    on_target, off_target = _num(block, "shots_on_target"), _num(block, "shots_off_target")
    if on_target is None and off_target is None:
        return None
    return (on_target or 0) + (off_target or 0)


def _store_stats(conn, match_id: int, values: dict, source_provider: str) -> None:
    columns = list(values)
    marks = ",".join("?" * len(columns))
    updates = ", ".join(f"{c}=excluded.{c}" for c in columns)
    conn.execute(
        f"INSERT INTO match_stats (match_id, {', '.join(columns)}, source_provider) "
        f"VALUES (?, {marks}, ?) "
        f"ON CONFLICT(match_id) DO UPDATE SET {updates}, "
        f"source_provider=excluded.source_provider, fetched_at=datetime('now')",
        [match_id, *[values[c] for c in columns], source_provider],
    )


def ingest_match_stats_for_finished_matches(limit: int = 150, days_back: int = 30) -> dict:
    """Recently finished matches that have a Bzzoiro id but no statistics yet.

    Newest first, and bounded to `days_back`. Both deliberate: an old match
    without stats has almost certainly never had them published, and retrying
    the whole 223,600-match history every cycle would spend the entire run on
    matches that will never return anything. The recent end is also the end that
    matters - features for an upcoming fixture are built from the last few
    matches, not from 2014.
    """
    conn = get_connection()
    summary = {"stats_written": 0, "corners_validated": 0, "no_stats_published": 0, "failed": 0}
    try:
        matches = conn.execute(
            """
            SELECT m.id AS match_id, m.status, mp.provider_match_id AS event_id
            FROM matches m
            JOIN match_provider_map mp ON mp.match_id = m.id AND mp.provider_name = 'bzzoiro'
            LEFT JOIN match_stats s ON s.match_id = m.id
            WHERE m.status = 'FINISHED' AND s.match_id IS NULL
              AND m.match_date >= datetime('now', ?)
            ORDER BY m.match_date DESC
            LIMIT ?
            """,
            (f"-{days_back} days", limit),
        ).fetchall()

        for row in matches:
            r = call_specific("bzzoiro", "stats_detailed", event_id=row["event_id"])
            if not r.ok:
                summary["failed"] += 1
                continue

            values = extract_stats(r.data)
            if not values:
                summary["no_stats_published"] += 1
                continue

            _store_stats(conn, row["match_id"], values, "bzzoiro")
            summary["stats_written"] += 1

            # Corners from the SAME response - the reason this does not simply
            # call the corners endpoint separately. Reuses that module's
            # validation so the 0-0-on-a-finished-match rule stays in one place.
            home = ((r.data or {}).get("stats") or {}).get("home") or {}
            away = ((r.data or {}).get("stats") or {}).get("away") or {}
            if "corner_kicks" in home and "corner_kicks" in away:
                if store_corners(conn, row["match_id"], "bzzoiro", row["status"],
                                 home["corner_kicks"], away["corner_kicks"]):
                    summary["corners_validated"] += 1

            # Committed per row, never across the next network call: the usage
            # logger writes on its own connection and SQLite has one writer.
            # Corners ingestion learned this the hard way.
            conn.commit()
    finally:
        conn.close()
    return summary


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print(ingest_match_stats_for_finished_matches(limit=20))
