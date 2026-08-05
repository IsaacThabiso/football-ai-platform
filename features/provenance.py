"""Where every model input actually comes from, and how much of it exists.

This exists because the honest answer to "what is the model looking at?" was
previously unavailable without reading features/team_features.py line by line -
and reading it would still not have told you that 117,234 matches of shot data
were being selected by the trainer and thrown away, or that 176,353 half-time
scores were being read by nothing at all. Both were invisible precisely because
nothing displayed the feature set against the data behind it.

Coverage and providers are QUERIED, never hardcoded. A number typed into this
file would be wrong within a day and would keep looking authoritative; a number
read from the database is either right or obviously broken. The one thing
declared by hand is which feature belongs to which source, and
tests/test_provenance.py asserts that mapping covers FEATURE_COLUMNS exactly -
so adding a feature without saying where it comes from fails the suite rather
than quietly showing up as untraced.
"""

import time

from features.team_features import FEATURE_COLUMNS

# Matches that any coverage figure is measured against.
_FINISHED = "SELECT COUNT(*) FROM matches WHERE status='FINISHED'"

# Measured on the live database: the full sweep costs ~43 seconds, almost all of
# it in unavoidable aggregates - COUNT(DISTINCT match_id) over 1.28M odds rows,
# and GROUP BY source over every match. Serving that per request would make the
# page unusable and would put a heavy read on the same SQLite file the scheduler
# is writing to.
#
# Cached rather than indexed on purpose. Indexes built solely for a diagnostics
# page would tax every ingestion write forever to speed up a page nobody loads
# in a loop. Coverage moves on the scale of hours, so a ten-minute-old number is
# not a stale one - and the page prints when it was measured, so the reader can
# see for themselves rather than trust that it is live.
CACHE_TTL_SECONDS = 600
_CACHE: dict = {"at": 0.0, "report": None}


class Source:
    """One origin of model inputs: what it feeds, where it is stored, and the
    query that says how much of it we hold."""

    def __init__(self, key, label, kind, table, why, features, coverage_sql, provider_sql=None):
        self.key = key
        self.label = label
        #: Broad category, used only for grouping in the UI.
        self.kind = kind
        self.table = table
        self.why = why
        self.features = features
        self.coverage_sql = coverage_sql
        self.provider_sql = provider_sql


SOURCES: list[Source] = [
    Source(
        "results", "Match results", "Observed play", "matches.home_score / away_score",
        "Full-time scores. The base of every rolling-form window, and the only input "
        "with essentially complete coverage.",
        ["home_goals_scored_avg_5", "home_goals_scored_avg_10", "home_goals_scored_max_5",
         "home_goals_scored_std_5", "home_goals_conceded_avg_5", "home_goals_conceded_avg_10",
         "home_goals_conceded_max_5", "home_total_goals_avg_5", "home_total_goals_avg_10",
         "home_points_per_game_5", "home_points_per_game_10", "home_goal_difference_avg_5",
         "home_largest_margin_10", "home_over_25_streak_5", "home_btts_streak_5",
         "home_form_trend_points", "home_rest_days",
         "away_goals_scored_avg_5", "away_goals_scored_avg_10", "away_goals_scored_max_5",
         "away_goals_scored_std_5", "away_goals_conceded_avg_5", "away_goals_conceded_avg_10",
         "away_goals_conceded_max_5", "away_total_goals_avg_5", "away_total_goals_avg_10",
         "away_points_per_game_5", "away_points_per_game_10", "away_goal_difference_avg_5",
         "away_largest_margin_10", "away_over_25_streak_5", "away_btts_streak_5",
         "away_form_trend_points", "away_rest_days",
         "h2h_goals_avg", "h2h_home_wins", "h2h_max_goals",
         "total_goals_avg_combined", "form_differential"],
        "SELECT COUNT(*) FROM matches WHERE status='FINISHED' AND home_score IS NOT NULL",
        "SELECT primary_source AS provider, COUNT(*) n FROM matches WHERE status='FINISHED' "
        "GROUP BY 1 ORDER BY n DESC",
    ),
    Source(
        "half_time", "Half-time scores", "Observed play", "matches.home_score_ht / away_score_ht",
        "Added this session. The four half-time markets were trained AND served on "
        "full-time form alone, so a side that plays cagey first halves was "
        "indistinguishable from one with the same full-time average that starts fast.",
        ["home_ht_goals_avg", "home_ht_over_05_streak", "home_ht_goal_share", "home_sh_goals_avg",
         "home_ht_matches", "away_ht_goals_avg", "away_ht_over_05_streak", "away_ht_goal_share",
         "away_sh_goals_avg", "away_ht_matches", "league_avg_ht_goals"],
        "SELECT COUNT(*) FROM matches WHERE status='FINISHED' AND home_score_ht IS NOT NULL",
        "SELECT primary_source AS provider, COUNT(*) n FROM matches "
        "WHERE status='FINISHED' AND home_score_ht IS NOT NULL GROUP BY 1 ORDER BY n DESC",
    ),
    Source(
        "corners", "Corners", "Observed play", "corners (is_validated=1 only)",
        "Only validated rows are trusted: legacy corner data carried silent 0-0 readings "
        "on finished matches, and training on those taught the model that corners do not happen.",
        ["home_corners_for_avg", "home_corners_against_avg", "home_corner_matches",
         "away_corners_for_avg", "away_corners_against_avg", "away_corner_matches",
         "league_avg_corners_per_team"],
        "SELECT COUNT(DISTINCT match_id) FROM corners WHERE is_validated=1",
        "SELECT source_provider AS provider, COUNT(*) n FROM corners WHERE is_validated=1 "
        "GROUP BY 1 ORDER BY n DESC",
    ),
    Source(
        "cards", "Cards and fouls", "Observed play", "match_stats.yellow_cards_* / fouls_* / red_cards_*",
        "Feeds the four card markets. Red cards were label-only until this session - "
        "red_card was predicted with yellow-card features and nothing else.",
        ["home_cards_for_avg", "home_fouls_for_avg", "home_card_matches", "home_reds_for_avg",
         "away_cards_for_avg", "away_fouls_for_avg", "away_card_matches", "away_reds_for_avg",
         "league_avg_cards_per_team", "league_avg_fouls_per_team"],
        "SELECT COUNT(*) FROM match_stats WHERE yellow_cards_home IS NOT NULL",
        "SELECT source_provider AS provider, COUNT(*) n FROM match_stats GROUP BY 1 ORDER BY n DESC",
    ),
    Source(
        "shots", "Shots and accuracy", "Observed play", "match_stats.shots_* / shots_on_target_*",
        "The trainer was already selecting these columns into every card-market training "
        "row and discarding them - the closest thing here to a chance-creation measure, "
        "which sits upstream of every goals market. Goalkeeping is DERIVED from the same "
        "rows: a save is a shot on target that did not become a goal. There is no "
        "per-match keeper data here (player_match_stats is empty, 78 players flagged as "
        "goalkeepers), but save_rate still separates a side that faces little from one "
        "that resists well - a distinction conceded-per-game cannot make.",
        ["home_shots_for_avg", "home_sot_for_avg", "home_sot_ratio",
         "away_shots_for_avg", "away_sot_for_avg", "away_sot_ratio",
         "league_avg_shots_per_team", "league_avg_sot_per_team",
         "home_sot_against_avg", "home_saves_avg", "home_save_rate",
         "away_sot_against_avg", "away_saves_avg", "away_save_rate"],
        "SELECT COUNT(*) FROM match_stats WHERE shots_home IS NOT NULL",
        "SELECT source_provider AS provider, COUNT(*) n FROM match_stats "
        "WHERE shots_home IS NOT NULL GROUP BY 1 ORDER BY n DESC",
    ),
    Source(
        "referee", "Match official", "Observed play", "matches.referee",
        "Added this session. A 3.9x spread in cards per match across 286 officials had "
        "already been measured by the referee agent, and no model could see it. Averaged "
        "strictly over matches BEFORE the fixture, so it cannot leak.",
        ["referee_cards_avg", "referee_reds_avg", "referee_matches", "has_referee"],
        "SELECT COUNT(*) FROM matches WHERE status='FINISHED' AND referee IS NOT NULL",
        "SELECT primary_source AS provider, COUNT(*) n FROM matches "
        "WHERE referee IS NOT NULL GROUP BY 1 ORDER BY n DESC",
    ),
    Source(
        "odds", "Bookmaker odds", "Market", "odds (1x2 / totals, de-vigged)",
        "The strongest single input the models have (+0.062 AUC on home_win). Coverage below "
        "is historical; what matters for a live prediction is how many UPCOMING fixtures "
        "carry a price, which is far lower.",
        ["implied_home", "implied_draw", "implied_away", "implied_over_25", "has_market_odds"],
        "SELECT COUNT(DISTINCT match_id) FROM odds",
        "SELECT source_provider AS provider, COUNT(*) n FROM odds GROUP BY 1 ORDER BY n DESC",
    ),
    Source(
        "standings", "League tables", "Context", "standings",
        "Only the rank GAP between the two sides reaches the model, plus a flag saying "
        "whether it is real. Per-side rank was computed for years and never used.",
        ["rank_gap", "has_standings"],
        "SELECT COUNT(DISTINCT league_id) FROM standings",
        "SELECT source_provider AS provider, COUNT(*) n FROM standings GROUP BY 1 ORDER BY n DESC",
    ),
    Source(
        "league_env", "League environment", "Derived", "computed from matches",
        "Baseline scoring rates per league, so one global model per market can adapt to a "
        "structurally high-scoring division instead of needing a model per league.",
        ["league_pct_team_5plus", "league_pct_team_7plus", "league_pct_combined_7plus",
         "league_avg_goals_conceded"],
        "SELECT COUNT(DISTINCT league_id) FROM matches WHERE status='FINISHED'",
        None,
    ),
]


def unmapped_features() -> list[str]:
    """Model inputs no source claims. Must be empty - see tests/test_provenance.py."""
    claimed = {f for s in SOURCES for f in s.features}
    return [c for c in FEATURE_COLUMNS if c not in claimed]


def unknown_features() -> list[str]:
    """Features a source claims that are not actually model inputs."""
    return [f for s in SOURCES for f in s.features if f not in FEATURE_COLUMNS]


def build_report(conn, use_cache: bool = False) -> dict:
    """Coverage and provider mix per source, read from the database.

    A source whose query fails reports the failure rather than a zero, because a
    zero here reads as "this source has no data" and would be indistinguishable
    from a broken query - the same ambiguity this whole page exists to remove.

    `use_cache` is off by default so tests and callers get a straight answer;
    the route turns it on because the sweep is expensive (see CACHE_TTL_SECONDS).
    """
    if use_cache and _CACHE["report"] is not None and time.time() - _CACHE["at"] < CACHE_TTL_SECONDS:
        return _CACHE["report"]

    started = time.time()
    total_finished = conn.execute(_FINISHED).fetchone()[0] or 0

    rows = []
    for source in SOURCES:
        try:
            covered = conn.execute(source.coverage_sql).fetchone()[0] or 0
            error = None
        except Exception as exc:
            covered, error = None, f"{type(exc).__name__}: {exc}"

        providers = []
        if source.provider_sql:
            try:
                providers = [
                    {"name": r["provider"] or "unattributed", "n": r["n"]}
                    for r in conn.execute(source.provider_sql).fetchall()
                ]
            except Exception:
                providers = []
        provider_total = sum(p["n"] for p in providers) or 0
        for p in providers:
            p["share"] = (p["n"] / provider_total) if provider_total else 0.0

        rows.append({
            "source": source,
            "covered": covered,
            "error": error,
            # Only meaningful for per-match sources; league-scoped ones (standings,
            # league environment) are counted in leagues and say so in the template.
            "pct": (covered / total_finished) if covered is not None and total_finished else None,
            "providers": providers[:6],
            "n_features": len(source.features),
        })

    report = {
        "rows": rows,
        "total_finished": total_finished,
        "n_features": len(FEATURE_COLUMNS),
        "unmapped": unmapped_features(),
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "took_seconds": round(time.time() - started, 1),
    }
    _CACHE.update({"at": time.time(), "report": report})
    return report
