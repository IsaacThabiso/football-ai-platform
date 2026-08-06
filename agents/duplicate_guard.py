"""Duplicate Guard: find the same fact stored twice, before it becomes the norm.

Duplicates here are not a tidiness concern. Every one of them corrupts something
downstream:

  - two league rows for one competition split its fixtures, so the same real
    match appears more than once with DIFFERENT predictions;
  - two team rows split a club's history, so its form is computed from half its
    matches;
  - repeated odds rows are counted repeatedly by the de-vigging and consensus
    maths, which is subtracted from model probabilities to find value.

The platform already prevents most of this structurally - `leagues.normalized_key`
is UNIQUE, and so are the provider maps, `predictions(match_id, market,
model_version)`, `match_stats(match_id)` and nine others. This agent watches the
tables that have NO such constraint, which is exactly where duplicates
accumulated unnoticed: `matches`, `teams`, `players` and `odds`.

It REPORTS; it does not delete. Merging rows is destructive and needs a backup
and a human decision, which `scripts/merge_duplicate_leagues.py` provides behind
an explicit `--apply`. An agent that quietly deleted data would be a worse
problem than the one it solves. This is the same split the model auditor uses:
it computes the verdict every run, and only retires when asked.

Costs no provider quota - every check is a query against data already on disk.
"""

import logging

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection

logger = logging.getLogger(__name__)

# Examples carried on each finding. Enough to recognise the pattern without
# turning a report into a data dump.
EXAMPLES_PER_CLASS = 5

# Below this many duplicates a class is reported as clean rather than as a
# finding. Not zero: a handful of rows is noise against 1.3M odds, and a guard
# that always finds something is a guard nobody reads.
REPORT_THRESHOLD = 1


class DuplicateClass:
    """One kind of duplicate: how to count it, how to show it, what to do.

    `remedy` is the honest one for that class, not a generic "clean this up".
    They genuinely differ - some are safe to merge automatically, some need a
    person, and some are not duplicates at all but a missing column.
    """

    def __init__(self, key: str, title: str, count_sql: str, example_sql: str, remedy: str):
        self.key = key
        self.title = title
        self.count_sql = count_sql
        self.example_sql = example_sql
        self.remedy = remedy


CLASSES: tuple[DuplicateClass, ...] = (
    DuplicateClass(
        key="leagues",
        title="Two league rows for one competition",
        count_sql="""
            SELECT COALESCE(SUM(k - 1), 0) FROM (
                SELECT COUNT(*) k FROM leagues
                GROUP BY LOWER(name), LOWER(COALESCE(country, '')) HAVING k > 1)
        """,
        example_sql="""
            SELECT LOWER(name) || ' [' || LOWER(COALESCE(country, '')) || ']' AS label,
                   COUNT(*) k, GROUP_CONCAT(id) ids
            FROM leagues GROUP BY LOWER(name), LOWER(COALESCE(country, ''))
            HAVING k > 1 ORDER BY k DESC LIMIT ?
        """,
        remedy="scripts/merge_duplicate_leagues.py --apply (backs up first)",
    ),
    DuplicateClass(
        key="matches_across_leagues",
        title="One fixture filed under two different leagues",
        # Deliberately NOT grouped by league_id. Grouped that way the count is
        # zero - no league contains the same fixture twice. The duplication is
        # BETWEEN leagues, and it is the symptom of the class above rather than
        # a separate problem, which is why the remedy points at the same script.
        count_sql="""
            SELECT COALESCE(SUM(k - 1), 0) FROM (
                SELECT COUNT(*) k FROM matches
                GROUP BY home_team_id, away_team_id, date(match_date) HAVING k > 1)
        """,
        example_sql="""
            SELECT ht.name || ' vs ' || at.name || ' on ' || date(m.match_date) AS label,
                   COUNT(*) k, GROUP_CONCAT(DISTINCT m.league_id) ids
            FROM matches m JOIN teams ht ON ht.id = m.home_team_id
                           JOIN teams at ON at.id = m.away_team_id
            GROUP BY m.home_team_id, m.away_team_id, date(m.match_date)
            HAVING k > 1 ORDER BY k DESC LIMIT ?
        """,
        remedy="resolves itself once the duplicate leagues above are merged",
    ),
    DuplicateClass(
        key="teams",
        title="Two team rows with the same name in one league",
        count_sql="""
            SELECT COALESCE(SUM(k - 1), 0) FROM (
                SELECT COUNT(*) k FROM teams
                GROUP BY LOWER(name), COALESCE(league_id, -1) HAVING k > 1)
        """,
        example_sql="""
            SELECT LOWER(name) AS label, COUNT(*) k, GROUP_CONCAT(id) ids FROM teams
            GROUP BY LOWER(name), COALESCE(league_id, -1) HAVING k > 1
            ORDER BY k DESC LIMIT ?
        """,
        remedy="scripts/merge_duplicate_leagues.py also merges teams",
    ),
    DuplicateClass(
        key="players",
        title="Two player rows for the same name in one squad",
        count_sql="""
            SELECT COALESCE(SUM(k - 1), 0) FROM (
                SELECT COUNT(*) k FROM players
                GROUP BY normalized_name, COALESCE(team_id, -1) HAVING k > 1)
        """,
        example_sql="""
            SELECT normalized_name AS label, COUNT(*) k, GROUP_CONCAT(id) ids FROM players
            GROUP BY normalized_name, COALESCE(team_id, -1) HAVING k > 1
            ORDER BY k DESC LIMIT ?
        """,
        remedy="ingestion/common.py upserts on (team_id, normalized_name); investigate any hit",
    ),
    DuplicateClass(
        key="odds_identical",
        title="The same price stored twice in one snapshot",
        # fetched_at is part of the key on purpose. Odds legitimately change, so
        # the same selection at a different price and a later time is price
        # HISTORY, not duplication. Only a byte-identical row inside a single
        # snapshot is a genuine double-write.
        count_sql="""
            SELECT COALESCE(SUM(k - 1), 0) FROM (
                SELECT COUNT(*) k FROM odds
                GROUP BY match_id, bookmaker, market, selection, odds_value, fetched_at
                HAVING k > 1)
        """,
        example_sql="""
            SELECT bookmaker || ' ' || market || ' ' || selection AS label,
                   COUNT(*) k, CAST(match_id AS TEXT) ids FROM odds
            GROUP BY match_id, bookmaker, market, selection, odds_value, fetched_at
            HAVING k > 1 ORDER BY k DESC LIMIT ?
        """,
        remedy="a UNIQUE index on those six columns would make it unrepeatable",
    ),
    DuplicateClass(
        key="odds_lost_line",
        title="One selection holding many prices in a single snapshot",
        # NOT a duplicate, and the most damaging of the six. 29 rows for
        # "Corners Totals / over" in one snapshot are 29 different HANDICAP
        # LINES - over 9.5, over 10.5, over 11.5 - all flattened into one key
        # because the line is not stored. A consumer cannot tell which price
        # belongs to which line, so any value calculation over them is
        # meaningless. Reported here because it is indistinguishable from
        # duplication until you look at the prices.
        count_sql="""
            SELECT COALESCE(SUM(k - 1), 0) FROM (
                SELECT COUNT(*) k FROM odds
                GROUP BY match_id, bookmaker, market, selection, fetched_at
                HAVING k > 1 AND COUNT(DISTINCT odds_value) > 1)
        """,
        example_sql="""
            SELECT bookmaker || ' ' || market || ' ' || selection AS label,
                   COUNT(*) k, CAST(COUNT(DISTINCT odds_value) AS TEXT) ids FROM odds
            GROUP BY match_id, bookmaker, market, selection, fetched_at
            HAVING k > 1 AND COUNT(DISTINCT odds_value) > 1
            ORDER BY k DESC LIMIT ?
        """,
        remedy="store the handicap line in `selection` (oddsapi_io already does); "
               "until then these prices cannot be attributed to a line",
    ),
)


def scan(conn) -> list[dict]:
    """Every duplicate class, with counts and examples. Read-only."""
    results = []
    for cls in CLASSES:
        count = conn.execute(cls.count_sql).fetchone()[0] or 0
        examples = []
        if count >= REPORT_THRESHOLD:
            for row in conn.execute(cls.example_sql, (EXAMPLES_PER_CLASS,)):
                examples.append({"label": row["label"], "copies": row["k"], "ids": row["ids"]})
        results.append({
            "key": cls.key, "title": cls.title, "duplicates": count,
            "examples": examples, "remedy": cls.remedy,
        })
    return results


class DuplicateGuardAgent(Agent):
    name = "duplicate_guard"
    description = ("Finds the same fact stored twice - split leagues, split clubs, repeated "
                   "odds - in the tables that have no uniqueness constraint. Reports and "
                   "names the remedy; never deletes.")

    # Reads only stored rows, so the coordinator's budget guard has nothing to
    # block and this still runs when every provider is exhausted.
    requires_capabilities: tuple = ()

    def should_run(self, context: dict) -> bool:
        # Not per-fixture: duplication is a property of the whole database, so
        # running it once per match would repeat identical work 40 times a
        # sweep. It runs as a scheduler job instead - see scheduler/jobs.py.
        return False

    def run(self, context: dict) -> AgentResult:
        conn = context.get("conn") or get_connection()
        close_after = "conn" not in context
        try:
            report = scan(conn)
            findings = [
                Finding(
                    kind="duplicate_data",
                    title=f"{entry['title']}: {entry['duplicates']:,}",
                    content=(
                        f"{entry['duplicates']:,} duplicate row(s). "
                        + ("Examples: " + "; ".join(
                            f"{e['label']} x{e['copies']}" for e in entry["examples"]) + ". "
                           if entry["examples"] else "")
                        + f"Remedy: {entry['remedy']}."
                    ),
                    source_provider="duplicate_guard",
                    source_url=f"internal://duplicates/{entry['key']}",
                    # A count is a fact, not an estimate - but the JUDGEMENT
                    # that these rows are duplicates rather than legitimate
                    # history is the agent's, so it is not stated as certainty.
                    confidence=0.9,
                )
                for entry in report if entry["duplicates"] >= REPORT_THRESHOLD
            ]

            total = sum(e["duplicates"] for e in report)
            clean = [e["key"] for e in report if e["duplicates"] < REPORT_THRESHOLD]
            return AgentResult(
                agent=self.name,
                ok=True,
                summary=(f"{total:,} duplicate row(s) across {len(findings)} class(es); "
                         f"clean: {', '.join(clean) if clean else 'none'}"),
                findings=findings,
                data={"classes": report, "total": total, "clean": clean},
            )
        finally:
            if close_after:
                conn.close()


agent = DuplicateGuardAgent()


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO)
    print(json.dumps(agent.run({}).data, indent=2, default=str))
