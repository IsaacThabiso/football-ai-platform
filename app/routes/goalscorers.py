"""Anytime-goalscorer predictions - statistical (Poisson) model, not an LLM guess.
Read-only against player_goal_predictions; cached narrative text is written only
by the scheduler (see models/goalscorer_model.py, scheduler/jobs.py)."""

from flask import Blueprint, render_template

from core.db import get_connection

bp = Blueprint("goalscorers", __name__)


@bp.route("/goalscorers")
def goalscorers():
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT m.id AS match_id, m.match_date, ht.name AS home_name, at.name AS away_name,
                   p.name AS player_name, t.name AS player_team_name, pgp.player_id,
                   pgp.probability_score, pgp.lambda_expected_goals, pgp.rank_in_match,
                   pgp.narrative_explanation, pgp.predicted_by,
                   pgp.probability_2plus, pgp.probability_3plus, pgp.probability_4plus
            FROM player_goal_predictions pgp
            JOIN matches m ON m.id = pgp.match_id
            JOIN teams ht ON ht.id = m.home_team_id JOIN teams at ON at.id = m.away_team_id
            JOIN players p ON p.id = pgp.player_id JOIN teams t ON t.id = pgp.team_id
            WHERE m.status='SCHEDULED' AND date(m.match_date) BETWEEN date('now') AND date('now', '+14 days')
              AND pgp.rank_in_match <= 3
            ORDER BY m.match_date ASC, pgp.rank_in_match ASC
            """
        ).fetchall()

        # The Goalscorer Analyst's form reading for these fixtures, keyed by the
        # player it describes. Stored as normal agent findings in match_research
        # (agents/goalscorer_agent.py), so the page reads them the same way it
        # would any other agent's work rather than through a private channel.
        match_ids = {r["match_id"] for r in rows}
        form_by_player: dict[tuple[int, int], dict] = {}
        if match_ids:
            marks = ",".join("?" * len(match_ids))
            for f in conn.execute(
                f"SELECT match_id, title, content, source_url, confidence FROM match_research "
                f"WHERE kind='goalscorer_form' AND match_id IN ({marks})",
                list(match_ids),
            ):
                # source_url is internal://player_match_stats/player/<id> - the
                # agent's own provenance format, see goalscorer_agent.py.
                try:
                    player_id = int(str(f["source_url"]).rsplit("/", 1)[-1])
                except ValueError:
                    continue
                form_by_player[(f["match_id"], player_id)] = dict(f)

        # Running career tally per player, over every appearance we hold. One
        # grouped query for all of them rather than one per row - the same N+1
        # the dashboard had to fix.
        totals: dict[int, dict] = {}
        player_ids = {r["player_id"] for r in rows}
        if player_ids:
            marks = ",".join("?" * len(player_ids))
            totals = {
                t["player_id"]: dict(t, source="per-match") for t in conn.execute(
                    f"SELECT player_id, COUNT(*) AS apps, SUM(goals) AS goals, "
                    f"       SUM(assists) AS assists, SUM(minutes_played) AS minutes "
                    f"FROM player_match_stats WHERE player_id IN ({marks}) GROUP BY player_id",
                    list(player_ids),
                )
            }

            # Season totals for anyone with no per-match history. Only 364 of
            # 7,000 players carry a Bzzoiro id, which is the only source of
            # per-match appearances, so most of the squads on this page came
            # from Kaggle or football-data.org and will never have one until
            # squad ingestion reaches their team.
            #
            # A dash implied we knew nothing about them. We know their season
            # goals - it is what the model's rate is built from - so showing it
            # is strictly more honest than hiding it, provided the page says
            # which of the two it is. The counts are not interchangeable:
            # per-match carries real minutes, season assumes a full 90.
            missing = [p for p in player_ids if p not in totals]
            if missing:
                marks = ",".join("?" * len(missing))
                for t in conn.execute(
                    f"SELECT player_id, SUM(played_matches) AS apps, SUM(goals) AS goals, "
                    f"       SUM(assists) AS assists, SUM(minutes_played) AS minutes "
                    f"FROM player_season_stats WHERE player_id IN ({marks}) GROUP BY player_id",
                    missing,
                ):
                    if t["apps"]:
                        totals[t["player_id"]] = dict(t, source="season")

        matches: dict[int, dict] = {}
        for r in rows:
            player = dict(r)
            player["form"] = form_by_player.get((r["match_id"], r["player_id"]))
            player["totals"] = totals.get(r["player_id"])
            matches.setdefault(r["match_id"], {
                "match_date": r["match_date"], "home_name": r["home_name"], "away_name": r["away_name"], "players": [],
            })["players"].append(player)

        # What the analyst had to work with, so an empty form column reads as
        # "not enough history yet" rather than as a broken page.
        appearances = conn.execute("SELECT COUNT(*) FROM player_match_stats").fetchone()[0]
        graded = conn.execute(
            "SELECT COUNT(*) FROM player_goal_predictions WHERE actual_scored IS NOT NULL"
        ).fetchone()[0]
    finally:
        conn.close()

    return render_template("goalscorers.html", matches=list(matches.values()),
                           appearances=appearances, graded=graded)
