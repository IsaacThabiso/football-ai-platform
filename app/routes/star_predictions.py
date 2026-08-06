"""Free-text match Q&A, backed by an LLM analyst reasoning over real retrieved
context rather than an LLM inventing numbers.

What the AI is given: this platform's own calibrated model probabilities, both
sides' actual recent results, the current league table where we have one, and
retrieved team news / injury / lineup reporting from the search and news APIs
(ingestion/research_ingestion.py).

What the AI is asked for: a reasoned verdict and the factors behind it.

What the AI is NOT asked for: a probability. Percentages on this page come
from the trained models, which are calibrated against 17,789 finished matches
and measurably accurate; an LLM's guess at a number is neither. This is the
CLAUDE.md hard rule, and it is also just the honest split - the model is good
at the number, the LLM is good at the explanation.

Failure is surfaced, not swallowed. Previously a failed LLM call left
`narrative` as "" and the template silently dropped the paragraph, which was
indistinguishable from the AI never having run at all.
"""

from flask import Blueprint, render_template, request

from agents.goal_volume_agent import agent as goal_volume
from agents.match_analyst import agent as match_analyst
from core.db import get_connection
from core.orchestrator import call as orchestrator_call
from features.team_features import build_match_features
from models.base_market_model import load_active_model
from models.coherence import apply as apply_coherence
from models.goalscorer_model import predict_match_goalscorers

bp = Blueprint("star_predictions", __name__)

NARRATIVE_MARKETS = ("home_win", "draw", "away_win", "over_25", "btts", "combined_7plus")
RESEARCH_SNIPPETS_IN_PROMPT = 6
MAX_SNIPPET_CHARS_IN_PROMPT = 400

def _find_match(conn, query: str):
    """Best-matching upcoming fixture for a free-text query.

    Candidates are gathered with an OR over the query words, then RANKED by how
    many distinct words they actually match. Taking the first OR hit by date -
    as this did - meant "Kansas City Racing Louisville" returned
    "Louisville City vs Birmingham Legion", because a single shared word was
    enough to win. Ties break on the earlier kickoff.
    """
    words = [w for w in query.strip().split() if len(w) > 2]
    if not words:
        return None
    clauses = " OR ".join(["ht.name LIKE ? OR at.name LIKE ?"] * len(words))
    params = []
    for w in words:
        params += [f"%{w}%", f"%{w}%"]
    candidates = conn.execute(
        f"SELECT m.id, m.match_date, m.league_id, m.home_team_id, m.away_team_id, "
        f"       ht.name AS home_name, at.name AS away_name, l.display_name AS league_name "
        f"FROM matches m JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id "
        f"LEFT JOIN leagues l ON l.id=m.league_id "
        f"WHERE m.status='SCHEDULED' AND ({clauses}) ORDER BY m.match_date ASC LIMIT 300",
        params,
    ).fetchall()
    if not candidates:
        return None

    lowered = [w.lower() for w in words]

    def score(row) -> int:
        haystack = f"{row['home_name']} {row['away_name']}".lower()
        return sum(1 for w in lowered if w in haystack)

    return max(candidates, key=lambda r: (score(r), -_date_key(r["match_date"])))


def _date_key(match_date: str | None) -> int:
    """Digits of the timestamp as an int, so an earlier kickoff wins a tie."""
    digits = "".join(ch for ch in (match_date or "") if ch.isdigit())[:14]
    return int(digits) if digits else 0


def _research_for(conn, match_id: int) -> list[dict]:
    """Best available team news and lineup reporting for this fixture.

    Selected per kind with its own quota, and ranked by the confidence the news
    agent computed rather than by recency. Taking the six most recent rows
    regardless of kind - as this did - had two problems: lineup findings were
    crowded out entirely whenever news happened to be written later, and a
    low-confidence aggregator snippet could displace a club's own injury
    announcement simply by arriving after it.

    `odds_intel` is deliberately excluded here. Those rows are computed market
    figures, not reporting, and they belong in their own section of the prompt -
    left in this list they would consume slots meant for team news.
    """
    rows = []
    for kind, limit in (("news_intel", 4), ("lineup", 2), ("team_news", 1), ("player_ratings", 1)):
        rows += [dict(r) for r in conn.execute(
            "SELECT kind, title, content, source_provider, source_url, confidence "
            "FROM match_research WHERE match_id=? AND kind=? "
            # NULLs last: older rows predate the confidence column and shouldn't
            # outrank a scored one.
            "ORDER BY confidence IS NULL, confidence DESC, fetched_at DESC LIMIT ?",
            (match_id, kind, limit),
        )]
    return rows[:RESEARCH_SNIPPETS_IN_PROMPT]


def _agent_analysis_for(conn, match) -> list[dict]:
    """The Match Analyst's read on both sides, computed now.

    Run live rather than read from match_research, because it costs no provider
    quota - every input is already on disk - and this page is on-demand. Reading
    stored findings would mean the section is empty for any fixture the agent
    coordinator has not reached yet, which for a free computation is a worse
    trade than recomputing.

    Read-only, so it does not violate the rule that Flask routes never write to
    prediction tables (CLAUDE.md); nothing is stored from here.

    Kept out of `_research_for` deliberately. Those rows are retrieved reporting
    with a real URL behind them and the template renders each as a link; these
    are aggregates over our own tables whose `source_url` is an `internal://`
    marker, which would render as a broken link and read as a citation the
    agent never had.
    """
    context = {
        "conn": conn,
        "match_id": match["id"],
        "match_date": match["match_date"],
        "league_id": match["league_id"],
        "home_team_id": match["home_team_id"],
        "away_team_id": match["away_team_id"],
        "home_name": match["home_name"],
        "away_name": match["away_name"],
    }
    findings = []
    # Both agents read only stored rows, so running them here costs nothing and
    # neither can be blocked by a provider budget. Each result carries the agent
    # that produced it, so the page attributes rather than presenting one
    # anonymous blob.
    for agent in (match_analyst, goal_volume):
        result = agent.run(context)
        if not result.ok:
            continue
        findings += [{"title": f.title, "content": f.content,
                      "confidence": f.confidence, "agent": agent.name}
                     for f in result.findings]
    return findings


def _market_context_for(conn, match_id: int) -> list[dict]:
    """What the bookmakers think, from the odds agent's stored assessments.

    Worth giving the analyst: a large disagreement between our model and a
    market carrying 100+ books is a genuine talking point, and the LLM can
    reason about WHY without ever being asked to produce a number itself.
    """
    return [dict(r) for r in conn.execute(
        "SELECT title, content FROM match_research WHERE match_id=? AND kind='odds_intel' "
        "ORDER BY fetched_at DESC LIMIT 4",
        (match_id,),
    )]


def _format_form(form: list[dict]) -> str:
    if not form:
        return "no recent matches on record"
    return ", ".join(
        f"{f['result']} {f['scored']}-{f['conceded']} vs {f['opponent']} ({f['home_or_away']})" for f in form
    )


def _format_table(row: dict | None) -> str:
    if not row:
        return "no league table available"
    return (
        f"{row['rank']}th, {row['points']} pts from {row['played']} "
        f"({row['won']}W {row['drawn']}D {row['lost']}L, {row['goals_for']}-{row['goals_against']} GD)"
    )


def _build_prompt(match, probs: dict, home_form, away_form, home_tbl, away_tbl, research, market=None) -> str:
    lines = [
        f"Analyse this upcoming football match: {match['home_name']} vs {match['away_name']}"
        f"{' in ' + match['league_name'] if match['league_name'] else ''}, kicking off {match['match_date'][:16]}.",
        "",
        "CALIBRATED MODEL PROBABILITIES (from our own trained models - treat these as given fact):",
    ]
    labels = {
        "home_win": f"{match['home_name']} win", "draw": "Draw", "away_win": f"{match['away_name']} win",
        "over_25": "Over 2.5 goals", "btts": "Both teams to score", "combined_7plus": "7+ total goals",
    }
    for key in NARRATIVE_MARKETS:
        if probs.get(key) is not None:
            lines.append(f"  - {labels[key]}: {probs[key]:.0%}")

    lines += [
        "",
        f"RECENT FORM - {match['home_name']} (most recent first): {_format_form(home_form)}",
        f"RECENT FORM - {match['away_name']} (most recent first): {_format_form(away_form)}",
        "",
        f"LEAGUE TABLE - {match['home_name']}: {_format_table(home_tbl)}",
        f"LEAGUE TABLE - {match['away_name']}: {_format_table(away_tbl)}",
    ]

    if market:
        lines += ["", "WHAT THE BOOKMAKERS THINK (de-vigged consensus across many books):"]
        for m in market:
            lines.append(f"  - {m.get('title') or ''}: {' '.join((m.get('content') or '').split())}")

    if research:
        lines += ["", "RETRIEVED TEAM NEWS AND PREVIEW COVERAGE:"]
        for r in research:
            body = " ".join((r.get("content") or "").split())[:MAX_SNIPPET_CHARS_IN_PROMPT]
            lines.append(f"  - [{r['kind']}] {r.get('title') or ''}: {body}")

    lines += [
        "",
        "Write a concise analysis (max 150 words) covering:",
        "1. Your verdict on the likely outcome and roughly how the goals go.",
        "2. The two or three factors that most drive it, citing the form, table or team news above.",
        "3. Anything in the team news that could change the picture.",
        "4. If our model and the bookmakers disagree notably, say which side you find more "
        "convincing and why - reasoning about the disagreement, not restating the numbers.",
        "",
        "Rules: do NOT state any probability or percentage of your own - the model's numbers above are "
        "the only ones shown to the user. Do not invent injuries, scores or table positions that are "
        "not stated above. If the team news above is thin or irrelevant, say so plainly rather than "
        "filling the gap.",
    ]
    return "\n".join(lines)


@bp.route("/star-predictions")
def star_predictions():
    query = request.args.get("query", "").strip()
    result = None

    if query:
        # Imported here so the module stays importable without the ingestion
        # package registered (tests import this route directly).
        from ingestion.research_ingestion import league_table_position, recent_form

        conn = get_connection()
        try:
            match = _find_match(conn, query)
            if match:
                features = build_match_features(conn, match["id"])

                raw = {}
                for market_name in NARRATIVE_MARKETS:
                    model = load_active_model(conn, market_name)
                    if model:
                        raw[market_name] = model.predict_proba(features)
                # An empty result here means every market failed to load, which
                # in practice means the modelling library is unavailable in this
                # process (load_active_model degrades to None on ImportError
                # rather than taking the site down). Said out loud rather than
                # rendered as a page with no percentages on it - a missing
                # number and a number of zero look identical otherwise, and this
                # page's own docstring makes the same point about the LLM.
                models_unavailable = not raw
                # Same coherence pass the scheduler applies, so this page can
                # never show a 1X2 that fails to sum to 1.
                probs = apply_coherence(raw)

                winner_label = "Draw"
                if probs.get("home_win") and probs.get("away_win"):
                    if probs["home_win"] > probs["away_win"] and probs["home_win"] > (probs.get("draw") or 0):
                        winner_label = match["home_name"]
                    elif probs["away_win"] > (probs.get("draw") or 0):
                        winner_label = match["away_name"]

                home_form = recent_form(conn, match["home_team_id"], match["match_date"])
                away_form = recent_form(conn, match["away_team_id"], match["match_date"])
                home_tbl = league_table_position(conn, match["home_team_id"], match["league_id"])
                away_tbl = league_table_position(conn, match["away_team_id"], match["league_id"])
                research = _research_for(conn, match["id"])
                analysis = _agent_analysis_for(conn, match)
                market = _market_context_for(conn, match["id"])
                scorers = predict_match_goalscorers(conn, match["id"], top_n=3)

                prompt = _build_prompt(
                    match, probs, home_form, away_form, home_tbl, away_tbl, research, market
                )
                llm = orchestrator_call("llm_narrative", prompt=prompt, max_tokens=400)

                result = {
                    "match": match, "winner_label": winner_label, "probs": probs, "scorers": scorers,
                    "narrative": llm.data if llm.ok else "",
                    # Surfaced so a failure is visible instead of rendering as
                    # a silently missing paragraph.
                    "narrative_error": None if llm.ok else (llm.reason or "no LLM provider available"),
                    "narrative_provider": llm.provider if llm.ok else None,
                    "home_form": home_form, "away_form": away_form,
                    "home_table": home_tbl, "away_table": away_tbl,
                    "research": research, "market": market, "analysis": analysis,
                    "analyst_name": match_analyst.name,
                    "models_unavailable": models_unavailable,
                }
            else:
                result = {"error": "No upcoming match found matching that query."}
        finally:
            conn.close()

    return render_template("star_predictions.html", query=query, result=result)
