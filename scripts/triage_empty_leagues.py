"""Decide which empty leagues are worth chasing, and retire only what evidence condemns.

533 of 696 leagues hold zero matches, and the temptation is to sort them by name
into "obviously amateur" and "obviously not". I tried that first and the data
refused it:

    women's          62 leagues,  6 HAVE data,  470 matches
    youth (U19/U20)  28 leagues,  7 HAVE data,   41 matches
    regional/amateur 39 leagues,  3 HAVE data,  123 matches
    playoff fragments 52 leagues, 0 have data,    0 matches

Three of those four categories are demonstrably reachable. Retiring all 56 empty
women's competitions as "no free provider carries this" would have been wrong on
its face - six of them are already ingesting. Only the fragments are categorical.

So the rule is evidence first, name second:

  RETIRE  a fragment - "Play Offs", "Relegation Group", "Championship Group".
          These are STAGES of a parent competition, not leagues, and no source
          will ever list them separately. 0 of 52 have ever held a match.

  RETIRE  a league that has failed repeatedly AND reads as regional/amateur.
          Neither signal alone is enough: ingestion.league_rotation backs off
          automatically as consecutive_empty_fetches grows, so a few misses mean
          little on their own, and a name is only a guess.

  KEEP    everything else, including every women's, youth and lower-tier
          competition that has not proven itself unreachable. league_rotation
          already widens their interval, so an unreachable league costs one call
          every few weeks - far cheaper than wrongly retiring a reachable one.

Nothing is deleted. is_active=0 stops ingestion attempting it, the row stays,
and the reason is written to leagues.notes so a wrong call is visible and
arguable rather than silent.

    python -m scripts.triage_empty_leagues --dry-run
    python -m scripts.triage_empty_leagues
"""

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.db import get_connection, write_with_retry  # noqa: E402

# A stage of a parent competition rather than a competition. No provider lists
# these separately, and 0 of 52 have ever held a match here.
_FRAGMENT = re.compile(
    r"play[\s-]?offs?\b|relegation group|championship group|promotion group|"
    r"\bqualification\b|\bqualifier|placement matches|final group|"
    r"\b\d(?:st|nd|rd|th)-\d(?:st|nd|rd|th)\b|- relegation\b|- promotion\b"
)

# Reads as semi-professional or regional. On its own this is only a guess -
# three such leagues are ingesting fine - so it is paired with failure evidence.
_REGIONAL = re.compile(
    r"\boberliga\b|\bregionalliga\b|\blandesliga\b|\bverbandsliga\b|\bprebor\b|"
    r"\bserie d\b|\b4\.?\s*liga\b|\bstate league\b|\bcounty\b|\bamateur\b|"
    r"\bdivision [3-9]\b|\bdivisjon [3-9]\b|\bkakkonen\b|\bkolmonen\b|"
    r"\bnorra\b|\bs(?:ö|o)dra\b|\bsvealand\b|\bnorrland\b|\bmsfl\b|\bkp\b"
)

# Attempts before a name-based guess is allowed to condemn a league. The
# rotation caps its own backoff at consecutive_empty_fetches=3, so this is as
# much evidence as the system ever accumulates.
MIN_FAILURES_TO_RETIRE = 2


def _clean(name: str) -> str:
    text = " " + re.sub(r"[^a-z0-9 .-]", " ", (name or "").lower()) + " "
    return " " + " ".join(text.split()) + " "


def classify(name: str, failures: int) -> tuple[str, str]:
    """(verdict, reason). Default is keep - retiring something reachable is the
    costlier mistake, and the rotation already makes an unreachable league cheap."""
    text = _clean(name)
    if _FRAGMENT.search(text):
        return "retire", "fragment: a stage of a parent competition, not a league in its own right"
    if _REGIONAL.search(text) and failures >= MIN_FAILURES_TO_RETIRE:
        return "retire", (f"regional/amateur and {failures} consecutive empty fetches - "
                          f"name and evidence agree")
    if _REGIONAL.search(text):
        return "keep", "reads regional, but has not yet failed enough to condemn it"
    return "keep", "no evidence against it"


def triage(dry_run: bool = False) -> dict:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT l.id, l.display_name, l.name, l.is_active, "
            "       COALESCE(lrs.consecutive_empty_fetches, 0) AS failures "
            "FROM leagues l LEFT JOIN league_refresh_state lrs ON lrs.league_id = l.id "
            "WHERE (SELECT COUNT(*) FROM matches m WHERE m.league_id = l.id) = 0"
        ).fetchall()

        planned, reasons = [], Counter()
        for r in rows:
            verdict, reason = classify(r["display_name"] or r["name"], r["failures"])
            reasons[reason.split(":")[0] if verdict == "retire" else "kept"] += 1
            if verdict == "retire" and r["is_active"]:
                planned.append((r["id"], r["display_name"] or r["name"], reason))

        if not dry_run and planned:
            def write(c):
                for league_id, _, reason in planned:
                    c.execute(
                        "UPDATE leagues SET is_active=0, "
                        "notes = COALESCE(notes || ' | ', '') || ? WHERE id=?",
                        (f"retired by triage: {reason}", league_id))
                return len(planned)
            write_with_retry(conn, write)

        return {"empty": len(rows), "retired" if not dry_run else "would_retire": len(planned),
                "breakdown": dict(reasons), "planned": planned}
    finally:
        conn.close()


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    result = triage(dry_run=dry)
    key = "would_retire" if dry else "retired"
    print(f"{result['empty']} empty league(s)")
    for label, n in sorted(result["breakdown"].items(), key=lambda kv: -kv[1]):
        print(f"  {label:24} {n}")
    print(f"\n{key}: {result[key]}")
    for _, name, reason in result["planned"][:12]:
        print(f"   {name[:48]:48} {reason.split(':')[0]}")
    if len(result["planned"]) > 12:
        print(f"   ... and {len(result['planned']) - 12} more")
