"""Settle the queued player-identity questions using evidence, not similarity.

    python scripts/review_player_identities.py           # report, change nothing
    python scripts/review_player_identities.py --apply   # record the settled ones

ingestion/player_identity.py and scripts/merge_duplicate_players.py both refuse
to guess when a name matches more than one person, and file the question in
entity_resolutions instead. That was right - "Nico González" belongs to several
professional footballers, and pooling their goals is silent and permanent - but
a queue nobody can answer is just a slower way of ignoring the problem.

So this asks a different question. Not "do these names look alike", which is
what put them in the queue and cannot settle anything, but "does the data
already say these are different people":

  same match      Both rows appear in the SAME fixture. Nobody plays himself,
                  so this is proof of two people.
  provider ids    One provider carries BOTH rows under DIFFERENT ids. That
                  provider has already decided they are different people, and
                  it knows more about its own catalogue than a string distance
                  does.
  overlapping     Both rows have season stats for the SAME season at DIFFERENT
  seasons         clubs. One man cannot have two seasons at once.

Any of those settles the question as DISTINCT, and the row is marked resolved so
it stops being asked. None of them merges anything: merging stays behind
scripts/merge_duplicate_players.py, and the evidence that two rows are the same
person is a different and much weaker thing than the evidence that they are not.

That asymmetry is the point. Being wrong about "different" costs a duplicate,
which the next pass can still merge. Being wrong about "same" pools two careers
into one record and nothing can separate them again.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.db import get_connection, write_with_retry  # noqa: E402

KINDS = ("player_identity", "player_identity_fuzzy")


def _external_ids(raw):
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _player_ids(evidence: str | None) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", evidence or "")]


def classify(conn, players) -> tuple[str, str]:
    """(verdict, why). verdict is 'distinct', 'same' or 'undecided'."""
    ids = [p["id"] for p in players]
    holes = ",".join("?" * len(ids))

    both = conn.execute(
        f"SELECT count(*) FROM player_match_stats a JOIN player_match_stats b "
        f"ON a.match_id = b.match_id AND a.player_id < b.player_id "
        f"WHERE a.player_id IN ({holes}) AND b.player_id IN ({holes})", ids + ids).fetchone()[0]
    if both:
        return "distinct", "both rows appear in the same fixture - nobody plays himself"

    by_provider: dict[str, set] = {}
    holders: dict[str, int] = {}
    for p in players:
        for provider, value in _external_ids(p["external_ids"]).items():
            by_provider.setdefault(provider, set()).add(str(value))
            holders[provider] = holders.get(provider, 0) + 1
    for provider, values in by_provider.items():
        if holders[provider] > 1 and len(values) > 1:
            return "distinct", f"{provider} carries these under different ids"
    for provider, values in by_provider.items():
        if holders[provider] > 1 and len(values) == 1:
            return "same", f"{provider} carries these under one id"

    seasons = {p["id"]: {(s["season"], s["team_id"]) for s in conn.execute(
        "SELECT season, team_id FROM player_season_stats WHERE player_id=?", (p["id"],))}
        for p in players}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            shared = {s for s, _ in seasons[a]} & {s for s, _ in seasons[b]}
            clubs_a = {t for _, t in seasons[a]}
            clubs_b = {t for _, t in seasons[b]}
            if shared and not (clubs_a & clubs_b):
                return "distinct", (f"both played season {sorted(shared)[0]} "
                                    f"at different clubs")
    return "undecided", "nothing in the data separates or joins them"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true",
                    help="record the settled verdicts (never merges)")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    conn = get_connection()
    try:
        tally = {"distinct": 0, "same": 0, "undecided": 0}
        undecided, settled = [], []
        for kind in KINDS:
            for row in conn.execute(
                    "SELECT id, kind, query, context, evidence FROM entity_resolutions "
                    "WHERE kind=? AND resolved_value IS NULL", (kind,)):
                ids = _player_ids(row["evidence"])
                if not ids:
                    continue
                holes = ",".join("?" * len(ids))
                players = conn.execute(
                    f"SELECT id, name, team_id, external_ids FROM players "
                    f"WHERE id IN ({holes})", ids).fetchall()
                if len(players) < 2:
                    # The merge already removed one side; the question is moot.
                    settled.append((row["id"], "moot", "fewer than two rows still exist"))
                    continue
                verdict, why = classify(conn, players)
                tally[verdict] += 1
                if verdict == "undecided":
                    undecided.append((row["query"], row["context"]))
                else:
                    settled.append((row["id"], verdict, why))

        print(f"queued questions   : {sum(tally.values())}")
        print(f"  settled DISTINCT : {tally['distinct']}")
        print(f"  settled SAME     : {tally['same']}  (merging stays with merge_duplicate_players.py)")
        print(f"  still undecided  : {tally['undecided']}")

        if undecided:
            print("\nstill needs a human:")
            for query, context in undecided:
                print(f"   {query[:56]:58} {context}")

        if not a.apply:
            print("\nreport only - re-run with --apply to record the settled verdicts.")
            return 0

        write_with_retry(conn, lambda c: c.executemany(
            "UPDATE entity_resolutions SET resolved_value=?, evidence=evidence || ' | ' || ?, "
            "confidence=0.9 WHERE id=?",
            [(verdict, why, rid) for rid, verdict, why in settled]))
        print(f"\nrecorded {len(settled)} verdict(s). Nothing was merged.")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
