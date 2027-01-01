"""Entrypoint: parse config/leagues_raw.txt into the leagues table.

Usage: python scripts/parse_leagues.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from collections import Counter

from ingestion.league_registry import parse_and_load


def main():
    rows = parse_and_load()
    print(f"Parsed {len(rows)} distinct leagues (post-dedup).")

    by_tier = Counter(r["tier"] for r in rows)
    for tier in sorted(by_tier):
        print(f"  Tier {tier}: {by_tier[tier]}")

    inactive = [r for r in rows if not r["is_active"]]
    print(f"\n{len(inactive)} flagged for manual review (is_active=0):")
    for r in inactive[:20]:
        print(f"  - [{r['country']}] {r['name']!r}  ({r['notes']})")
    if len(inactive) > 20:
        print(f"  ... and {len(inactive) - 20} more")


if __name__ == "__main__":
    main()
