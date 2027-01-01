"""Integrity check for the .env / providers.yaml pairing. Never prints a key value.

Every problem this looks for has actually happened here:

  DUPLICATE ASSIGNMENTS   the same name set twice in .env, where the last one
                          silently wins. A key can look configured while a
                          stale value is what actually gets used.
  REUSED VALUES           the same credential pasted into two different
                          providers' slots, or into both a primary and its own
                          _2 fallback - which looks like two keys of capacity
                          and is one, so quota accounting over-counts.
  UNREAD NAMES            a name in .env that no provider reads. ENTITYSPORT_KEY
                          sat like this for months with a comment claiming it
                          worked; a key pasted there did nothing.
  MISSING SLOTS           a name providers.yaml reads that .env does not define.
  DUPLICATE PROVIDERS     two provider entries sharing a name, env_key or
                          base_url - the registry would silently keep one.

Values are compared by SHA-256 prefix so duplicates are detectable without any
key ever being printed, logged or written (CLAUDE.md: never print, log or
persist a full key value).

    python -m scripts.check_config_integrity

Exit code is non-zero if anything needs attention, so it can gate a commit.
"""

import hashlib
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ingestion.providers  # noqa: F401,E402 - registers every adapter
from core.provider_registry import registry  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Names that are settings rather than credentials, or are read outside the
# provider registry, so "no provider reads this" is expected and correct.
_NON_PROVIDER_NAMES = {
    "DEBUG", "ENVIRONMENT",
    "KAGGLE_API_TOKEN",          # ingestion/kaggle_import.py reads this directly
    "SOFASCORE_HOST",            # core/settings.py -> X-RapidAPI-Host header
    "TOTALCORNER_HOST",
    "OPENLIGADB_KEY",            # openligadb is keyless; harmless leftover
}


def _fingerprint(value: str) -> str:
    """A short, non-reversible tag for equality comparison only."""
    return hashlib.sha256(value.encode()).hexdigest()[:10]


def parse_env(path: Path) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Returns (assignments in file order, name -> last value that wins)."""
    assignments, final = [], {}
    if not path.exists():
        return assignments, final
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = re.match(r"\s*([A-Z0-9_]+)\s*=(.*)$", line)
        if not m:
            continue
        name, value = m.group(1), m.group(2).strip()
        assignments.append((name, value))
        final[name] = value
    return assignments, final


def check() -> list[str]:
    problems: list[str] = []
    assignments, env = parse_env(ROOT / ".env")

    # --- duplicate assignments in .env ---
    counts = Counter(name for name, _ in assignments)
    for name, n in sorted(counts.items()):
        if n > 1:
            values = {v for nm, v in assignments if nm == name and v}
            detail = "same value" if len(values) <= 1 else f"{len(values)} DIFFERENT values"
            problems.append(f"duplicate assignment: {name} appears {n} times ({detail}); the last one wins")

    # --- the same credential used in more than one slot ---
    by_value: dict[str, list[str]] = defaultdict(list)
    for name, value in env.items():
        if value and name not in _NON_PROVIDER_NAMES:
            by_value[_fingerprint(value)].append(name)
    for fp, names in sorted(by_value.items()):
        if len(names) > 1:
            problems.append(f"same credential in {len(names)} slots ({fp}): {', '.join(sorted(names))} "
                            f"- this looks like extra capacity but is one key")

    # --- provider registry self-consistency ---
    seen_names, seen_env, seen_url = Counter(), defaultdict(list), defaultdict(list)
    for p in registry.all():
        seen_names[p.name] += 1
        if p.env_key:
            seen_env[p.env_key].append(p.name)
        if getattr(p, "base_url", None):
            seen_url[p.base_url].append(p.name)
    for name, n in seen_names.items():
        if n > 1:
            problems.append(f"duplicate provider id in providers.yaml: {name} defined {n} times")
    for key, owners in seen_env.items():
        if len(owners) > 1:
            problems.append(f"env_key {key} claimed by {len(owners)} providers: {', '.join(owners)}")
    for url, owners in seen_url.items():
        if len(owners) > 1:
            problems.append(f"base_url {url} shared by: {', '.join(owners)}")

    # --- names providers.yaml reads that .env does not define ---
    read_by_someone: set[str] = set()
    for p in registry.all():
        if p.env_key:
            read_by_someone.add(p.env_key)
            read_by_someone.update(p.fallback_env_keys)
    for name in sorted(read_by_someone - set(env)):
        problems.append(f"missing from .env: {name} is read by providers.yaml but never defined")

    # --- names in .env that nothing reads ---
    for name in sorted(set(env) - read_by_someone - _NON_PROVIDER_NAMES):
        state = "HAS A VALUE" if env[name] else "empty"
        if env[name]:
            problems.append(f"unread name: {name} ({state}) - no provider reads it, so a key here does nothing")

    return problems


def summarise() -> None:
    _, env = parse_env(ROOT / ".env")
    configured = [p.name for p in registry.all() if p.is_configured]
    print(f"{len(registry.all())} providers, {len(configured)} configured, "
          f"{len([v for v in env.values() if v])} of {len(env)} .env names populated")


if __name__ == "__main__":
    summarise()
    found = check()
    if not found:
        print("\nno duplicates or mismatches found")
        raise SystemExit(0)
    print(f"\n{len(found)} issue(s):")
    for item in found:
        print(f"  - {item}")
    raise SystemExit(1)
