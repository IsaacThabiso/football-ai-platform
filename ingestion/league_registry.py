"""Parses config/leagues_raw.txt (a messy, copy-pasted league list) into the
canonical `leagues` table.

Handles three source formats seen in the raw paste:
  1. "COUNTRY:League Name" on a single line (the majority case).
  2. "League Name:COUNTRY" - the same single-line format but reversed (e.g.
     "Premier league:England"). Detected by checking both sides of the
     delimiter against the known-country list rather than assuming position.
  3. An inverted two-line pair with no delimiter at all: a league name on one
     line followed by its country on the very next line (confirmed by cross-
     checking several such pairs against their normal-form duplicates
     elsewhere in the same list - e.g. "National league" / "SOMALIA" matches
     "SOMALIA:National league" seen earlier in the document).

This is a small, explicit, best-effort parser - not a claim of generically
solving arbitrary copy-paste corruption. Anything it can't confidently place
is kept (never dropped) with is_active=0 and a note for manual review.
"""

import re
import sqlite3
from pathlib import Path

from core.db import get_connection

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
RAW_LEAGUES_PATH = CONFIG_DIR / "leagues_raw.txt"
FIXUPS_PATH = CONFIG_DIR / "league_paste_fixups.txt"

# Authoritative country list used both to detect standalone country lines and
# to resolve which side of a delimiter is the country on reversed lines. Not
# exhaustive of all ~195 world countries - just what's needed for this document.
KNOWN_COUNTRIES = {
    "AFGHANISTAN", "ALBANIA", "ALGERIA", "ANDORRA", "ANGOLA", "ARGENTINA", "ARMENIA",
    "ARUBA", "AUSTRALIA", "AUSTRIA", "AZERBAIJAN", "BAHRAIN", "BANGLADESH", "BARBADOS",
    "BELARUS", "BELGIUM", "BELIZE", "BENIN", "BHUTAN", "BOLIVIA", "BOSNIA AND HERZEGOVINA",
    "BOTSWANA", "BRAZIL", "BULGARIA", "BURKINA FASO", "CAMBODIA", "CAMEROON", "CANADA",
    "CAPE VERDE", "CHILE", "CHINA", "COLOMBIA", "COSTA RICA", "CROATIA", "CYPRUS",
    "CZECH REPUBLIC", "DENMARK", "DR CONGO", "ECUADOR", "EGYPT", "EL SALVADOR",
    "ENGLAND", "ENTITYSPORT", "ESTONIA", "ESWATINI", "ETHIOPIA", "FAROE ISLANDS",
    "FINLAND", "FRANCE", "GABON", "GAMBIA", "GEORGIA", "GERMANY", "GHANA", "GREECE",
    "GUATEMALA", "HONDURAS", "HONG KONG", "HUNGARY", "ICELAND", "INDIA", "INDONESIA",
    "IRAN", "IRAQ", "IRELAND", "ISRAEL", "ITALY", "JAMAICA", "JAPAN", "JORDAN",
    "KAZAKHSTAN", "KENYA", "KOSOVO", "KUWAIT", "KYRGYZSTAN", "LATVIA", "LEBANON",
    "LIBYA", "LIECHTENSTEIN", "LITHUANIA", "LUXEMBOURG", "MALAYSIA", "MALI", "MALTA",
    "MEXICO", "MOLDOVA", "MONGOLIA", "MONTENEGRO", "MOROCCO", "MOZAMBIQUE", "MYANMAR",
    "NETHERLANDS", "NEW ZEALAND", "NICARAGUA", "NIGER", "NIGERIA", "NORTH MACEDONIA",
    "NORTHERN IRELAND", "NORWAY", "OMAN", "PARAGUAY", "PERU", "PHILIPPINES", "POLAND",
    "PORTUGAL", "QATAR", "ROMANIA", "RUSSIA", "SAN MARINO", "SAUDI ARABIA", "SCOTLAND",
    "SERBIA", "SIERRA LEONE", "SINGAPORE", "SLOVAKIA", "SLOVENIA", "SOMALIA",
    "REPUBLIC OF KOREA",
    "SOUTH AFRICA", "SOUTH KOREA", "SPAIN", "SWEDEN", "SWITZERLAND", "SYRIA", "TAIWAN",
    "TAJIKISTAN", "TANZANIA", "THAILAND", "TUNISIA", "TURKEY", "TURKIE", "TURKMENISTAN",
    "UGANDA", "UKRAINE", "UNITED ARAB EMIRATES", "URUGUAY", "USA", "UZBEKISTAN",
    "VENEZUELA", "VIETNAM", "WALES", "ZAMBIA", "ZIMBABWE",
    # Pseudo-regions used as a "country" slot in this document
    "WORLD", "EUROPE", "ASIA", "AUSTRALIA & OCEANIA", "INTERNATIONAL",
}

GENDER_RE = re.compile(
    r"\bwomen'?s?\b|\bladies\b|\bfeminin[ae]\b|\bf[ée]minine\b|\bfemenin[ao]\b|\bfemminile\b|"
    r"\bdames\b|\bfrauen\b|\bnsl women\b",
    re.IGNORECASE,
)
YOUTH_RE = re.compile(r"\bu1[0-9]\b|\bu2[0-3]\b|\byouth\b|\bjunior\b|\bprimavera\b", re.IGNORECASE)
RESERVE_RE = re.compile(r"\breserve\b", re.IGNORECASE)
CUP_RE = re.compile(r"\bcup\b|\btrophy\b|\bcopa\b|\bcoppa\b|\bcupen\b|\bbeker\b", re.IGNORECASE)
FRIENDLY_RE = re.compile(r"\bfriendl", re.IGNORECASE)
QUALIFIER_RE = re.compile(
    r"play.?off|promotion|relegation|qualif|placement|final stage|championship group|"
    r"relegation group|third stage", re.IGNORECASE,
)

# A handful of well-known top-flight leagues, matched by (country, keyword-in-name).
# Deliberately a short, explicit allowlist rather than an attempt at completeness -
# tiering is a best-effort initial classification, refinable later from real data
# (which leagues actually produce fixtures/interest), not a one-shot perfect solve.
TIER_1_RULES = [
    ("ENGLAND", "premier league"), ("SPAIN", "laliga"), ("SPAIN", "primera division"),
    ("ITALY", "serie a"), ("GERMANY", "bundesliga"), ("FRANCE", "ligue 1"),
    ("WORLD", "champions league"), ("EUROPE", "champions league"),
    ("WORLD", "europa league"), ("EUROPE", "europa league"),
    ("WORLD", "conference league"), ("EUROPE", "conference league"),
    ("BRAZIL", "brasileiro"), ("ARGENTINA", "primera"), ("USA", "mls"),
    ("PORTUGAL", "primeira liga"), ("PORTUGAL", "liga portugal"),
    ("NETHERLANDS", "eredivisie"), ("BELGIUM", "pro league"), ("TURKEY", "super lig"),
    ("TURKIE", "super lig"), ("RUSSIA", "premier league"), ("SAUDI ARABIA", "professional league"),
    ("JAPAN", "j1 league"), ("MEXICO", "liga mx"), ("SCOTLAND", "premiership"),
]
TIER_1_EXCLUDE_KEYWORDS = ("u18", "u20", "u23", "2", "women", "youth", "reserve")

TIER_2_RULES = [
    ("ENGLAND", "championship"), ("GERMANY", "2.bundesliga"), ("GERMANY", "bundesliga 2"),
    ("SPAIN", "segunda"), ("ITALY", "serie b"), ("FRANCE", "ligue 2"),
    ("DENMARK", "superliga"), ("NORWAY", "eliteserien"), ("SWEDEN", "allsvenskan"),
    ("POLAND", "ekstraklasa"), ("SWITZERLAND", "super league"), ("AUSTRIA", "bundesliga"),
    ("GREECE", "super league"), ("UKRAINE", "premier league"), ("CZECH REPUBLIC", "premier league"),
    ("SOUTH KOREA", "k league"), ("CHINA", "super league"), ("SAUDI ARABIA", "professional"),
    ("QATAR", "stars league"), ("UNITED ARAB EMIRATES", "pro league"),
    ("WORLD", "women's champions league"), ("EUROPE", "women's champions league"),
    ("ENGLAND", "women's super league"), ("USA", "national women"),
    ("FRANCE", "premiere ligue"), ("GERMANY", "frauen-bundesliga"), ("ITALY", "women's serie a"),
]


def load_fixups(path: Path = FIXUPS_PATH) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    fixups = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "|" not in line:
            continue
        find, _, replace = line.partition("|")
        fixups.append((find, replace))
    return fixups


def apply_fixups(text: str, fixups: list[tuple[str, str]]) -> str:
    for find, replace in fixups:
        text = text.replace(find, replace)
    return text


def _is_country_token(token: str, known: set[str]) -> bool:
    return token.strip().rstrip(":").strip().upper() in known


def _title_country(country_upper: str) -> str:
    if country_upper in ("USA", "DR CONGO"):
        return country_upper
    return " ".join(w.capitalize() for w in country_upper.split(" "))


def _split_single_line(line: str, known: set[str]) -> tuple[str, str, str | None] | None:
    """Try to split one line into (country, league, note). Returns None if no delimiter found.

    Some lines in the source are in reversed "League:Country" order (e.g.
    "Premier league:England" instead of "England:Premier League"). Since a
    naive "before the colon is always the country" rule would corrupt the
    known-country set the moment it hits one of these, both sides are checked
    against `known` and swapped if only the second side matches.
    """
    if "," in line and (":" not in line or line.index(",") < line.index(":")):
        part_a, _, part_b = line.partition(",")
        part_b = part_b.strip().lstrip(":").strip()
        part_b = part_b.replace(":", " - ", 1) if ":" in part_b else part_b
    elif ":" in line:
        part_a, _, part_b = line.partition(":")
        part_b = part_b.strip()
    else:
        return None

    part_a = part_a.strip()
    a_is_country = part_a.rstrip(":").upper() in known
    b_is_country = part_b.rstrip(":").upper() in known

    if b_is_country and not a_is_country and part_b:
        return part_b, part_a, None
    if part_b:
        return part_a, part_b, None if a_is_country else "country not recognized, verify"
    return part_a, part_b, None


def classify(league_name: str) -> tuple[str, str, str]:
    gender = "women" if GENDER_RE.search(league_name) else "men"
    if YOUTH_RE.search(league_name):
        age_group = "youth"
    elif RESERVE_RE.search(league_name):
        age_group = "reserve"
    else:
        age_group = "senior"
    if FRIENDLY_RE.search(league_name):
        category = "friendly"
    elif CUP_RE.search(league_name):
        category = "cup"
    elif QUALIFIER_RE.search(league_name):
        category = "playoff_or_qualifier"
    else:
        category = "league"
    return gender, age_group, category


def assign_tier(country_upper: str, league_name: str, gender: str, age_group: str, category: str) -> int:
    name_lower = league_name.lower()
    if age_group in ("youth", "reserve") or category == "friendly":
        return 4
    # Anchored at the start, not a substring match anywhere - "Northern Premier
    # League" must NOT match just because "premier league" appears in it.
    if gender == "men":
        for c, kw in TIER_1_RULES:
            if c == country_upper and name_lower.startswith(kw):
                if not any(x in name_lower for x in ("u18", "u20", "u23", "2", "youth", "reserve")):
                    return 1
    for c, kw in TIER_2_RULES:
        if c == country_upper and name_lower.startswith(kw):
            return 2
    if category in ("cup", "playoff_or_qualifier"):
        return 3
    return 3


def normalize_key(country_upper: str, league_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", " ", league_name.lower()).strip()
    slug = re.sub(r"\s+", " ", slug)
    return f"{country_upper.lower()}|{slug}"


def parse_raw_leagues(raw_text: str, fixups: list[tuple[str, str]] | None = None) -> list[dict]:
    fixups = fixups if fixups is not None else load_fixups()
    text = apply_fixups(raw_text, fixups)
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]

    known = set(KNOWN_COUNTRIES)

    rows: list[dict] = []
    seen_keys: dict[str, int] = {}  # normalized_key -> index into rows, for dedupe

    def emit(country_raw: str, league_raw: str, raw_name: str, is_active: int = 1, note: str | None = None):
        country_upper = country_raw.strip().rstrip(":").upper()
        country_display = _title_country(country_upper) if country_upper not in ("WORLD", "EUROPE", "ASIA") else country_upper.title()
        league_name = league_raw.strip()
        if not league_name:
            league_name = "(unspecified)"
            is_active = 0
            note = note or "orphaned country line, no league name found"
        elif note == "country not recognized, verify":
            # Best-guess split on an unrecognized country token (e.g. a line
            # missing its real country prefix) - keep the row so nothing is
            # silently dropped, but don't present it as confident data.
            is_active = 0
        gender, age_group, category = classify(league_name)
        tier = assign_tier(country_upper, league_name, gender, age_group, category) if is_active else 4
        key = normalize_key(country_upper, league_name)
        display_name = f"{country_display}: {league_name}"

        if key in seen_keys:
            existing = rows[seen_keys[key]]
            existing_notes = existing["notes"] or ""
            addition = f"also seen as: {raw_name!r}"
            existing["notes"] = f"{existing_notes}; {addition}".strip("; ")
            return

        seen_keys[key] = len(rows)
        rows.append({
            "raw_name": raw_name,
            "country": country_display,
            "name": league_name,
            "display_name": display_name,
            "normalized_key": key,
            "tier": tier,
            "gender": gender,
            "age_group": age_group,
            "category": category,
            "is_active": is_active,
            "notes": note,
        })

    pending_league_fragment: str | None = None

    def flush_pending(note: str) -> None:
        nonlocal pending_league_fragment
        if pending_league_fragment is not None:
            emit("UNKNOWN", pending_league_fragment, pending_league_fragment, is_active=0, note=note)
            pending_league_fragment = None

    for line in lines:
        split = _split_single_line(line, known)
        if split:
            country_part, league_part, note = split
            if league_part:
                flush_pending("orphaned league fragment, no following country line")
                emit(country_part, league_part, line, note=note)
                continue
            # "COUNTRY:" alone (trailing colon, nothing after) behaves like a
            # standalone country line for the inverted-pair state machine - fall
            # through to the country-token check below using country_part.
            line = country_part

        stripped_for_country_check = line.rstrip(":").strip()
        if _is_country_token(stripped_for_country_check, known):
            if pending_league_fragment is not None:
                emit(stripped_for_country_check, pending_league_fragment, f"{pending_league_fragment} / {line}")
                pending_league_fragment = None
            else:
                emit(stripped_for_country_check, "", line, is_active=0, note="orphaned country line, no preceding league fragment")
            continue

        # Plain league-only fragment candidate - hold it and see if the next line is a country.
        flush_pending("orphaned league fragment, no following country line")
        pending_league_fragment = line

    flush_pending("orphaned league fragment at end of list")

    return rows


def load_into_db(rows: list[dict], conn: sqlite3.Connection | None = None) -> int:
    own_conn = conn is None
    conn = conn or get_connection()
    inserted = 0
    try:
        for row in rows:
            cur = conn.execute(
                """
                INSERT INTO leagues (raw_name, country, name, display_name, normalized_key,
                                      tier, gender, age_group, category, is_active, notes)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(normalized_key) DO UPDATE SET
                    notes = excluded.notes,
                    updated_at = datetime('now')
                """,
                (
                    row["raw_name"], row["country"], row["name"], row["display_name"],
                    row["normalized_key"], row["tier"], row["gender"], row["age_group"],
                    row["category"], row["is_active"], row["notes"],
                ),
            )
            if cur.rowcount:
                inserted += 1
        conn.commit()
    finally:
        if own_conn:
            conn.close()
    return inserted


def parse_and_load(raw_path: Path = RAW_LEAGUES_PATH, fixups_path: Path = FIXUPS_PATH) -> list[dict]:
    raw_text = raw_path.read_text(encoding="utf-8")
    fixups = load_fixups(fixups_path)
    rows = parse_raw_leagues(raw_text, fixups)
    load_into_db(rows)
    return rows
