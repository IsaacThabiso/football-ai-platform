"""Loads config/odds_market_map.yaml - the bridge between this platform's
internal market keys and the vocabulary bookmakers actually publish, plus the
de-vigging metadata needed to compare against them honestly.

Without the mapping, /value-bets looked odds up by the internal key
("over_25") while the odds table stores provider vocabulary ("totals" /
"Over 2.5"), so the lookup missed on every row and the page could never show
anything.

Matching is case-insensitive on both fields because providers are genuinely
inconsistent - "bothteamsscore" ships "Yes"/"No" while "Both Teams To Score"
ships "yes"/"no".
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "odds_market_map.yaml"


@dataclass(frozen=True)
class OddsCandidate:
    """One provider's way of spelling a market this platform predicts.

    `market` and `selection` are lowercased for matching. `market_raw` keeps
    the provider's own casing so SQL can filter with a plain equality against
    the indexed column - wrapping it in LOWER() defeats idx_odds_latest_price
    and measured twice as slow on the live table. `devig_with` holds the other
    selections in the same mutually-exclusive set, needed because a raw
    bookmaker price embeds the house margin, so implied probabilities across a
    full market sum to well above 1.
    """
    market: str
    selection: str
    market_raw: str = ""
    devig_with: tuple[str, ...] = field(default_factory=tuple)

    @property
    def full_set(self) -> tuple[str, ...]:
        """Every selection in the exclusive set, this one first."""
        return (self.selection,) + self.devig_with


class OddsMarketMap:
    def __init__(self, config_path: Path | None = None):
        with open(config_path or DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        self._candidates: dict[str, list[OddsCandidate]] = {}
        for market_key, entries in (data.get("markets") or {}).items():
            parsed = []
            for entry in entries or []:
                if entry.get("market") is None or entry.get("selection") is None:
                    continue
                parsed.append(
                    OddsCandidate(
                        market=str(entry["market"]).lower(),
                        selection=str(entry["selection"]).lower(),
                        market_raw=str(entry["market"]),
                        devig_with=tuple(str(s).lower() for s in (entry.get("devig_with") or [])),
                    )
                )
            self._candidates[market_key] = parsed

    def candidates_for(self, market_key: str) -> list[OddsCandidate]:
        """Provider spellings for this market, in priority order. An empty list
        means no bookmaker publishes an equivalent at all."""
        return self._candidates.get(market_key, [])

    def has_bookmaker_equivalent(self, market_key: str) -> bool:
        return bool(self._candidates.get(market_key))

    @property
    def mapped_markets(self) -> list[str]:
        return list(self._candidates)

    @property
    def provider_market_names(self) -> list[str]:
        """Every provider market name in its ORIGINAL casing, for an
        index-friendly `market IN (...)` filter."""
        return sorted({c.market_raw for cands in self._candidates.values() for c in cands if c.market_raw})


registry = OddsMarketMap()
