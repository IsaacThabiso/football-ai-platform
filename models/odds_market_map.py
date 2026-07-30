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

    `market` and `selection` are lowercased for matching. `devig_with` holds
    the other selections in the same mutually-exclusive set - needed because a
    raw bookmaker price embeds the house margin, so implied probabilities
    across a full market sum to well above 1.
    """
    market: str
    selection: str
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


registry = OddsMarketMap()
