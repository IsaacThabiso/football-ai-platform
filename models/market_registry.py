"""Reads config/market_definitions.yaml into MarketDefinition objects.

outcome_fn is evaluated in a restricted namespace built from whatever match
facts the caller supplies - this is what lets one generic training loop
(models/trainer.py) serve every market instead of ~16 near-identical
hand-written blocks.

The namespace used to be four fixed names (home_score, away_score,
home_corners, away_corners), which made "generic" true only for goals and
corners. Cards could not be expressed at all, and neither could half-time
goals, despite 122,558 rows of card data and 181,951 matches carrying
half-time scores. Facts are now passed as keyword arguments, so a market that
needs a new statistic needs a new SELECT column and nothing else.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "market_definitions.yaml"

_SAFE_BUILTINS = {"max": max, "min": min, "abs": abs}

# Every fact a market expression may reference. Anything absent evaluates as
# None, so an expression that needs a statistic this match does not have raises
# a TypeError and the row is skipped - which is correct, and is how a corners
# market already skips a match with no validated corner reading.
_FACT_NAMES = (
    "home_score", "away_score",
    "home_score_ht", "away_score_ht",
    "home_corners", "away_corners",
    "yellow_cards_home", "yellow_cards_away",
    "red_cards_home", "red_cards_away",
    "shots_home", "shots_away",
    "shots_on_target_home", "shots_on_target_away",
    "fouls_home", "fouls_away",
)


@dataclass
class MarketDefinition:
    name: str
    category: str
    display_name: str
    outcome_fn_src: str
    requires_table: str | None = None
    poisson_fallback: bool = False
    ui_treatment: str | None = None
    exclude_from_value_bets: bool = False
    notes: str = ""

    def outcome(self, home_score: int | None = None, away_score: int | None = None,
                home_corners: int | None = None, away_corners: int | None = None,
                **facts: Any) -> bool:
        """True if this market won, given the match facts supplied.

        Goals and corners stay positional because every existing caller and test
        passes them that way; everything else arrives as keywords. Unsupplied
        facts are None rather than missing, so a bad expression fails loudly
        with a TypeError instead of a NameError that reads like a typo.
        """
        namespace: dict[str, Any] = dict.fromkeys(_FACT_NAMES)
        namespace.update(
            home_score=home_score, away_score=away_score,
            home_corners=home_corners, away_corners=away_corners,
        )
        # Only declared facts are visible: a market definition is config, and
        # config should not be able to reach arbitrary names.
        namespace.update({k: v for k, v in facts.items() if k in _FACT_NAMES})
        namespace["__builtins__"] = _SAFE_BUILTINS
        return bool(eval(self.outcome_fn_src, namespace))  # noqa: S307 - restricted namespace, config-controlled expressions only


class MarketRegistry:
    def __init__(self, config_path: Path = CONFIG_PATH):
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.markets: dict[str, MarketDefinition] = {}
        for name, cfg in (data.get("markets") or {}).items():
            self.markets[name] = MarketDefinition(
                name=name,
                category=cfg.get("category", "other"),
                display_name=cfg.get("display_name", name),
                outcome_fn_src=cfg["outcome_fn"],
                requires_table=cfg.get("requires_table"),
                poisson_fallback=cfg.get("poisson_fallback", False),
                ui_treatment=cfg.get("ui_treatment"),
                exclude_from_value_bets=cfg.get("exclude_from_value_bets", False),
                notes=cfg.get("notes", ""),
            )
        training_cfg = data.get("training", {})
        self.min_positive_samples = training_cfg.get("min_positive_samples", 50)
        self.min_negative_samples = training_cfg.get("min_negative_samples", 50)
        self.test_holdout_fraction = training_cfg.get("test_holdout_fraction", 0.18)

    def get(self, name: str) -> MarketDefinition:
        return self.markets[name]

    def all(self) -> list[MarketDefinition]:
        return list(self.markets.values())

    def by_category(self, category: str) -> list[MarketDefinition]:
        return [m for m in self.markets.values() if m.category == category]


registry = MarketRegistry()
