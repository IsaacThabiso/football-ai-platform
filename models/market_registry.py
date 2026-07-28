"""Reads config/market_definitions.yaml into MarketDefinition objects.

outcome_fn is compiled once into a real function via a restricted eval
namespace (only home_score/away_score/home_corners/away_corners visible) -
this is what lets one generic training loop (models/trainer.py) serve every
market instead of ~16 near-identical hand-written blocks.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "market_definitions.yaml"

_SAFE_BUILTINS = {"max": max, "min": min, "abs": abs}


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

    def outcome(self, home_score: int, away_score: int, home_corners: int | None = None, away_corners: int | None = None) -> bool:
        namespace = {
            "home_score": home_score, "away_score": away_score,
            "home_corners": home_corners, "away_corners": away_corners,
            "__builtins__": _SAFE_BUILTINS,
        }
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
