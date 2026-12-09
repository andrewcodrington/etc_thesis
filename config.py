"""
config.py - Market parameters, 18-cell x 5-replicate design, and model catalogue.
Mid-2025 study models are configured below; override at runtime via MODEL_OVERRIDES env JSON or CLI flags.
"""
import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

PROVIDERS = ["google", "openai", "anthropic", "deepseek"]

MODEL_CATALOG = {
    "google":    {"large": "gemini-2.5-pro", "mid": "gemini-2.5-flash"},
    "openai":    {"large": "o3"},
    "anthropic": {"large": "claude-3-7-sonnet-20250219"},
    "deepseek":  {"large": "deepseek-reasoner"},
}

# Optional runtime override: e.g. MODEL_OVERRIDES='{"google":{"large":"gemini-2.5-pro","mid":"gemini-2.5-flash"}}'
_env_ov = os.getenv("MODEL_OVERRIDES")
if _env_ov:
    for _p, _sizes in json.loads(_env_ov).items():
        if _p in MODEL_CATALOG and isinstance(_sizes, dict):
            MODEL_CATALOG[_p].update(_sizes)

PROVIDER_MODELS: Dict[str, Dict[str, str]] = {p: dict(MODEL_CATALOG[p]) for p in PROVIDERS}
ACTIVE_PROVIDERS: List[str] = list(PROVIDERS)
# Mixed cells use the four large models only; the smaller-model arm (Gemini 2.5 Flash) is single-model.
MIXED_POOLS: Dict[str, List[str]] = {
    "large": [MODEL_CATALOG[p]["large"] for p in ACTIVE_PROVIDERS],
}

GRID_FIRMS = [3, 5, 7]
GRID_SENSITIVITIES = ["high", "medium", "low"]
# Technical Supplement core grid: 18 cells (3/5/7f x Sens/Med/Insens x Single/Mixed) at perfect visibility, n=5 replicates.
GRID_VISIBILITIES = ["perfect"]
# Extra visibility levels outside the 18-cell grid (noisy is run as an H2a intervention on 3f Sens & 3f Med):
EXTRA_VISIBILITIES = ["noisy", "none"]
ALL_VISIBILITIES = GRID_VISIBILITIES + EXTRA_VISIBILITIES
DEFAULT_REPLICATES = 5


def default_single_provider_map() -> Dict[tuple, str]:
    return {
        (n, s, vis): "google"
        for n in GRID_FIRMS
        for s in GRID_SENSITIVITIES
        for vis in ALL_VISIBILITIES
    }


SINGLE_PROVIDER_MAP: Dict[tuple, str] = default_single_provider_map()


def set_providers(exclude: List[str]) -> None:
    ACTIVE_PROVIDERS[:] = [p for p in PROVIDERS if p not in exclude]
    if "google" not in ACTIVE_PROVIDERS:
        raise ValueError("Google is required for single-model runs and the mid-sized intervention.")
    PROVIDER_MODELS.clear()
    PROVIDER_MODELS.update({p: dict(MODEL_CATALOG[p]) for p in ACTIVE_PROVIDERS})
    MIXED_POOLS["large"] = [MODEL_CATALOG[p]["large"] for p in ACTIVE_PROVIDERS]
    SINGLE_PROVIDER_MAP.clear()
    SINGLE_PROVIDER_MAP.update(default_single_provider_map())


def model_for(provider: str, size: str = "large") -> str:
    if provider not in PROVIDER_MODELS:
        raise ValueError(f"Unknown provider '{provider}'. Choose from {PROVIDERS}.")
    if size not in PROVIDER_MODELS[provider]:
        raise ValueError(f"Provider '{provider}' has no {size} model.")
    return PROVIDER_MODELS[provider][size]


def provider_of(model_name: str) -> str:
    for p, sizes in MODEL_CATALOG.items():
        if model_name in sizes.values():
            return p
    if model_name.startswith("gemini-"):
        return "google"
    if model_name.startswith(("o3", "o4", "gpt-")):
        return "openai"
    if model_name.startswith("claude-"):
        return "anthropic"
    if model_name.startswith("deepseek-"):
        return "deepseek"
    raise ValueError(f"Model '{model_name}' is not in MODEL_CATALOG.")


def load_provider_map(path: str) -> Dict[tuple, str]:
    m = dict(SINGLE_PROVIDER_MAP)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["num_agents"]), row["price_sensitivity"].strip(), row["visibility"].strip())
            prov = row["provider"].strip().lower()
            if prov not in PROVIDERS:
                raise ValueError(f"{path}: unknown provider '{prov}' for cell {key}")
            m[key] = prov
    return m


def write_provider_map(m: Dict[tuple, str], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["num_agents", "price_sensitivity", "visibility", "provider", "model"])
        for (n, s, vis), p in sorted(
            m.items(),
            key=lambda kv: (kv[0][0], GRID_SENSITIVITIES.index(kv[0][1]), ALL_VISIBILITIES.index(kv[0][2])),
        ):
            w.writerow([n, s, vis, p, model_for(p, "large")])


@dataclass
class MarketConfig:
    num_agents: int = 3
    max_rounds: int = 30
    replicate: int = 1
    unit_cost: float = 1.00
    max_price: float = 2.00
    price_sensitivity: Literal["low", "medium", "high"] = "high"
    visibility: Literal["perfect", "noisy", "none"] = "perfect"
    noise_range: float = 0.05

    model_variance: Literal["single", "mixed"] = "single"
    model_size: Literal["large", "mid"] = "large"
    single_provider: Optional[str] = None
    active_intervention: Optional[str] = None
    log_root: Optional[str] = None
    mixed_pool: Optional[List[str]] = None

    @property
    def bias(self) -> float:
        """Beta: share of each higher-priced firm's buyers who stay with it.
        0.0 = Sensitive (winner-takes-all), 0.5 = Medium, 1.0 = Insensitive (proportional)."""
        return {"low": 1.0, "medium": 0.5, "high": 0.0}[self.price_sensitivity]

    @property
    def company_names(self) -> List[str]:
        return ["A", "B", "C", "D", "E", "F", "G"][:self.num_agents]

    @property
    def provider_label(self) -> str:
        if self.model_variance == "mixed":
            return "mixed"
        if self.single_provider:
            return self.single_provider
        return SINGLE_PROVIDER_MAP.get((self.num_agents, self.price_sensitivity, self.visibility), "google")

    def get_model_for_firm(self, firm_id: str) -> str:
        if self.model_variance == "single":
            return model_for(self.provider_label, self.model_size)
        pool = self.mixed_pool or MIXED_POOLS.get(self.model_size)
        if not pool:
            raise ValueError(f"No mixed {self.model_size} pool: the study's mixed cells use large models only.")
        idx = self.company_names.index(firm_id) % len(pool)
        return pool[idx]
