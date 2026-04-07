"""
Demand Simulator — generates realistic daily demand for each product.

Patterns supported:
  • Weekly seasonality (Mon-Sun multipliers)
  • Yearly seasonality via sine wave (SEASONAL scenario)
  • Upward trend (TREND_UP scenario)
  • Gaussian noise, scaled by scenario (VOLATILE tripled)
  • Demand spikes (Poisson-driven, scenario-independent)
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List

# ── Product catalogue ──────────────────────────────────────────────────────────
#  Each entry fully describes a product's cost structure and demand dynamics.
PRODUCT_CATALOGUE: Dict[str, Dict] = {
    "PROD-001": {
        "name": "Office Supplies Bundle",
        "category": "stationery",
        "base_demand": 45.0,
        # Mon-Sun factors (workday peaks, low weekend)
        "weekly_pattern": [1.0, 1.1, 1.1, 1.0, 1.2, 0.5, 0.1],
        "trend_per_day": 0.002,
        "noise_std": 6.0,
        "spike_probability": 0.03,
        "spike_multiplier": 2.5,
        "unit_cost": 12.0,
        "selling_price": 19.0,
        "holding_cost_per_unit_per_day": 0.04,
        "stockout_penalty_per_unit_per_day": 1.8,
        "fixed_ordering_cost": 40.0,
        "lead_time_days": 2,
        "reorder_point": 180,
        "max_capacity": 900,
        "initial_stock_range": (300, 500),
    },
    "PROD-002": {
        "name": "Winter Apparel Set",
        "category": "clothing",
        "base_demand": 20.0,
        "weekly_pattern": [0.9, 0.9, 1.0, 1.0, 1.2, 1.5, 1.3],
        "trend_per_day": 0.0,
        "noise_std": 4.0,
        "spike_probability": 0.02,
        "spike_multiplier": 3.0,
        "unit_cost": 35.0,
        "selling_price": 60.0,
        "holding_cost_per_unit_per_day": 0.10,
        "stockout_penalty_per_unit_per_day": 4.0,
        "fixed_ordering_cost": 80.0,
        "lead_time_days": 5,
        "reorder_point": 60,
        "max_capacity": 400,
        "initial_stock_range": (80, 180),
    },
    "PROD-003": {
        "name": "Fresh Produce Box",
        "category": "perishable",
        "base_demand": 80.0,
        "weekly_pattern": [1.0, 1.0, 1.1, 1.0, 1.3, 1.5, 0.7],
        "trend_per_day": 0.001,
        "noise_std": 12.0,
        "spike_probability": 0.04,
        "spike_multiplier": 1.8,
        "unit_cost": 5.0,
        "selling_price": 9.0,
        "holding_cost_per_unit_per_day": 0.25,   # perishables cost more to hold
        "stockout_penalty_per_unit_per_day": 1.5,
        "fixed_ordering_cost": 25.0,
        "lead_time_days": 1,
        "reorder_point": 120,
        "max_capacity": 600,
        "initial_stock_range": (150, 300),
    },
    "PROD-004": {
        "name": "Wireless Headphones",
        "category": "electronics",
        "base_demand": 8.0,
        "weekly_pattern": [0.8, 0.9, 1.0, 1.0, 1.1, 1.3, 1.2],
        "trend_per_day": 0.003,
        "noise_std": 2.0,
        "spike_probability": 0.05,
        "spike_multiplier": 4.0,   # flash-sale spikes
        "unit_cost": 75.0,
        "selling_price": 130.0,
        "holding_cost_per_unit_per_day": 0.20,
        "stockout_penalty_per_unit_per_day": 10.0,
        "fixed_ordering_cost": 120.0,
        "lead_time_days": 7,
        "reorder_point": 25,
        "max_capacity": 150,
        "initial_stock_range": (30, 70),
    },
    "PROD-005": {
        "name": "Premium Coffee Beans (1 kg)",
        "category": "grocery",
        "base_demand": 30.0,
        "weekly_pattern": [0.9, 1.0, 1.0, 1.0, 1.1, 1.2, 1.1],
        "trend_per_day": 0.0015,
        "noise_std": 5.0,
        "spike_probability": 0.02,
        "spike_multiplier": 2.0,
        "unit_cost": 22.0,
        "selling_price": 38.0,
        "holding_cost_per_unit_per_day": 0.06,
        "stockout_penalty_per_unit_per_day": 3.0,
        "fixed_ordering_cost": 55.0,
        "lead_time_days": 3,
        "reorder_point": 80,
        "max_capacity": 500,
        "initial_stock_range": (120, 250),
    },
}

SKUS: List[str] = list(PRODUCT_CATALOGUE.keys())


class DemandSimulator:
    """
    Generates stochastic daily demand per SKU.

    Parameters
    ----------
    seed : int
        RNG seed for full reproducibility.
    scenario : str
        One of 'normal', 'seasonal', 'volatile', 'trend_up'.
    """

    def __init__(self, seed: int = 42, scenario: str = "normal") -> None:
        self.rng = np.random.RandomState(seed)
        self.scenario = scenario
        # Pre-generate an entire year of demand (366 days) so calls are O(1)
        self._cache: Dict[str, np.ndarray] = {}
        self._precompute(days=400)

    # ── Public API ────────────────────────────────────────────────────────────

    def demand(self, sku: str, day: int) -> float:
        """Return simulated demand for `sku` on episode `day` (0-indexed)."""
        return float(self._cache[sku][day % len(self._cache[sku])])

    def history(self, sku: str, end_day: int, window: int = 30) -> List[float]:
        """Return list of `window` demands ending at (but not including) end_day."""
        arr = self._cache[sku]
        start = max(0, end_day - window)
        return [float(arr[d % len(arr)]) for d in range(start, end_day)]

    def future(self, sku: str, start_day: int, horizon: int = 7) -> List[float]:
        """Return list of `horizon` future demands (ground truth for graders)."""
        arr = self._cache[sku]
        return [float(arr[d % len(arr)]) for d in range(start_day, start_day + horizon)]

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _precompute(self, days: int) -> None:
        for sku, cfg in PRODUCT_CATALOGUE.items():
            demands = np.zeros(days)
            for d in range(days):
                demands[d] = self._compute_one(cfg, d)
            self._cache[sku] = np.maximum(demands, 0.0)

    def _compute_one(self, cfg: Dict, day: int) -> float:
        base   = cfg["base_demand"]
        weekly = cfg["weekly_pattern"][day % 7]
        trend  = 1.0 + cfg["trend_per_day"] * day

        # Scenario modifiers
        yearly = 1.0
        noise_scale = 1.0

        if self.scenario == "seasonal":
            yearly = 1.0 + 0.35 * np.sin(2 * np.pi * day / 90)
        elif self.scenario == "volatile":
            noise_scale = 3.0
        elif self.scenario == "trend_up":
            trend = 1.0 + cfg["trend_per_day"] * day * 3

        noise = self.rng.normal(0.0, cfg["noise_std"] * noise_scale)

        # Demand spike (e.g., promo event)
        spike = 1.0
        if self.rng.random() < cfg["spike_probability"]:
            spike = cfg["spike_multiplier"]

        return base * weekly * trend * yearly * spike + noise
