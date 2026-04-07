"""
Task definitions for the Inventory Restocking OpenEnv environment.

Task IDs
--------
identify_low_stock   (easy)   – Classify which products need restocking
predict_demand       (medium) – Forecast next-7-day demand per product
optimize_reorder     (hard)   – Run a full episode with optimal reorder strategy
"""

from __future__ import annotations

from typing import Dict

from .models import TaskConfig, TaskDifficulty

TASKS: Dict[str, TaskConfig] = {
    # ── Easy ─────────────────────────────────────────────────────────────────
    "identify_low_stock": TaskConfig(
        task_id="identify_low_stock",
        name="Identify Low-Stock Items",
        difficulty=TaskDifficulty.EASY,
        description=(
            "Given the current inventory observation, identify which products "
            "have fallen below their reorder point and require immediate restocking. "
            "Return a JSON list of SKUs that need restocking."
        ),
        evaluation_criteria=[
            "Correctly identifies all SKUs with current_stock < reorder_point",
            "Does not flag SKUs that have sufficient stock",
            "Response must contain a 'low_stock_skus' key with a list of SKU strings",
        ],
        scoring_rubric={
            "method": "f1_score",
            "tp_weight": 1.0,
            "fp_penalty": 0.5,
            "fn_penalty": 1.0,
            "description": (
                "F1 score on the binary classification of low-stock products. "
                "False negatives (missed low-stock) are penalised twice as heavily "
                "as false positives (unnecessary alarms)."
            ),
        },
    ),

    # ── Medium ────────────────────────────────────────────────────────────────
    "predict_demand": TaskConfig(
        task_id="predict_demand",
        name="Predict Next-7-Day Demand",
        difficulty=TaskDifficulty.MEDIUM,
        description=(
            "Using the demand history provided in the observation (last 30 days), "
            "predict the daily demand for each product over the next 7 days. "
            "Return a JSON object with key 'predictions' mapping each SKU to a "
            "list of 7 float values (one per future day)."
        ),
        evaluation_criteria=[
            "Predictions provided for all 5 SKUs",
            "Each SKU maps to exactly 7 non-negative float values",
            "Low Mean Absolute Percentage Error (MAPE) vs ground truth",
            "Agent may optionally include a 'reasoning' field explaining its approach",
        ],
        scoring_rubric={
            "method": "mape_based",
            "perfect_mape_threshold": 0.05,
            "acceptable_mape_threshold": 0.30,
            "description": (
                "Score = max(0, 1 - MAPE / 0.50). "
                "MAPE ≤ 5 % → ~1.0,  MAPE = 30 % → 0.40,  MAPE ≥ 50 % → 0.0."
            ),
        },
    ),

    # ── Hard ──────────────────────────────────────────────────────────────────
    "optimize_reorder": TaskConfig(
        task_id="optimize_reorder",
        name="Optimise Reorder Strategy (Full Episode)",
        difficulty=TaskDifficulty.HARD,
        description=(
            "Run a complete 90-day episode by calling /step repeatedly. "
            "At each step, decide optimal reorder quantities for each product. "
            "Your goal is to maximise service level while minimising total costs "
            "(holding + ordering + stockout). "
            "After the episode ends, call /grade with task_id='optimize_reorder'. "
            "The grade request needs: 'session_id' only (the full episode history "
            "is stored server-side)."
        ),
        evaluation_criteria=[
            "Average service level ≥ 0.90 (90 % of demand fulfilled)",
            "Total cost below the naive always-max-order baseline",
            "No prolonged stockout periods (> 3 consecutive days for any product)",
            "Reasonable stock balance (avoid extreme over- or under-stocking)",
        ],
        scoring_rubric={
            "method": "multi_objective",
            "service_weight": 0.40,
            "cost_weight": 0.35,
            "balance_weight": 0.25,
            "naive_baseline": "order_to_max_every_day",
            "description": (
                "Composite score: "
                "  0.40 × service_level  "
                "  0.35 × cost_efficiency_vs_baseline  "
                "  0.25 × stock_balance_score"
            ),
        },
    ),
}


def get_task(task_id: str) -> TaskConfig:
    if task_id not in TASKS:
        raise KeyError(
            f"Unknown task '{task_id}'. Available tasks: {list(TASKS.keys())}"
        )
    return TASKS[task_id]


def list_tasks() -> list:
    return [t.model_dump() for t in TASKS.values()]
