"""
Baseline Inference Script — Inventory Restocking OpenEnv
=========================================================

Implements three rule-based agents corresponding to each task:

  Easy   → ThresholdAgent    identifies low-stock by comparing stock to reorder point
  Medium → MovingAvgAgent    predicts demand using weighted moving average + weekly factor
  Hard   → EOQAgent          uses Economic Order Quantity formula for reorder decisions

Run this script directly to reproduce baseline scores:

    python -m baseline.baseline_agent --url http://localhost:7860 --seed 42

Expected approximate scores (seed=42, normal scenario):
  identify_low_stock  : 0.95+
  predict_demand      : 0.65–0.75
  optimize_reorder    : 0.60–0.72
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from typing import Any, Dict, List, Optional

import httpx


# ─────────────────────────────────────────────────────────────────────────────
# HTTP client helpers
# ─────────────────────────────────────────────────────────────────────────────

class EnvClient:
    def __init__(self, base_url: str = "http://localhost:7860", timeout: float = 30.0):
        self.base = base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout)

    def reset(self, seed: int = 42, scenario: str = "normal",
              episode_length: int = 90, task_id: Optional[str] = None) -> Dict:
        payload: Dict = {
            "seed": seed,
            "demand_scenario": scenario,
            "episode_length": episode_length,
        }
        if task_id:
            payload["task_id"] = task_id
        r = self.client.post(f"{self.base}/reset", json=payload)
        r.raise_for_status()
        return r.json()

    def step(self, session_id: str, orders: List[Dict], reasoning: str = "") -> Dict:
        payload = {"orders": orders, "reasoning": reasoning}
        r = self.client.post(f"{self.base}/step/{session_id}", json=payload)
        r.raise_for_status()
        return r.json()

    def state(self, session_id: str) -> Dict:
        r = self.client.get(f"{self.base}/state/{session_id}")
        r.raise_for_status()
        return r.json()

    def grade(self, session_id: str, task_id: str,
              agent_response: Dict, use_llm: bool = False) -> Dict:
        payload = {
            "session_id": session_id,
            "task_id": task_id,
            "agent_response": agent_response,
            "use_llm_scoring": use_llm,
        }
        r = self.client.post(f"{self.base}/grade", json=payload)
        r.raise_for_status()
        return r.json()


# ─────────────────────────────────────────────────────────────────────────────
# Easy task — Threshold Agent
# ─────────────────────────────────────────────────────────────────────────────

def run_easy_task(client: EnvClient, seed: int = 42) -> Dict:
    """
    ThresholdAgent: compare current_stock to reorder_point for each product.
    Score is typically near 1.0 (this is the baseline lower bound for easy).
    """
    print("\n[EASY] identify_low_stock — ThresholdAgent")
    obs = client.reset(seed=seed, task_id="identify_low_stock")
    session_id = obs["session_id"]

    # The observation already has is_low_stock flag, but we re-derive it
    low_stock_skus = [
        p["sku"]
        for p in obs["products"]
        if p["current_stock"] < p["reorder_point"]
    ]
    print(f"  Products observed: {[(p['sku'], round(p['current_stock'],1), p['reorder_point']) for p in obs['products']]}")
    print(f"  Agent identified as low-stock: {low_stock_skus}")

    result = client.grade(
        session_id=session_id,
        task_id="identify_low_stock",
        agent_response={"low_stock_skus": low_stock_skus},
    )
    print(f"  Score: {result['score']:.4f}  |  {result['feedback']}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Medium task — Moving Average Demand Predictor
# ─────────────────────────────────────────────────────────────────────────────

def _weighted_moving_avg(history: List[float], window: int = 14) -> float:
    """Exponentially-weighted moving average (recent days matter more)."""
    data = history[-window:]
    if not data:
        return 0.0
    n = len(data)
    weights = [math.exp(0.15 * i) for i in range(n)]
    wsum = sum(w * d for w, d in zip(weights, data))
    return wsum / sum(weights)

# Day-of-week multipliers (Mon=0 … Sun=6) — generic prior
_DOW_FACTOR = [1.0, 1.05, 1.05, 1.0, 1.1, 0.85, 0.6]


def run_medium_task(client: EnvClient, seed: int = 42) -> Dict:
    """
    MovingAvgAgent: predict next-7-day demand using weighted EMA + weekly seasonality.
    """
    print("\n[MEDIUM] predict_demand — MovingAvgAgent")
    obs = client.reset(seed=seed, task_id="predict_demand")
    session_id = obs["session_id"]

    # Advance a few steps to accumulate history (start at day 0 so minimal history)
    # We already have 30-day synthetic history from reset
    demand_history = obs["demand_history"]
    current_day = obs["day"]

    predictions: Dict[str, List[float]] = {}
    for sku, hist in demand_history.items():
        base = _weighted_moving_avg(hist, window=21)
        pred_7 = []
        for offset in range(7):
            dow = (current_day + offset) % 7
            pred_7.append(round(max(0.0, base * _DOW_FACTOR[dow]), 1))
        predictions[sku] = pred_7
        print(f"  {sku}: base={base:.1f}, predictions={pred_7}")

    result = client.grade(
        session_id=session_id,
        task_id="predict_demand",
        agent_response={
            "predictions": predictions,
            "reasoning": "Weighted moving average with day-of-week seasonal adjustment.",
        },
    )
    print(f"  Score: {result['score']:.4f}  |  MAPE={result['details'].get('mean_mape', 'N/A')}")
    print(f"  Feedback: {result['feedback']}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Hard task — EOQ (Economic Order Quantity) Agent
# ─────────────────────────────────────────────────────────────────────────────

def _eoq(demand_per_day: float, fixed_order_cost: float,
          holding_per_day: float) -> float:
    """Classic EOQ: sqrt(2*D*S / H)."""
    D = demand_per_day * 365  # annual
    S = fixed_order_cost
    H = holding_per_day * 365
    if H <= 0:
        return demand_per_day * 30  # fallback: 30-day supply
    return math.sqrt(2 * D * S / H)


def _should_reorder(product: Dict, expected_demand_per_day: float) -> bool:
    """Reorder when stock is ≤ safety_stock + demand during lead time."""
    lead = product["lead_time_days"]
    safety = expected_demand_per_day * 1.5  # 1.5× safety factor
    return product["current_stock"] <= (expected_demand_per_day * lead + safety)


class EOQAgent:
    """
    Stateful EOQ-based agent.

    Strategy:
     1. Use weighted moving-average demand estimate.
     2. Trigger reorder when stock ≤ reorder_point + safety buffer.
     3. Order qty = max(EOQ, enough to fill to 60 % of max_capacity).
    """

    def __init__(self):
        self._demand_estimates: Dict[str, float] = {}

    def decide(self, obs: Dict) -> List[Dict]:
        products = obs["products"]
        demand_history = obs["demand_history"]
        orders = []

        for p in products:
            sku = p["sku"]
            hist = demand_history.get(sku, [])
            est = _weighted_moving_avg(hist, 14) if hist else p["reorder_point"] / 7
            self._demand_estimates[sku] = est

            if _should_reorder(p, est):
                eoq = _eoq(
                    demand_per_day=est,
                    fixed_order_cost=p["fixed_ordering_cost"],
                    holding_per_day=p["holding_cost_per_unit_per_day"],
                )
                # Don't exceed capacity; don't order if pending orders cover us
                pending = sum(
                    d["quantity"]
                    for d in obs.get("pending_deliveries", [])
                    if d["sku"] == sku
                )
                space = p["max_capacity"] - p["current_stock"] - pending
                qty = min(max(eoq, est * 7), space)
                if qty > 1:
                    orders.append({"sku": sku, "quantity": round(qty, 0)})

        return orders


def run_hard_task(client: EnvClient, seed: int = 42,
                  episode_length: int = 90) -> Dict:
    """Run a full episode with the EOQ agent and grade at the end."""
    print(f"\n[HARD] optimize_reorder — EOQAgent (seed={seed}, {episode_length} days)")
    obs = client.reset(seed=seed, episode_length=episode_length,
                       task_id="optimize_reorder")
    session_id = obs["session_id"]
    agent = EOQAgent()

    step_count = 0
    cumulative_reward = 0.0

    while not obs.get("done", False):
        orders = agent.decide(obs)
        result = client.step(session_id, orders,
                             reasoning="EOQ formula with moving-average demand estimate")
        obs = result["observation"]
        cumulative_reward += result["reward"]
        step_count += 1

        if step_count % 10 == 0:
            cm = obs["cumulative_metrics"]
            print(
                f"  Day {step_count:>3}: svc={cm['avg_service_level']:.2%} "
                f"cost=${cm['total_holding_cost']+cm['total_ordering_cost']+cm['total_stockout_cost']:,.0f}"
                f" reward_cum={cumulative_reward:.2f}"
            )

    print(f"  Episode complete after {step_count} steps.")
    result = client.grade(
        session_id=session_id,
        task_id="optimize_reorder",
        agent_response={"reasoning": "EOQ formula with moving-average demand estimation."},
    )
    print(f"  Score: {result['score']:.4f}")
    print(f"  Feedback: {result['feedback']}")
    d = result["details"]
    print(f"  Service level : {d.get('service_level', 0):.2%}")
    print(f"  Cost efficiency: {d.get('cost_efficiency_vs_naive', 0):.2%}")
    print(f"  Stock balance  : {d.get('stock_balance_score', 0):.2%}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def wait_for_server(base_url: str, retries: int = 30, delay: float = 2.0) -> bool:
    for i in range(retries):
        try:
            r = httpx.get(f"{base_url}/health", timeout=5)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        print(f"  Waiting for server... ({i+1}/{retries})")
        time.sleep(delay)
    return False


def main():
    parser = argparse.ArgumentParser(description="Inventory Restocking OpenEnv Baseline")
    parser.add_argument("--url", default="http://localhost:7860", help="API base URL")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--scenario", default="normal",
                        choices=["normal", "seasonal", "volatile", "trend_up"])
    parser.add_argument("--episode-length", type=int, default=90)
    parser.add_argument("--task", default="all",
                        choices=["all", "easy", "medium", "hard"])
    parser.add_argument("--wait", action="store_true",
                        help="Wait for server to be ready")
    args = parser.parse_args()

    print(f"Inventory Restocking OpenEnv — Baseline Agent")
    print(f"  Server  : {args.url}")
    print(f"  Seed    : {args.seed}")
    print(f"  Scenario: {args.scenario}")

    if args.wait:
        if not wait_for_server(args.url):
            print("ERROR: server did not start in time", file=sys.stderr)
            sys.exit(1)

    client = EnvClient(args.url)

    scores: Dict[str, float] = {}

    if args.task in ("all", "easy"):
        r = run_easy_task(client, seed=args.seed)
        scores["identify_low_stock"] = r["score"]

    if args.task in ("all", "medium"):
        r = run_medium_task(client, seed=args.seed)
        scores["predict_demand"] = r["score"]

    if args.task in ("all", "hard"):
        r = run_hard_task(client, seed=args.seed, episode_length=args.episode_length)
        scores["optimize_reorder"] = r["score"]

    print("\n" + "=" * 50)
    print("BASELINE SCORES SUMMARY")
    print("=" * 50)
    for task, score in scores.items():
        bar = "█" * int(score * 20)
        print(f"  {task:<22} {score:.4f}  |{bar}")
    if scores:
        avg = sum(scores.values()) / len(scores)
        print(f"  {'AVERAGE':<22} {avg:.4f}")
    print("=" * 50)

    # Machine-readable output for CI
    print("\nJSON_SCORES:", json.dumps(scores))


if __name__ == "__main__":
    main()
