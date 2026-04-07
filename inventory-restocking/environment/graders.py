"""
Graders for the Inventory Restocking OpenEnv environment.

Each grader:
  • Takes the agent's response dict + session state.
  • Returns a GradeResult with a score in [0.0, 1.0].
  • Provides detailed feedback and per-criterion breakdowns.
  • Optionally calls the Anthropic API for LLM scoring (strategy quality).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional

#from .demand_simulator import PRODUCT_CATALOGUE, SKUS, _SIMULATORS  # noqa: F401
from .demand_simulator import PRODUCT_CATALOGUE, SKUS
from .inventory_env import _SIMULATORS, _SESSIONS, get_session
from .models import GradeRequest, GradeResult, SessionState

# ─────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────────────────────────────────────

def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _mape(actual: List[float], predicted: List[float]) -> float:
    """Mean Absolute Percentage Error, handling zero actuals."""
    errors = []
    for a, p in zip(actual, predicted):
        if a > 0:
            errors.append(abs(a - p) / a)
        elif p > 0:
            errors.append(1.0)  # predicted non-zero when actual is zero
    return sum(errors) / len(errors) if errors else 0.0


def _f1(tp: int, fp: int, fn: int) -> float:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ─────────────────────────────────────────────────────────────────────────────
# Easy grader — identify_low_stock
# ─────────────────────────────────────────────────────────────────────────────

def grade_identify_low_stock(
    req: GradeRequest,
    state: SessionState,
) -> GradeResult:
    """
    Agent must return:  {"low_stock_skus": ["PROD-001", ...]}

    Score = weighted F1 (false negatives penalised more heavily).
    """
    resp = req.agent_response

    # ── Parse agent answer ────────────────────────────────────────────────────
    agent_skus: List[str] = []
    parse_error = ""
    try:
        raw = resp.get("low_stock_skus", [])
        if not isinstance(raw, list):
            parse_error = "'low_stock_skus' must be a list"
        else:
            agent_skus = [str(s).upper() for s in raw]
    except Exception as e:
        parse_error = str(e)

    # ── Ground truth ──────────────────────────────────────────────────────────
    truth_skus = {
        p.sku for p in state.products if p.current_stock < p.reorder_point
    }
    agent_set  = set(agent_skus) & set(SKUS)  # only valid SKUs count

    tp = len(truth_skus & agent_set)
    fp = len(agent_set - truth_skus)
    fn = len(truth_skus - agent_set)

    # Weighted F1: FN twice as costly as FP
    f1_score = _f1(tp, fp * 1, fn * 2) if not parse_error else 0.0
    prog_score = _clamp(f1_score)

    details = {
        "ground_truth_low_stock": sorted(truth_skus),
        "agent_identified": sorted(agent_set),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "parse_error": parse_error or None,
    }

    # Feedback
    if prog_score == 1.0:
        feedback = "Perfect identification of all low-stock products."
    elif parse_error:
        feedback = f"Parse error: {parse_error}. Ensure response has 'low_stock_skus' key."
    else:
        missed  = sorted(truth_skus - agent_set)
        wrongly = sorted(agent_set - truth_skus)
        parts   = []
        if missed:
            parts.append(f"Missed low-stock SKUs: {missed}.")
        if wrongly:
            parts.append(f"Incorrectly flagged SKUs: {wrongly}.")
        feedback = " ".join(parts) if parts else "Partial success."

    return GradeResult(
        task_id=req.task_id,
        session_id=req.session_id,
        score=round(prog_score, 4),
        programmatic_score=round(prog_score, 4),
        llm_score=None,
        details=details,
        feedback=feedback,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Medium grader — predict_demand
# ─────────────────────────────────────────────────────────────────────────────

def grade_predict_demand(
    req: GradeRequest,
    state: SessionState,
) -> GradeResult:
    """
    Agent must return:
        {
          "predictions": {
            "PROD-001": [d1, d2, d3, d4, d5, d6, d7],
            ...
          }
        }

    Score = max(0, 1 - mean_MAPE / 0.50).
    """
    resp = req.agent_response
    sim  = _SIMULATORS.get(req.session_id)

    if sim is None:
        return GradeResult(
            task_id=req.task_id, session_id=req.session_id,
            score=0.0, programmatic_score=0.0,
            details={"error": "Simulator not found for session"},
            feedback="Internal error: simulator not available.",
        )

    # Ground truth: next 7 days from current day
    horizon = 7
    ground_truth: Dict[str, List[float]] = {
        sku: sim.future(sku, state.current_day, horizon)
        for sku in SKUS
    }

    # Parse agent predictions
    parse_error = ""
    predictions: Dict[str, List[float]] = {}
    try:
        raw_preds = resp.get("predictions", {})
        for sku in SKUS:
            if sku not in raw_preds:
                parse_error = f"Missing predictions for {sku}"
                break
            vals = raw_preds[sku]
            if not isinstance(vals, list) or len(vals) != horizon:
                parse_error = f"{sku}: expected list of {horizon} floats"
                break
            predictions[sku] = [max(0.0, _safe_float(v)) for v in vals]
    except Exception as e:
        parse_error = str(e)

    if parse_error:
        return GradeResult(
            task_id=req.task_id, session_id=req.session_id,
            score=0.0, programmatic_score=0.0,
            details={"parse_error": parse_error, "ground_truth": ground_truth},
            feedback=f"Parse error: {parse_error}",
        )

    # Compute per-SKU MAPE and aggregate
    sku_mapes: Dict[str, float] = {}
    for sku in SKUS:
        sku_mapes[sku] = round(_mape(ground_truth[sku], predictions[sku]), 4)

    mean_mape = sum(sku_mapes.values()) / len(sku_mapes)
    prog_score = _clamp(1.0 - mean_mape / 0.50)

    details = {
        "mean_mape": round(mean_mape, 4),
        "per_sku_mape": sku_mapes,
        "ground_truth": {k: [round(v, 1) for v in vs] for k, vs in ground_truth.items()},
        "agent_predictions": {k: [round(v, 1) for v in vs] for k, vs in predictions.items()},
    }

    if prog_score >= 0.90:
        feedback = f"Excellent demand forecasting! Mean MAPE = {mean_mape:.1%}"
    elif prog_score >= 0.70:
        worst = max(sku_mapes, key=sku_mapes.get)
        feedback = f"Good predictions overall. Worst SKU: {worst} (MAPE={sku_mapes[worst]:.1%})"
    elif prog_score >= 0.40:
        feedback = f"Moderate accuracy. Mean MAPE = {mean_mape:.1%}. Consider trend and seasonality."
    else:
        feedback = f"Poor predictions (MAPE={mean_mape:.1%}). Try using the 30-day history more carefully."

    return GradeResult(
        task_id=req.task_id, session_id=req.session_id,
        score=round(prog_score, 4), programmatic_score=round(prog_score, 4),
        details=details, feedback=feedback,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Hard grader — optimize_reorder
# ─────────────────────────────────────────────────────────────────────────────

def grade_optimize_reorder(
    req: GradeRequest,
    state: SessionState,
    use_llm: bool = False,
) -> GradeResult:
    """
    Grade the entire episode based on cumulative metrics.

    Composite score:
      0.40 × service_level
      0.35 × cost_efficiency_vs_naive
      0.25 × stock_balance_score
    """
    if not state.done and state.current_day < 3:
        return GradeResult(
            task_id=req.task_id, session_id=req.session_id,
            score=0.0, programmatic_score=0.0,
            details={"error": "Episode not yet started"},
            feedback="Run at least a few steps before grading.",
        )

    cm = state.cumulative_metrics

    # ── Service level ─────────────────────────────────────────────────────────
    service_level = cm.avg_service_level

    # ── Cost efficiency vs naive baseline ────────────────────────────────────
    # Naive: order-to-max every day (maximum possible ordering cost)
    naive_ordering_cost = 0.0
    for sku in SKUS:
        cfg = PRODUCT_CATALOGUE[sku]
        naive_ordering_cost += state.current_day * (
            cfg["fixed_ordering_cost"]
            + cfg["max_capacity"] * cfg["unit_cost"]
        )
    agent_total_cost = (
        cm.total_holding_cost + cm.total_ordering_cost + cm.total_stockout_cost
    )
    # Naive also has huge holding cost (always at max)
    naive_holding = sum(
        PRODUCT_CATALOGUE[sku]["max_capacity"]
        * PRODUCT_CATALOGUE[sku]["holding_cost_per_unit_per_day"]
        * state.current_day
        for sku in SKUS
    )
    naive_total = naive_ordering_cost + naive_holding

    if naive_total > 0:
        cost_efficiency = _clamp(1.0 - agent_total_cost / naive_total)
    else:
        cost_efficiency = 0.5  # fallback

    # ── Stock balance ─────────────────────────────────────────────────────────
    # Proportion of days where each product was in healthy range
    balance_scores = []
    for dm in state.daily_metrics:
        # Use service level as a daily proxy for balance
        balance_scores.append(dm.service_level)
    stock_balance = (
        sum(balance_scores) / len(balance_scores) if balance_scores else 0.5
    )

    # Prolonged stockout penalty
    consecutive_stockout_days = _check_prolonged_stockout(state)
    stockout_penalty = min(consecutive_stockout_days / state.current_day, 0.5)
    stock_balance = _clamp(stock_balance - stockout_penalty)

    # ── Composite score ───────────────────────────────────────────────────────
    prog_score = _clamp(
        0.40 * service_level
        + 0.35 * cost_efficiency
        + 0.25 * stock_balance
    )

    # ── Optional LLM scoring ─────────────────────────────────────────────────
    llm_score: Optional[float] = None
    if use_llm:
        llm_score = _llm_score_strategy(state, req.agent_response)

    # Blend if LLM available
    final_score = prog_score
    if llm_score is not None:
        final_score = _clamp(0.75 * prog_score + 0.25 * llm_score)

    details = {
        "days_run": state.current_day,
        "episode_complete": state.done,
        "service_level": round(service_level, 4),
        "cost_efficiency_vs_naive": round(cost_efficiency, 4),
        "stock_balance_score": round(stock_balance, 4),
        "agent_total_cost": round(agent_total_cost, 2),
        "naive_baseline_cost": round(naive_total, 2),
        "total_orders_placed": cm.total_orders_placed,
        "total_revenue": round(cm.total_revenue, 2),
        "prolonged_stockout_days": consecutive_stockout_days,
        "cumulative_metrics": cm.model_dump(),
        "llm_score": llm_score,
        "programmatic_score": round(prog_score, 4),
    }

    # Feedback
    parts = []
    if service_level >= 0.92:
        parts.append(f"Excellent service level ({service_level:.1%}).")
    elif service_level >= 0.80:
        parts.append(f"Acceptable service level ({service_level:.1%}), but aim for >92%.")
    else:
        parts.append(f"Poor service level ({service_level:.1%}). Many customers went unserved.")

    if cost_efficiency >= 0.70:
        parts.append("Good cost discipline.")
    else:
        parts.append(f"High costs vs naive baseline (efficiency={cost_efficiency:.1%}).")

    if consecutive_stockout_days > 5:
        parts.append(f"Warning: {consecutive_stockout_days} prolonged stockout days detected.")

    return GradeResult(
        task_id=req.task_id, session_id=req.session_id,
        score=round(final_score, 4),
        programmatic_score=round(prog_score, 4),
        llm_score=llm_score,
        details=details,
        feedback=" ".join(parts),
    )


def _check_prolonged_stockout(state: SessionState) -> int:
    """Count days where service_level < 0.5 (significant stockout events)."""
    return sum(1 for dm in state.daily_metrics if dm.service_level < 0.5)


def _llm_score_strategy(
    state: SessionState,
    agent_response: Dict[str, Any],
) -> Optional[float]:
    """
    Ask Claude to score the agent's reorder strategy on a 0–1 scale.
    Requires ANTHROPIC_API_KEY env variable.
    """
    try:
        import anthropic  # type: ignore

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return None

        client = anthropic.Anthropic(api_key=api_key)
        cm = state.cumulative_metrics
        summary = {
            "days": state.current_day,
            "avg_service_level": round(cm.avg_service_level, 3),
            "total_holding_cost": round(cm.total_holding_cost, 2),
            "total_ordering_cost": round(cm.total_ordering_cost, 2),
            "total_stockout_cost": round(cm.total_stockout_cost, 2),
            "total_orders_placed": cm.total_orders_placed,
        }

        prompt = f"""
You are evaluating an AI inventory management agent.

Episode summary:
{json.dumps(summary, indent=2)}

Agent's last reasoning (if any):
{agent_response.get('reasoning', 'Not provided')}

Rate the agent's STRATEGY QUALITY from 0.0 to 1.0 based on:
- Proactiveness in avoiding stockouts
- Efficiency of ordering decisions (not over- or under-ordering)
- Adaptability to demand fluctuations

Reply with ONLY a JSON object: {{"score": <float 0.0-1.0>, "rationale": "<one sentence>"}}
"""
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        parsed = json.loads(raw)
        return _clamp(float(parsed["score"]))
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────────────────────────────────────

def grade(req: GradeRequest) -> GradeResult:
    """Route grading request to the appropriate grader."""
    state = get_session(req.session_id)

    if req.task_id == "identify_low_stock":
        return grade_identify_low_stock(req, state)
    elif req.task_id == "predict_demand":
        return grade_predict_demand(req, state)
    elif req.task_id == "optimize_reorder":
        return grade_optimize_reorder(req, state, use_llm=req.use_llm_scoring)
    else:
        raise ValueError(
            f"Unknown task_id '{req.task_id}'. "
            "Valid: identify_low_stock, predict_demand, optimize_reorder"
        )
