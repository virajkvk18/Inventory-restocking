"""
InventoryEnvironment — core OpenEnv-compliant simulation engine.
"""

from __future__ import annotations

import math
import random
import uuid
from typing import Any, Dict, List, Optional

from .demand_simulator import PRODUCT_CATALOGUE, SKUS, DemandSimulator
from .models import (
    CumulativeMetrics,
    DailyMetrics,
    InventoryObservation,
    PendingDelivery,
    Product,
    ResetRequest,
    RestockAction,
    SessionState,
    StepResult,
)

# Global storage (Moved to top to prevent NameErrors)
_SESSIONS: Dict[str, SessionState] = {}
_SIMULATORS: Dict[str, DemandSimulator] = {}

# Maximum number of concurrent sessions kept in memory
_MAX_SESSIONS = 1000
# Demand history window exposed to the agent
HISTORY_WINDOW = 30

# ─────────────────────────── Public helpers ───────────────────────────────────

def get_session(session_id: str) -> SessionState:
    if session_id not in _SESSIONS:
        raise KeyError(f"Session '{session_id}' not found. Call /reset first.")
    return _SESSIONS[session_id]

def all_sessions() -> Dict[str, SessionState]:
    return _SESSIONS

# ─────────────────────────── Core environment ────────────────────────────────

class InventoryEnvironment:
    """Stateless helper — all state lives in SessionState stored in _SESSIONS."""

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self, config: ResetRequest) -> InventoryObservation:
        """Create a new episode and return the initial observation."""
        if len(_SESSIONS) >= _MAX_SESSIONS:
            # Evict the oldest session from BOTH stores
            oldest = next(iter(_SESSIONS))
            _SESSIONS.pop(oldest, None)
            _SIMULATORS.pop(oldest, None)

        seed = config.seed if config.seed is not None else random.randint(0, 2**31)
        sim = DemandSimulator(seed=seed, scenario=config.demand_scenario)
        rng = random.Random(seed)

        products = []
        demand_history: Dict[str, list] = {}

        for sku in SKUS:
            cfg = PRODUCT_CATALOGUE[sku]
            lo, hi = cfg["initial_stock_range"]
            init_stock = rng.uniform(lo, hi)

            p = Product(
                sku=sku,
                name=cfg["name"],
                category=cfg["category"],
                current_stock=round(init_stock, 1),
                reorder_point=cfg["reorder_point"],
                max_capacity=cfg["max_capacity"],
                unit_cost=cfg["unit_cost"],
                selling_price=cfg["selling_price"],
                holding_cost_per_unit_per_day=cfg["holding_cost_per_unit_per_day"],
                stockout_penalty_per_unit_per_day=cfg["stockout_penalty_per_unit_per_day"],
                fixed_ordering_cost=cfg["fixed_ordering_cost"],
                lead_time_days=cfg["lead_time_days"],
                is_low_stock=init_stock < cfg["reorder_point"],
            )
            products.append(p)
            demand_history[sku] = sim.history(sku, end_day=0, window=HISTORY_WINDOW)

        session_id = str(uuid.uuid4())
        state = SessionState(
            session_id=session_id,
            config=config,
            current_day=0,
            products=products,
            demand_history=demand_history,
            pending_deliveries=[],
            daily_metrics=[],
            cumulative_metrics=CumulativeMetrics(),
            done=False,
            seed=seed,
        )
        
        _SIMULATORS[session_id] = sim
        _SESSIONS[session_id] = state

        return self._build_observation(state)

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, session_id: str, action: RestockAction) -> StepResult:
        """Advance the episode by one day and return the result."""
        state = get_session(session_id)
        if state.done:
            raise RuntimeError("Episode is done. Call /reset to start a new one.")

        sim = _SIMULATORS[session_id]
        day = state.current_day

        # 1. Receive deliveries
        remaining_deliveries = []
        for delivery in state.pending_deliveries:
            if delivery.arrival_day <= day:
                for p in state.products:
                    if p.sku == delivery.sku:
                        p.current_stock = round(min(
                            p.current_stock + delivery.quantity,
                            p.max_capacity
                        ), 1)
                        break
            else:
                remaining_deliveries.append(delivery)
        state.pending_deliveries = remaining_deliveries

        # 2. Simulate demand & fulfillment
        total_demand = total_fulfilled = total_stockout = 0.0
        total_holding = total_ordering = total_stockout_cost = total_revenue = 0.0
        fulfilled_per_sku, demand_per_sku = {}, {}

        for p in state.products:
            raw_demand = sim.demand(p.sku, day)
            fulfilled = min(p.current_stock, raw_demand)
            stockout = max(0.0, raw_demand - fulfilled)

            p.current_stock = round(max(0.0, p.current_stock - fulfilled), 1)
            p.is_low_stock = p.current_stock < p.reorder_point

            state.demand_history[p.sku].append(raw_demand)
            if len(state.demand_history[p.sku]) > HISTORY_WINDOW:
                state.demand_history[p.sku].pop(0)

            # Metrics calculation
            holding = p.current_stock * p.holding_cost_per_unit_per_day
            sc = stockout * p.stockout_penalty_per_unit_per_day
            revenue = fulfilled * p.selling_price

            total_demand += raw_demand
            total_fulfilled += fulfilled
            total_stockout += stockout
            total_holding += holding
            total_stockout_cost += sc
            total_revenue += revenue
            fulfilled_per_sku[p.sku], demand_per_sku[p.sku] = fulfilled, raw_demand

        # 3. Place orders
        orders_by_sku = {o.sku: o.quantity for o in action.orders}
        for p in state.products:
            qty = orders_by_sku.get(p.sku, 0.0)
            if qty > 0:
                state.pending_deliveries.append(
                    PendingDelivery(
                        sku=p.sku, quantity=qty, ordered_on_day=day, 
                        arrival_day=day + p.lead_time_days
                    )
                )
                total_ordering += p.fixed_ordering_cost + (qty * p.unit_cost)
                state.cumulative_metrics.total_orders_placed += 1

        # 4. Reward
        service_level = total_fulfilled / total_demand if total_demand > 0 else 1.0
        reward = self._compute_reward(service_level, total_holding, total_ordering, total_stockout_cost, state.products)

        # 5. Record & Advance
        dm = DailyMetrics(
            day=day, total_demand=round(total_demand, 2), total_fulfilled=round(total_fulfilled, 2),
            total_stockout=round(total_stockout, 2), holding_cost=round(total_holding, 2),
            ordering_cost=round(total_ordering, 2), stockout_cost=round(total_stockout_cost, 2),
            revenue=round(total_revenue, 2), service_level=round(service_level, 4), reward=round(reward, 4)
        )
        state.daily_metrics.append(dm)
        
        cm = state.cumulative_metrics
        cm.total_demand += total_demand
        cm.total_fulfilled += total_fulfilled
        cm.total_holding_cost += total_holding
        cm.total_ordering_cost += total_ordering
        cm.total_stockout_cost += total_stockout_cost
        cm.total_revenue += total_revenue
        cm.avg_service_level = cm.total_fulfilled / cm.total_demand if cm.total_demand > 0 else 1.0
        cm.cumulative_reward += reward

        state.current_day += 1
        state.done = state.current_day >= state.config.episode_length

        return StepResult(
            observation=self._build_observation(state),
            reward=round(reward, 6), done=state.done, truncated=False,
            info={
                "day": day, "service_level": round(service_level, 4),
                "demand_per_sku": {k: round(v, 1) for k, v in demand_per_sku.items()},
                "fulfilled_per_sku": {k: round(v, 1) for k, v in fulfilled_per_sku.items()},
            }
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def state(self, session_id: str) -> InventoryObservation:
        return self._build_observation(get_session(session_id))

    def _build_observation(self, state: SessionState) -> InventoryObservation:
        return InventoryObservation(
            session_id=state.session_id, day=state.current_day,
            episode_length=state.config.episode_length,
            products=[p.model_copy() for p in state.products],
            demand_history={k: list(v) for k, v in state.demand_history.items()},
            pending_deliveries=list(state.pending_deliveries),
            cumulative_metrics=state.cumulative_metrics.model_copy(),
            daily_history=list(state.daily_metrics),
        )

    def _compute_reward(self, service_level, holding_cost, ordering_cost, stockout_cost, products) -> float:
        svc = service_level * 0.60
        balance_scores = []
        for p in products:
            ideal_lo, ideal_hi = p.reorder_point, 0.75 * p.max_capacity
            if p.current_stock < ideal_lo:
                bal = p.current_stock / ideal_lo if ideal_lo > 0 else 0.0
            elif p.current_stock > ideal_hi:
                bal = 1.0 - (p.current_stock - ideal_hi) / (p.max_capacity - ideal_hi + 1)
            else:
                bal = 1.0
            balance_scores.append(max(0.0, min(1.0, bal)))
        
        balance = (sum(balance_scores) / len(balance_scores)) * 0.20
        budget = sum(PRODUCT_CATALOGUE[p.sku]["base_demand"] * PRODUCT_CATALOGUE[p.sku]["unit_cost"] * 0.2 for p in products)
        cost_term = -min((holding_cost + ordering_cost + stockout_cost) / (budget + 1), 1.0) * 0.20
        return svc + balance + cost_term