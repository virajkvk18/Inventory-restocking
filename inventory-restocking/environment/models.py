"""
Typed Pydantic models for the Inventory Restocking OpenEnv environment.
All API inputs/outputs use these models for strict validation.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ─────────────────────────── Enumerations ────────────────────────────────────

class DemandScenario(str, Enum):
    NORMAL   = "normal"
    SEASONAL = "seasonal"
    VOLATILE = "volatile"
    TREND_UP = "trend_up"


class TaskDifficulty(str, Enum):
    EASY   = "easy"
    MEDIUM = "medium"
    HARD   = "hard"


# ─────────────────────────── Core domain models ──────────────────────────────

class Product(BaseModel):
    sku: str                               # unique product identifier
    name: str
    category: str
    current_stock: float = Field(ge=0)
    reorder_point: float = Field(ge=0)     # trigger level
    max_capacity: float  = Field(gt=0)
    unit_cost: float     = Field(gt=0)     # purchase cost per unit
    selling_price: float = Field(gt=0)
    holding_cost_per_unit_per_day: float = Field(ge=0)
    stockout_penalty_per_unit_per_day: float = Field(ge=0)
    fixed_ordering_cost: float = Field(ge=0)  # cost to place any order
    lead_time_days: int  = Field(ge=1)
    is_low_stock: bool   = False           # current_stock < reorder_point


class PendingDelivery(BaseModel):
    sku: str
    quantity: float
    ordered_on_day: int
    arrival_day: int


class DailyMetrics(BaseModel):
    day: int
    total_demand: float
    total_fulfilled: float
    total_stockout: float
    holding_cost: float
    ordering_cost: float
    stockout_cost: float
    revenue: float
    service_level: float   # fulfilled / demand  (1.0 if demand == 0)
    reward: float


class CumulativeMetrics(BaseModel):
    total_demand: float     = 0.0
    total_fulfilled: float  = 0.0
    total_stockout: float   = 0.0
    total_holding_cost: float   = 0.0
    total_ordering_cost: float  = 0.0
    total_stockout_cost: float  = 0.0
    total_revenue: float    = 0.0
    total_orders_placed: int    = 0
    avg_service_level: float    = 0.0
    cumulative_reward: float    = 0.0


# ─────────────────────────── Observation / Action ────────────────────────────

class InventoryObservation(BaseModel):
    session_id: str
    day: int
    episode_length: int
    products: List[Product]
    demand_history: Dict[str, List[float]]   # sku → last-N-days demand
    pending_deliveries: List[PendingDelivery]
    cumulative_metrics: CumulativeMetrics
    daily_history: List[DailyMetrics]        # full per-day log


class RestockOrder(BaseModel):
    sku: str
    quantity: float = Field(ge=0, description="Units to order; 0 = no order")


class RestockAction(BaseModel):
    """Action submitted by the agent at each step."""
    orders: List[RestockOrder] = Field(
        default_factory=list,
        description="List of restock orders. Omit a SKU to order nothing.",
    )
    reasoning: Optional[str] = Field(
        None,
        description="Optional natural-language justification (used by LLM grader)",
    )


class StepResult(BaseModel):
    observation: InventoryObservation
    reward: float
    done: bool
    truncated: bool
    info: Dict[str, Any]


# ─────────────────────────── API request / response ──────────────────────────

class ResetRequest(BaseModel):
    episode_length: int = Field(default=90, ge=7, le=365)
    seed: Optional[int] = None
    demand_scenario: DemandScenario = DemandScenario.NORMAL
    task_id: Optional[str] = Field(
        None,
        description="Pin evaluation to a specific task (easy/medium/hard)",
    )


class TaskConfig(BaseModel):
    task_id: str
    name: str
    difficulty: TaskDifficulty
    description: str
    evaluation_criteria: List[str]
    scoring_rubric: Dict[str, Any]
    max_score: float = 1.0


class GradeRequest(BaseModel):
    session_id: str
    task_id: str
    agent_response: Dict[str, Any]
    use_llm_scoring: bool = False


class GradeResult(BaseModel):
    task_id: str
    session_id: str
    score: float = Field(ge=0.0, le=1.0)
    programmatic_score: float
    llm_score: Optional[float] = None
    details: Dict[str, Any]
    feedback: str


# ─────────────────────────── Internal session state ──────────────────────────

class SessionState(BaseModel):
    """Full mutable state stored server-side per session."""

    session_id: str
    config: ResetRequest
    current_day: int = 0
    products: List[Product] = Field(default_factory=list)
    demand_history: Dict[str, List[float]] = Field(default_factory=dict)
    pending_deliveries: List[PendingDelivery] = Field(default_factory=list)
    daily_metrics: List[DailyMetrics] = Field(default_factory=list)
    cumulative_metrics: CumulativeMetrics = Field(
        default_factory=CumulativeMetrics
    )
    done: bool = False
    seed: int = 42
    # saved snapshots used by task graders
    task_snapshot: Optional[Dict[str, Any]] = None

    class Config:
        arbitrary_types_allowed = True
