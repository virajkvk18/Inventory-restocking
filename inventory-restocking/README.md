---
title: Inventory Restocking
emoji: 📦
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---
# 📦 Inventory Restocking Decision System — OpenEnv

[![OpenEnv Spec](https://img.shields.io/badge/OpenEnv-1.0-blue)](openenv.yaml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-green)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688)](https://fastapi.tiangolo.com)

A **real-world AI environment** where agents learn to manage inventory across five products — deciding when to restock, how much to order, and how to balance cost against service level.

> **Domain:** Supply Chain & Operations Management  
> **Difficulty:** Easy → Medium → Hard  
> **API:** OpenEnv standard (`/reset`, `/step`, `/state`, `/grade`)

---

## 🗺️ Environment Description

An agent manages a warehouse stocking five distinct products:

| SKU | Product | Lead Time | Base Demand/Day |
|-----|---------|-----------|-----------------|
| PROD-001 | Office Supplies Bundle | 2 days | ~45 units |
| PROD-002 | Winter Apparel Set | 5 days | ~20 units |
| PROD-003 | Fresh Produce Box | 1 day | ~80 units |
| PROD-004 | Wireless Headphones | 7 days | ~8 units |
| PROD-005 | Premium Coffee Beans | 3 days | ~30 units |

Each product has realistic cost structure: **holding cost**, **stockout penalty**, and **fixed ordering cost**. Demand follows weekly seasonal patterns with configurable noise and trends.

---

## 🎯 Tasks

### ⭐ Easy — `identify_low_stock`
**Goal:** Identify which products have fallen below their reorder point.

```json
POST /grade
{
  "session_id": "...",
  "task_id": "identify_low_stock",
  "agent_response": {
    "low_stock_skus": ["PROD-001", "PROD-003"]
  }
}
```

**Scoring:** Weighted F1 score. False negatives penalised 2× more than false positives.

---

### ⭐⭐ Medium — `predict_demand`
**Goal:** Forecast next-7-day demand per product using 30-day history.

```json
POST /grade
{
  "session_id": "...",
  "task_id": "predict_demand",
  "agent_response": {
    "predictions": {
      "PROD-001": [44.5, 49.0, 48.0, 45.0, 54.0, 24.0, 5.0],
      "PROD-002": [18.0, 18.5, 20.0, 19.5, 24.0, 30.0, 26.0],
      "PROD-003": [79.0, 81.0, 89.0, 80.0, 104.0, 120.0, 56.0],
      "PROD-004": [7.0, 8.0, 8.5, 8.0, 9.0, 10.5, 9.5],
      "PROD-005": [27.0, 30.0, 30.0, 29.0, 33.0, 36.0, 33.0]
    }
  }
}
```

**Scoring:** `max(0, 1 − MAPE/0.50)`. Perfect forecast → 1.0; MAPE ≥ 50% → 0.0.

---

### ⭐⭐⭐ Hard — `optimize_reorder`
**Goal:** Run a full 90-day episode, making daily reorder decisions that minimise cost while keeping customers served.

```json
POST /step/{session_id}
{
  "orders": [
    {"sku": "PROD-001", "quantity": 300},
    {"sku": "PROD-003", "quantity": 200}
  ],
  "reasoning": "PROD-001 at safety stock level; lead time 2 days."
}
```

After episode ends:
```json
POST /grade
{
  "session_id": "...",
  "task_id": "optimize_reorder",
  "agent_response": {}
}
```

**Scoring:** Multi-objective composite:
- **40%** Average service level (demand fulfilled)
- **35%** Cost efficiency vs naive always-max baseline
- **25%** Stock balance (avoiding extremes)

---

## 📐 Observation Space

```json
{
  "session_id": "uuid",
  "day": 15,
  "episode_length": 90,
  "products": [
    {
      "sku": "PROD-001",
      "name": "Office Supplies Bundle",
      "current_stock": 182.5,
      "reorder_point": 180,
      "max_capacity": 900,
      "unit_cost": 12.0,
      "holding_cost_per_unit_per_day": 0.04,
      "stockout_penalty_per_unit_per_day": 1.8,
      "fixed_ordering_cost": 40.0,
      "lead_time_days": 2,
      "is_low_stock": true
    }
  ],
  "demand_history": {
    "PROD-001": [43.1, 51.2, 48.8, ...]
  },
  "pending_deliveries": [
    {"sku": "PROD-001", "quantity": 500, "arrival_day": 17}
  ],
  "cumulative_metrics": {
    "avg_service_level": 0.934,
    "total_holding_cost": 1240.5,
    "total_ordering_cost": 8800.0,
    "total_stockout_cost": 220.0
  }
}
```

## ⚙️ Action Space

```json
{
  "orders": [
    {"sku": "PROD-001", "quantity": 500},
    {"sku": "PROD-003", "quantity": 200}
  ],
  "reasoning": "Optional explanation for LLM grader"
}
```

Omit a SKU to place no order. Quantity 0 is also valid.

---

## 🏆 Reward Function

```
reward ∈ [-1, +1]

service_component = (fulfilled / demand) × 0.60
balance_component = (fraction in healthy zone) × 0.20
cost_component    = -min(daily_cost / budget, 1.0) × 0.20

reward = service_component + balance_component + cost_component
```

**Partial progress** is always rewarded — no binary win/lose.

---

## 🚀 Quick Start

### Local Development

```bash
# Clone and install
git clone <repo_url>
cd inventory-restocking
pip install -r requirements.txt

# Start the server
uvicorn app:app --host 0.0.0.0 --port 7860 --reload

# Run baseline agent (in another terminal)
python -m baseline.baseline_agent --url http://localhost:7860 --seed 42 --wait
```

### Docker

```bash
# Build
docker build -t inventory-restocking .

# Run
docker run -p 7860:7860 inventory-restocking

# Baseline inside container
docker exec <container_id> python -m baseline.baseline_agent --wait
```

### Hugging Face Spaces

1. Create a new HF Space (Docker SDK)
2. Upload all files maintaining directory structure
3. Set `ANTHROPIC_API_KEY` secret (optional, enables LLM grading)
4. Space auto-deploys on push

---

## 📊 Baseline Scores (seed=42, normal scenario)

| Task | Agent | Score |
|------|-------|-------|
| `identify_low_stock` | ThresholdAgent | **~0.95** |
| `predict_demand` | MovingAvgAgent | **~0.68** |
| `optimize_reorder` | EOQAgent | **~0.64** |

Run to reproduce:
```bash
python -m baseline.baseline_agent --seed 42 --scenario normal
```

---

## 🔧 Demand Scenarios

| Scenario | Description |
|----------|-------------|
| `normal` | Steady demand with weekly pattern and Gaussian noise |
| `seasonal` | Strong sine-wave yearly seasonality |
| `volatile` | 3× noise — tests robust policy |
| `trend_up` | Accelerating upward demand trend |

```bash
# Try a harder scenario
python -m baseline.baseline_agent --scenario volatile --seed 42
```

---

## 🧪 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness probe |
| `GET` | `/tasks` | List all 3 tasks |
| `GET` | `/tasks/{task_id}` | Task detail |
| `POST` | `/reset` | New episode |
| `POST` | `/step/{session_id}` | Advance 1 day |
| `GET` | `/state/{session_id}` | Current observation |
| `POST` | `/grade` | Grade agent |
| `DELETE` | `/session/{session_id}` | Clean up session |

Interactive docs: `http://localhost:7860/docs`

---

## 🔬 Grader Details

### Programmatic Graders
All three tasks are graded deterministically — no randomness in scoring.

### LLM Grader (optional)
The hard task (`optimize_reorder`) supports optional LLM scoring of **strategy quality** using Claude. Enable with:
```json
{ "use_llm_scoring": true }
```
Requires `ANTHROPIC_API_KEY` environment variable.

### Anti-Gaming
- Easy: ground truth computed server-side at grade time (not from agent observation)
- Medium: future demand generated from simulator state not visible to agent
- Hard: full episode history used — agent cannot fabricate results

---

## 📁 Project Structure

```
inventory-restocking/
├── openenv.yaml              # OpenEnv specification
├── Dockerfile                # HF Spaces deployment
├── requirements.txt
├── app.py                    # FastAPI application
├── environment/
│   ├── models.py             # Pydantic typed models
│   ├── demand_simulator.py   # Stochastic demand engine
│   ├── inventory_env.py      # Core step/reset/state logic
│   ├── tasks.py              # Task definitions & rubrics
│   └── graders.py            # Scoring logic
└── baseline/
    └── baseline_agent.py     # EOQ + MovingAvg baseline
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
