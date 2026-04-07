"""
Inventory Restocking OpenEnv — FastAPI Application

Endpoints
---------
GET  /                  Info / health
GET  /health            Liveness probe
GET  /tasks             List all tasks
GET  /state/{sid}       Get current observation
POST /reset             Start new episode
POST /step/{sid}        Advance episode by one day
POST /grade             Grade agent on a task
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from environment import (
    GradeRequest,
    GradeResult,
    InventoryEnvironment,
    InventoryObservation,
    ResetRequest,
    RestockAction,
    StepResult,
    TaskConfig,
    grade,
    list_tasks,
)
from environment.inventory_env import _SESSIONS

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Inventory Restocking OpenEnv",
    version="1.0.0",
    description=(
        "OpenEnv-compliant inventory management simulation. "
        "AI agents decide when and how much stock to reorder "
        "to maximise service level while controlling costs."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # This MUST be "*" to allow the validator to connect
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
ENV = InventoryEnvironment()

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "active_sessions": len(_SESSIONS),
        "timestamp": time.time(),
    }


@app.get("/tasks", response_model=List[Dict[str, Any]])
async def get_tasks():
    """Return all available tasks with descriptions and scoring rubrics."""
    return list_tasks()


@app.get("/tasks/{task_id}", response_model=Dict[str, Any])
async def get_task_detail(task_id: str):
    """Return detail for a specific task."""
    from environment.tasks import get_task
    try:
        return get_task(task_id).model_dump()
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/reset", response_model=InventoryObservation)
async def reset_env(config: ResetRequest):
    """
    Create a new episode.

    Returns the initial observation. The `session_id` in the response
    must be used in all subsequent /step and /grade calls.
    """
    try:
        obs = ENV.reset(config)
        return obs
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step/{session_id}", response_model=StepResult)
async def step_env(session_id: str, action: RestockAction):
    """
    Advance the episode by one day.

    Submit your reorder decisions as a list of `{sku, quantity}` pairs.
    Omit a SKU to place no order for that product.

    Returns the new observation, reward, and done flag.
    """
    try:
        result = ENV.step(session_id, action)
        return result
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state/{session_id}", response_model=InventoryObservation)
async def get_state(session_id: str):
    """
    Return the current observation without advancing the episode.
    Useful for inspecting state between steps.
    """
    try:
        return ENV.state(session_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/grade", response_model=GradeResult)
async def grade_agent(req: GradeRequest):
    """
    Grade the agent's performance on a specific task.

    For **identify_low_stock** and **predict_demand**, pass `agent_response`
    with the agent's answer dict.

    For **optimize_reorder**, the full episode history is stored server-side;
    pass an empty `agent_response: {}` (or include `reasoning`).
    """
    try:
        result = grade(req)
        return result
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Clean up a session to free memory."""
    if session_id in _SESSIONS:
        del _SESSIONS[session_id]
        from environment.inventory_env import _SIMULATORS
        _SIMULATORS.pop(session_id, None)
        return {"deleted": session_id}
    raise HTTPException(status_code=404, detail="Session not found")


@app.get("/sessions")
async def list_sessions():
    """List all active sessions (for debugging)."""
    return {
        "count": len(_SESSIONS),
        "sessions": [
            {
                "session_id": sid,
                "day": s.current_day,
                "done": s.done,
                "scenario": s.config.demand_scenario,
            }
            for sid, s in list(_SESSIONS.items())[:20]
        ],
    }


# ── Dev entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)