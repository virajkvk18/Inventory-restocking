import asyncio
import os
import json
import textwrap
from typing import List, Optional
from openai import OpenAI
import httpx

# --- MANDATORY OPENENV CONFIG ---
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
ENV_URL = os.getenv("ENV_URL") or "http://localhost:8000" 

TASK_NAME = "optimize_reorder"
BENCHMARK = "inventory-restocking-v1"
MAX_STEPS = 10 
SUCCESS_SCORE_THRESHOLD = 0.5

SYSTEM_PROMPT = """
You are an AI Inventory Manager. You manage 5 products (PROD-001 to PROD-005).
Goal: Maintain stock above reorder points but below max capacity.
Reply ONLY with a JSON object. Example: {"orders": [{"sku": "PROD-001", "quantity": 50}], "reasoning": "stock low"}
"""

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={float(reward):.2f} done={str(done).lower()} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{float(r):.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={float(score):.3f} rewards={rewards_str}", flush=True)

async def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    rewards, steps_taken, score, success = [], 0, 0.0, False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        async with httpx.AsyncClient() as http_client:
            # 1. RESET the environment
            reset_resp = await http_client.post(f"{ENV_URL}/reset", json={"demand_scenario": "normal"})
            data = reset_resp.json()
            session_id = data["session_id"]
            obs = data["products"]

            for step in range(1, MAX_STEPS + 1):
                # 2. ASK THE LLM for an action
                prompt = f"Step: {step}. Current Stock: {obs}. Decide reorder quantities."
                completion = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                    response_format={ "type": "json_object" }
                )
                action_text = completion.choices[0].message.content
                
                # 3. STEP the environment
                step_resp = await http_client.post(f"{ENV_URL}/step/{session_id}", json=json.loads(action_text))
                step_data = step_resp.json()
                
                reward = step_data["reward"]
                done = step_data["done"]
                obs = step_data["observation"]["products"]
                
                rewards.append(reward)
                steps_taken = step
                log_step(step=step, action=action_text.replace("\n", ""), reward=reward, done=done, error=None)
                
                if done: break

        score = sum(rewards) / len(rewards) if rewards else 0.0
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Error during inference: {e}")
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    asyncio.run(main())