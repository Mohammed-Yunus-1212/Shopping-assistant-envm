from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Iterable

import requests
from openai import OpenAI

from server.models import ShoppingAction, ShoppingObservation

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-4.1-mini")
HF_TOKEN = os.getenv("HF_TOKEN")
ENV_NAME = "shopping-assistant-env"

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")


def post_json(url: str, payload: Dict[str, Any] | None = None, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
    response = requests.post(url, json=payload, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def deterministic_policy(obs: ShoppingObservation) -> ShoppingAction:
    affordable_products = [
        product.name
        for product in obs.products_seen
        if product.price <= obs.budget
        and all(
            pref.lower() in product.category.lower()
            or any(pref.lower() in attr.lower() for attr in product.attributes)
            for pref in obs.preferences[:2]
        )
    ]
    if not affordable_products:
        affordable_products = [product.name for product in obs.products_seen if product.price <= obs.budget]

    best_platform = ""
    if obs.platform_offers:
        best_platform = max(
            obs.platform_offers,
            key=lambda platform: (
                obs.platform_offers[platform].base_discount_percent
                + obs.platform_offers[platform].cashback_percent
            ),
        )
    elif obs.available_platforms:
        best_platform = obs.available_platforms[0]

    best_time = ""
    if obs.historical_sales:
        best_time = max(obs.historical_sales, key=lambda sale: sale.average_discount_percent).sale
    elif best_platform and best_platform in obs.seasonal_trends:
        best_time = obs.seasonal_trends[best_platform]

    reasoning = (
        f"Selected products within budget {int(obs.budget)} that match {', '.join(obs.preferences)}. "
        f"Chose {best_platform or 'the listed platform'} based on the strongest simulated discount/cashback signal. "
        f"Buy during {best_time or 'the listed sale window'} because historical or seasonal trend data suggests better savings."
    )
    return ShoppingAction(
        recommended_products=affordable_products[:2],
        platform_suggestions=[best_platform] if best_platform else [],
        predicted_buy_time=best_time,
        reasoning=reasoning,
    )


def generate_action(client: OpenAI, obs: ShoppingObservation) -> ShoppingAction:
    prompt = {
        "instruction": (
            "Return only JSON with recommended_products, platform_suggestions, "
            "predicted_buy_time, and reasoning."
        ),
        "observation": obs.model_dump(),
    }
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0,
            messages=[
                {"role": "system", "content": "You are a careful shopping assistant in a deterministic RL environment."},
                {"role": "user", "content": json.dumps(prompt)},
            ],
        )
        content = response.choices[0].message.content or "{}"
        return ShoppingAction.model_validate_json(content)
    except Exception:
        return deterministic_policy(obs)


def compact_action(action: ShoppingAction) -> str:
    return json.dumps(action.model_dump(), separators=(",", ":"), ensure_ascii=False)


def bool_str(value: bool) -> str:
    return "true" if value else "false"


def iter_episodes(selected_difficulty: str, task_index: int) -> Iterable[tuple[str, int]]:
    if selected_difficulty == "all":
        for difficulty in ("easy", "medium", "hard"):
            yield difficulty, task_index
        return
    yield selected_difficulty, task_index


def run_episode(client: OpenAI, base_url: str, difficulty: str, task_index: int, steps: int) -> None:
    rewards: list[float] = []
    success = False
    step_count = 0
    obs: ShoppingObservation | None = None

    try:
        obs_payload = post_json(
            f"{base_url}/reset",
            params={"difficulty": difficulty, "task_index": task_index},
        )
        obs = ShoppingObservation.model_validate(obs_payload)
        print(f"[START] task={obs.task_name} env={ENV_NAME} model={MODEL_NAME}")

        for step_number in range(1, steps + 1):
            action = generate_action(client, obs)
            action_str = compact_action(action)
            error = "null"
            done = False
            reward_value = 0.0

            try:
                result = post_json(f"{base_url}/step", payload=action.model_dump())
                reward_value = float(result["reward"]["value"])
                done = bool(result["done"])
                obs = ShoppingObservation.model_validate(result["observation"])
            except Exception as exc:
                error = str(exc)
                done = True

            step_count = step_number
            rewards.append(reward_value)
            print(
                f"[STEP] step={step_number} action={action_str} reward={reward_value:.2f} "
                f"done={bool_str(done)} error={error}"
            )
            if done:
                success = error == "null"
                break
    finally:
        rewards_text = ",".join(f"{reward:.2f}" for reward in rewards)
        print(f"[END] success={bool_str(success)} steps={step_count} rewards={rewards_text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline runner for the shopping assistant environment.")
    parser.add_argument("--env-url", default=os.getenv("SHOPPING_ENV_URL", "http://localhost:7860"))
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard", "all"], default="all")
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    base_url = args.env_url.rstrip("/")

    for difficulty, task_index in iter_episodes(args.difficulty, args.task_index):
        run_episode(client, base_url, difficulty, task_index, args.steps)


if __name__ == "__main__":
    main()
