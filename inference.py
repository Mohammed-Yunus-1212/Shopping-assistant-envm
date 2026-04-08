from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

import requests

from server.models import ShoppingAction, ShoppingObservation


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


def openai_policy(obs: ShoppingObservation) -> ShoppingAction:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return deterministic_policy(obs)

    try:
        from openai import OpenAI
    except ImportError:
        return deterministic_policy(obs)

    client = OpenAI(api_key=api_key)
    prompt = {
        "instruction": "Return only JSON with recommended_products, platform_suggestions, predicted_buy_time, and reasoning.",
        "observation": obs.model_dump(),
    }
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        messages=[
            {"role": "system", "content": "You are a careful shopping assistant in a deterministic RL environment."},
            {"role": "user", "content": json.dumps(prompt)},
        ],
    )
    content = response.choices[0].message.content or "{}"
    try:
        return ShoppingAction.model_validate_json(content)
    except Exception:
        return deterministic_policy(obs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline runner for the shopping assistant environment.")
    parser.add_argument("--base-url", default=os.getenv("SHOPPING_ENV_URL", "http://localhost:7860"))
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="hard")
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--use-openai", action="store_true")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    obs_payload = post_json(
        f"{base_url}/reset",
        params={"difficulty": args.difficulty, "task_index": args.task_index},
    )
    obs = ShoppingObservation.model_validate(obs_payload)

    print(f"[START] difficulty={obs.difficulty} query_id={obs.query_id} budget={obs.budget}")
    final_reward = 0.0
    for step_index in range(args.steps):
        action = openai_policy(obs) if args.use_openai else deterministic_policy(obs)
        result = post_json(f"{base_url}/step", payload=action.model_dump())
        final_reward = result["reward"]["value"]
        print(
            "[STEP] "
            f"step={step_index + 1} reward={final_reward} "
            f"products={action.recommended_products} platforms={action.platform_suggestions} "
            f"buy_time={action.predicted_buy_time}"
        )
        obs = ShoppingObservation.model_validate(result["observation"])
        if result["done"]:
            break

    print(f"[END] final_reward={final_reward} done={obs.done}")


if __name__ == "__main__":
    main()
