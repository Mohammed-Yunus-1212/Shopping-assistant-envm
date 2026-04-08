from __future__ import annotations

import re
from typing import Iterable, Set

from .models import ShoppingAction, ShoppingReward, ShoppingTask


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def normalized_set(values: Iterable[str]) -> Set[str]:
    return {normalize(value) for value in values if value}


def overlap_score(predicted: Iterable[str], expected: Iterable[str]) -> float:
    predicted_values = normalized_set(predicted)
    expected_values = normalized_set(expected)
    if not expected_values:
        return 1.0
    return len(predicted_values & expected_values) / len(expected_values)


def reasoning_score(action: ShoppingAction, task: ShoppingTask) -> float:
    text = normalize(action.reasoning)
    if not text:
        return 0.0

    signals = [
        str(int(task.budget)),
        normalize(task.best_platform),
        normalize(task.best_time),
        normalize(task.cashback_card),
    ]
    preference_hits = sum(1 for preference in task.preferences if normalize(preference) in text)
    signal_hits = sum(1 for signal in signals if signal and signal in text)
    return min(1.0, (preference_hits + signal_hits) / 4)


def timing_score(action: ShoppingAction, task: ShoppingTask) -> float:
    predicted = normalize(action.predicted_buy_time)
    expected = normalize(task.best_time)
    if not predicted:
        return 0.0
    if predicted == expected or expected in predicted:
        return 1.0

    for sale in task.historical_sales:
        sale_name = normalize(sale.sale)
        if sale_name in predicted or predicted in sale_name:
            return min(0.75, sale.average_discount_percent / 25)
    return 0.0


def grade_action(action: ShoppingAction, task: ShoppingTask, difficulty: str) -> ShoppingReward:
    product_score = overlap_score(action.recommended_products, task.correct_products)
    platform_score = overlap_score(action.platform_suggestions, [task.best_platform])
    buy_time_score = timing_score(action, task)
    explanation_score = reasoning_score(action, task)

    if difficulty == "easy":
        weights = {
            "product_match": 0.75,
            "platform": 0.10,
            "timing": 0.05,
            "reasoning": 0.10,
        }
    elif difficulty == "medium":
        weights = {
            "product_match": 0.45,
            "platform": 0.35,
            "timing": 0.05,
            "reasoning": 0.15,
        }
    else:
        weights = {
            "product_match": 0.35,
            "platform": 0.20,
            "timing": 0.30,
            "reasoning": 0.15,
        }

    components = {
        "product_match": round(product_score, 4),
        "platform": round(platform_score, 4),
        "timing": round(buy_time_score, 4),
        "reasoning": round(explanation_score, 4),
    }
    value = sum(components[name] * weight for name, weight in weights.items())
    feedback = build_feedback(components)

    return ShoppingReward(
        value=round(min(1.0, value), 4),
        components=components,
        feedback=feedback,
    )


def build_feedback(components: dict[str, float]) -> str:
    weak_components = [name for name, score in components.items() if score < 1.0]
    if not weak_components:
        return "Excellent recommendation. Product fit, platform, timing, and reasoning all match the target."
    return "Improve: " + ", ".join(weak_components) + "."
