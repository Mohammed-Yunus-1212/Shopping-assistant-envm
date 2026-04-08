from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .models import ShoppingTask

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DIFFICULTIES = ("easy", "medium", "hard")


def load_tasks() -> Dict[str, List[ShoppingTask]]:
    tasks: Dict[str, List[ShoppingTask]] = {}
    for difficulty in DIFFICULTIES:
        path = DATA_DIR / f"{difficulty}.json"
        with path.open("r", encoding="utf-8") as handle:
            raw_tasks = json.load(handle)
        tasks[difficulty] = [ShoppingTask.model_validate(item) for item in raw_tasks]
    return tasks


TASKS_BY_DIFFICULTY = load_tasks()


def get_task(difficulty: str, index: int = 0) -> ShoppingTask:
    normalized = difficulty.lower()
    if normalized not in TASKS_BY_DIFFICULTY:
        valid = ", ".join(DIFFICULTIES)
        raise ValueError(f"Unknown difficulty '{difficulty}'. Expected one of: {valid}.")

    tasks = TASKS_BY_DIFFICULTY[normalized]
    return tasks[index % len(tasks)]
