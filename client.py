from __future__ import annotations

import requests

from models import EnvironmentState, ShoppingAction, ShoppingObservation, StepResponse


class ShoppingAssistantClient:
    def __init__(self, base_url: str = "http://localhost:7860") -> None:
        self.base_url = base_url.rstrip("/")

    def reset(self, difficulty: str = "easy", task_index: int = 0) -> ShoppingObservation:
        response = requests.post(
            f"{self.base_url}/reset",
            params={"difficulty": difficulty, "task_index": task_index},
            timeout=30,
        )
        response.raise_for_status()
        return ShoppingObservation.model_validate(response.json())

    def step(self, action: ShoppingAction) -> StepResponse:
        response = requests.post(
            f"{self.base_url}/step",
            json=action.model_dump(),
            timeout=30,
        )
        response.raise_for_status()
        return StepResponse.model_validate(response.json())

    def state(self) -> EnvironmentState:
        response = requests.get(f"{self.base_url}/state", timeout=30)
        response.raise_for_status()
        return EnvironmentState.model_validate(response.json())
