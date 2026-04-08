from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
import uvicorn

from .environment import ShoppingAssistantEnvironment
from .models import EnvironmentState, ShoppingAction, ShoppingObservation, StepResponse

app = FastAPI(
    title="Intelligent Shopping Assistant OpenEnv",
    description="A deterministic shopping recommendation environment with product, platform, and deal-timing tasks.",
    version="1.0.0",
)

env = ShoppingAssistantEnvironment()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/reset", response_model=ShoppingObservation)
def reset(
    difficulty: str = Query("easy", description="Task difficulty: easy, medium, or hard."),
    task_index: int = Query(0, ge=0, description="Deterministic task index for the selected difficulty."),
) -> ShoppingObservation:
    try:
        return env.reset(difficulty=difficulty, task_index=task_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/step", response_model=StepResponse)
def step(action: ShoppingAction) -> StepResponse:
    return env.step(action)


@app.get("/state", response_model=EnvironmentState)
def state() -> EnvironmentState:
    return env.state()


def main() -> None:
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
