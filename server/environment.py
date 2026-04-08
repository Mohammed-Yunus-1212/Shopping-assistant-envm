from __future__ import annotations

from uuid import uuid4

from .graders import grade_action
from .models import EnvironmentState, ShoppingAction, ShoppingObservation, ShoppingTask, StepResponse
from .tasks import get_task


class ShoppingAssistantEnvironment:
    def __init__(self) -> None:
        self._difficulty = "easy"
        self._task: ShoppingTask = get_task(self._difficulty)
        self._episode_id = str(uuid4())
        self._step_count = 0
        self._done = False
        self._last_reward = 0.0
        self._best_reward = 0.0
        self._last_action: ShoppingAction | None = None

    def reset(self, difficulty: str = "easy", task_index: int = 0) -> ShoppingObservation:
        self._difficulty = difficulty.lower()
        self._task = get_task(self._difficulty, task_index)
        self._episode_id = str(uuid4())
        self._step_count = 0
        self._done = False
        self._last_reward = 0.0
        self._best_reward = 0.0
        self._last_action = None
        return self._observation(feedback="Submit a shopping recommendation.")

    def step(self, action: ShoppingAction) -> StepResponse:
        if self._done:
            return StepResponse(
                observation=self._observation(feedback="Episode is complete. Call /reset to start a new task."),
                reward=grade_action(action, self._task, self._difficulty),
                done=True,
                info={"episode_id": self._episode_id},
            )

        reward = grade_action(action, self._task, self._difficulty)
        loop_penalty = 0.02 * self._step_count
        repeated_action_penalty = 0.05 if self._last_action == action else 0.0
        adjusted_value = max(0.0, round(reward.value - loop_penalty - repeated_action_penalty, 4))
        reward.value = adjusted_value
        if repeated_action_penalty:
            reward.feedback = f"{reward.feedback} Repeated actions are penalized."

        self._step_count += 1
        self._last_reward = reward.value
        self._best_reward = max(self._best_reward, reward.value)
        self._last_action = action
        self._done = reward.value >= 0.999 or self._step_count >= 5

        return StepResponse(
            observation=self._observation(feedback=reward.feedback),
            reward=reward,
            done=self._done,
            info={
                "episode_id": self._episode_id,
                "max_steps": 5,
                "best_reward": self._best_reward,
            },
        )

    def state(self) -> EnvironmentState:
        return EnvironmentState(
            episode_id=self._episode_id,
            difficulty=self._difficulty,
            query_id=self._task.query_id,
            step_count=self._step_count,
            done=self._done,
            last_reward=self._last_reward,
            best_reward=self._best_reward,
            last_action=self._last_action,
        )

    def _observation(self, feedback: str) -> ShoppingObservation:
        return ShoppingObservation(
            query_id=self._task.query_id,
            task_name=self._task.task_name,
            difficulty=self._difficulty,
            user_query=self._task.user_query,
            budget=self._task.budget,
            preferences=self._task.preferences,
            available_platforms=self._task.available_platforms,
            seasonal_trends=self._task.seasonal_trends,
            products_seen=self._task.products,
            platform_offers=self._task.platform_offers,
            historical_sales=self._task.historical_sales,
            step_count=self._step_count,
            done=self._done,
            reward=self._last_reward,
            feedback=feedback,
        )
