#!/usr/bin/env sh
set -eu

PYTHONDONTWRITEBYTECODE=1 python - <<'PY'
import ast
from pathlib import Path

files = list(Path("server").glob("*.py")) + [Path("inference.py"), Path("client.py"), Path("models.py")]
for path in files:
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
print(f"syntax ok: {len(files)} files")
PY
PYTHONDONTWRITEBYTECODE=1 python - <<'PY'
from server.environment import ShoppingAssistantEnvironment
from server.models import ShoppingAction

env = ShoppingAssistantEnvironment()
obs = env.reset("hard", 0)
result = env.step(
    ShoppingAction(
        recommended_products=["ASUS TUF Gaming F15 RTX 4060", "Lenovo LOQ RTX 4050"],
        platform_suggestions=["Flipkart"],
        predicted_buy_time="Big Billion Days",
        reasoning="Both fit budget 90000, match RTX graphics and 16GB RAM, Flipkart has Axis Bank Credit Card cashback, and Big Billion Days has the best historical discount.",
    )
)
assert result.reward.value > 0.9, result.reward
print("prevalidation ok")
PY
