---
title: Shopping Assistant Env
emoji: "🛒"
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
app_port: 7860
---

# Intelligent Shopping Assistant OpenEnv

Intelligent Shopping Assistant OpenEnv is a deterministic shopping-focused RL environment where an agent learns to act like a smart e-commerce assistant. Given a user query, budget, and preferences, the agent must recommend suitable products, choose the best platform using simulated discounts and cashback offers, and predict the best time to buy based on seasonal and historical sale trends.

## Live Links

- Hugging Face Space: [https://huggingface.co/spaces/Riyasat/shopping-assistant-env](https://huggingface.co/spaces/Riyasat/shopping-assistant-env)
- Live API: [https://riyasat-shopping-assistant-env.hf.space](https://riyasat-shopping-assistant-env.hf.space)
- Health Check: [https://riyasat-shopping-assistant-env.hf.space/health](https://riyasat-shopping-assistant-env.hf.space/health)
- API Docs: [https://riyasat-shopping-assistant-env.hf.space/docs](https://riyasat-shopping-assistant-env.hf.space/docs)

## Problem Setting

This environment models a realistic shopping assistant workflow:

1. Understand the user request.
2. Filter products by budget and preferences.
3. Compare e-commerce platforms using synthetic discounts and cashback conditions.
4. Predict the best buying window from simulated sale history.
5. Explain the recommendation in natural language.

The environment is deterministic, reproducible, and built for OpenEnv-style evaluation.

## Task Levels

| Level | Task Name | Description | Main Scoring Focus |
| --- | --- | --- | --- |
| Easy | Budget Fit Recommender | Recommend products under the user's budget that satisfy basic preferences. | Product fit |
| Medium | Platform & Offer Analyzer | Recommend products and identify the best platform using simulated discounts and cashback. | Product fit + platform choice |
| Hard | Deal Timing Predictor | Recommend products, the best platform, and the best time to buy from historical sale trends. | Product fit + platform + timing + reasoning |

## Environment API

The server exposes OpenEnv-style endpoints:

```text
GET  /health
POST /reset?difficulty=easy|medium|hard&task_index=0
POST /step
GET  /state
```

### Example Action

```json
{
  "recommended_products": [
    "ASUS TUF Gaming F15 RTX 4060",
    "Lenovo LOQ RTX 4050"
  ],
  "platform_suggestions": ["Flipkart"],
  "predicted_buy_time": "Big Billion Days",
  "reasoning": "Both products fit the 90000 budget and match the RTX graphics and 16GB RAM preferences. Flipkart offers the strongest combined discount and cashback, and Big Billion Days has the highest historical discount."
}
```

## Reward Design

Rewards are normalized to the range `0.0` to `1.0` and include a component breakdown:

- `product_match`
- `platform`
- `timing`
- `reasoning`

Difficulty-specific weighting keeps the grader deterministic while increasing task complexity:

- Easy emphasizes budget and product fit.
- Medium emphasizes product fit and platform selection.
- Hard emphasizes product fit, platform choice, timing prediction, and explanation quality.

## Project Structure

```text
.
├── data/
│   ├── easy.json
│   ├── medium.json
│   └── hard.json
├── server/
│   ├── app.py
│   ├── environment.py
│   ├── graders.py
│   ├── models.py
│   └── tasks.py
├── client.py
├── Dockerfile
├── inference.py
├── models.py
├── openenv.yaml
├── prevalidation.sh
├── README.md
└── requirements.txt
```

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API server:

```bash
python -m uvicorn server.app:app --host 127.0.0.1 --port 7860
```

Open docs:

```text
http://127.0.0.1:7860/docs
```

Run the baseline:

```bash
python inference.py --base-url http://127.0.0.1:7860 --difficulty hard --steps 3
```

Expected log format:

```text
[START] difficulty=hard query_id=hard-gaming-laptop-001 budget=90000.0
[STEP] step=1 reward=1.0 products=['ASUS TUF Gaming F15 RTX 4060', 'Lenovo LOQ RTX 4050'] platforms=['Flipkart'] buy_time=Big Billion Days
[END] final_reward=1.0 done=True
```

To enable an OpenAI-backed policy, set `OPENAI_API_KEY` and pass `--use-openai`. Without an API key, the script falls back to a deterministic policy for reproducible testing.

## Docker

Build:

```bash
docker build -t shopping-env .
```

Run:

```bash
docker run -p 7860:7860 shopping-env
```

## Validation Checklist

- FastAPI server exposes `/reset`, `/step`, and `/state`
- Three deterministic difficulty levels are included
- Reward shaping returns a scalar score plus interpretable components
- `openenv.yaml`, `Dockerfile`, `requirements.txt`, and `inference.py` are present
- Hugging Face Space deployment is live
- Baseline logs follow the required format

## Why This Fits OpenEnv

This environment matches OpenEnv goals because it is:

- grounded in a realistic task domain
- deterministic and easy to grade
- structured around sequential decision-making
- focused on constrained optimization and reasoning
- deployable as an API-driven environment for agent evaluation

## Reference

The implementation follows the OpenEnv-style `reset`, `step`, and `state` workflow described in the official docs:

- [https://meta-pytorch.org/OpenEnv/](https://meta-pytorch.org/OpenEnv/)
