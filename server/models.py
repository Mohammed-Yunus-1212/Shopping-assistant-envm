from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Product(BaseModel):
    name: str
    category: str
    price: float
    attributes: List[str] = Field(default_factory=list)
    ratings: float


class PlatformOffer(BaseModel):
    base_discount_percent: float
    cashback_percent: float
    cashback_card: str


class HistoricalSale(BaseModel):
    sale: str
    month: str
    average_discount_percent: float


class ShoppingTask(BaseModel):
    query_id: str
    task_name: str
    user_query: str
    budget: float
    preferences: List[str]
    available_platforms: List[str]
    seasonal_trends: Dict[str, str]
    products: List[Product]
    correct_products: List[str]
    best_platform: str
    best_time: str
    cashback_card: str
    platform_offers: Dict[str, PlatformOffer] = Field(default_factory=dict)
    historical_sales: List[HistoricalSale] = Field(default_factory=list)


class ShoppingObservation(BaseModel):
    query_id: str
    task_name: str
    difficulty: str
    user_query: str
    budget: float
    preferences: List[str]
    available_platforms: List[str]
    seasonal_trends: Dict[str, str]
    products_seen: List[Product]
    platform_offers: Dict[str, PlatformOffer] = Field(default_factory=dict)
    historical_sales: List[HistoricalSale] = Field(default_factory=list)
    step_count: int = 0
    done: bool = False
    reward: float = 0.0
    feedback: str = "Submit a shopping recommendation."


class ShoppingAction(BaseModel):
    recommended_products: List[str] = Field(default_factory=list)
    platform_suggestions: List[str] = Field(default_factory=list)
    predicted_buy_time: str = ""
    reasoning: str = ""


class ShoppingReward(BaseModel):
    value: float = Field(ge=0.0, le=1.0)
    components: Dict[str, float]
    feedback: str


class StepResponse(BaseModel):
    observation: ShoppingObservation
    reward: ShoppingReward
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


class EnvironmentState(BaseModel):
    episode_id: str
    difficulty: str
    query_id: str
    step_count: int
    done: bool
    last_reward: float
    best_reward: float
    last_action: Optional[ShoppingAction] = None
