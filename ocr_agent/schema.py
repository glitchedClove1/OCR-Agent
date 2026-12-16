"""The receipt JSON the agent produces (decision #38).

Amounts are whole numbers in the receipt's currency units (rupiah on CORD), or null when the receipt
doesn't print that amount. Pydantic checks the model's answer has this exact shape; its JSON schema is
also handed to Ollama so the model is forced to answer in this shape (structured output).
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Item(BaseModel):
    name: str = Field(description="item name as printed")
    count: int | None = Field(default=None, description="quantity; null if not printed")
    price: int | None = Field(default=None, description="line total for this item (count x unit price)")


class ReceiptData(BaseModel):
    merchant: str | None = None
    date: str | None = None
    items: list[Item] = Field(default_factory=list)
    subtotal: int | None = None
    tax: int | None = None
    service: int | None = None
    discount: int | None = None
    total: int | None = None
    cash: int | None = None
    change: int | None = None


AMOUNT_FIELDS = ["subtotal", "tax", "service", "discount", "total", "cash", "change"]
