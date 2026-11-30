"""Target schema + business-rule validation.

Schema validation catches malformed output. Business rules catch output that is
well-formed but wrong: line items that don't add up, a total that doesn't equal
subtotal + tax, a due date before the invoice date. These are the errors that
quietly corrupt an accounting system.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field, field_validator

TOLERANCE = Decimal("0.02")
ISO_CURRENCIES = {"USD", "EUR", "GBP", "AUD", "INR", "CAD", "SGD", "AED", "CHF", "JPY", "NZD"}


class LineItem(BaseModel):
    description: str = Field(min_length=1)
    quantity: Decimal = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    amount: Decimal = Field(ge=0)


class Invoice(BaseModel):
    invoice_number: str = Field(min_length=1)
    invoice_date: date
    due_date: date | None = None
    vendor_name: str = Field(min_length=1)
    bill_to: str | None = None
    currency: str
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    total: Decimal
    line_items: list[LineItem] = Field(default_factory=list)

    @field_validator("currency")
    @classmethod
    def _iso_currency(cls, v: str) -> str:
        v = v.upper().strip()
        if v not in ISO_CURRENCIES:
            raise ValueError(f"unsupported currency {v!r}")
        return v


def business_rule_errors(inv: Invoice) -> list[str]:
    """Return human-readable rule violations (empty list = consistent)."""
    errs: list[str] = []
    for i, li in enumerate(inv.line_items, 1):
        if abs(li.quantity * li.unit_price - li.amount) > TOLERANCE:
            errs.append(f"line {i}: quantity x unit_price ({li.quantity * li.unit_price}) != amount ({li.amount})")
    if inv.line_items and inv.subtotal is not None:
        s = sum((li.amount for li in inv.line_items), Decimal(0))
        if abs(s - inv.subtotal) > TOLERANCE:
            errs.append(f"line items sum to {s}, subtotal says {inv.subtotal}")
    if inv.subtotal is not None:
        expected = inv.subtotal + (inv.tax or Decimal(0))
        if abs(expected - inv.total) > TOLERANCE:
            errs.append(f"subtotal + tax = {expected}, total says {inv.total}")
    if inv.due_date and inv.due_date < inv.invoice_date:
        errs.append("due date is before invoice date")
    return errs
