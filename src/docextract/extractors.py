"""Extractors turn document text into a candidate dict.

- RuleExtractor: offline, deterministic, free. Handles common invoice layouts.
- LLMExtractor: any OpenAI-compatible model in JSON mode. On validation failure it is
  re-prompted with the exact errors (a "self-repair" loop), up to ``max_repairs`` times.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Protocol

import httpx

from .schema import Invoice

CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "A$": "AUD", "AU$": "AUD"}
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y", "%d %B %Y", "%d %b %Y",
                "%B %d, %Y", "%b %d, %Y", "%d-%b-%Y"]


class Extractor(Protocol):
    name: str

    def extract(self, text: str, feedback: list[str] | None = None) -> dict[str, Any]: ...


def parse_money(s: str) -> str | None:
    """'1,234.50' / '1.234,50' / '$ 99' -> '1234.50' (as a string, so Decimal stays exact)."""
    s = re.sub(r"[^\d,.\-]", "", s or "")
    if not s:
        return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = f"{head.replace(',', '')}.{tail}" if len(tail) == 2 else s.replace(",", "")
    return s


def parse_date(s: str) -> str | None:
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s.strip().rstrip("."))
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


MONEY = r"([A-Z]{3}|A\$|AU\$|[$€£₹])?\s?(-?[\d.,]+\d)"


def _field(text: str, labels: list[str], pattern: str = r"(.+)") -> str | None:
    for label in labels:
        m = re.search(rf"^\s*{label}\s*[:#.]?\s*{pattern}\s*$", text, re.I | re.M)
        if m:
            return m.group(1).strip()
    return None


def _money_field(text: str, labels: list[str]) -> tuple[str | None, str | None]:
    for label in labels:
        m = re.search(rf"^\s*{label}(?![a-z])[^\n\d$€£₹A-Z]*{MONEY}\s*$", text, re.I | re.M)
        if m:
            sym = m.group(1)
            return parse_money(m.group(2)), (CURRENCY_SYMBOLS.get(sym, sym) if sym else None)
    return None, None


class RuleExtractor:
    name = "rules"

    def extract(self, text: str, feedback: list[str] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        out["invoice_number"] = _field(text, [r"invoice\s*(?:no|number|#)", r"inv\s*#", r"reference"],
                                       r"([A-Z0-9][A-Z0-9\-/]{2,})")
        for key, labels in {"invoice_date": [r"invoice\s*date", r"date\s*of\s*issue", r"issued", r"date"],
                            "due_date": [r"due\s*date", r"payment\s*due", r"due"]}.items():
            raw = _field(text, labels)
            out[key] = parse_date(raw) if raw else None

        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
        vendor = _field(text, [r"from", r"vendor", r"supplier", r"seller"])
        out["vendor_name"] = vendor or (lines[0] if lines else None)
        out["bill_to"] = _field(text, [r"bill\s*to", r"billed\s*to", r"customer", r"client"])

        currencies: list[str] = []
        for key, labels in {"subtotal": [r"sub\s*-?total", r"net\s*amount"],
                            "tax": [r"(?:vat|gst|tax|sales\s*tax)(?:\s*\(?\d+(?:\.\d+)?%\)?)?"],
                            "total": [r"(?:grand\s*)?total(?:\s*due)?", r"amount\s*due", r"balance\s*due"]}.items():
            val, cur = _money_field(text, labels)
            out[key] = val
            if cur:
                currencies.append(cur)
        explicit = _field(text, [r"currency"], r"([A-Z]{3})")
        out["currency"] = explicit or (currencies[0] if currencies else None)

        items = []
        for line in text.splitlines():
            cols = [c.strip() for c in re.split(r"\s{2,}", line.strip()) if c.strip()]
            if len(cols) < 4 or not re.match(r"[A-Za-z]", cols[0]):
                continue
            nums = [parse_money(c) for c in cols[-3:]]
            if all(n and re.fullmatch(r"-?\d+(\.\d+)?", n) for n in nums):
                items.append({"description": " ".join(cols[:-3]), "quantity": nums[0],
                              "unit_price": nums[1], "amount": nums[2]})
        out["line_items"] = items
        return out


SYSTEM_PROMPT = """You extract invoice data. Return ONLY a JSON object matching this JSON schema:
{schema}
Rules: copy values exactly as they appear in the document (numbers without currency symbols or
thousands separators, dates as YYYY-MM-DD, currency as an ISO code). If a field is not present,
use null. Never guess or invent values."""


class LLMExtractor:
    """OpenAI-compatible chat model in JSON mode (OpenAI, Gemini, Groq, Ollama, vLLM...)."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY", timeout: float = 60):
        self.name = f"llm:{model}"
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.key = os.getenv(api_key_env, "")

    def extract(self, text: str, feedback: list[str] | None = None) -> dict[str, Any]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(
                        schema=json.dumps(Invoice.model_json_schema()))},
                    {"role": "user", "content": text[:30_000]}]
        if feedback:
            messages.append({"role": "user", "content": "Your previous answer failed validation:\n- "
                             + "\n- ".join(feedback) + "\nRe-read the document and return corrected JSON."})
        r = httpx.post(f"{self.base_url}/chat/completions", timeout=self.timeout,
                       headers={"Authorization": f"Bearer {self.key}"},
                       json={"model": self.model, "messages": messages, "temperature": 0,
                             "response_format": {"type": "json_object"}})
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])
