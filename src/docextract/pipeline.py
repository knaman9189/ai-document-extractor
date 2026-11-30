"""Extraction pipeline: extract -> validate -> ground -> route.

Every document ends in exactly one of three states:
- approved : schema-valid, business rules pass, every value is found in the source text
- review   : extracted but something needs a human (with the exact reasons)
- failed   : nothing usable could be extracted
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .extractors import DATE_FORMATS, Extractor, RuleExtractor, parse_money
from .schema import Invoice, business_rule_errors

REQUIRED = ["invoice_number", "invoice_date", "vendor_name", "currency", "total"]
GROUNDED_FIELDS = ["invoice_number", "invoice_date", "due_date", "vendor_name", "subtotal", "tax", "total"]


@dataclass
class Result:
    doc_id: str
    source: str
    status: str
    data: dict[str, Any] | None
    issues: list[str] = field(default_factory=list)
    field_confidence: dict[str, float] = field(default_factory=dict)
    attempts: int = 1
    extractor: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


def load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:  # optional dependency
            raise RuntimeError("PDF support needs `pip install pypdf`") from e
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")  # also strips a BOM from Windows exports
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")  # common for older accounting exports


# ---------- grounding: is each value actually in the document? ----------

def _numbers_in(text: str) -> set[Decimal]:
    out = set()
    for tok in re.findall(r"-?\d[\d.,]*\d|\d", text):
        try:
            out.add(Decimal(parse_money(tok) or "x"))
        except InvalidOperation:
            pass
    return out


def _date_strings(d: date) -> set[str]:
    forms = {d.strftime(f).lower() for f in DATE_FORMATS}
    forms |= {f.replace(f" 0{d.day} ", f" {d.day} ") for f in forms}
    forms |= {f.replace(f" 0{d.day},", f" {d.day},") for f in forms}
    forms.add(f"{d.day} {d.strftime('%B').lower()} {d.year}")
    return forms


def grounding(inv: Invoice, text: str) -> dict[str, float]:
    flat = " ".join(re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text).lower().split())
    numbers = _numbers_in(text)
    conf: dict[str, float] = {}
    for name in GROUNDED_FIELDS:
        v = getattr(inv, name)
        if v is None:
            continue
        if isinstance(v, Decimal):
            ok = v in numbers
        elif isinstance(v, date):
            ok = any(s in flat for s in _date_strings(v))
        else:
            ok = " ".join(str(v).lower().split()) in flat
        conf[name] = 1.0 if ok else 0.0
    return conf


# ---------- idempotent cache ----------

class Cache:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS results (k TEXT PRIMARY KEY, v TEXT)")

    def get(self, key: str) -> Result | None:
        row = self.db.execute("SELECT v FROM results WHERE k=?", (key,)).fetchone()
        return Result(**json.loads(row[0])) if row else None

    def put(self, key: str, r: Result) -> None:
        self.db.execute("INSERT OR REPLACE INTO results VALUES (?,?)", (key, r.to_json()))
        self.db.commit()


class Pipeline:
    def __init__(self, extractor: Extractor | None = None, max_repairs: int = 2,
                 cache: Cache | None = None, require_grounding: bool = True):
        self.extractor = extractor or RuleExtractor()
        self.max_repairs = max_repairs
        self.cache = cache
        self.require_grounding = require_grounding

    def process_text(self, text: str, source: str = "<text>") -> Result:
        doc_id = hashlib.sha256(text.encode()).hexdigest()[:16]
        key = f"{self.extractor.name}:{doc_id}"
        if self.cache and (hit := self.cache.get(key)):
            return hit

        feedback: list[str] | None = None
        raw: Any = None
        inv: Invoice | None = None
        issues: list[str] = []
        attempts = 0
        for attempts in range(1, self.max_repairs + 2):
            try:
                raw = self.extractor.extract(text, feedback)
            except Exception as e:  # provider/network error: don't crash the batch
                issues = [f"extractor error: {type(e).__name__}: {e}"]
                break
            try:
                inv = Invoice.model_validate(raw)
                issues = business_rule_errors(inv)
            except ValidationError as e:
                inv = None
                issues = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
            # rule-based extraction is deterministic: retrying can't help
            if not issues or isinstance(self.extractor, RuleExtractor):
                break
            feedback = issues

        if inv is None:
            usable = raw_has_any(raw)
            res = Result(doc_id, source, "review" if usable else "failed",
                         raw if usable else None, issues, {}, attempts, self.extractor.name)
        else:
            conf = grounding(inv, text)
            ungrounded = [f"{k} not found in document (possible hallucination)" for k, c in conf.items() if c < 1]
            if self.require_grounding:
                issues = issues + ungrounded
            status = "approved" if not issues else "review"
            res = Result(doc_id, source, status, json.loads(inv.model_dump_json()), issues, conf,
                         attempts, self.extractor.name)
        if self.cache:
            self.cache.put(key, res)
        return res

    def process_file(self, path: Path) -> Result:
        try:
            text = load_text(path)
        except Exception as e:
            return Result("", str(path), "failed", None, [f"could not read file: {e}"])
        return self.process_text(text, path.name)

    def process_dir(self, folder: Path, patterns: tuple[str, ...] = ("*.txt", "*.pdf")) -> list[Result]:
        files = sorted(p for pat in patterns for p in folder.glob(pat))
        return flag_duplicates([self.process_file(p) for p in files])


def flag_duplicates(results: list[Result]) -> list[Result]:
    """The same invoice often arrives twice (email + upload, or a resent PDF).
    Paying it twice is a classic AP error, so duplicates by vendor + invoice number go to review."""
    seen: dict[tuple[str, str], str] = {}
    for r in results:
        if not r.data or not r.data.get("invoice_number"):
            continue
        key = (str(r.data.get("vendor_name", "")).strip().lower(), str(r.data["invoice_number"]).strip().upper())
        if key in seen:
            r.status = "review"
            r.issues.append(f"possible duplicate of {seen[key]} (same vendor and invoice number)")
        else:
            seen[key] = r.source
    return results


def raw_has_any(raw: Any) -> bool:
    return isinstance(raw, dict) and any(v not in (None, "", []) for v in raw.values())
