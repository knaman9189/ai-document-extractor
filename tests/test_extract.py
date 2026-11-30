from decimal import Decimal
from pathlib import Path

from docextract.cli import main
from docextract.extractors import parse_date, parse_money
from docextract.pipeline import Cache, Pipeline

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples/invoices"


def run(name: str):
    return Pipeline().process_file(SAMPLES / name)


def test_parse_money_handles_locales():
    assert parse_money("£1,194.00") == "1194.00"
    assert parse_money("1.234,56") == "1234.56"
    assert parse_money("70,68") == "70.68"
    assert parse_money("A$2,860.00") == "2860.00"


def test_parse_date_formats():
    assert parse_date("03.11.2026") == "2026-11-03"
    assert parse_date("5 November 2026") == "2026-11-05"
    assert parse_date("Nov 1, 2026") == "2026-11-01"


def test_clean_invoice_is_approved_with_line_items():
    r = run("01-acme-cloud.txt")
    assert r.status == "approved", r.issues
    assert r.data["total"] == "1194.00" and r.data["currency"] == "GBP"
    assert len(r.data["line_items"]) == 3
    assert all(c == 1.0 for c in r.field_confidence.values())


def test_european_number_format():
    r = run("03-kappa-gmbh.txt")
    assert r.status == "approved" and r.data["tax"] == "70.68"


def test_arithmetic_mismatch_goes_to_review():
    r = run("05-mismatch.txt")
    assert r.status == "review"
    assert any("total says 1841.40" in i for i in r.issues)


def test_missing_required_field_is_not_approved():
    assert run("06-missing-number.txt").status in ("review", "failed")


def test_due_date_before_issue_date_flagged():
    r = run("07-due-before-issue.txt")
    assert r.status == "review" and "due date is before invoice date" in r.issues


class HallucinatingLLM:
    """Returns a well-formed invoice whose total is NOT in the document."""
    name = "fake-llm"

    def __init__(self):
        self.calls = 0
        self.feedback_seen = []

    def extract(self, text, feedback=None):
        self.calls += 1
        self.feedback_seen.append(feedback)
        return {"invoice_number": "BDS-7781", "invoice_date": "2026-09-14", "vendor_name": "Brightline Design Studio",
                "currency": "USD", "subtotal": "4700.00", "tax": "0.00", "total": "4700.00" if self.calls > 1 else "4900.00"}


def test_self_repair_loop_and_hallucination_guard():
    llm = HallucinatingLLM()
    text = (SAMPLES / "02-brightline.txt").read_text()
    r = Pipeline(llm, max_repairs=2).process_text(text)
    assert llm.calls == 2  # first answer failed the business rule, second was repaired
    assert llm.feedback_seen[1] and "total says 4900.00" in llm.feedback_seen[1][0]
    assert r.status == "approved" and r.attempts == 2


def test_ungrounded_value_never_auto_approved():
    class Inventor:
        name = "inventor"

        def extract(self, text, feedback=None):
            return {"invoice_number": "INV-9999", "invoice_date": "2026-09-14", "vendor_name": "Brightline Design Studio",
                    "currency": "USD", "total": "4700.00"}

    r = Pipeline(Inventor(), max_repairs=0).process_text((SAMPLES / "02-brightline.txt").read_text())
    assert r.status == "review"
    assert r.field_confidence["invoice_number"] == 0.0
    assert any("invoice_number not found" in i for i in r.issues)


def test_extractor_errors_do_not_crash_batch():
    class Down:
        name = "down"

        def extract(self, text, feedback=None):
            raise TimeoutError("provider timeout")

    r = Pipeline(Down()).process_text("anything")
    assert r.status == "failed" and "provider timeout" in r.issues[0]


def test_cache_makes_reruns_idempotent(tmp_path):
    class Counting:
        name = "counting"
        calls = 0

        def extract(self, text, feedback=None):
            Counting.calls += 1
            return {}

    p = Pipeline(Counting(), max_repairs=0, cache=Cache(str(tmp_path / "c.db")))
    p.process_text("same doc")
    p.process_text("same doc")
    assert Counting.calls == 1


def test_eval_cli(capsys):
    main(["eval", str(SAMPLES), "--expected", str(ROOT / "samples/expected.json")])
    out = capsys.readouterr().out
    assert "Routing accuracy:            8/8" in out
    assert "Bad documents auto-approved: 0" in out


def test_duplicate_invoice_in_batch_goes_to_review(tmp_path):
    src = (SAMPLES / "01-acme-cloud.txt").read_text()
    (tmp_path / "a.txt").write_text(src)
    (tmp_path / "b.txt").write_text(src + "\n")  # resent copy, slightly different bytes
    a, b = Pipeline().process_dir(tmp_path)
    assert a.status == "approved"
    assert b.status == "review" and "possible duplicate of a.txt" in b.issues[-1]


def test_load_text_handles_bom_and_windows_encoding(tmp_path):
    from docextract.pipeline import load_text
    (tmp_path / "a.txt").write_bytes(b"\xef\xbb\xbfInvoice INV-1")
    (tmp_path / "b.txt").write_bytes(b"Invoice from Caf\xe9 M\xfcller")
    assert load_text(tmp_path / "a.txt") == "Invoice INV-1"
    assert load_text(tmp_path / "b.txt") == "Invoice from Café Müller"
