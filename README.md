# AI Document Extractor

**Turn invoices into clean, validated data, and never let a wrong number slip into your books.**

Every finance, procurement and ops team has the same pile: PDFs and emails full of invoices that someone types into an accounting system by hand. Extracting the data with an LLM is the easy part. The hard part is **knowing when the extraction is wrong**. A model will happily return a well-formed JSON with a total that isn't on the page.

This project is built around that problem. Every document ends in one of three states:

| State | Meaning |
|---|---|
| **approved** | Valid against the schema, passes accounting checks, and every value was found in the source document |
| **review** | Extracted, but a human needs to look at it, with the exact reason |
| **failed** | Nothing usable could be extracted |

## Results on the sample set

```
$ docextract eval samples/invoices

| document            | expected         | got      | ok |
|---------------------|------------------|----------|----|
| 01-acme-cloud       | approved         | approved | ✓  |
| 02-brightline       | approved         | approved | ✓  |
| 03-kappa-gmbh       | approved         | approved | ✓  |
| 04-sydney-ops       | approved         | approved | ✓  |
| 05-mismatch         | review           | review   | ✓  |
| 06-missing-number   | failed_or_review | review   | ✓  |
| 07-due-before-issue | review           | review   | ✓  |
| 08-saas-monthly     | approved         | approved | ✓  |

Routing accuracy:            8/8
Field accuracy (approved):   45/45
Straight-through rate:       5/8 auto-approved
Bad documents auto-approved: 0
```

The 8 samples cover UK, US, German and Australian invoices, with GBP, USD, EUR (with `1.234,56` number formatting) and AUD. Three of them are deliberately broken: totals that don't add up, a missing invoice number, and a due date before the issue date. All three were caught and sent to review.

**Honest caveat:** 8 synthetic text invoices is a demo, not a benchmark. For a real deployment, build an eval set from 50–200 of your own documents; the `eval` command is built for that.

## How it works

```
document (.txt / .pdf)
   │
   ▼
extract ── offline rules (default, free)  or  any LLM in JSON mode
   │
   ▼
validate
   ├─ schema: required fields, types, ISO currency, positive quantities
   └─ business rules: qty × price = amount, line items = subtotal,
                      subtotal + tax = total, due date ≥ invoice date
   │      └─ fails? → re-prompt the LLM with the exact errors (self-repair, up to N times)
   ▼
ground: is every extracted value actually present in the document?
   │      └─ not found → flagged as a possible hallucination
   ▼
route → approved  |  review queue (with reasons)  |  failed
```

**What makes it production-minded:**
- **A hallucination guard.** A value the model "found" that doesn't exist in the document can never be auto-approved. Every field gets a confidence score.
- **Accounting checks, not just schema checks.** Well-formed but inconsistent invoices go to review instead of into your ledger.
- **Self-repair.** Validation errors are fed back to the LLM so it can correct itself. Rule-based extraction isn't retried, because it's deterministic.
- **Idempotent batches.** Results are cached by content hash, so re-running a folder never double-processes a document or double-bills you for LLM calls.
- **A batch never crashes.** Provider timeouts and unreadable files become `failed` results with the reason attached.
- **Locale-aware parsing.** Handles `1,234.50` and `1.234,50`, the `$ € £ ₹ A$` symbols, and dates like `03.11.2026`, `5 November 2026` or `Nov 1, 2026`.

## Quick start

```bash
pip install -e ".[dev,pdf]"
pytest                                            # 12 tests
docextract eval samples/invoices                  # the table above
docextract run samples/invoices --out results.jsonl --review review_queue.jsonl --cache .cache.db
```

```
8 documents: {'approved': 5, 'review': 3, 'failed': 0}
  [review] 05-mismatch.txt: subtotal + tax = 1814.40, total says 1841.40
  [review] 06-missing-number.txt: invoice_number: Input should be a valid string
  [review] 07-due-before-issue.txt: due date is before invoice date
```

### Use an LLM instead of the offline rules

Rules cover common layouts for free. For messy, scanned or unusual documents, switch to any OpenAI-compatible model (OpenAI, Gemini, Groq, Ollama, vLLM, …):

```bash
export OPENAI_API_KEY=...
docextract run invoices/ --model <your-model>
# or a different endpoint:
DOCEXTRACT_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai docextract run invoices/ --model <gemini-model>
```

The same validation, grounding and routing apply whichever extractor you use. That's the point: the model can change, and the safety net stays.

### As a library

```python
from docextract.pipeline import Pipeline
from docextract.extractors import LLMExtractor

result = Pipeline(LLMExtractor("<model>"), max_repairs=2).process_file(Path("invoice.pdf"))
if result.status == "approved":
    push_to_accounting(result.data)
else:
    send_to_review(result.issues)
```

## Limitations

- The offline rule extractor handles common text layouts. Anything unusual should use the LLM extractor.
- PDF support reads embedded text. Scanned images need an OCR step first, for example Tesseract or a vision model.
- Grounding checks exact values. A legitimately reformatted value, such as a vendor name abbreviated on the page, gets flagged for review. That's the safe default.

## What I'd add for production

- **Ingestion:** OCR or vision-model support for scanned documents, plus email-inbox and S3 ingestion.
- **Review UI and learning:** a review UI where corrections flow back into the eval set and the prompts.
- **Reference data:** vendor master-data matching (fuzzy match to known suppliers and their tax IDs) and duplicate-invoice detection.
- **Integrations:** export to Xero, QuickBooks or NetSuite.
- **Tracking:** per-document cost and latency.

## Need this for your product?

I'm Naman Kaushik, a backend and applied-AI engineer with 15 years of experience. I build AI data pipelines that are measurable and safe to automate: extraction, enrichment, deduplication and RAG. If your team still types data out of documents by hand, I can help.

**→ [namankaushik.me](https://namankaushik.me)**

## License

MIT
