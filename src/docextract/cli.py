"""CLI.

    docextract run  samples/invoices --out results.jsonl     # batch extract + route
    docextract eval samples/invoices --expected samples/expected.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .extractors import LLMExtractor, RuleExtractor
from .pipeline import Cache, Pipeline

FIELDS = ["invoice_number", "invoice_date", "due_date", "vendor_name", "currency", "subtotal", "tax", "total"]


def build(args: argparse.Namespace) -> Pipeline:
    model = getattr(args, "model", None) or os.getenv("DOCEXTRACT_MODEL")
    extractor = (LLMExtractor(model, os.getenv("DOCEXTRACT_BASE_URL", "https://api.openai.com/v1"))
                 if model else RuleExtractor())
    cache = Cache(args.cache) if getattr(args, "cache", None) else None
    return Pipeline(extractor, cache=cache)


def cmd_run(args: argparse.Namespace) -> None:
    results = build(args).process_dir(Path(args.folder))
    with open(args.out, "w") as f:
        for r in results:
            f.write(r.to_json() + "\n")
    review = [r for r in results if r.status != "approved"]
    with open(args.review, "w") as f:
        for r in review:
            f.write(r.to_json() + "\n")
    counts = {s: sum(r.status == s for r in results) for s in ("approved", "review", "failed")}
    print(f"{len(results)} documents: {counts}")
    for r in review:
        print(f"  [{r.status}] {r.source}: {'; '.join(r.issues)}")
    print(f"Results -> {args.out}   Review queue -> {args.review}")


def cmd_eval(args: argparse.Namespace) -> None:
    expected = json.loads(Path(args.expected).read_text())
    results = {Path(r.source).stem: r for r in build(args).process_dir(Path(args.folder))}
    routed_ok = field_ok = field_total = wrongly_approved = 0
    rows = []
    for doc, exp in expected.items():
        r = results[doc]
        want = exp["status"]
        ok = r.status == want or (want == "failed_or_review" and r.status in ("failed", "review"))
        routed_ok += ok
        if r.status == "approved" and want != "approved":
            wrongly_approved += 1
        if want == "approved" and r.status == "approved":
            for f in FIELDS:
                field_total += 1
                field_ok += str(r.data.get(f)) == str(exp[f])
            field_total += 1
            field_ok += len(r.data.get("line_items", [])) == exp["line_items"]
        rows.append(f"| {doc} | {want} | {r.status} | {'✓' if ok else '✗'} |")
    n = len(expected)
    approved = sum(r.status == "approved" for r in results.values())
    print("| document | expected | got | ok |\n|---|---|---|---|\n" + "\n".join(rows))
    print(f"\nRouting accuracy:            {routed_ok}/{n}")
    print(f"Field accuracy (approved):   {field_ok}/{field_total}")
    print(f"Straight-through rate:       {approved}/{n} auto-approved")
    print(f"Bad documents auto-approved: {wrongly_approved}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="docextract")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="extract a folder of .txt/.pdf invoices")
    run.add_argument("folder")
    run.add_argument("--out", default="results.jsonl")
    run.add_argument("--review", default="review_queue.jsonl")
    run.add_argument("--cache", help="sqlite path; re-runs skip already-processed documents")
    run.add_argument("--model", help="use an OpenAI-compatible LLM instead of the offline rules")
    run.set_defaults(fn=cmd_run)
    ev = sub.add_parser("eval", help="score extraction against expected results")
    ev.add_argument("folder")
    ev.add_argument("--expected", default="samples/expected.json")
    ev.add_argument("--model")
    ev.set_defaults(fn=cmd_eval)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
