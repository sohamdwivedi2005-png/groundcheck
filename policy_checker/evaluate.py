"""Compare the checker modes on the independently labeled policy cases."""

import argparse
import json
import os
import platform
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from time import perf_counter

from . import Verdict, check
from .__main__ import add_model_options, model_options
from .nli import MODEL_REVISIONS, NLIError, RobertaNLI
from .verification import MODES


DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "cases.json"


def evaluate(cases: list[dict], mode: str, **options) -> dict:
    rows = []
    elapsed = 0.0
    for case in cases:
        start = perf_counter()
        results = check(case["reference"], case["answer"], mode=mode, **options)
        elapsed += perf_counter() - start
        by_claim = defaultdict(deque)
        for result in results:
            by_claim[result.claim.casefold()].append(result)
        for gold in case["expected"]:
            matches = by_claim[gold["claim"].casefold()]
            result = matches.popleft() if matches else None
            rows.append({
                "document": case["id"], "case": gold["case"], "claim": gold["claim"],
                "expected": gold["verdict"], "actual": result.verdict.value if result else None,
                "evidence": result.evidence if result else None,
            })
        for extras in by_claim.values():
            for result in extras:
                rows.append({
                    "document": case["id"], "case": "extra extraction", "claim": result.claim,
                    "expected": None, "actual": result.verdict.value, "evidence": result.evidence,
                })

    expected = Counter(row["expected"] for row in rows)
    actual = Counter(row["actual"] for row in rows)
    correct = Counter(row["expected"] for row in rows if row["expected"] == row["actual"])
    total = len(rows) - expected[None]
    supported = Verdict.SUPPORTED.value
    return {
        "accuracy": sum(correct.values()) / total,
        "supported_precision": correct[supported] / actual[supported] if actual[supported] else None,
        "false_supported": actual[supported] - correct[supported],
        "missing_claims": actual[None],
        "extra_claims": expected[None],
        "elapsed_seconds": elapsed,
        "ms_per_gold_claim": elapsed * 1000 / total,
        "by_class": {
            verdict.value: {
                "gold": expected[verdict.value], "predicted": actual[verdict.value], "correct": correct[verdict.value],
            } for verdict in Verdict
        },
        "claims": rows,
    }


def _print_mode(name: str, result: dict) -> None:
    precision = result["supported_precision"]
    precision_text = f"{precision:.1%}" if precision is not None else "n/a"
    print(
        f"{name}: accuracy {result['accuracy']:.1%}, supported precision {precision_text}, "
        f"false supported {result['false_supported']}, {result['ms_per_gold_claim']:.1f} ms/gold claim"
    )
    for label, counts in result["by_class"].items():
        print(f"  {label}: {counts['correct']}/{counts['gold']} correct, {counts['predicted']} predicted")
    print(f"  Extraction: {result['missing_claims']} missing, {result['extra_claims']} extra")
    for row in result["claims"]:
        if row["actual"] == Verdict.SUPPORTED.value and row["expected"] != row["actual"]:
            print(f"  False supported [{row['document']}]: {row['claim']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, action="append", help="Repeat to select modes (default: all three)")
    parser.add_argument("--output", type=Path, help="Write detailed results to JSON")
    add_model_options(parser)
    args = parser.parse_args()
    modes = args.mode or MODES
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    report = {
        "dataset": "evaluation/cases.json", "documents": len(dataset),
        "python": platform.python_version(), "platform": f"{sys.platform} {platform.machine()}",
        "logical_cpus": os.cpu_count(), "thresholds": model_options(args), "modes": {},
    }
    scorer = RobertaNLI(args.model, offline=args.offline)
    try:
        for mode in modes:
            if mode != "lexical" and "model" not in report:
                start = perf_counter()
                scorer.load()
                report["model_load_seconds"] = perf_counter() - start
                report["model"] = args.model
                report["revision"] = MODEL_REVISIONS[args.model]
                import torch
                import transformers

                report.update(torch=torch.__version__, transformers=transformers.__version__, cpu_threads=torch.get_num_threads())
                # Exclude one warm-up batch and model loading from measured checks.
                scorer.score([(dataset[0]["reference"].splitlines()[0], dataset[0]["expected"][0]["claim"])])
            metrics = evaluate(dataset, mode, scorer=scorer, **model_options(args))
            report["modes"][mode] = metrics
            _print_mode(mode, metrics)
    except NLIError as error:
        parser.exit(1, f"GroundCheck NLI error: {error}\n")

    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
