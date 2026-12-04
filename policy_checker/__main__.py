import argparse
from pathlib import Path

from . import check
from .nli import BASE_MODEL, DEFAULT_THRESHOLD, MODELS, NLIError, RobertaNLI
from .verification import MODES


def _read_input(parser: argparse.ArgumentParser, path: Path, label: str) -> str:
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        parser.error(f"could not read {label} file {path}: {error}")
    if not content.strip():
        parser.error(f"{label} file is empty: {path}")
    return content


def _print_results(reference: str, answer: str, **options) -> None:
    results = check(reference, answer, **options)
    if not results:
        print("No claims found in the answer.")
        return

    for index, result in enumerate(results, 1):
        print(f"{index}. [{result.verdict.value}] {result.claim}")
        print(f"   Reason: {result.reason}")
        for quote in result.evidence_quotes:
            print(f'   Evidence (line {quote.line}): "{quote.text}"')
        if not result.evidence_quotes:
            print("   Evidence: (none)")
        for item in result.nli_evidence:
            scores = item.scores
            if item.quote not in result.evidence_quotes:
                print(f'   Candidate (line {item.quote.line}): "{item.quote.text}"')
            print(
                f"   NLI inference scores (line {item.quote.line}, {scores.classification}): "
                f"entailment={scores.entailment:.3f}, neutral={scores.neutral:.3f}, "
                f"contradiction={scores.contradiction:.3f}"
            )
        if options.get("mode") != "lexical" and not result.nli_evidence:
            print("   NLI inference scores: (none)")
        if options.get("mode") == "hybrid":
            print("   Deterministic rules:", "; ".join(result.deterministic_rules) or "(none)")


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace, **options) -> None:
    if args.demo:
        if args.reference is not None or args.answer is not None:
            parser.error("--demo cannot be combined with --reference or --answer")
        examples = Path(__file__).resolve().parents[1] / "examples"
        for name in ("guest-badges", "diagnostic-bundles", "audit-exports"):
            print(f"\n{name}")
            directory = examples / name
            reference = _read_input(parser, directory / "reference.txt", "reference")
            answer = _read_input(parser, directory / "answer.txt", "answer")
            _print_results(reference, answer, **options)
        return

    if args.reference is None or args.answer is None:
        parser.error("provide --reference and --answer, or use --demo")
    reference = _read_input(parser, args.reference, "reference")
    answer = _read_input(parser, args.answer, "answer")
    _print_results(reference, answer, **options)


def _threshold(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("threshold must be greater than 0 and at most 1")
    return value


def add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", choices=MODELS, default=BASE_MODEL, help="NLI checkpoint")
    parser.add_argument("--offline", action="store_true", help="Load model files from the local cache only")
    parser.add_argument("--entailment-threshold", type=_threshold, default=DEFAULT_THRESHOLD)
    parser.add_argument("--contradiction-threshold", type=_threshold, default=DEFAULT_THRESHOLD)


def model_options(args: argparse.Namespace) -> dict:
    return {
        "entailment_threshold": args.entailment_threshold,
        "contradiction_threshold": args.contradiction_threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check answer claims against a plain-text policy reference.")
    parser.add_argument("--reference", type=Path, help="Path to the reference policy text file")
    parser.add_argument("--answer", type=Path, help="Path to the generated answer text file")
    parser.add_argument("--demo", action="store_true", help="Run the three example cases")
    parser.add_argument("--mode", choices=MODES, default="lexical", help="Verification mode")
    add_model_options(parser)
    args = parser.parse_args()
    scorer = RobertaNLI(args.model, offline=args.offline) if args.mode != "lexical" else None
    try:
        _run(parser, args, mode=args.mode, scorer=scorer, **model_options(args))
    except NLIError as error:
        parser.exit(1, f"GroundCheck NLI error: {error}\n")


if __name__ == "__main__":
    main()
