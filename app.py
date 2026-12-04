"""Streamlit interface for the GroundCheck checker."""

import json
import os
from collections import Counter
from dataclasses import asdict
from html import escape
from pathlib import Path
from time import perf_counter

import streamlit as st
from starlette.types import ASGIApp

from policy_checker import ClaimResult, Verdict, check
from policy_checker.nli import BASE_MODEL, DEFAULT_THRESHOLD, MODEL_REVISIONS, NLIError, RobertaNLI
from policy_checker.parsing import extract_claims


ROOT = Path(__file__).resolve().parent
TITLE = "GroundCheck — AI Response Grounding Evaluator"
MODES = {"lexical": "Lexical", "semantic": "Semantic (RoBERTa NLI)", "hybrid": "Hybrid"}
MIXED_PRESET = "Mixed · Diagnostic bundles"
MAX_CHARACTERS = 12_000
MAX_CLAIMS = 30


def read_text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def example_pairs() -> dict[str, tuple[str, str]]:
    export_policy = read_text("examples/audit-exports/reference.txt")
    export_answer = read_text("examples/audit-exports/answer.txt")
    bundle_policy = read_text("examples/diagnostic-bundles/reference.txt")
    bundle_answer = read_text("examples/diagnostic-bundles/answer.txt")
    cases = json.loads(read_text("evaluation/cases.json"))
    makerspace = next(case for case in cases if case["id"] == "makerspace-lending")
    return {
        "Supported · Security approval": (export_policy, export_answer.splitlines()[0]),
        "Unsupported · Encryption claim": (bundle_policy, bundle_answer.splitlines()[-1]),
        MIXED_PRESET: (bundle_policy, bundle_answer),
        "Adversarial · Eligibility and policy additions": (makerspace["reference"], makerspace["answer"]),
    }


@st.cache_resource(show_spinner=False)
def get_scorer(offline: bool) -> RobertaNLI:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    model = RobertaNLI(offline=offline)
    model.load()
    return model


def make_report(results: list[ClaimResult], mode: str, elapsed: float) -> dict:
    counts = Counter(result.verdict for result in results)
    claims = []
    for result in results:
        claim = asdict(result)
        claim["verdict"] = result.verdict.value
        for scored, item in zip(claim["nli_evidence"], result.nli_evidence, strict=True):
            scored["classification"] = item.scores.classification
        claims.append(claim)
    report = {
        "mode": mode,
        "elapsed_seconds": elapsed,
        "total_claims": len(results),
        "verdict_counts": {verdict.value: counts[verdict] for verdict in Verdict},
        "support_rate": counts[Verdict.SUPPORTED] / len(results) if results else None,
        "claims": claims,
    }
    if mode != "lexical":
        report["model"] = {
            "id": BASE_MODEL,
            "revision": MODEL_REVISIONS[BASE_MODEL],
            "entailment_threshold": DEFAULT_THRESHOLD,
            "contradiction_threshold": DEFAULT_THRESHOLD,
        }
    return report


def clear_report() -> None:
    st.session_state.pop("report", None)


def edit_input() -> None:
    st.session_state.preset = None
    clear_report()


def load_preset(presets: dict[str, tuple[str, str]]) -> None:
    selected = st.session_state.preset
    if selected is not None:
        st.session_state.reference_text, st.session_state.answer_text = presets[selected]
        clear_report()


def reset_editor() -> None:
    st.session_state.update(reference_text="", answer_text="", mode="lexical", preset=None)
    clear_report()


def evaluate(reference: str, answer: str, mode: str) -> None:
    clear_report()
    if not reference.strip() or not answer.strip():
        st.error("Enter both a reference policy and an AI-generated answer.")
        return
    if max(len(reference), len(answer)) > MAX_CHARACTERS:
        st.error(f"Use at most {MAX_CHARACTERS:,} characters in each field.")
        return
    if len(extract_claims(answer)) > MAX_CLAIMS:
        st.error(f"Use an answer with no more than {MAX_CLAIMS} extracted claims.")
        return

    start = perf_counter()
    try:
        if mode == "lexical":
            results = check(reference, answer, mode=mode)
        else:
            offline = os.environ.get("GROUND_CHECK_OFFLINE") == "1"
            with st.spinner("Evaluating with RoBERTa. The first run may download the model.", show_time=True):
                results = check(reference, answer, mode=mode, scorer=get_scorer(offline))
    except (NLIError, MemoryError, OSError):
        st.error(
            "Evaluation could not complete. Check the host’s available memory and, for RoBERTa, "
            "its model cache, dependencies, and download access. Retry or choose Lexical for a separate evaluation."
        )
        return
    st.session_state.report = make_report(results, mode, perf_counter() - start)


def passage_html(quote: dict, label: str) -> str:
    return (
        f'<figure class="passage"><figcaption>{label} · line {quote["line"]}</figcaption>'
        f'<blockquote>{escape(quote["text"])}</blockquote></figure>'
    )


def render_claim(claim: dict) -> None:
    verdict = claim["verdict"]
    passages = "".join(passage_html(quote, "Reference evidence") for quote in claim["evidence_quotes"])
    rules = claim["deterministic_rules"]
    applied = f'<p><strong>Applied rules</strong> · {escape(" · ".join(rules))}</p>' if rules else ""
    st.html(
        f'<article class="claim"><span class="verdict {verdict.lower()}">{verdict}</span>'
        f'<h3>{escape(claim["claim"])}</h3><p>{escape(claim["reason"])}</p>'
        f'{passages or "<p>No reference evidence established this verdict.</p>"}{applied}</article>'
    )


def render_details(report: dict) -> None:
    with st.expander("Technical details"):
        st.text(f"Mode · {MODES[report['mode']]}")
        model = report.get("model")
        if not model:
            st.write("Deterministic rule evaluation.")
            return
        st.text(f"Model · {model['id']}")
        st.text(f"Revision · {model['revision']}")
        st.caption("Elapsed time includes any model load. Scores are NLI outputs and have no demonstrated calibration for policy correctness.")
        st.text(f"Thresholds · Entailment {model['entailment_threshold']:.2f} · Contradiction {model['contradiction_threshold']:.2f}")
        for claim in report["claims"]:
            st.html(f'<p><strong>{escape(claim["claim"])}</strong></p>')
            if not claim["nli_evidence"]:
                st.caption("No NLI passage scores are available for this claim.")
            for item in claim["nli_evidence"]:
                quote = item["quote"]
                role = "Evidence" if quote in claim["evidence_quotes"] else "Candidate"
                scores = item["scores"]
                st.text(
                    f'{role} · line {quote["line"]} · {item["classification"].capitalize()} | '
                    f'entailment {scores["entailment"]:.3f} · neutral {scores["neutral"]:.3f} · '
                    f'contradiction {scores["contradiction"]:.3f}'
                )
                if role == "Candidate":
                    st.html(passage_html(quote, "Scored candidate"))


def render_results(report: dict) -> None:
    with st.container(border=True, key="results"):
        heading, export = st.columns([3, 1], vertical_alignment="center")
        with heading:
            st.subheader("Evaluation results")
            st.caption(f"{MODES[report['mode']]} · {report['elapsed_seconds']:.3f} seconds")
        with export:
            st.download_button(
                "Download JSON", data=json.dumps(report, ensure_ascii=False, indent=2),
                file_name="groundcheck-report.json", mime="application/json",
                on_click="ignore", width="stretch",
            )
        counts = report["verdict_counts"]
        rate = report["support_rate"]
        metrics = (
            ("Total claims", report["total_claims"], ""),
            ("Supported", counts["SUPPORTED"], "supported"),
            ("Unsupported", counts["UNSUPPORTED"], "unsupported"),
            ("Contradicted", counts["CONTRADICTED"], "contradicted"),
            ("Claim support rate", f"{rate:.1%}" if rate is not None else "—", ""),
        )
        cards = "".join(f'<div class="{style}"><dt>{label}</dt><dd>{value}</dd></div>' for label, value, style in metrics)
        st.html(f'<dl class="summary" aria-label="Claim summary">{cards}</dl>')
        if not report["claims"]:
            st.info("The checker found no claims to evaluate.")
        for claim in report["claims"]:
            render_claim(claim)
        render_details(report)


def render_benchmark() -> None:
    path = ROOT / "evaluation" / "results.json"
    if not path.is_file():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for mode, measured in report["modes"].items():
        precision = measured["supported_precision"]
        cells = (
            MODES[mode], f'{measured["accuracy"]:.1%}', f"{precision:.1%}" if precision is not None else "—",
            measured["false_supported"], f'{measured["ms_per_gold_claim"]:.1f}',
        )
        rows.append("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in cells) + "</tr>")
    if not rows:
        return
    sample = next(iter(report["modes"].values()))
    gold_count = sum(item["gold"] for item in sample["by_class"].values())
    headings = ("Mode", "Accuracy", "Supported precision", "False supported", "Warm ms per claim")
    header = "".join(f'<th scope="col">{column}</th>' for column in headings)
    with st.container(border=True, key="benchmark"):
        st.subheader("Measured benchmark")
        st.caption(f"Recorded CPU run on {gold_count} labeled claims across {report['documents']} fictional policies.")
        st.html(f'<div class="bench-wrap"><table class="bench"><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="wide")
    st.html(ROOT / "app.css")
    st.html(
        '<header class="app-heading"><h1>GroundCheck <span>— AI Response Grounding Evaluator</span></h1>'
        '<p>Compare an AI-generated answer with a reference policy. Review each claim, its verdict, and the policy text behind it.</p></header>'
    )
    presets = example_pairs()
    if "reference_text" not in st.session_state:
        reference, answer = presets[MIXED_PRESET]
        st.session_state.update(reference_text=reference, answer_text=answer, preset=MIXED_PRESET)

    with st.container(border=True, key="editor"):
        examples, mode_box = st.columns([1, 1])
        with examples:
            st.selectbox("Preset example", list(presets), index=None, key="preset", placeholder="Choose an example",
                         on_change=load_preset, args=(presets,))
        with mode_box:
            mode = st.selectbox("Evaluation mode", list(MODES), format_func=MODES.get, key="mode", on_change=clear_report)
        left, right = st.columns(2)
        with left:
            reference = st.text_area("Reference policy document", value=None, height=198, key="reference_text", on_change=edit_input,
                                     placeholder="Paste the policy you want to use as evidence.")
        with right:
            answer = st.text_area("AI-generated answer", value=None, height=198, key="answer_text", on_change=edit_input,
                                  placeholder="Paste the answer you want to evaluate.")
        actions, privacy = st.columns([1, 2], vertical_alignment="center")
        with actions:
            evaluate_button, reset_button = st.columns([3, 2])
            with evaluate_button:
                submitted = st.button("Evaluate", key="evaluate_action", type="primary", width="stretch")
            with reset_button:
                st.button("Reset", key="reset_action", on_click=reset_editor, width="stretch")
        with privacy:
            st.caption("Inputs stay in session memory. JSON exports include claim text and quoted passages.")
        if submitted:
            evaluate(reference, answer, mode)

    if report := st.session_state.get("report"):
        render_results(report)
    render_benchmark()


def create_asgi_app() -> ASGIApp:
    streamlit_app = st.App(ROOT / "app.py")
    frontend = ROOT / "streamlit_frontend"
    if not (frontend / "index.html").is_file():
        return streamlit_app

    from starlette.responses import FileResponse
    from starlette.routing import Mount, Route, Router
    from starlette.staticfiles import StaticFiles

    async def serve_index(_request):
        return FileResponse(frontend / "index.html", headers={"Cache-Control": "no-cache"})

    async def serve_favicon(_request):
        return FileResponse(frontend / "favicon.png")

    frontend_router = Router(
        routes=[
            Route("/", serve_index),
            Route("/favicon.png", serve_favicon),
            Mount("/static", StaticFiles(directory=frontend / "static")),
        ],
        default=streamlit_app,
    )

    async def serve(scope, receive, send):
        handler = frontend_router if scope["type"] == "http" else streamlit_app
        await handler(scope, receive, send)

    return serve


# ASGI hosts import this module. Streamlit runs the UI script as __main__.
app = create_asgi_app() if __name__ != "__main__" else None


if __name__ == "__main__":
    main()
