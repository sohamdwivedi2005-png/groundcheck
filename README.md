# GroundCheck

GroundCheck checks whether individual claims in an AI-generated answer follow from a supplied policy. The CLI and Streamlit app use the same Python checker and return a verdict, an explanation, and exact reference quotes with line numbers when available.

**Public GitHub repository URL** · [sohamdwivedi2005-png/groundcheck](https://github.com/sohamdwivedi2005-png/groundcheck)

**Live demo URL** · _Pending deployment_

## Problem

An answer can repeat policy language while changing a retention period, dropping an eligibility condition, or adding an unsupported promise. GroundCheck helps a reviewer spot those changes one claim at a time.

## Quickstart

From the repository root, run the lexical demo with Python 3.12 or later. It uses the standard library and runs all three bundled examples in one command.

```sh
python -m policy_checker --demo
```

To check your own UTF-8 files, replace the paths in the command below. The default mode is `lexical`.

```sh
python -m policy_checker --reference examples/diagnostic-bundles/reference.txt --answer examples/diagnostic-bundles/answer.txt
```

### Example

**Reference**

```text
Diagnostic bundles are retained for at most 14 days.
```

**Answer**

```text
Diagnostic bundles are retained for no more than 14 days.
Diagnostic bundles are retained for 21 days.
Diagnostic bundles are encrypted at rest.
```

**Actual CLI output, excerpted**

```text
1. [SUPPORTED] Diagnostic bundles are retained for no more than 14 days.
   Evidence (line 1): "Diagnostic bundles are retained for at most 14 days."
2. [CONTRADICTED] Diagnostic bundles are retained for 21 days.
   Evidence (line 1): "Diagnostic bundles are retained for at most 14 days."
3. [UNSUPPORTED] Diagnostic bundles are encrypted at rest.
   Evidence: (none)
```

## Run the web app or enable NLI

For either optional setup, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS or Linux.

**Streamlit app**

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

Choose a preset or paste your own texts, then select **Evaluate**. The app shows a claim summary, quoted evidence, technical details, and a downloadable JSON report. It holds input in session memory. An export includes extracted claims and quoted passages.

**Optional RoBERTa for the CLI**

Install the CPU wheel below on Windows or Linux. On macOS, install `torch==2.11.0` from PyPI on a supported architecture. The Streamlit requirements already install these dependencies.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
python -m pip install -r requirements-semantic.txt
python -m policy_checker --demo --mode hybrid
```

Use `--mode semantic` for model-based verdicts with relevance checks. The first Semantic or Hybrid run downloads the pinned RoBERTa checkpoint, about 499 MB for the weights, plus tokenizer files. Inference runs on a 64-bit CPU. Allow disk space for the dependencies and model cache, and memory to load the checkpoint. After caching, use `--offline` for the CLI or set `GROUND_CHECK_OFFLINE=1` for Streamlit. `HF_HOME` can point both to the same cache. [Model card](https://huggingface.co/cross-encoder/nli-roberta-base)

For **Streamlit Community Cloud**, select the GitHub repository, branch, and `app.py` entry point with Python 3.12. CPU throttling, memory limits, and first-run model downloads can affect Semantic and Hybrid startup. Verify a cold evaluation on the deployed app before sharing its URL. [Deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Resource limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-resources-and-limits)

## Architecture and verdicts

```mermaid
flowchart TD
    UI["CLI or Streamlit"] --> Parse["Extract answer claims and policy passages"]
    Parse --> Rules["Match topics and check policy rules"]
    Parse --> Retrieve["Select candidate passages"]
    Retrieve --> NLI["Run local RoBERTa NLI"]
    NLI --> Semantic["Apply semantic thresholds"]
    NLI --> Hybrid["Apply thresholds and deterministic checks"]
    Rules -.-> Hybrid
    Rules --> Result["Return verdict, reasons, and exact evidence when available"]
    Semantic --> Result
    Hybrid --> Result
```

| Mode | How it works |
| --- | --- |
| **Lexical** | Applies deterministic rules for recognized forms, including permissions, negation, durations, and conditions. |
| **Semantic** | Scores each selected policy passage as the premise and each claim as the hypothesis. Entailment and contradiction thresholds default to 0.90. NLI contradictions require at least two shared content words. |
| **Hybrid** | Uses NLI with scope, quantity, modality, and eligibility checks. Explicit same-scope rules can override model scores. Conflicting evidence can produce an unsupported verdict. |

**Similarity** measures overlap and helps retrieve candidates. **Entailment** asks whether the passage, taken as true, establishes the claim. The 14-day and 21-day statements in the example share most of their words and express incompatible durations.

- `SUPPORTED` means the applicable passage establishes the claim.
- `CONTRADICTED` means applicable evidence conflicts with the claim in the same scope.
- `UNSUPPORTED` means evidence is absent, insufficient, ambiguous, or outside the checker's reliable coverage.

Entailment, neutral, and contradiction scores describe the model's judgment for a particular passage–claim pair. Interpreting a 0.90 score as a 90% chance of factual correctness would require calibration on representative held-out data.

## Comparative evaluation

The [dataset](evaluation/cases.json) contains 20 claims across four fictional policies with expected verdicts set before inference. The [recorded CPU run](evaluation/results.json) used both NLI thresholds at 0.90 and excluded model load and warm-up from the timing.

| Mode | Accuracy | Supported precision | False supported | Warm ms per gold claim |
| --- | ---: | ---: | ---: | ---: |
| Lexical | 70.0% | 100.0% | 0 | 0.2 |
| Semantic | 85.0% | 85.7% | 1 | 164.4 |
| Hybrid | 85.0% | 100.0% | 0 | 162.2 |

Semantic mode falsely supported a claim that omitted an active-membership requirement. Hybrid abstained on that claim and also missed some valid paraphrases and a unit mismatch. The small dataset supports a comparison on these cases. Reproduce the comparison with `python -m policy_checker.evaluate --offline` after caching the model.

## Testing

```sh
python -m unittest discover -s tests -v
```

The standard suite covers the CLI, fixtures, rule behavior, and adversarial regressions. Installing the web dependencies enables Streamlit tests that compare displayed results and JSON export data to the backend. Set `RUN_NLI_INTEGRATION=1` and rerun the suite with the checkpoint cached to include real NLI and UI integration tests. Use `$env:RUN_NLI_INTEGRATION = '1'` in PowerShell.

## Known limitations

- The rule parser favors self-contained English policy sentences. Shared subjects in compound claims, inherited heading scope, distant exceptions, and cross-references can be missed.
- Duration checks require matching units. Long references use candidate shortlisting, which can miss low-overlap paraphrases. Overlength passage–claim pairs are left unscored.
- NLI can misread negation, eligibility, or numerical bounds. Hybrid reduces some false supports at the cost of abstaining on some valid claims.

**With more time**, I would attach section headings and exception scope to each candidate passage before verification, then measure false supports on a held-out set of dropped-qualifier cases.

## Use of Codex

Codex assisted with the lexical checker, NLI integration, Streamlit app, tests, and adversarial review. Its code was verified by comparing CLI results against prewritten verdicts, running the automated suite with the cached real checkpoint, checking Streamlit results against the backend, and inspecting the browser's downloaded JSON report.
