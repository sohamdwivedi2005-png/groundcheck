import re
from dataclasses import dataclass

from .models import ClaimResult, NLIEvidence, NLIScores, Verdict
from .nli import NLIError, Scorer
from .parsing import Rule, is_question, normalize, parse_rule
from .retrieval import ReferenceClause, semantic_candidates, shared_terms
from .verification import _compare, _verify


_QUANTITY = re.compile(
    r"(?<!\w)([$€£]?[+-]?\d+(?:[.,]\d+)*)(?:\s*(%|(?:minutes?|hours?|days?|weeks?|months?|years?)\b))?"
)
_NEGATION = re.compile(r"\b(?:never|not|cannot|can't|forbidden|prohibited|non-?refundable)\b")
_CONDITION = re.compile(
    r"\b(?:only|except|unless|if|when|whenever|with|without|after|before|during|provided|subject to)\b"
)
_STRONG_RESTRICTION = re.compile(r"\b(?:only|unless|except|subject to)\b")
_EXPANSION = re.compile(r"\b(?:all|every|always|automatically|guaranteed|unlimited|and|must|required)\b")


@dataclass(frozen=True)
class _Finding:
    evidence: NLIEvidence
    verdict: Verdict
    reason: str
    rule: str = ""


def _threshold_verdict(scores: NLIScores, entailment: float, contradiction: float) -> Verdict:
    if scores.classification == "entailment" and scores.entailment >= entailment:
        return Verdict.SUPPORTED
    if scores.classification == "contradiction" and scores.contradiction >= contradiction:
        return Verdict.CONTRADICTED
    return Verdict.UNSUPPORTED


def _quantities(text: str) -> list[tuple[str, str]]:
    return [(number, unit.removesuffix("s")) for number, unit in _QUANTITY.findall(text)]


def _guard(
    passage: ReferenceClause, claim_text: str, claim: Rule | None, verdict: Verdict,
) -> str:
    policy = passage.rule
    if policy and claim:
        if policy.topic == claim.topic:
            return "Parsed rule does not establish the same scope, modality, quantity, or unit"
        if policy.family == claim.family and policy.action == claim.action and policy.subject != claim.subject:
            return "Different named subjects for the same action or property"

    premise, hypothesis = normalize(passage.quote.text), normalize(claim_text)
    if _quantities(premise) != _quantities(hypothesis):
        return "Numerical or unit difference without a verified same-scope conflict"
    if verdict is Verdict.SUPPORTED:
        if bool(_NEGATION.search(premise)) != bool(_NEGATION.search(hypothesis)):
            return "Explicit negation differs"
        premise_scope = bool(_CONDITION.search(premise))
        claim_scope = bool(_CONDITION.search(hypothesis))
        if premise_scope != claim_scope or set(_STRONG_RESTRICTION.findall(premise)) - set(
            _STRONG_RESTRICTION.findall(hypothesis)
        ):
            return "Eligibility or policy conditions may have changed"
        if set(_EXPANSION.findall(hypothesis)) - set(_EXPANSION.findall(premise)):
            return "Claim adds an obligation, broad qualifier, or extra clause"
    return ""


def _decide(
    claim_text: str, candidates: list[ReferenceClause], scores: list[NLIScores | None],
    lexical: ClaimResult | None, entailment: float, contradiction: float,
) -> ClaimResult:
    if is_question(claim_text):
        return ClaimResult(claim_text, Verdict.UNSUPPORTED, "The answer passage is a question.")
    if not candidates:
        return ClaimResult(claim_text, Verdict.UNSUPPORTED, "Evidence retrieval found no candidate passages.")
    scored = [
        (candidate, NLIEvidence(candidate.quote, score))
        for candidate, score in zip(candidates, scores, strict=True) if score is not None
    ]
    if lexical and lexical.deterministic_rules:
        relevant = tuple(evidence for _, evidence in scored if evidence.quote in lexical.evidence_quotes)
        return ClaimResult(
            claim_text, Verdict.UNSUPPORTED, lexical.reason, lexical.evidence_quotes, relevant,
            lexical.deterministic_rules,
        )
    if len(scored) != len(candidates):
        skipped = tuple(candidate.quote for candidate, score in zip(candidates, scores, strict=True) if score is None)
        return ClaimResult(
            claim_text, Verdict.UNSUPPORTED, "At least one candidate exceeds the model token limit and was left unscored.",
            skipped,
        )

    claim = parse_rule(claim_text) if lexical is not None else None
    findings = []
    blocked = []
    detached = []
    for candidate, evidence in scored:
        if candidate.has_detached_condition:
            if len(shared_terms(claim_text, evidence.quote.text)) >= 2:
                detached.append(evidence)
            continue
        verdict = _threshold_verdict(evidence.scores, entailment, contradiction)
        if lexical is not None:
            policy = candidate.rule
            decision = _compare(policy, claim) if policy and claim and policy.topic == claim.topic else None
            if decision:
                if decision[0] is Verdict.CONTRADICTED:
                    label = "Explicit same-scope rule conflict"
                else:
                    label = "Exact parsed rule" if policy == claim else "Same-scope numerical bound"
                findings.append(_Finding(evidence, *decision, label))
                continue
            if verdict is not Verdict.UNSUPPORTED:
                guard = _guard(candidate, claim_text, claim, verdict)
                if guard:
                    blocked.append(_Finding(evidence, Verdict.UNSUPPORTED, f"{guard}.", guard))
                    continue
        if verdict is Verdict.CONTRADICTED and len(shared_terms(claim_text, evidence.quote.text)) < 2:
            reason = "Insufficient shared context to establish a contradiction"
            blocked.append(_Finding(evidence, Verdict.UNSUPPORTED, f"{reason}.", reason if lexical else ""))
            continue
        if verdict is not Verdict.UNSUPPORTED:
            findings.append(_Finding(evidence, verdict, f"NLI {evidence.scores.classification} met the configured threshold."))

    support = [finding for finding in findings if finding.verdict is Verdict.SUPPORTED]
    conflicts = [finding for finding in findings if finding.verdict is Verdict.CONTRADICTED]
    strongest_support = max(support, key=lambda item: item.evidence.scores.entailment, default=None)
    strongest_conflict = max(conflicts, key=lambda item: item.evidence.scores.contradiction, default=None)
    if strongest_support and strongest_conflict:
        selected = (strongest_support, strongest_conflict)
        return ClaimResult(
            claim_text, Verdict.UNSUPPORTED, "Candidate passages produce conflicting entailment and contradiction findings.",
            tuple(item.evidence.quote for item in selected), tuple(item.evidence for item in selected),
            tuple(item.rule for item in selected if item.rule),
        )
    finding = strongest_support or strongest_conflict
    if finding is None and detached:
        return ClaimResult(
            claim_text, Verdict.UNSUPPORTED, "A detached condition prevents using the passage as an unconditional rule.",
            tuple(evidence.quote for evidence in detached), tuple(detached),
        )
    if finding is None and blocked:
        finding = max(blocked, key=lambda item: max(item.evidence.scores.entailment, item.evidence.scores.contradiction))
    if finding:
        return ClaimResult(
            claim_text, finding.verdict, finding.reason,
            (finding.evidence.quote,) if finding.verdict is not Verdict.UNSUPPORTED else (),
            (finding.evidence,),
            (finding.rule,) if finding.rule else (),
        )
    evidence = max(
        (evidence for _, evidence in scored), key=lambda item: max(item.scores.entailment, item.scores.contradiction),
    )
    return ClaimResult(
        claim_text, Verdict.UNSUPPORTED, "No candidate met the entailment or contradiction threshold.",
        nli_evidence=(evidence,),
    )


def verify_semantic(
    claims: list[str], reference: list[ReferenceClause], scorer: Scorer, *, hybrid: bool,
    entailment_threshold: float, contradiction_threshold: float,
) -> list[ClaimResult]:
    groups = [[] if is_question(claim) else semantic_candidates(claim, reference) for claim in claims]
    pairs = [(candidate.quote.text, claim) for claim, candidates in zip(claims, groups) for candidate in candidates]
    scores = scorer.score(pairs) if pairs else []
    if len(scores) != len(pairs):
        raise NLIError("The model returned a different number of scores than requested pairs.")

    results = []
    offset = 0
    for claim, candidates in zip(claims, groups):
        end = offset + len(candidates)
        results.append(_decide(
            claim, candidates, scores[offset:end], _verify(claim, reference) if hybrid else None,
            entailment_threshold, contradiction_threshold,
        ))
        offset = end
    return results
