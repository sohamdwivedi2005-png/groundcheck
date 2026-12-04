from itertools import combinations
from typing import TYPE_CHECKING

from .models import ClaimResult, Verdict
from .nli import DEFAULT_THRESHOLD
from .parsing import Rule, extract_claims, parse_rule
from .retrieval import ReferenceClause, reference_clauses, retrieve_evidence

if TYPE_CHECKING:
    from .nli import Scorer


MODES = ("lexical", "semantic", "hybrid")
_CAP_MODES = {"cap", "permission cap"}


def _scope(rule: Rule) -> tuple[str, str]:
    return rule.condition, rule.condition_detail


def _compare(policy: Rule, claim: Rule) -> tuple[Verdict, str] | None:
    """Compare two rules on the same topic, returning only decisive findings."""
    if _scope(policy) != _scope(claim):
        if (
            policy.family == "permission"
            and policy.mode == "allowed"
            and policy.condition == "only with"
            and claim.mode in {"allowed", "required"}
            and claim.condition == "without"
            and policy.condition_detail == claim.condition_detail
        ):
            return (
                Verdict.CONTRADICTED,
                f"The policy requires {policy.condition_detail}. The claim says the action is allowed without it.",
            )
        return None

    if policy == claim:
        return Verdict.SUPPORTED, "The policy states the same rule, including any quantity and condition."

    if policy.family == "permission" and "prohibited" in {policy.mode, claim.mode}:
        return Verdict.CONTRADICTED, "The policy and claim give opposite permission for the same action and scope."

    if policy.family == "refund status":
        return Verdict.CONTRADICTED, "The policy gives the opposite refund status for the same subject and scope."

    if policy.quantity is None or claim.quantity is None or policy.unit != claim.unit:
        return None
    if claim.mode == "cap":
        if policy.mode in {"exact", "cap"} and policy.quantity <= claim.quantity:
            return Verdict.SUPPORTED, "The policy's duration is within the claimed upper bound."
        if policy.mode in _CAP_MODES:
            return None
    if (
        (policy.mode == claim.mode == "exact" and policy.quantity != claim.quantity)
        or (policy.mode in _CAP_MODES and claim.quantity > policy.quantity)
        or (claim.mode in _CAP_MODES and policy.mode == "exact" and policy.quantity > claim.quantity)
    ):
        return (
            Verdict.CONTRADICTED,
            f"The policy number is {policy.quantity} and the claim number is {claim.quantity}, "
            f"both in {policy.unit}s. These quantities conflict.",
        )
    return None


def _conflict(left: Rule, right: Rule) -> bool:
    if (
        left.family == "permission"
        and (not left.condition or not right.condition)
        and (left.mode == "prohibited") != (right.mode == "prohibited")
    ):
        return True
    return any(
        decision is not None and decision[0] is Verdict.CONTRADICTED
        for decision in (_compare(left, right), _compare(right, left))
    )


def _verify(claim_text: str, reference: list[ReferenceClause]) -> ClaimResult:
    claim = parse_rule(claim_text)
    if claim is None:
        return ClaimResult(claim_text, Verdict.UNSUPPORTED, "The claim could not be parsed as a single known rule.")

    candidates = retrieve_evidence(claim, reference)
    if not candidates:
        return ClaimResult(claim_text, Verdict.UNSUPPORTED, "No reference clause matches the subject and action or property.")

    quotes = tuple(candidate.quote for candidate in candidates)
    rules = [(candidate.rule, candidate.quote) for candidate in candidates if candidate.rule is not None]
    if len(rules) != len(candidates):
        return ClaimResult(
            claim_text, Verdict.UNSUPPORTED,
            "Potentially relevant reference text could not be parsed. The applicable rule is uncertain.",
            quotes,
            deterministic_rules=("Unresolved same-topic reference text",),
        )

    for (left, left_quote), (right, right_quote) in combinations(rules, 2):
        if _scope(claim) in {_scope(left), _scope(right)} and _conflict(left, right):
            return ClaimResult(
                claim_text, Verdict.UNSUPPORTED, "Reference rules conflict for this claim's scope.",
                (left_quote, right_quote),
                deterministic_rules=("Conflicting same-topic policy rules",),
            )

    for rule, quote in rules:
        decision = _compare(rule, claim)
        if decision is None:
            continue
        verdict, reason = decision
        if verdict is Verdict.SUPPORTED and not claim.condition and any(
            other.condition for other, _ in rules
        ):
            return ClaimResult(
                claim_text, Verdict.UNSUPPORTED,
                "The reference also gives a condition for this topic. The broader scope is uncertain.",
                quotes,
                deterministic_rules=("Unresolved eligibility scope",),
            )
        return ClaimResult(claim_text, verdict, reason, (quote,))

    if all(_scope(rule) != _scope(claim) for rule, _ in rules):
        reason = "The reference condition differs from the claim's condition or is missing from the claim."
    elif claim.quantity is not None:
        reason = "The reference does not establish the claimed number, unit, or kind of limit."
    else:
        reason = "The matching reference topic does not establish the claim's stated rule."
    return ClaimResult(claim_text, Verdict.UNSUPPORTED, reason, quotes)


def check(
    reference_text: str, answer_text: str, *,
    mode: str = "lexical", scorer: "Scorer | None" = None,
    entailment_threshold: float = DEFAULT_THRESHOLD, contradiction_threshold: float = DEFAULT_THRESHOLD,
) -> list[ClaimResult]:
    """Check each extracted claim against a plain-text policy."""
    if not isinstance(reference_text, str) or not isinstance(answer_text, str):
        raise TypeError("reference_text and answer_text must be strings")
    if mode not in MODES:
        raise ValueError(f"Unknown verification mode: {mode}")
    if not (0 < entailment_threshold <= 1 and 0 < contradiction_threshold <= 1):
        raise ValueError("NLI thresholds must be greater than 0 and at most 1.")
    claims = extract_claims(answer_text)
    if not claims:
        return []
    if not reference_text.strip():
        return [
            ClaimResult(claim, Verdict.UNSUPPORTED, "The reference is empty, so there is no evidence.")
            for claim in claims
        ]
    reference = reference_clauses(reference_text)
    if mode == "lexical":
        return [_verify(claim, reference) for claim in claims]

    from .nli import RobertaNLI
    from .semantic import verify_semantic

    return verify_semantic(
        claims, reference, scorer if scorer is not None else RobertaNLI(), hybrid=mode == "hybrid",
        entailment_threshold=entailment_threshold, contradiction_threshold=contradiction_threshold,
    )
