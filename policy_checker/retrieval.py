import re
from dataclasses import dataclass

from .models import EvidenceQuote
from .parsing import Rule, is_question, normalize, parse_rule, split_sentences


_SEARCH_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_STOP_WORDS = set("a an and are as at be by can for from had has have if in is it may must of on or that the to was were will with".split())
_DETACHED = re.compile(r"^(?:only (?:if|when|with|after|before|for)|unless|except|subject to|provided that)\b")
_INDEPENDENT_MODAL = re.compile(r"\b(?:may|must|shall|can|should|will)\b")


@dataclass(frozen=True)
class ReferenceClause:
    quote: EvidenceQuote
    rule: Rule | None
    has_detached_condition: bool = False


def reference_clauses(text: str) -> list[ReferenceClause]:
    clauses = []
    line_start = span_start = 0
    previous_line = None
    for line_number, line in enumerate(text.splitlines(keepends=True), 1):
        cursor = 0
        for sentence in split_sentences(line):
            start = line.index(sentence, cursor)
            cursor = start + len(sentence)
            if is_question(sentence):
                previous_line = None
                continue
            normalized = normalize(sentence)
            if (
                previous_line in (line_number, line_number - 1)
                and _DETACHED.match(normalized)
                and not _INDEPENDENT_MODAL.search(normalized)
            ):
                # Preserve the source slice, including the original separator.
                quote = EvidenceQuote(text[span_start:line_start + cursor], clauses[-1].quote.line)
                clauses[-1] = ReferenceClause(quote, None, has_detached_condition=True)
            else:
                span_start = line_start + start
                clauses.append(ReferenceClause(EvidenceQuote(sentence, line_number), parse_rule(sentence)))
            previous_line = line_number
        line_start += len(line)
    return clauses


def retrieve_evidence(claim: Rule, reference: list[ReferenceClause]) -> list[ReferenceClause]:
    """Find every rule on the same topic and flag unparsed text that may qualify it."""
    subject = re.escape(claim.subject)
    action = re.escape(claim.action)
    topic_hint = re.compile(rf"\b{subject}\b.*\b{action}\b")
    matches = []
    for clause in reference:
        if clause.rule is not None:
            if clause.rule.topic == claim.topic:
                matches.append(clause)
        elif topic_hint.search(normalize(clause.quote.text)):
            # A topic hint can make a verdict uncertain. It cannot prove a claim.
            matches.append(clause)
    return matches


def shared_terms(claim: str, passage: str) -> set[str]:
    return (
        set(_SEARCH_WORD.findall(normalize(claim)))
        & set(_SEARCH_WORD.findall(normalize(passage)))
    ) - _STOP_WORDS


def semantic_candidates(claim_text: str, reference: list[ReferenceClause]) -> list[ReferenceClause]:
    """Scan short references in full and shortlist longer ones without merging clauses."""
    if len(reference) <= 24:
        return reference
    claim = parse_rule(claim_text)
    exact = retrieve_evidence(claim, reference) if claim else []
    remaining = [
        (len(shared_terms(claim_text, clause.quote.text)), clause) for clause in reference
        if clause not in exact
    ]
    remaining.sort(key=lambda item: item[0], reverse=True)
    return exact + [clause for overlap, clause in remaining[:12] if overlap]
