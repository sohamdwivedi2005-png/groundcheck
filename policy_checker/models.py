from dataclasses import dataclass
from enum import Enum


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"


@dataclass(frozen=True)
class EvidenceQuote:
    text: str
    line: int


@dataclass(frozen=True)
class NLIScores:
    entailment: float
    neutral: float
    contradiction: float

    @property
    def classification(self) -> str:
        scores = (("entailment", self.entailment), ("neutral", self.neutral), ("contradiction", self.contradiction))
        highest = max(score for _, score in scores)
        winners = [label for label, score in scores if score == highest]
        return winners[0] if len(winners) == 1 else "neutral"


@dataclass(frozen=True)
class NLIEvidence:
    quote: EvidenceQuote
    scores: NLIScores


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: Verdict
    reason: str
    evidence_quotes: tuple[EvidenceQuote, ...] = ()
    nli_evidence: tuple[NLIEvidence, ...] = ()
    deterministic_rules: tuple[str, ...] = ()

    @property
    def evidence(self) -> str | None:
        """The first exact reference quote, if any."""
        return self.evidence_quotes[0].text if self.evidence_quotes else None
