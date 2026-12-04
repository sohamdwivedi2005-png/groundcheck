import re
from dataclasses import dataclass


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_QUESTION_END = re.compile(r"""\?["'”’)\]]*$""")
_BULLET = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
_CONJUNCTION = re.compile(r"(?:,\s*|\s+)(?:and|but)\s+", re.IGNORECASE)
_CONDITION = re.compile(r"\b(only with|only when|only after|only if|with|without|when|after|if)\s+")
_UNPARSED_SYNTAX = re.compile(
    r"\b(?:and|or|but|except|unless|only|before|subject to|provided|not|never|"
    r"always|no|if|when|after|with|without|may|must|should|can|cannot|required|prohibited)\b"
)
_WORD = r"\w+(?:-\w+)*"
_PHRASE = rf"{_WORD}(?: {_WORD})*"
_MODAL = re.compile(rf"(?P<subject>{_PHRASE}?) (?P<mode>may not|must not|may|must) (?P<action>{_PHRASE})")
_MODES = {"may": "allowed", "must": "required", "may not": "prohibited", "must not": "prohibited"}
_DURATION = re.compile(
    rf"(?P<subject>{_PHRASE}?) (?P<link>is|are|may be) (?P<action>retained|stored|kept) for "
    r"(?:(?P<bound>at most|no more than|up to|exactly) )?"
    r"(?P<value>[0-9]{1,9}) (?P<unit>minutes?|hours?|days?|weeks?|months?|years?)"
)
_REFUND = re.compile(rf"(?P<subject>{_PHRASE}?) (?:is|are) (?P<status>non-?refundable|not refundable|refundable)")
_SCHEDULE = re.compile(rf"(?P<subject>{_PHRASE}?) happen (?P<frequency>daily|weekly|monthly|quarterly|annually)")
_REQUIREMENT = re.compile(rf"(?P<subject>{_PHRASE}?) require (?P<action>{_PHRASE})")
_HYPHENS = str.maketrans({"‐": "-", "‑": "-"})


@dataclass(frozen=True)
class Rule:
    family: str
    subject: str
    action: str
    mode: str
    condition: str = ""
    condition_detail: str = ""
    quantity: int | None = None
    unit: str = ""

    @property
    def topic(self) -> tuple[str, str, str]:
        return self.family, self.subject, self.action


def split_sentences(text: str) -> list[str]:
    """Return exact sentence fragments, ignoring surrounding whitespace."""
    sentences = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Keep a quotation or a list marker inside its original line.
        body = _BULLET.sub("", line)
        if any(quote in body for quote in ('"', "“", "”")):
            sentences.append(line)
            continue
        marker = line[:len(line) - len(body)]
        parts = _SENTENCE_BOUNDARY.split(body)
        parts[0] = marker + parts[0]
        sentences.extend(parts)
    return sentences


def normalize(text: str) -> str:
    """Normalize case, whitespace and hyphen spelling while preserving word order."""
    text = _BULLET.sub("", text.strip())
    return " ".join(text.translate(_HYPHENS).casefold().split())


def is_question(text: str) -> bool:
    return bool(_QUESTION_END.search(text.rstrip()))


def parse_rule(text: str) -> Rule | None:
    body = normalize(text).removesuffix(".").removesuffix("!")
    condition = ""
    detail = ""
    marker = _CONDITION.search(body)
    if marker:
        condition = marker[1]
        detail = body[marker.end():]
        body = body[:marker.start()].rstrip()
        if not re.fullmatch(_PHRASE, detail) or _UNPARSED_SYNTAX.search(detail):
            return None

    match = _DURATION.fullmatch(body)
    if match and not _UNPARSED_SYNTAX.search(match["subject"]):
        mode = "exact"
        if match["bound"] in {"at most", "no more than", "up to"}:
            mode = "permission cap" if match["link"] == "may be" else "cap"
        elif match["link"] == "may be":
            mode = "permitted duration"
        return Rule(
            "duration", match["subject"], match["action"], mode, condition, detail,
            int(match["value"]), match["unit"].removesuffix("s"),
        )

    match = _REFUND.fullmatch(body)
    if match and not _UNPARSED_SYNTAX.search(match["subject"]):
        mode = "refundable" if match["status"] == "refundable" else "non-refundable"
        return Rule("refund status", match["subject"], "refundable", mode, condition, detail)

    match = _MODAL.fullmatch(body)
    if match and not any(_UNPARSED_SYNTAX.search(match[field]) for field in ("subject", "action")):
        return Rule("permission", match["subject"], match["action"], _MODES[match["mode"]], condition, detail)

    match = _SCHEDULE.fullmatch(body)
    if match and not _UNPARSED_SYNTAX.search(match["subject"]):
        return Rule("schedule", match["subject"], "happen", match["frequency"], condition, detail)

    match = _REQUIREMENT.fullmatch(body)
    if match and not any(_UNPARSED_SYNTAX.search(match[field]) for field in ("subject", "action")):
        return Rule("requirement", match["subject"], match["action"], "required", condition, detail)

    return None


def extract_claims(text: str) -> list[str]:
    """Split only compounds with recognizable standalone parts and clear scope."""
    claims = []
    for sentence in split_sentences(text):
        sentence = _BULLET.sub("", sentence)
        if is_question(sentence):
            claims.append(sentence)
            continue
        segments = [part.strip() for part in sentence.split(";")]
        if len(segments) == 1 or any(parse_rule(part) is None for part in segments):
            segments = [sentence]
        for segment in segments:
            parts = _CONJUNCTION.split(segment)
            if len(parts) > 1:
                rules = [parse_rule(part) for part in parts]
                if any(rule is None or rule.condition for rule in rules):
                    parts = [segment]
            for part in parts:
                if part:
                    claims.append(part if part.endswith((".", "!", "?")) else part + ".")
    return claims
