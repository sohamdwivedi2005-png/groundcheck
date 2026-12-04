"""Optional, local CPU inference for premise and hypothesis pairs."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from .models import NLIScores


BASE_MODEL = "cross-encoder/nli-roberta-base"
DISTIL_MODEL = "cross-encoder/nli-distilroberta-base"
MODELS = (BASE_MODEL, DISTIL_MODEL)
MODEL_REVISIONS = {
    BASE_MODEL: "1be0567456f0543475805e758725f151f283705a",
    DISTIL_MODEL: "b14d131f9d32668a5e6a982729b57ff6ed5dfcbd",
}
DEFAULT_THRESHOLD = 0.90
_NLI_LABELS = {"entailment", "neutral", "contradiction"}


class NLIError(RuntimeError):
    """The requested semantic inference could not run."""


class Scorer(Protocol):
    def score(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScores | None]: ...


def label_indices(id2label: Mapping[int | str, str]) -> dict[str, int]:
    """Validate the model configuration before interpreting any logit."""
    try:
        indices = {label.strip().casefold(): int(index) for index, label in id2label.items()}
    except (AttributeError, TypeError, ValueError) as error:
        raise NLIError("The model configuration has an invalid NLI label mapping.") from error
    if len(id2label) != 3 or indices.keys() != _NLI_LABELS or set(indices.values()) != {0, 1, 2}:
        raise NLIError("The model configuration must name all three NLI labels at distinct output indices.")
    return indices


class RobertaNLI:
    def __init__(self, model_id: str = BASE_MODEL, *, offline: bool = False):
        if model_id not in MODELS:
            raise ValueError(f"Unknown model {model_id!r}. Choose from {', '.join(MODELS)}.")
        self.model_id = model_id
        self.offline = offline
        self._resources = None

    def load(self) -> None:
        """Load once, on the first inference or an explicit evaluation warm-up."""
        if self._resources is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise NLIError("Install the optional CPU PyTorch and Transformers dependencies from the README.") from error

        options = {
            "local_files_only": self.offline, "trust_remote_code": False, "token": False,
            "revision": MODEL_REVISIONS[self.model_id],
        }
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, **options)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id, use_safetensors=True, **options,
            )
            model.to("cpu")
            model.eval()
            self._resources = torch, tokenizer, model, label_indices(model.config.id2label)
        except NLIError:
            raise
        except Exception as error:
            raise NLIError(f"Could not load {self.model_id} for local CPU inference: {error}") from error

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScores | None]:
        """Score ordered pairs in batches. None marks an overlength pair."""
        if not pairs:
            return []
        self.load()
        torch, tokenizer, model, labels = self._resources
        limit = min(512, tokenizer.model_max_length)
        results = [None] * len(pairs)
        try:
            with torch.inference_mode():
                for start in range(0, len(pairs), 8):
                    premises, hypotheses = zip(*pairs[start:start + 8])
                    encoded = tokenizer(list(premises), list(hypotheses), truncation=False, verbose=False)
                    kept = [index for index, ids in enumerate(encoded["input_ids"]) if len(ids) <= limit]
                    if not kept:
                        continue
                    features = [{key: values[index] for key, values in encoded.items()} for index in kept]
                    batch = tokenizer.pad(features, padding=True, return_tensors="pt")
                    rows = model(**batch).logits.float().softmax(dim=-1).tolist()
                    for index, row in zip(kept, rows, strict=True):
                        results[start + index] = NLIScores(**{label: row[output] for label, output in labels.items()})
        except Exception as error:
            raise NLIError(f"Local inference failed for {self.model_id}: {error}") from error
        return results
