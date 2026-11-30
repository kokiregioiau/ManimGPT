import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

from manimgpt.config import ManimGPTError
from manimgpt.experts.registry import EXPERTS

FORMAT = "manimgpt-prompt-router-v1"
FEATURE_SCHEMA = "nfkc-casefold-word-unigrams-bigrams-v1"
ARTIFACT_PATH = Path("adapters", "prompt-router.json")
WORDS = re.compile(r"\b[^\W\d_]\w*\b")


def features(prompt: str) -> list[str]:
    words = WORDS.findall(unicodedata.normalize("NFKC", prompt).casefold())
    return words + [f"{left} {right}" for left, right in zip(words, words[1:])]


class PromptRouter:
    def __init__(self, payload: dict):
        if (not isinstance(payload, dict) or payload.get("format") != FORMAT
                or payload.get("feature_schema") != FEATURE_SCHEMA):
            raise ManimGPTError("Unsupported prompt router artifact format or feature schema")
        labels = payload.get("labels")
        terms = payload.get("terms")
        idf = payload.get("idf")
        weights = payload.get("coefficients")
        intercept = payload.get("intercept")
        if labels != sorted(EXPERTS) or not isinstance(terms, list) or not terms:
            raise ManimGPTError("Router artifact must contain the registered experts and a fitted vocabulary")
        if any(not isinstance(term, str) or not term for term in terms) or len(set(terms)) != len(terms):
            raise ManimGPTError("Invalid router vocabulary")

        def numeric_vector(values, length):
            return isinstance(values, list) and len(values) == length and all(
                type(value) in {float, int} and math.isfinite(value) for value in values)

        if (not numeric_vector(idf, len(terms)) or any(value <= 0 for value in idf)
                or not numeric_vector(intercept, len(labels)) or not isinstance(weights, list)
                or len(weights) != len(labels) or any(not numeric_vector(row, len(terms)) for row in weights)):
            raise ManimGPTError("Invalid TF-IDF or classifier coefficients in router artifact")

        self.labels = tuple(labels)
        self.vocabulary = {term: index for index, term in enumerate(terms)}
        self.idf = tuple(idf)
        self.coefficients = tuple(tuple(row) for row in weights)
        self.intercept = tuple(intercept)

    @classmethod
    def load(cls, path: Path):
        try:
            return cls(json.loads(path.read_bytes()))
        except FileNotFoundError as exc:
            raise ManimGPTError(f"Router weights missing at {path}. Run 'manimgpt train router'.") from exc
        except (ValueError, OverflowError) as exc:
            raise ManimGPTError(f"Could not read prompt router weights at {path}: {exc}") from exc

    def predict(self, prompt: str) -> tuple[dict[str, float], int]:
        if not prompt.strip():
            raise ManimGPTError("Provide a nonempty prompt to route")
        counts = Counter(self.vocabulary[term] for term in features(prompt) if term in self.vocabulary)
        weighted = {index: count * self.idf[index] for index, count in counts.items()}
        norm = math.sqrt(sum(weight * weight for weight in weighted.values())) or 1.0
        logits = [bias + sum(row[index] * (weight / norm) for index, weight in weighted.items())
                  for bias, row in zip(self.intercept, self.coefficients, strict=True)]
        maximum = max(logits)
        exponentials = [math.exp(logit - maximum) for logit in logits]
        total = sum(exponentials)
        return {label: value / total for label, value in zip(self.labels, exponentials, strict=True)}, len(counts)

    def route(self, prompt: str, top_k: int = 1) -> dict:
        if top_k not in {1, 2}:
            raise ManimGPTError("Prompt routing supports Top-1 and Top-2")
        probabilities, known_terms = self.predict(prompt)
        ranked = sorted(self.labels, key=lambda label: (-probabilities[label], label))
        return {"known_terms": known_terms,
                "candidates": [{"expert": label, "score": probabilities[label]} for label in ranked[:top_k]]}
