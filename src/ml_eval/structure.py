"""Deterministic, objective text-structure indicators (Phase 1.6).

Important design rule: these features measure observable *text structure* only
(directness, example cues, length, repetition, filler rate). They never claim
to measure psychological confidence, honesty, or personality.
"""

from __future__ import annotations

import re
from collections import Counter

from ml_eval.preprocess import PreprocessedText
from ml_eval.schemas import StructureIndicators

EXAMPLE_CUE_PATTERN = re.compile(
    r"\b("
    r"for example|for instance|e\.g\.|such as|suppose|imagine|"
    r"cancer screening|spam|fraud|coordinates|negative ages|"
    r"like random forest|like xgboost|like 1[,\s]+1[,\s]+3|"
    r"when you have|in practice"
    r")\b",
    re.IGNORECASE,
)


def compute_repetition_ratio(lexical_tokens: list[str]) -> float:
    """Fraction of repeated content bigrams (or unigrams for very short texts)."""
    if len(lexical_tokens) <= 3:
        return 0.0
    if len(lexical_tokens) >= 6:
        bigrams = [
            (lexical_tokens[i], lexical_tokens[i + 1]) for i in range(len(lexical_tokens) - 1)
        ]
        counts = Counter(bigrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        return round(min(1.0, repeated / max(len(bigrams), 1)), 4)
    counts_u = Counter(lexical_tokens)
    repeated_u = sum(c - 1 for c in counts_u.values() if c > 1)
    return round(min(1.0, repeated_u / max(len(lexical_tokens), 1)), 4)


def has_concrete_example(transformer_text: str) -> bool:
    return bool(EXAMPLE_CUE_PATTERN.search(transformer_text))


def build_structure_indicators(
    prep: PreprocessedText,
    addresses_question: bool,
) -> StructureIndicators:
    return StructureIndicators(
        addresses_question=addresses_question,
        has_example=has_concrete_example(prep.transformer_text),
        word_count=prep.word_count,
        repetition_ratio=compute_repetition_ratio(prep.lexical_tokens),
        filler_rate=prep.filler_rate,
    )
