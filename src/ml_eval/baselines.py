"""Honest baseline estimators for Stage 1 (Phase 1.4).

These deliberately simple models establish our sanity floor before adding
pretrained transformers or NLI:
1. Relevance: Majority class, TF-IDF (answer-only) + LogisticRegression, and
   Q-A/Ref lexical overlap + IDK cue + LogisticRegression.
2. Concept coverage: Token overlap against each expected concept (cannot detect
   contradictions — exposing why lexical matching fails on swapped answers).
3. Quality score: Simple deterministic formula and Ridge Regression.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_eval.preprocess import preprocess_text
from ml_eval.schemas import LabeledAnswer, Question


def _jaccard_coverage(concept_tokens: set[str], answer_tokens: set[str]) -> float:
    if not concept_tokens:
        return 0.0
    return len(concept_tokens & answer_tokens) / len(concept_tokens)


def extract_baseline_features(
    questions: dict[str, Question],
    answers: list[LabeledAnswer],
    tfidf_vectorizer: TfidfVectorizer | None = None,
) -> tuple[np.ndarray, list[str], TfidfVectorizer]:
    """Compute cheap lexical features strictly using a vectorizer fit on train."""
    q_prep = {qid: preprocess_text(q.question_text) for qid, q in questions.items()}
    ref_prep = {qid: preprocess_text(q.reference_answer) for qid, q in questions.items()}
    c_prep = {
        qid: {c.id: preprocess_text(c.text) for c in q.expected_concepts}
        for qid, q in questions.items()
    }
    a_preps = [preprocess_text(a.candidate_answer) for a in answers]

    if tfidf_vectorizer is None:
        corpus = (
            [p.lexical_text for p in q_prep.values()]
            + [p.lexical_text for p in ref_prep.values()]
            + [p.lexical_text for p in a_preps]
        )
        tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        tfidf_vectorizer.fit(corpus)

    rows: list[list[float]] = []
    for ans, ap in zip(answers, a_preps, strict=True):
        q = questions[ans.question_id]
        qp = q_prep[ans.question_id]
        rp = ref_prep[ans.question_id]

        vec_a = tfidf_vectorizer.transform([ap.lexical_text])
        vec_q = tfidf_vectorizer.transform([qp.lexical_text])
        vec_r = tfidf_vectorizer.transform([rp.lexical_text])

        sim_q = float(cosine_similarity(vec_a, vec_q)[0, 0])
        sim_r = float(cosine_similarity(vec_a, vec_r)[0, 0])

        a_tok = set(ap.lexical_tokens)
        q_tok = set(qp.lexical_tokens)
        r_tok = set(rp.lexical_tokens)
        overlap_q = _jaccard_coverage(q_tok, a_tok)
        overlap_r = _jaccard_coverage(r_tok, a_tok)

        total_w = sum(c.weight for c in q.expected_concepts)
        weighted_cov = 0.0
        for c in q.expected_concepts:
            c_tok = set(c_prep[ans.question_id][c.id].lexical_tokens)
            weighted_cov += c.weight * _jaccard_coverage(c_tok, a_tok)
        weighted_cov /= max(total_w, 1e-6)

        rows.append(
            [
                sim_q,
                sim_r,
                overlap_q,
                overlap_r,
                weighted_cov,
                float(np.log1p(ap.word_count)),
                float(ap.is_idk_response),
                float(ap.has_negation),
            ]
        )

    names = [
        "tfidf_sim_q",
        "tfidf_sim_ref",
        "overlap_q",
        "overlap_ref",
        "keyword_concept_cov",
        "log_word_count",
        "is_idk",
        "has_negation",
    ]
    return np.asarray(rows, dtype=float), names, tfidf_vectorizer


def predict_lexical_concept_status(
    question: Question,
    candidate_answer: str,
    covered_thresh: float = 0.45,
    partial_thresh: float = 0.20,
) -> dict[str, str]:
    """Keyword-only baseline: never predicts 'contradicted'."""
    a_tok = set(preprocess_text(candidate_answer).lexical_tokens)
    out: dict[str, str] = {}
    for c in question.expected_concepts:
        c_tok = set(preprocess_text(c.text).lexical_tokens)
        ratio = _jaccard_coverage(c_tok, a_tok)
        if ratio >= covered_thresh:
            out[c.id] = "covered"
        elif ratio >= partial_thresh:
            out[c.id] = "partial"
        else:
            out[c.id] = "missing"
    return out


def make_relevance_answer_only_baseline() -> Pipeline:
    """Deliberately naive answer-only TF-IDF baseline (cannot compare to question)."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )


def make_relevance_qa_baseline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )


def make_ridge_score_baseline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=10.0)),
        ]
    )
