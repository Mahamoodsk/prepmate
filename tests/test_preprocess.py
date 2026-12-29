"""Unit tests for dual-track NLP preprocessing edge cases."""

from __future__ import annotations

import json
from pathlib import Path

from ml_eval.preprocess import preprocess_text

ROOT = Path(__file__).resolve().parents[1]


def test_negation_is_preserved_in_lexical_track() -> None:
    pos = preprocess_text("Tuples can be modified after creation.")
    neg = preprocess_text("Tuples cannot be modified after creation.")
    assert "cannot" in neg.lexical_tokens or "not" in neg.lexical_tokens
    assert neg.has_negation is True
    assert pos.has_negation is False


def test_contracted_negations_are_expanded_and_kept() -> None:
    res = preprocess_text("Random Forest doesn't require scaling, and it won't break.")
    assert res.negation_count >= 2
    assert "not" in res.lexical_tokens


def test_technical_tokens_survive_normalization() -> None:
    res = preprocess_text("C++ runs in O(n log n); check p-value, ROC-AUC, k-NN, and R-squared.")
    toks = set(res.lexical_tokens)
    for expected in ("cpp", "o_nlogn", "pvalue", "roc_auc", "knn", "r2"):
        assert expected in toks, f"Missing {expected} in {toks}"


def test_transformer_track_keeps_stopwords_and_punctuation() -> None:
    raw = "Overfitting means it does not generalize well, even though training accuracy is high."
    res = preprocess_text(raw)
    assert "does not" in res.transformer_text
    assert res.transformer_text.endswith(".")
    assert len(res.sentences) == 1


def test_safe_stt_cleanup_fixes_acronyms_without_breaking_verbs() -> None:
    noisy = (
        "in sequel we use k n n and rock a u c and pee value; "
        "to pulls are fixed, unlike wanting to pull data"
    )
    res = preprocess_text(noisy)
    assert "in SQL" in res.transformer_text
    assert "k-NN" in res.transformer_text
    assert "ROC-AUC" in res.transformer_text
    assert "p-value" in res.transformer_text
    assert "tuples are fixed" in res.transformer_text
    assert "wanting to pull data" in res.transformer_text


def test_fillers_and_self_correction_detected_without_counting_like_preposition() -> None:
    txt = "um basically use models like Random Forest wait no XGBoost you know"
    res = preprocess_text(txt)
    assert "um" in res.filler_tokens
    assert "basically" in res.filler_tokens
    assert "you know" in res.filler_tokens
    assert "like" not in res.filler_tokens  # comparison preposition, not filler
    assert "wait no" in res.self_correction_cues
    assert 0.0 < res.filler_rate < 1.0


def test_idk_detector_avoids_false_positive_on_real_long_answers() -> None:
    short_idk = preprocess_text("Sorry, I don't know the difference right now.")
    long_real = preprocess_text(
        "I'm not sure about every edge case of Box-Cox, but strong skewness pulls the mean "
        "away from the median and you can apply log1p or Yeo-Johnson transforms to stabilize it."
    )
    assert short_idk.is_idk_response is True
    assert long_real.is_idk_response is False


def test_all_starter_dataset_rows_preprocess_cleanly() -> None:
    path = ROOT / "data" / "processed" / "answers_ds_starter_v1.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 256
    for row in rows:
        out = preprocess_text(row["candidate_answer"])
        assert len(out.sentences) >= 1
        assert 0.0 <= out.filler_rate <= 1.0
        if row["archetype"] == "irrelevant":
            # Most irrelevant answers are short refusals/IDK; never crash on any row
            assert out.word_count >= 1
