"""End-to-end contract test for the packaged PrepMateEvaluator (skips if artifacts absent)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / "v1"
sys.path.insert(0, str(ROOT / "scripts"))

from validate_data import load_questions  # noqa: E402

from ml_eval.evaluator import PrepMateEvaluator  # noqa: E402
from ml_eval.schemas import EvaluationSignal  # noqa: E402


@pytest.mark.skipif(
    not (ARTIFACT_DIR / "metadata.json").exists(),
    reason="Stage 1 artifacts not built yet (run scripts/train_stage1.py).",
)
def test_packaged_evaluator_contract_and_sanity() -> None:
    questions, _ = load_questions(ROOT / "data" / "processed" / "questions_ds_v1.jsonl")
    q = questions["ds_py_001"]
    ev = PrepMateEvaluator(ARTIFACT_DIR)

    good = ev.evaluate(
        q,
        "Lists are mutable and can be modified in place for dynamic collections. "
        "Tuples are immutable, great for fixed records, and usable as dict keys if hashable.",
    )
    idk = ev.evaluate(q, "Sorry, I don't know.")
    wrong = ev.evaluate(
        q,
        "Tuples are mutable collections you freely modify, while lists are immutable "
        "and used as dictionary keys.",
    )

    assert isinstance(good, EvaluationSignal)
    assert isinstance(idk, EvaluationSignal)
    assert isinstance(wrong, EvaluationSignal)
    # Round-trip strict JSON contract check
    assert EvaluationSignal.model_validate_json(good.model_dump_json()) == good
    assert good.quality_score.score > idk.quality_score.score
    assert good.quality_score.score > wrong.quality_score.score
    assert idk.relevance.label == "irrelevant"
    assert idk.next_move_hint.action == "scaffold"
