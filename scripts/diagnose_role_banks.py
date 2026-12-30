"""Diagnostic phrasing check across PrepMate role question banks (NOT an accuracy benchmark).

Evaluates each question's own `reference_answer`, an IDK refusal, and an unrelated
off-topic sentence through `PrepMateEvaluator` to spot expected concepts that trigger
false NLI contradictions, missed concept retrieval, or unexpected relevance drift due
to symbol notation or phrasing quirks.

Usage:
    PYTHONPATH=src python scripts/diagnose_role_banks.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from validate_data import load_questions  # noqa: E402

from ml_eval.evaluator import DEFAULT_ARTIFACT_DIR, PrepMateEvaluator  # noqa: E402

DEFAULT_BANK_PATHS = (
    ROOT / "data" / "processed" / "questions_sde_v1.jsonl",
    ROOT / "data" / "processed" / "questions_ai_v1.jsonl",
    ROOT / "data" / "processed" / "questions_mle_v1.jsonl",
)
DEFAULT_OUT_PATH = ROOT / "experiments" / "role_bank_nli_diagnostics.json"
OFF_TOPIC_TEXT = (
    "Yesterday afternoon I baked sourdough bread at home and watered the tomato "
    "plants on my balcony before taking a long walk in the park."
)


def diagnose_banks(
    bank_paths: tuple[Path, ...],
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> dict[str, Any]:
    evaluator = PrepMateEvaluator(artifact_dir)
    t0 = time.perf_counter()

    by_role: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "question_count": 0,
            "ref_scores": [],
            "ref_coverages": [],
            "off_topic_scores": [],
            "idk_scores": [],
            "ref_contradicted": 0,
            "ref_missing": 0,
            "ref_partial": 0,
            "ref_covered": 0,
            "off_topic_misclassified": 0,
        }
    )
    flagged_questions: list[dict[str, Any]] = []

    for bank_path in bank_paths:
        questions, errors = load_questions(bank_path)
        if errors:
            raise ValueError(f"Validation errors in {bank_path}: {errors[:3]}")

        for q in questions.values():
            role_bucket = by_role[q.role]
            role_bucket["question_count"] += 1

            ref_sig = evaluator.evaluate(q, q.reference_answer)
            off_sig = evaluator.evaluate(q, OFF_TOPIC_TEXT)
            idk_sig = evaluator.evaluate(q, "Sorry, I don't know.")

            role_bucket["ref_scores"].append(float(ref_sig.quality_score.score))
            role_bucket["ref_coverages"].append(float(ref_sig.coverage_ratio))
            role_bucket["off_topic_scores"].append(float(off_sig.quality_score.score))
            role_bucket["idk_scores"].append(float(idk_sig.quality_score.score))

            concept_map = {c.id: c.text for c in q.expected_concepts}
            problem_concepts: list[dict[str, Any]] = []
            for item in ref_sig.concept_coverage:
                role_bucket[f"ref_{item.status}"] += 1
                if item.status in {"contradicted", "missing"}:
                    problem_concepts.append(
                        {
                            "concept_id": item.concept_id,
                            "status": item.status,
                            "concept_text": concept_map[item.concept_id],
                            "entailment_prob": item.entailment_prob,
                            "contradiction_prob": item.contradiction_prob,
                            "evidence_span": item.evidence_span,
                        }
                    )

            off_issue = off_sig.relevance.label == "relevant" or off_sig.quality_score.score >= 35.0
            if off_issue:
                role_bucket["off_topic_misclassified"] += 1

            low_ref = (
                ref_sig.quality_score.score < 70.0
                or ref_sig.coverage_ratio < 0.65
                or ref_sig.relevance.label != "relevant"
            )
            if problem_concepts or low_ref or off_issue:
                flagged_questions.append(
                    {
                        "question_id": q.question_id,
                        "role": q.role,
                        "topic": q.topic,
                        "ref_score": float(ref_sig.quality_score.score),
                        "ref_coverage": float(ref_sig.coverage_ratio),
                        "ref_relevance": ref_sig.relevance.label,
                        "problem_concepts": problem_concepts,
                        "off_topic_score": float(off_sig.quality_score.score),
                        "off_topic_relevance": off_sig.relevance.label,
                    }
                )

    summary_by_role: dict[str, dict[str, Any]] = {}
    for role, vals in sorted(by_role.items()):
        n = max(vals["question_count"], 1)
        summary_by_role[role] = {
            "question_count": vals["question_count"],
            "mean_ref_score": round(sum(vals["ref_scores"]) / n, 2),
            "min_ref_score": round(min(vals["ref_scores"]), 2),
            "mean_ref_coverage": round(sum(vals["ref_coverages"]) / n, 4),
            "min_ref_coverage": round(min(vals["ref_coverages"]), 4),
            "concept_status_counts": {
                "covered": vals["ref_covered"],
                "partial": vals["ref_partial"],
                "missing": vals["ref_missing"],
                "contradicted": vals["ref_contradicted"],
            },
            "mean_off_topic_score": round(sum(vals["off_topic_scores"]) / n, 2),
            "mean_idk_score": round(sum(vals["idk_scores"]) / n, 2),
            "off_topic_misclassified": vals["off_topic_misclassified"],
        }

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "note": (
            "Diagnostic phrasing/retrieval sanity check using each question's own reference "
            "answer, off-topic text, and IDK refusal. NOT a real human accuracy benchmark."
        ),
        "model_version": evaluator.model_version,
        "elapsed_seconds": elapsed,
        "summary_by_role": summary_by_role,
        "flagged_count": len(flagged_questions),
        "flagged_questions": flagged_questions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NLI phrasing diagnostic across role banks.")
    parser.add_argument("banks", nargs="*", type=Path, help="Optional JSONL question files.")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output JSON report.")
    args = parser.parse_args()

    bank_paths = tuple(args.banks) if args.banks else DEFAULT_BANK_PATHS
    report = diagnose_banks(bank_paths, artifact_dir=args.artifact_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Diagnosed banks in {report['elapsed_seconds']}s -> {args.out}")
    print(json.dumps(report["summary_by_role"], indent=2))
    print(f"Flagged questions: {report['flagged_count']}")
    for item in report["flagged_questions"][:15]:
        print(
            f"  - {item['question_id']}: ref_score={item['ref_score']}, "
            f"cov={item['ref_coverage']}, issues={len(item['problem_concepts'])}, "
            f"off_rel={item['off_topic_relevance']} ({item['off_topic_score']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
