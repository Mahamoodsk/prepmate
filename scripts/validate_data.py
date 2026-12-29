"""Validate PrepMate JSONL question and answer datasets against Pydantic contracts.

Usage:
    python scripts/validate_data.py data/processed/questions_ds_v1.jsonl
    python scripts/validate_data.py data/processed/questions_ds_v1.jsonl \\
        --answers data/processed/answers_ds_v1.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from ml_eval.schemas import LabeledAnswer, Question


def load_questions(path: Path) -> tuple[dict[str, Question], list[str]]:
    """Load and validate a questions JSONL file."""
    questions: dict[str, Question] = {}
    errors: list[str] = []

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                q = Question.model_validate_json(line)
            except ValidationError as exc:
                errors.append(f"{path.name}:{line_no}: {exc}")
                continue
            if q.question_id in questions:
                errors.append(f"{path.name}:{line_no}: Duplicate question_id '{q.question_id}'")
                continue
            questions[q.question_id] = q

    return questions, errors


def load_answers(
    path: Path, questions: dict[str, Question]
) -> tuple[list[LabeledAnswer], list[str]]:
    """Load and validate a labeled answers JSONL file with referential checks."""
    answers: list[LabeledAnswer] = []
    by_id: dict[str, LabeledAnswer] = {}
    errors: list[str] = []

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                ans = LabeledAnswer.model_validate_json(line)
            except (ValidationError, json.JSONDecodeError) as exc:
                errors.append(f"{path.name}:{line_no}: {exc}")
                continue

            if ans.answer_id in by_id:
                errors.append(f"{path.name}:{line_no}: Duplicate answer_id '{ans.answer_id}'")
                continue

            q = questions.get(ans.question_id)
            if q is None:
                errors.append(
                    f"{path.name}:{line_no}: Unknown question_id '{ans.question_id}'"
                )
                continue

            valid_concepts = {c.id for c in q.expected_concepts}
            unknown_concepts = set(ans.concept_labels.keys()) - valid_concepts
            if unknown_concepts:
                errors.append(
                    f"{path.name}:{line_no}: Unknown concept_ids {sorted(unknown_concepts)} "
                    f"for question '{ans.question_id}'"
                )
                continue

            by_id[ans.answer_id] = ans
            answers.append(ans)

    # Check noisy_stt twin references after reading all rows
    for ans in answers:
        if ans.twin_of_id is not None:
            twin = by_id.get(ans.twin_of_id)
            if twin is None:
                errors.append(
                    f"{path.name}: answer '{ans.answer_id}' references missing "
                    f"twin_of_id '{ans.twin_of_id}'"
                )
            elif twin.question_id != ans.question_id:
                errors.append(
                    f"{path.name}: answer '{ans.answer_id}' twin '{ans.twin_of_id}' "
                    f"belongs to different question '{twin.question_id}'"
                )

    return answers, errors


def print_summary(questions: dict[str, Question], answers: list[LabeledAnswer]) -> None:
    """Print concise dataset distribution stats."""
    q_list = list(questions.values())
    print(f"Questions validated: {len(q_list)}")
    print("  By role:      ", dict(sorted(Counter(q.role for q in q_list).items())))
    print("  By topic:     ", dict(sorted(Counter(q.topic for q in q_list).items())))
    print("  By difficulty:", dict(sorted(Counter(q.difficulty for q in q_list).items())))
    print("  By source:    ", dict(sorted(Counter(q.source for q in q_list).items())))
    total_concepts = sum(len(q.expected_concepts) for q in q_list)
    avg_concepts = total_concepts / max(len(q_list), 1)
    print(f"  Total expected concepts: {total_concepts} (avg {avg_concepts:.2f}/q)")

    if answers:
        print(f"\nAnswers validated: {len(answers)}")
        print("  By archetype: ", dict(sorted(Counter(a.archetype for a in answers).items())))
        print("  By source:    ", dict(sorted(Counter(a.source_type for a in answers).items())))
        print("  By relevance: ", dict(sorted(Counter(a.relevance_label for a in answers).items())))


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate PrepMate JSONL datasets.")
    parser.add_argument(
        "questions",
        nargs="+",
        type=Path,
        help="Path(s) to questions JSONL file(s).",
    )
    parser.add_argument(
        "--answers",
        type=Path,
        default=None,
        help="Optional path to labeled answers JSONL file.",
    )
    args = parser.parse_args()

    questions: dict[str, Question] = {}
    errors: list[str] = []
    seen_texts: dict[str, str] = {}
    for q_path in args.questions:
        loaded, q_errors = load_questions(q_path)
        errors.extend(q_errors)
        for qid, q in loaded.items():
            if qid in questions:
                errors.append(f"{q_path.name}: Duplicate question_id '{qid}' across files")
                continue
            norm = q.question_text.strip().lower()
            if norm in seen_texts:
                errors.append(
                    f"{q_path.name}: Duplicate question_text for '{qid}' "
                    f"(already used by '{seen_texts[norm]}')"
                )
            else:
                seen_texts[norm] = qid
            questions[qid] = q

    answers: list[LabeledAnswer] = []
    if args.answers is not None:
        answers, ans_errors = load_answers(args.answers, questions)
        errors.extend(ans_errors)

    if errors:
        print(f"VALIDATION FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print_summary(questions, answers)
    print("\nVALIDATION PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
