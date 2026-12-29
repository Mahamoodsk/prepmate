"""Export CSV spreadsheets for human answer collection and blind 60-row peer grading.

Usage:
    PYTHONPATH=src python scripts/export_collection_sheet.py \
        data/processed/questions_ds_v1.jsonl \
        --answers data/processed/answers_ds_starter_v1.jsonl \
        --out-dir data/annotation
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from validate_data import load_answers, load_questions  # noqa: E402

from ml_eval.schemas import LabeledAnswer, Question  # noqa: E402


def export_human_collection_csv(
    questions: dict[str, Question],
    out_path: Path,
    answers_per_question: int = 3,
) -> int:
    """Create a blank sheet peers can open in Google Sheets/Excel to submit real answers."""
    fieldnames = [
        "question_id",
        "topic",
        "difficulty",
        "question_text",
        "contributor_id",
        "candidate_answer",
        "notes_optional",
    ]
    rows_written = 0
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for q in sorted(questions.values(), key=lambda x: (x.topic, x.question_id)):
            for _ in range(answers_per_question):
                writer.writerow(
                    {
                        "question_id": q.question_id,
                        "topic": q.topic,
                        "difficulty": q.difficulty,
                        "question_text": q.question_text,
                        "contributor_id": "",
                        "candidate_answer": "",
                        "notes_optional": "",
                    }
                )
                rows_written += 1
    return rows_written


def export_blind_peer_sheet(
    questions: dict[str, Question],
    answers: list[LabeledAnswer],
    out_path: Path,
    sample_size: int = 60,
    seed: int = 42,
) -> int:
    """Export a blind double-labeling CSV with author scores, archetype, and source stripped."""
    rng = random.Random(seed)
    pool = list(answers)
    rng.shuffle(pool)

    # Sample proportionally across relevance labels so the friend sees all 3 classes
    by_rel: dict[str, list[LabeledAnswer]] = {}
    for ans in pool:
        by_rel.setdefault(ans.relevance_label, []).append(ans)

    target_n = min(sample_size, len(pool))
    chosen: list[LabeledAnswer] = []
    if pool:
        quotas = {
            rel: max(1, round(target_n * len(items) / len(pool)))
            for rel, items in by_rel.items()
        }
        for rel, items in by_rel.items():
            chosen.extend(items[: quotas[rel]])
        chosen = chosen[:target_n]
        if len(chosen) < target_n:
            seen = {a.answer_id for a in chosen}
            chosen.extend([a for a in pool if a.answer_id not in seen][: target_n - len(chosen)])
    rng.shuffle(chosen)

    fieldnames = [
        "answer_id",
        "question_id",
        "topic",
        "question_text",
        "reference_answer",
        "expected_concepts",
        "candidate_answer",
        "peer_relevance",
        "peer_concept_labels_json",
        "peer_quality_score",
        "peer_notes",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ans in chosen:
            q = questions[ans.question_id]
            concepts_text = " | ".join(
                f"{c.id} (w={c.weight}): {c.text}" for c in q.expected_concepts
            )
            writer.writerow(
                {
                    "answer_id": ans.answer_id,
                    "question_id": q.question_id,
                    "topic": q.topic,
                    "question_text": q.question_text,
                    "reference_answer": q.reference_answer,
                    "expected_concepts": concepts_text,
                    "candidate_answer": ans.candidate_answer,
                    "peer_relevance": "",
                    "peer_concept_labels_json": "",
                    "peer_quality_score": "",
                    "peer_notes": "",
                }
            )
    return len(chosen)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export collection and blind peer grading CSVs.")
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
        help="Optional labeled answers JSONL used to generate the blind 60-row peer sheet.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/annotation"),
        help="Output directory for CSV files.",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default="answer_collection_sheet.csv",
        help="Output filename for the blank answer collection CSV.",
    )
    parser.add_argument(
        "--answers-per-question",
        type=int,
        default=3,
        help="Blank rows generated per question for peer answer collection.",
    )
    parser.add_argument("--sample-size", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    questions: dict[str, Question] = {}
    q_errors: list[str] = []
    for q_path in args.questions:
        loaded, errs = load_questions(q_path)
        q_errors.extend(errs)
        for qid, q in loaded.items():
            if qid in questions:
                q_errors.append(f"{q_path.name}: Duplicate question_id '{qid}'")
            else:
                questions[qid] = q
    if q_errors:
        print("\n".join(q_errors), file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    collection_csv = args.out_dir / args.collection_name
    n_rows = export_human_collection_csv(
        questions,
        collection_csv,
        answers_per_question=max(1, args.answers_per_question),
    )
    print(f"Wrote {n_rows} blank collection rows -> {collection_csv}")

    if args.answers is not None:
        answers, a_errors = load_answers(args.answers, questions)
        if a_errors:
            print("\n".join(a_errors), file=sys.stderr)
            return 1
        blind_csv = args.out_dir / f"peer_blind_{min(args.sample_size, len(answers))}_sheet.csv"
        n_blind = export_blind_peer_sheet(
            questions, answers, blind_csv, sample_size=args.sample_size, seed=args.seed
        )
        print(f"Wrote {n_blind} blind peer-grading rows -> {blind_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
