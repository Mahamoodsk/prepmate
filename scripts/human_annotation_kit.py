"""Human answer collection -> grading spreadsheet -> validated LabeledAnswer JSONL tool.

Completes PrepMate's Data Gate pipeline so student answers gathered in CSV/Google Sheets
become strict Pydantic-validated `source_type="human"` training/eval rows cleanly.

Subcommands:
1. `prepare-grading`:
   Reads completed rows (`candidate_answer` non-empty) from one or more answer collection
   CSVs (which never reveal `reference_answer` to contributors) and writes an author
   grading spreadsheet containing `reference_answer`, `expected_concepts`, and pre-seeded
   JSON concept templates + rubric columns (`relevance`, `concepts`, `depth`, `structure`).
2. `to-jsonl`:
   Reads a completed grading CSV, validates every row against `Question` and
   `LabeledAnswer` contracts (checking concept statuses and 0-100 rubric breakdown sum),
   writes validated `answers_human.jsonl`, and optionally exports a stratified blind peer
   CSV for `scripts/compute_agreement.py`.

Usage:
    PYTHONPATH=src python scripts/human_annotation_kit.py prepare-grading \
        data/annotation/answer_collection_sheet.csv \
        --questions data/processed/questions_ds_v2.jsonl \
        --out data/annotation/grading_sheet.csv

    PYTHONPATH=src python scripts/human_annotation_kit.py to-jsonl \
        data/annotation/grading_sheet.csv \
        --questions data/processed/questions_ds_v2.jsonl \
        --out data/processed/answers_human.jsonl \
        --blind-out data/annotation/peer_blind_60_human.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from export_collection_sheet import export_blind_peer_sheet  # noqa: E402
from validate_data import load_questions  # noqa: E402

from ml_eval.schemas import ConceptStatus, LabeledAnswer, Question, RubricBreakdown  # noqa: E402

VALID_STATUSES: frozenset[str] = frozenset({"covered", "partial", "missing", "contradicted"})


def _load_question_map(question_paths: list[Path]) -> dict[str, Question]:
    questions: dict[str, Question] = {}
    errors: list[str] = []
    for path in question_paths:
        loaded, errs = load_questions(path)
        errors.extend(errs)
        for qid, q in loaded.items():
            if qid in questions:
                errors.append(f"{path.name}: Duplicate question_id '{qid}'")
            else:
                questions[qid] = q
    if errors:
        raise ValueError("Invalid question bank(s):\n" + "\n".join(errors[:5]))
    return questions


def parse_concept_labels(raw: str, question: Question) -> dict[str, ConceptStatus]:
    """Parse JSON dict, `c1=covered; c2=missing` pairs, or ordered CSV statuses."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("concept_labels_json is empty.")

    expected_ids = [c.id for c in question.expected_concepts]
    parsed_raw: dict[str, str] = {}

    if text.startswith("{"):
        loaded = json.loads(text)
        if not isinstance(loaded, dict):
            raise ValueError("JSON concept labels must be an object mapping concept_id -> status.")
        parsed_raw = {str(k).strip(): str(v).strip().lower() for k, v in loaded.items()}
    elif "=" in text:
        for chunk in text.replace(",", ";").split(";"):
            part = chunk.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Expected 'cid=status' pair, got '{part}'.")
            k, v = part.split("=", 1)
            parsed_raw[k.strip()] = v.strip().lower()
    else:
        parts = [p.strip().lower() for p in text.split(",") if p.strip()]
        if len(parts) != len(expected_ids):
            raise ValueError(
                f"Ordered concept statuses count ({len(parts)}) does not match "
                f"expected concepts ({len(expected_ids)}) for {question.question_id}."
            )
        parsed_raw = dict(zip(expected_ids, parts, strict=True))

    missing = set(expected_ids) - set(parsed_raw.keys())
    unknown = set(parsed_raw.keys()) - set(expected_ids)
    if missing:
        raise ValueError(f"Missing concept IDs {sorted(missing)} for {question.question_id}.")
    if unknown:
        raise ValueError(f"Unknown concept IDs {sorted(unknown)} for {question.question_id}.")

    clean: dict[str, ConceptStatus] = {}
    for cid in expected_ids:
        status = parsed_raw[cid]
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid concept status '{status}' for {cid}; "
                f"expected one of {sorted(VALID_STATUSES)}."
            )
        clean[cid] = status  # type: ignore[assignment]
    return clean


def prepare_grading_sheet(
    collection_csvs: list[Path],
    questions: dict[str, Question],
    out_csv: Path,
    default_annotator: str = "author",
) -> int:
    """Attach reference answers + rubric columns to non-empty collected human answers."""
    per_q_counter: dict[str, int] = defaultdict(int)
    rows_to_write: list[dict[str, str]] = []

    for csv_path in collection_csvs:
        with csv_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                answer = (row.get("candidate_answer") or "").strip()
                if not answer:
                    continue
                qid = (row.get("question_id") or "").strip()
                q = questions.get(qid)
                if q is None:
                    raise ValueError(f"{csv_path.name}: Unknown question_id '{qid}'.")

                per_q_counter[qid] += 1
                answer_id = f"{qid}_h{per_q_counter[qid]:02d}"
                concepts_text = " | ".join(
                    f"{c.id} (w={c.weight}): {c.text}" for c in q.expected_concepts
                )
                template = json.dumps({c.id: "" for c in q.expected_concepts})

                rows_to_write.append(
                    {
                        "answer_id": answer_id,
                        "question_id": q.question_id,
                        "role": q.role,
                        "topic": q.topic,
                        "difficulty": q.difficulty,
                        "contributor_id": (row.get("contributor_id") or "").strip() or "student",
                        "question_text": q.question_text,
                        "reference_answer": q.reference_answer,
                        "expected_concepts": concepts_text,
                        "candidate_answer": answer,
                        "relevance_label": "",
                        "concept_labels_json": template,
                        "rubric_relevance": "",
                        "rubric_concepts": "",
                        "rubric_depth": "",
                        "rubric_structure": "",
                        "quality_score": "",
                        "annotator_id": default_annotator,
                    }
                )

    fieldnames = [
        "answer_id",
        "question_id",
        "role",
        "topic",
        "difficulty",
        "contributor_id",
        "question_text",
        "reference_answer",
        "expected_concepts",
        "candidate_answer",
        "relevance_label",
        "concept_labels_json",
        "rubric_relevance",
        "rubric_concepts",
        "rubric_depth",
        "rubric_structure",
        "quality_score",
        "annotator_id",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_to_write)
    return len(rows_to_write)


def convert_grading_csv_to_jsonl(
    grading_csv: Path,
    questions: dict[str, Question],
    out_jsonl: Path,
) -> list[LabeledAnswer]:
    """Validate graded human answers and write Pydantic-verified JSONL (`source_type='human'`)."""
    items: list[LabeledAnswer] = []
    seen_ids: set[str] = set()

    with grading_csv.open("r", encoding="utf-8") as fh:
        for row_num, row in enumerate(csv.DictReader(fh), start=2):
            answer_text = (row.get("candidate_answer") or "").strip()
            rel_raw = (row.get("relevance_label") or "").strip().lower()
            if not answer_text or not rel_raw:
                continue

            aid = (row.get("answer_id") or "").strip()
            qid = (row.get("question_id") or "").strip()
            if qid not in questions:
                raise ValueError(f"Row {row_num}: Unknown question_id '{qid}'.")
            if aid in seen_ids:
                raise ValueError(f"Row {row_num}: Duplicate answer_id '{aid}'.")
            seen_ids.add(aid)
            q = questions[qid]

            concepts = parse_concept_labels(row.get("concept_labels_json", ""), q)

            r_rel = (row.get("rubric_relevance") or "").strip()
            r_con = (row.get("rubric_concepts") or "").strip()
            r_dep = (row.get("rubric_depth") or "").strip()
            r_str = (row.get("rubric_structure") or "").strip()
            breakdown: RubricBreakdown | None = None
            if r_rel and r_con and r_dep and r_str:
                breakdown = RubricBreakdown(
                    relevance=float(r_rel),
                    concepts=float(r_con),
                    depth=float(r_dep),
                    structure=float(r_str),
                )

            q_score_raw = (row.get("quality_score") or "").strip()
            if q_score_raw:
                quality_score = float(q_score_raw)
            elif breakdown is not None:
                quality_score = breakdown.total
            else:
                raise ValueError(
                    f"Row {row_num} ({aid}): Provide quality_score or all four rubric_* subscores."
                )

            # Infer concise archetype honestly from relevance/concept labels for stratification
            if rel_raw == "irrelevant":
                archetype = "irrelevant"
            elif any(s == "contradicted" for s in concepts.values()):
                archetype = "adversarial_contradiction"
            elif rel_raw == "partial":
                archetype = "vague"
            elif all(s == "covered" for s in concepts.values()):
                archetype = "complete"
            else:
                archetype = "partial"

            annotator = (row.get("annotator_id") or "").strip() or "author"
            labeled = LabeledAnswer(
                answer_id=aid,
                question_id=qid,
                candidate_answer=answer_text,
                archetype=archetype,  # type: ignore[arg-type]
                source_type="human",
                twin_of_id=None,
                relevance_label=rel_raw,  # type: ignore[arg-type]
                concept_labels=concepts,
                quality_score=quality_score,
                rubric_breakdown=breakdown,
                annotator_id=annotator,
                rubric_version="v1.0",
            )
            items.append(labeled)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(x.model_dump_json() for x in items) + "\n", encoding="utf-8")
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="PrepMate Data Gate human annotation utilities.")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser(
        "prepare-grading",
        help="Attach reference answers & rubric columns to filled answer collection CSVs.",
    )
    prep.add_argument("collection_csvs", nargs="+", type=Path)
    prep.add_argument("--questions", nargs="+", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--annotator", type=str, default="author")

    conv = sub.add_parser(
        "to-jsonl",
        help="Validate graded CSV into human LabeledAnswer JSONL + optional blind peer sheet.",
    )
    conv.add_argument("grading_csv", type=Path)
    conv.add_argument("--questions", nargs="+", type=Path, required=True)
    conv.add_argument("--out", type=Path, required=True)
    conv.add_argument("--blind-out", type=Path, default=None)
    conv.add_argument("--sample-size", type=int, default=60)
    conv.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    questions = _load_question_map(args.questions)

    if args.command == "prepare-grading":
        count = prepare_grading_sheet(
            args.collection_csvs,
            questions,
            args.out,
            default_annotator=args.annotator,
        )
        print(f"Prepared {count} grading row(s) -> {args.out}")
        return 0

    items = convert_grading_csv_to_jsonl(args.grading_csv, questions, args.out)
    print(f"Validated and wrote {len(items)} human LabeledAnswer row(s) -> {args.out}")
    if args.blind_out is not None and items:
        n_blind = export_blind_peer_sheet(
            questions, items, args.blind_out, sample_size=args.sample_size, seed=args.seed
        )
        print(f"Exported {n_blind} blind peer-grading row(s) -> {args.blind_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
