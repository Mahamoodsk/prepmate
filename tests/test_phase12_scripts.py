"""Tests for Phase 1.2 dataset, CSV export, agreement metrics, and group splitting."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compute_agreement import compute_agreement_metrics  # noqa: E402
from export_collection_sheet import export_blind_peer_sheet  # noqa: E402
from human_annotation_kit import (  # noqa: E402
    convert_grading_csv_to_jsonl,
    parse_concept_labels,
    prepare_grading_sheet,
)
from make_splits import create_group_split  # noqa: E402
from validate_data import load_answers, load_questions  # noqa: E402


def test_starter_dataset_is_valid_and_honestly_tagged() -> None:
    questions, q_err = load_questions(ROOT / "data" / "processed" / "questions_ds_v1.jsonl")
    assert q_err == []
    answers, a_err = load_answers(
        ROOT / "data" / "processed" / "answers_ds_starter_v1.jsonl", questions
    )
    assert a_err == []
    assert len(answers) == 256
    assert all(a.source_type in {"synthetic", "noisy_stt"} for a in answers)
    assert sum(1 for a in answers if a.source_type == "noisy_stt") == 32


def test_blind_peer_sheet_strips_author_labels(tmp_path: Path) -> None:
    questions, _ = load_questions(ROOT / "data" / "processed" / "questions_ds_v1.jsonl")
    answers, _ = load_answers(
        ROOT / "data" / "processed" / "answers_ds_starter_v1.jsonl", questions
    )
    out = tmp_path / "blind.csv"
    n = export_blind_peer_sheet(questions, answers, out, sample_size=20, seed=7)
    assert n == 20

    with out.open("r", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    forbidden = {"quality_score", "relevance_label", "archetype", "source_type", "concept_labels"}
    assert forbidden.isdisjoint(set(header))


def test_compute_agreement_perfect_and_partial() -> None:
    questions, _ = load_questions(ROOT / "data" / "processed" / "questions_ds_v1.jsonl")
    answers, _ = load_answers(
        ROOT / "data" / "processed" / "answers_ds_starter_v1.jsonl", questions
    )
    by_id = {a.answer_id: a for a in answers[:10]}

    perfect_rows = [
        {
            "answer_id": a.answer_id,
            "peer_relevance": a.relevance_label,
            "peer_quality_score": str(a.quality_score),
            "peer_concept_labels_json": "",
        }
        for a in by_id.values()
    ]
    res = compute_agreement_metrics(by_id, perfect_rows)
    assert res["relevance_cohen_kappa"] == 1.0
    assert res["score_mae"] == 0.0
    assert res["score_within_10_pct"] == 100.0

    noisy_rows = list(perfect_rows)
    noisy_rows[0] = {**noisy_rows[0], "peer_quality_score": str(answers[0].quality_score - 20.0)}
    res2 = compute_agreement_metrics(by_id, noisy_rows)
    assert res2["score_mae"] == 2.0
    assert res2["top_disagreements"][0][0] == 20.0


def test_group_split_disjoint_and_topic_balanced() -> None:
    questions, _ = load_questions(ROOT / "data" / "processed" / "questions_ds_v1.jsonl")
    qids = sorted(questions.keys())
    topic_map = {qid: q.topic for qid, q in questions.items()}
    split = create_group_split(qids, val_frac=0.16, test_frac=0.16, seed=42, topic_by_qid=topic_map)

    tr = set(split["train_question_ids"])
    va = set(split["val_question_ids"])
    te = set(split["test_question_ids"])
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert tr | va | te == set(qids)
    # 5 val questions and 5 test questions should span 5 distinct topics each
    assert len({topic_map[q] for q in va}) == 5
    assert len({topic_map[q] for q in te}) == 5


def test_human_annotation_kit_roundtrip_all_concept_formats(tmp_path: Path) -> None:
    questions, _ = load_questions(ROOT / "data" / "processed" / "questions_sde_v1.jsonl")
    q = questions["sde_os_001"]  # 3 concepts: c1, c2, c3
    assert parse_concept_labels('{"c1":"covered","c2":"partial","c3":"missing"}', q) == {
        "c1": "covered",
        "c2": "partial",
        "c3": "missing",
    }
    assert parse_concept_labels("c1=covered; c2=missing; c3=contradicted", q) == {
        "c1": "covered",
        "c2": "missing",
        "c3": "contradicted",
    }
    assert parse_concept_labels("covered, partial, missing", q) == {
        "c1": "covered",
        "c2": "partial",
        "c3": "missing",
    }

    collection_csv = tmp_path / "collected.csv"
    with collection_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["question_id", "contributor_id", "candidate_answer"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "question_id": "sde_os_001",
                "contributor_id": "peer_01",
                "candidate_answer": (
                    "Processes have isolated address space while threads share heap memory."
                ),
            }
        )
        writer.writerow(
            {"question_id": "sde_dbms_001", "contributor_id": "", "candidate_answer": ""}
        )

    grading_csv = tmp_path / "grading.csv"
    n_prepared = prepare_grading_sheet([collection_csv], questions, grading_csv)
    assert n_prepared == 1

    with grading_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["reference_answer"] == q.reference_answer
    rows[0]["relevance_label"] = "relevant"
    rows[0]["concept_labels_json"] = "covered, partial, missing"
    rows[0]["rubric_relevance"] = "14"
    rows[0]["rubric_concepts"] = "33"
    rows[0]["rubric_depth"] = "12"
    rows[0]["rubric_structure"] = "13"
    with grading_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    out_jsonl = tmp_path / "answers_human.jsonl"
    labeled = convert_grading_csv_to_jsonl(grading_csv, questions, out_jsonl)
    assert len(labeled) == 1
    assert labeled[0].source_type == "human"
    assert labeled[0].quality_score == 72.0
    loaded_ans, errs = load_answers(out_jsonl, questions)
    assert errs == []
    assert len(loaded_ans) == 1

