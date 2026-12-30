"""Tests for Phase 1.2 dataset, CSV export, agreement metrics, and group splitting."""

from __future__ import annotations

import csv
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compute_agreement import compute_agreement_metrics  # noqa: E402
from evaluate_synthetic_workbook import _summarize_group, read_xlsx_rows  # noqa: E402
from export_collection_sheet import export_blind_peer_sheet  # noqa: E402
from human_annotation_kit import (  # noqa: E402
    convert_grading_csv_to_jsonl,
    load_collection_rows,
    parse_concept_labels,
    prepare_grading_sheet,
    summarize_collection_progress,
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


def _write_minimal_xlsx(
    xlsx_path: Path, *, with_shared_strings: bool = False
) -> None:
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    workbook_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<workbook xmlns="{ns_main}" xmlns:r="{ns_rel}">'
        f'<sheets><sheet name="Data Scientist" sheetId="1" r:id="rId1"/></sheets>'
        f"</workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    if with_shared_strings:
        shared_xml = (
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<sst xmlns="{ns_main}" count="2" uniqueCount="2">'
            f"<si><t>ds_py_001</t></si><si><t>Shared answer text</t></si>"
            f"</sst>"
        )
        data_row = (
            '<row r="2">'
            '<c r="A2" t="s"><v>0</v></c>'
            '<c r="B2" t="s"><v>1</v></c>'
            '<c r="C2"><v>42</v></c>'
            "</row>"
        )
    else:
        shared_xml = ""
        data_row = (
            '<row r="2">'
            '<c r="A2" t="inlineStr"><is><t>ds_py_001</t></is></c>'
            '<c r="B2" t="inlineStr"><is><t>Inline answer text</t></is></c>'
            '<c r="C2"><v>42</v></c>'
            "</row>"
        )
    sheet_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<worksheet xmlns="{ns_main}"><sheetData>'
        '<row r="1">'
        '<c r="A1" t="inlineStr"><is><t>question_id</t></is></c>'
        '<c r="B1" t="inlineStr"><is><t>answer_text</t></is></c>'
        '<c r="C1" t="inlineStr"><is><t>duration_sec</t></is></c>'
        "</row>"
        f"{data_row}"
        '<row r="3"><c r="A3" t="inlineStr"><is><t>   </t></is></c></row>'
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        if with_shared_strings:
            zf.writestr("xl/sharedStrings.xml", shared_xml)


def test_read_xlsx_rows_inline_and_shared_strings(tmp_path: Path) -> None:
    inline_xlsx = tmp_path / "inline_only.xlsx"
    _write_minimal_xlsx(inline_xlsx, with_shared_strings=False)
    inline_sheets = read_xlsx_rows(inline_xlsx)
    assert inline_sheets == {
        "Data Scientist": [
            {
                "question_id": "ds_py_001",
                "answer_text": "Inline answer text",
                "duration_sec": "42",
            }
        ]
    }

    shared_xlsx = tmp_path / "shared_strings.xlsx"
    _write_minimal_xlsx(shared_xlsx, with_shared_strings=True)
    shared_sheets = read_xlsx_rows(shared_xlsx)
    assert shared_sheets == {
        "Data Scientist": [
            {
                "question_id": "ds_py_001",
                "answer_text": "Shared answer text",
                "duration_sec": "42",
            }
        ]
    }


def test_summarize_group_metrics() -> None:
    records = [
        {
            "score": 80.0,
            "coverage_ratio": 1.0,
            "relevance": "relevant",
            "next_move": "advance",
            "flag_count": 0,
        },
        {
            "score": 60.0,
            "coverage_ratio": 0.5,
            "relevance": "partial",
            "next_move": "clarify",
            "flag_count": 2,
        },
    ]
    summary = _summarize_group(records)
    assert summary["n"] == 2
    assert summary["mean_score"] == 70.0
    assert summary["median_score"] == 70.0
    assert summary["min_score"] == 60.0
    assert summary["max_score"] == 80.0
    assert summary["mean_coverage"] == 0.75
    assert summary["relevance_counts"] == {"partial": 1, "relevant": 1}
    assert summary["next_move_counts"] == {"advance": 1, "clarify": 1}
    assert summary["rows_with_contradiction_flag"] == 1
    assert summary["total_contradiction_flags"] == 2


def test_xlsx_collection_progress_and_prepare_grading(tmp_path: Path) -> None:
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    workbook_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<workbook xmlns="{ns_main}" xmlns:r="{ns_rel}"><sheets>'
        '<sheet name="Instructions" sheetId="1" r:id="rId1"/>'
        '<sheet name="Data Scientist" sheetId="2" r:id="rId2"/>'
        "</sheets></workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet2.xml"/>'
        "</Relationships>"
    )
    inst_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="{ns_main}"><sheetData>'
        '<row r="1"><c r="A1" t="inlineStr"><is><t>candidate_answer</t></is></c></row>'
        '<row r="2"><c r="A2" t="inlineStr"><is><t>Ignored tab text</t></is></c></row>'
        "</sheetData></worksheet>"
    )
    ds_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="{ns_main}"><sheetData>'
        '<row r="1">'
        '<c r="A1" t="inlineStr"><is><t>question_id</t></is></c>'
        '<c r="B1" t="inlineStr"><is><t>contributor_id</t></is></c>'
        '<c r="C1" t="inlineStr"><is><t>candidate_answer</t></is></c>'
        "</row>"
        '<row r="2">'
        '<c r="A2" t="inlineStr"><is><t>ds_py_001</t></is></c>'
        '<c r="B2" t="inlineStr"><is><t>peer_01</t></is></c>'
        '<c r="C2" t="inlineStr"><is><t>Lists are mutable while tuples are immutable.</t></is></c>'
        "</row>"
        '<row r="3">'
        '<c r="A3" t="inlineStr"><is><t>ds_py_001</t></is></c>'
        '<c r="B3" t="inlineStr"><is><t>user@example.com</t></is></c>'
        '<c r="C3" t="inlineStr"><is><t>   </t></is></c>'
        "</row>"
        "</sheetData></worksheet>"
    )
    xlsx_path = tmp_path / "gate.xlsx"
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", inst_xml)
        zf.writestr("xl/worksheets/sheet2.xml", ds_xml)

    rows = load_collection_rows([xlsx_path])
    assert len(rows) == 1
    assert rows[0]["question_id"] == "ds_py_001"

    questions, _ = load_questions(ROOT / "data" / "processed" / "questions_ds_v2.jsonl")
    summary = summarize_collection_progress([xlsx_path], questions)
    assert summary["total_filled_rows"] == 1
    assert summary["by_role"]["data_scientist"]["filled_rows"] == 1
    assert summary["milestones"]["blind_peer_60_ready"] is False

    out_csv = tmp_path / "grading.csv"
    count = prepare_grading_sheet([xlsx_path], questions, out_csv)
    assert count == 1
    assert out_csv.exists()


def test_synthetic_contributor_blocked_from_human_tag(tmp_path: Path) -> None:
    import pytest

    questions, _ = load_questions(ROOT / "data" / "processed" / "questions_ds_v1.jsonl")
    coll_csv = tmp_path / "synthetic_sample.csv"
    with coll_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["question_id", "contributor_id", "candidate_answer"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "question_id": "ds_py_001",
                "contributor_id": "ai_synthetic_01",
                "candidate_answer": "Lists are mutable and tuples are immutable.",
            }
        )
    grading_csv = tmp_path / "grading_syn.csv"
    prepare_grading_sheet([coll_csv], questions, grading_csv)
    rows = list(csv.DictReader(grading_csv.open("r", encoding="utf-8")))
    rows[0]["relevance_label"] = "relevant"
    rows[0]["concept_labels_json"] = "covered, covered, missing, missing"
    rows[0]["quality_score"] = "80"
    with grading_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="ai_synthetic"):
        convert_grading_csv_to_jsonl(grading_csv, questions, tmp_path / "bad.jsonl")

    syn_items = convert_grading_csv_to_jsonl(
        grading_csv, questions, tmp_path / "ok_syn.jsonl", source_type="synthetic"
    )
    assert len(syn_items) == 1
    assert syn_items[0].source_type == "synthetic"




