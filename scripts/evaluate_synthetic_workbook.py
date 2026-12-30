"""Stress-test PrepMateEvaluator across all 438 answers in the uploaded synthetic workbook.

Explicitly marks all metrics as a *synthetic cross-role stress test* (clean vs.
conversational prefix vs. truncated partial across 146 questions), NOT real human accuracy.

Reads `.xlsx` via stdlib `zipfile` + `xml.etree.ElementTree` (supports both `sharedStrings.xml`
and `inlineStr` cells without requiring `openpyxl`).

Usage:
    PYTHONPATH=src python scripts/evaluate_synthetic_workbook.py \
        /path/to/PrepMate_Data_Gate_Humanised_AI_Sample_Answers.xlsx
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from validate_data import load_questions  # noqa: E402

from ml_eval.evaluator import DEFAULT_ARTIFACT_DIR, PrepMateEvaluator  # noqa: E402
from ml_eval.schemas import Question  # noqa: E402

DEFAULT_QUESTION_FILES = (
    ROOT / "data" / "processed" / "questions_ds_v2.jsonl",
    ROOT / "data" / "processed" / "questions_sde_v1.jsonl",
    ROOT / "data" / "processed" / "questions_ai_v1.jsonl",
    ROOT / "data" / "processed" / "questions_mle_v1.jsonl",
)
DEFAULT_OUT_PATH = ROOT / "experiments" / "synthetic_workbook_stress_test.json"

_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
_MAIN_T = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def read_xlsx_rows(xlsx_path: Path) -> dict[str, list[dict[str, str]]]:
    """Read every worksheet in an .xlsx archive into dict[sheet_name, list[row_dict]]."""
    sheets: dict[str, list[dict[str, str]]] = {}
    with zipfile.ZipFile(xlsx_path) as zf:
        sst: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_root.findall("main:si", _NS):
                sst.append("".join(el.text or "" for el in si.iter(_MAIN_T)))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {el.attrib["Id"]: el.attrib["Target"] for el in rels_root}

        for sheet_el in wb_root.findall(".//main:sheet", _NS):
            title = sheet_el.attrib["name"]
            rid = sheet_el.attrib[_REL_ID]
            target = rel_map[rid].lstrip("/")
            if not target.startswith("xl/"):
                target = f"xl/{target}"
            ws_root = ET.fromstring(zf.read(target))

            raw_rows: list[dict[str, str]] = []
            for row_el in ws_root.findall(".//main:row", _NS):
                col_vals: dict[str, str] = {}
                for cell_el in row_el.findall("main:c", _NS):
                    ref = cell_el.attrib.get("r", "")
                    col_letters = "".join(ch for ch in ref if ch.isalpha())
                    cell_type = cell_el.attrib.get("t", "")
                    val_el = cell_el.find("main:v", _NS)
                    inline_el = cell_el.find("main:is", _NS)
                    if cell_type == "s" and val_el is not None and val_el.text:
                        text = sst[int(val_el.text)]
                    elif cell_type == "inlineStr" and inline_el is not None:
                        text = "".join(el.text or "" for el in inline_el.iter(_MAIN_T))
                    elif val_el is not None and val_el.text is not None:
                        text = val_el.text
                    else:
                        text = ""
                    if col_letters:
                        col_vals[col_letters] = text
                raw_rows.append(col_vals)

            if not raw_rows:
                sheets[title] = []
                continue

            header_map = {
                col: name.strip() for col, name in raw_rows[0].items() if name and name.strip()
            }
            parsed_rows: list[dict[str, str]] = []
            for r in raw_rows[1:]:
                item = {hdr: r.get(col, "") for col, hdr in header_map.items()}
                if any(v.strip() for v in item.values()):
                    parsed_rows.append(item)
            sheets[title] = parsed_rows
    return sheets


def _load_all_questions(paths: tuple[Path, ...]) -> dict[str, Question]:
    questions: dict[str, Question] = {}
    for path in paths:
        loaded, errs = load_questions(path)
        if errs:
            raise ValueError(f"Validation errors in {path}: {errs[:3]}")
        questions.update(loaded)
    return questions


def _summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [r["score"] for r in records]
    covs = [r["coverage_ratio"] for r in records]
    sorted_abs = sorted(scores)
    return {
        "n": len(records),
        "mean_score": round(statistics.mean(scores), 2),
        "median_score": round(statistics.median(scores), 2),
        "min_score": round(sorted_abs[0], 1),
        "max_score": round(sorted_abs[-1], 1),
        "mean_coverage": round(statistics.mean(covs), 4),
        "relevance_counts": dict(sorted(Counter(r["relevance"] for r in records).items())),
        "next_move_counts": dict(sorted(Counter(r["next_move"] for r in records).items())),
        "rows_with_contradiction_flag": sum(1 for r in records if r["flag_count"] > 0),
        "total_contradiction_flags": sum(r["flag_count"] for r in records),
    }


def evaluate_workbook(
    xlsx_path: Path,
    question_paths: tuple[Path, ...] = DEFAULT_QUESTION_FILES,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> dict[str, Any]:
    questions = _load_all_questions(question_paths)
    sheets = read_xlsx_rows(xlsx_path)
    evaluator = PrepMateEvaluator(artifact_dir)

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    by_qid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for sheet_name, rows in sheets.items():
        if sheet_name in {"Instructions", "Pilot Feedback"}:
            continue
        for row in rows:
            ans = (row.get("candidate_answer") or "").strip()
            if not ans:
                continue
            qid = (row.get("question_id") or "").strip()
            variant = (row.get("contributor_id") or "").strip() or "unknown"
            q = questions.get(qid)
            if q is None:
                raise ValueError(f"Sheet '{sheet_name}' references unknown question_id '{qid}'.")

            sig = evaluator.evaluate(q, ans)
            concept_text = {c.id: c.text for c in q.expected_concepts}
            flagged_details = [
                {
                    "concept_id": item.concept_id,
                    "concept_text": concept_text.get(item.concept_id, item.concept_id),
                    "contradiction_prob": item.contradiction_prob,
                    "entailment_prob": item.entailment_prob,
                    "evidence_span": item.evidence_span,
                }
                for item in sig.concept_coverage
                if item.status == "contradicted"
            ]

            rec = {
                "question_id": qid,
                "role": q.role,
                "topic": q.topic,
                "difficulty": q.difficulty,
                "variant": variant,
                "word_count": sig.structure_indicators.word_count,
                "score": float(sig.quality_score.score),
                "coverage_ratio": float(sig.coverage_ratio),
                "relevance": sig.relevance.label,
                "next_move": sig.next_move_hint.action,
                "flag_count": len(flagged_details),
                "flagged_concepts": flagged_details,
            }
            records.append(rec)
            by_qid[qid][variant] = rec

    by_variant: dict[str, Any] = {}
    for var in sorted({r["variant"] for r in records}):
        sub = [r for r in records if r["variant"] == var]
        by_variant[var] = _summarize_group(sub)

    by_role_variant: dict[str, dict[str, Any]] = {}
    for role in sorted({r["role"] for r in records}):
        by_role_variant[role] = {}
        for var in sorted({r["variant"] for r in records}):
            sub = [r for r in records if r["role"] == role and r["variant"] == var]
            if sub:
                by_role_variant[role][var] = _summarize_group(sub)

    # Controlled triplet analysis (s01 clean vs s02 prefix vs s03 truncated)
    prefix_abs_deltas: list[float] = []
    prefix_signed_deltas: list[float] = []
    prefix_outliers: list[dict[str, Any]] = []
    trunc_drops: list[float] = []
    trunc_scored_lower = 0
    trunc_total = 0

    for qid, variants in sorted(by_qid.items()):
        s1 = variants.get("ai_synthetic_01")
        s2 = variants.get("ai_synthetic_02")
        s3 = variants.get("ai_synthetic_03")
        if s1 and s2:
            diff = round(s2["score"] - s1["score"], 2)
            abs_diff = abs(diff)
            prefix_signed_deltas.append(diff)
            prefix_abs_deltas.append(abs_diff)
            prefix_outliers.append(
                {
                    "question_id": qid,
                    "role": s1["role"],
                    "s01_score": s1["score"],
                    "s02_score": s2["score"],
                    "delta_s02_minus_s01": diff,
                }
            )
        if s1 and s3:
            trunc_total += 1
            drop = round(s1["score"] - s3["score"], 2)
            trunc_drops.append(drop)
            if s3["score"] < s1["score"]:
                trunc_scored_lower += 1

    prefix_outliers.sort(key=lambda x: abs(x["delta_s02_minus_s01"]), reverse=True)
    sorted_abs = sorted(prefix_abs_deltas)
    p95_idx = min(len(sorted_abs) - 1, max(0, round(0.95 * (len(sorted_abs) - 1))))

    s01_flagged = [
        {
            "question_id": r["question_id"],
            "role": r["role"],
            "topic": r["topic"],
            "score": r["score"],
            "coverage_ratio": r["coverage_ratio"],
            "flagged_concepts": r["flagged_concepts"],
        }
        for r in records
        if r["variant"] == "ai_synthetic_01" and r["flag_count"] > 0
    ]

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "note": (
            "Synthetic workbook stress test (AI-generated fluent/prefixed/truncated triplets). "
            "NOT real human student validation; does not replace Data Gate."
        ),
        "source_workbook": xlsx_path.name,
        "model_version": evaluator.model_version,
        "total_answers_evaluated": len(records),
        "unique_questions": len(by_qid),
        "elapsed_seconds": elapsed,
        "summary_by_variant": by_variant,
        "summary_by_role_and_variant": by_role_variant,
        "triplet_diagnostics": {
            "prefix_invariance_s02_vs_s01": {
                "pairs": len(prefix_abs_deltas),
                "mean_abs_delta": round(statistics.mean(prefix_abs_deltas), 2),
                "median_abs_delta": round(statistics.median(prefix_abs_deltas), 2),
                "p95_abs_delta": round(sorted_abs[p95_idx], 2) if sorted_abs else 0.0,
                "mean_signed_delta": round(statistics.mean(prefix_signed_deltas), 2),
                "within_5_pts_pct": round(
                    100.0 * sum(1 for d in prefix_abs_deltas if d <= 5.0) / len(prefix_abs_deltas),
                    1,
                ),
                "top_5_prefix_swings": prefix_outliers[:5],
            },
            "truncation_sensitivity_s03_vs_s01": {
                "pairs": trunc_total,
                "mean_score_drop_s01_minus_s03": round(statistics.mean(trunc_drops), 2),
                "s03_lower_than_s01_count": trunc_scored_lower,
                "s03_lower_than_s01_pct": round(
                    100.0 * trunc_scored_lower / max(trunc_total, 1), 1
                ),
            },
        },
        "s01_clean_false_contradiction_count": len(s01_flagged),
        "s01_clean_false_contradictions": s01_flagged[:25],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate synthetic Data Gate Excel workbook.")
    parser.add_argument("workbook", type=Path, help="Path to filled .xlsx workbook.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output JSON report.")
    args = parser.parse_args()

    report = evaluate_workbook(args.workbook)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Evaluated {report['total_answers_evaluated']} rows across "
        f"{report['unique_questions']} questions in {report['elapsed_seconds']}s -> {args.out}"
    )
    print("\nSummary by variant:")
    print(json.dumps(report["summary_by_variant"], indent=2))
    print("\nTriplet diagnostics:")
    print(json.dumps(report["triplet_diagnostics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
