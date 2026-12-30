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
import subprocess
import sys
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

from export_collection_sheet import export_blind_peer_sheet  # noqa: E402
from validate_data import load_questions  # noqa: E402

from ml_eval.schemas import (  # noqa: E402
    ConceptStatus,
    LabeledAnswer,
    Question,
    RubricBreakdown,
    SourceType,
)

VALID_STATUSES: frozenset[str] = frozenset({"covered", "partial", "missing", "contradicted"})
NON_COLLECTION_SHEETS: frozenset[str] = frozenset({"Instructions", "Pilot Feedback"})
DEFAULT_DATA_GATE_SPREADSHEET_ID = "1e83tRbWAh8yV37E3fjefH0UGTyyMLTJKieqkLM-mw9k"
DEFAULT_QUESTION_BANKS = (
    ROOT / "data" / "processed" / "questions_ds_v2.jsonl",
    ROOT / "data" / "processed" / "questions_sde_v1.jsonl",
    ROOT / "data" / "processed" / "questions_ai_v1.jsonl",
    ROOT / "data" / "processed" / "questions_mle_v1.jsonl",
)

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


def load_collection_rows(inputs: list[Path]) -> list[dict[str, str]]:
    """Load non-empty collected answer rows from CSV files or multi-tab .xlsx workbooks."""
    collected: list[dict[str, str]] = []
    for path in inputs:
        if path.suffix.lower() == ".xlsx":
            sheets = read_xlsx_rows(path)
            for sheet_name, rows in sheets.items():
                if sheet_name in NON_COLLECTION_SHEETS:
                    continue
                for row in rows:
                    if (row.get("candidate_answer") or "").strip():
                        collected.append(row)
        else:
            with path.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if (row.get("candidate_answer") or "").strip():
                        collected.append(row)
    return collected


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

    for row in load_collection_rows(collection_csvs):
        answer = (row.get("candidate_answer") or "").strip()
        if not answer:
            continue
        qid = (row.get("question_id") or "").strip()
        q = questions.get(qid)
        if q is None:
            raise ValueError(f"Unknown question_id '{qid}' in collection input.")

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
    source_type: SourceType = "human",
) -> list[LabeledAnswer]:
    """Validate graded answers and write Pydantic-verified JSONL (default source_type='human')."""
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
            contrib = (row.get("contributor_id") or "").strip()
            if source_type == "human" and contrib.lower().startswith("ai_synthetic"):
                raise ValueError(
                    f"Row {row_num} ({aid}): contributor_id '{contrib}' starts with "
                    "'ai_synthetic'; refusing to tag AI-generated text as source_type='human'."
                )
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
                source_type=source_type,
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


def summarize_collection_progress(
    collection_inputs: list[Path],
    questions: dict[str, Question],
) -> dict[str, Any]:
    """Summarize filled human answer coverage, anonymous IDs, and Data Gate readiness."""
    rows = load_collection_rows(collection_inputs)
    bank_by_role = Counter(q.role for q in questions.values())
    filled_by_role: Counter[str] = Counter()
    qids_by_role: dict[str, set[str]] = defaultdict(set)
    contribs_by_role: dict[str, set[str]] = defaultdict(set)
    all_contribs: set[str] = set()
    unknown_qids: list[str] = []
    pii_warnings: list[str] = []

    for row in rows:
        qid = (row.get("question_id") or "").strip()
        q = questions.get(qid)
        if q is None:
            unknown_qids.append(qid)
            continue
        contrib = (row.get("contributor_id") or "").strip() or "unspecified"
        if "@" in contrib:
            pii_warnings.append(f"{qid}: contributor_id looks like email ('{contrib}')")
        filled_by_role[q.role] += 1
        qids_by_role[q.role].add(qid)
        contribs_by_role[q.role].add(contrib)
        all_contribs.add(contrib)

    by_role: dict[str, dict[str, Any]] = {}
    for role in sorted(bank_by_role):
        by_role[role] = {
            "filled_rows": int(filled_by_role[role]),
            "questions_with_answers": len(qids_by_role[role]),
            "bank_questions": int(bank_by_role[role]),
            "unique_contributors": len(contribs_by_role[role]),
        }

    ds_stats = by_role.get("data_scientist", {})
    total_filled = sum(filled_by_role.values())
    return {
        "total_filled_rows": int(total_filled),
        "unique_contributors": len(all_contribs),
        "by_role": by_role,
        "unknown_question_ids": sorted(set(unknown_qids)),
        "pii_id_warnings": pii_warnings[:10],
        "milestones": {
            "ds_minimum_120_rows_30_questions": (
                ds_stats.get("filled_rows", 0) >= 120
                and ds_stats.get("questions_with_answers", 0) >= 30
            ),
            "blind_peer_60_ready": total_filled >= 60,
            "full_multi_role_300_ready": total_filled >= 300,
        },
    }


def pull_gsheet_workbook(
    out_xlsx: Path,
    spreadsheet_id: str = DEFAULT_DATA_GATE_SPREADSHEET_ID,
) -> Path:
    """Export the live PrepMate Data Gate Google Sheet as an .xlsx workbook via gsheets."""
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gsheets",
        "readonly",
        "export",
        spreadsheet_id,
        str(out_xlsx),
        "--format",
        "xlsx",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"gsheets export failed (code {proc.returncode}): {proc.stderr or proc.stdout}"
        )
    return out_xlsx


def main() -> int:
    parser = argparse.ArgumentParser(description="PrepMate Data Gate human annotation utilities.")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser(
        "prepare-grading",
        help="Attach reference answers & rubric columns to filled answer collection CSVs/.xlsx.",
    )
    prep.add_argument("collection_csvs", nargs="+", type=Path)
    prep.add_argument("--questions", nargs="+", type=Path, default=list(DEFAULT_QUESTION_BANKS))
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--annotator", type=str, default="author")

    conv = sub.add_parser(
        "to-jsonl",
        help="Validate graded CSV into LabeledAnswer JSONL + optional blind peer sheet.",
    )
    conv.add_argument("grading_csv", type=Path)
    conv.add_argument("--questions", nargs="+", type=Path, default=list(DEFAULT_QUESTION_BANKS))
    conv.add_argument("--out", type=Path, required=True)
    conv.add_argument("--blind-out", type=Path, default=None)
    conv.add_argument("--sample-size", type=int, default=60)
    conv.add_argument("--seed", type=int, default=42)
    conv.add_argument("--source-type", choices=("human", "synthetic"), default="human")

    stat = sub.add_parser(
        "sheet-status",
        help="Summarize filled answer counts per role & Data Gate readiness from CSVs/.xlsx.",
    )
    stat.add_argument("collection_inputs", nargs="+", type=Path)
    stat.add_argument("--questions", nargs="+", type=Path, default=list(DEFAULT_QUESTION_BANKS))

    pull = sub.add_parser(
        "pull-sheet",
        help="Export the live Google Sheet via `gsheets` to .xlsx and report collection status.",
    )
    pull.add_argument("--sheet-id", type=str, default=DEFAULT_DATA_GATE_SPREADSHEET_ID)
    pull.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "annotation" / "live_data_gate.xlsx",
    )
    pull.add_argument("--questions", nargs="+", type=Path, default=list(DEFAULT_QUESTION_BANKS))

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

    if args.command == "sheet-status":
        report = summarize_collection_progress(args.collection_inputs, questions)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "pull-sheet":
        xlsx_path = pull_gsheet_workbook(args.out, spreadsheet_id=args.sheet_id)
        report = summarize_collection_progress([xlsx_path], questions)
        print(f"Exported live Google Sheet -> {xlsx_path}")
        print(json.dumps(report, indent=2))
        return 0

    items = convert_grading_csv_to_jsonl(
        args.grading_csv, questions, args.out, source_type=args.source_type
    )
    print(f"Validated and wrote {len(items)} {args.source_type} LabeledAnswer row(s) -> {args.out}")
    if args.blind_out is not None and items:
        n_blind = export_blind_peer_sheet(
            questions, items, args.blind_out, sample_size=args.sample_size, seed=args.seed
        )
        print(f"Exported {n_blind} blind peer-grading row(s) -> {args.blind_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
