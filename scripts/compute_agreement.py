"""Compute inter-annotator agreement between author labels and a blind peer CSV.

Metrics reported:
- Relevance: Cohen's kappa and raw exact agreement (%)
- Quality score (0-100): MAE, RMSE, Spearman rank correlation, and % within +-10 points
- Concept labels (if filled): Cohen's kappa across aligned (answer_id, concept_id) pairs
- Top disagreements: largest |author_score - peer_score| rows to refine the rubric

Usage:
    PYTHONPATH=src python scripts/compute_agreement.py \
        data/processed/questions_ds_v1.jsonl \
        data/processed/answers_ds_starter_v1.jsonl \
        data/annotation/peer_blind_60_completed.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from validate_data import load_answers, load_questions  # noqa: E402


def compute_agreement_metrics(
    author_by_id: dict[str, Any],
    peer_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Compare aligned author LabeledAnswer objects with completed peer CSV rows."""
    rel_author: list[str] = []
    rel_peer: list[str] = []
    score_author: list[float] = []
    score_peer: list[float] = []
    concept_author: list[str] = []
    concept_peer: list[str] = []
    disagreements: list[tuple[float, str, float, float, str, str]] = []

    for row in peer_rows:
        aid = row.get("answer_id", "").strip()
        if aid not in author_by_id:
            continue
        ans = author_by_id[aid]
        p_rel = row.get("peer_relevance", "").strip().lower()
        p_score_raw = row.get("peer_quality_score", "").strip()
        if not p_rel or not p_score_raw:
            continue

        p_score = float(p_score_raw)
        rel_author.append(ans.relevance_label)
        rel_peer.append(p_rel)
        score_author.append(ans.quality_score)
        score_peer.append(p_score)
        disagreements.append(
            (
                abs(ans.quality_score - p_score),
                aid,
                ans.quality_score,
                p_score,
                ans.relevance_label,
                p_rel,
            )
        )

        raw_concepts = row.get("peer_concept_labels_json", "").strip()
        if raw_concepts:
            parsed = json.loads(raw_concepts)
            for cid, p_status in parsed.items():
                if cid in ans.concept_labels:
                    concept_author.append(ans.concept_labels[cid])
                    concept_peer.append(str(p_status).strip().lower())

    if not score_author:
        raise ValueError("No completed aligned rows found in peer CSV.")

    y_a = np.asarray(score_author, dtype=float)
    y_p = np.asarray(score_peer, dtype=float)
    abs_err = np.abs(y_a - y_p)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_a - y_p) ** 2)))
    within_10 = float(np.mean(abs_err <= 10.0) * 100.0)
    rho = float(spearmanr(y_a, y_p).statistic) if len(y_a) >= 2 else float("nan")

    rel_exact = float(np.mean([a == p for a, p in zip(rel_author, rel_peer, strict=True)]) * 100.0)
    rel_kappa = (
        float(cohen_kappa_score(rel_author, rel_peer))
        if len(set(rel_author) | set(rel_peer)) > 1
        else 1.0
    )

    concept_kappa = None
    if concept_author:
        concept_kappa = (
            float(cohen_kappa_score(concept_author, concept_peer))
            if len(set(concept_author) | set(concept_peer)) > 1
            else 1.0
        )

    disagreements.sort(reverse=True, key=lambda x: x[0])
    return {
        "n_rows": len(score_author),
        "relevance_exact_pct": round(rel_exact, 2),
        "relevance_cohen_kappa": round(rel_kappa, 4),
        "score_mae": round(mae, 2),
        "score_rmse": round(rmse, 2),
        "score_spearman_rho": round(rho, 4),
        "score_within_10_pct": round(within_10, 2),
        "concept_pairs": len(concept_author),
        "concept_cohen_kappa": round(concept_kappa, 4) if concept_kappa is not None else None,
        "top_disagreements": disagreements[:5],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute author vs. peer labeling agreement.")
    parser.add_argument("questions", type=Path)
    parser.add_argument("author_answers", type=Path)
    parser.add_argument("peer_csv", type=Path)
    parser.add_argument(
        "--extra-questions",
        action="append",
        type=Path,
        default=[],
        help="Optional extra role question JSONL files.",
    )
    args = parser.parse_args()

    questions: dict[str, Any] = {}
    q_err: list[str] = []
    for q_path in [args.questions, *args.extra_questions]:
        loaded, errs = load_questions(q_path)
        q_err.extend(errs)
        questions.update(loaded)
    if q_err:
        print("\n".join(q_err), file=sys.stderr)
        return 1
    answers, a_err = load_answers(args.author_answers, questions)
    if a_err:
        print("\n".join(a_err), file=sys.stderr)
        return 1

    with args.peer_csv.open("r", encoding="utf-8") as fh:
        peer_rows = list(csv.DictReader(fh))

    metrics = compute_agreement_metrics({a.answer_id: a for a in answers}, peer_rows)
    print(f"Aligned double-labeled rows: {metrics['n_rows']}")
    print(
        f"Relevance  -> exact: {metrics['relevance_exact_pct']:.1f}% | "
        f"Cohen's kappa: {metrics['relevance_cohen_kappa']:.4f}"
    )
    print(
        f"Score      -> MAE: {metrics['score_mae']:.2f} | RMSE: {metrics['score_rmse']:.2f} | "
        f"Spearman rho: {metrics['score_spearman_rho']:.4f} | "
        f"Within +-10 pts: {metrics['score_within_10_pct']:.1f}%"
    )
    if metrics["concept_cohen_kappa"] is not None:
        print(
            f"Concepts   -> pairs: {metrics['concept_pairs']} | "
            f"Cohen's kappa: {metrics['concept_cohen_kappa']:.4f}"
        )
    print("\nTop score disagreements (review rubric rules on these):")
    for gap, aid, sa, sp, ra, rp in metrics["top_disagreements"]:
        print(f"  {aid}: author={sa:.1f} ({ra}) vs peer={sp:.1f} ({rp}) | diff={gap:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
