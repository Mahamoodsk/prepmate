"""Extract and cache bi-encoder + NLI raw features for all starter dataset rows.

Caching raw model outputs (similarities and NLI probabilities — NO labels used!)
lets Phase 1.6-1.7 iterate on classifiers, thresholds, and ablations in <1 second
without re-running PyTorch every time. Also measures peak RSS memory for 8 GB RAM
laptop verification.

Usage:
    PYTHONPATH=src python scripts/extract_features.py
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from validate_data import load_answers, load_questions  # noqa: E402

from ml_eval.nli import DEFAULT_NLI_MODEL, NLIConceptVerifier, NLIThresholds  # noqa: E402
from ml_eval.preprocess import preprocess_text  # noqa: E402
from ml_eval.semantic import DEFAULT_BI_ENCODER, SemanticSimilarityModel  # noqa: E402
from ml_eval.structure import build_structure_indicators  # noqa: E402


def _token_overlap(target_tokens: set[str], answer_tokens: set[str]) -> float:
    if not target_tokens:
        return 0.0
    return round(len(target_tokens & answer_tokens) / len(target_tokens), 4)


def _rss_mb() -> float:
    # Linux ru_maxrss is in kilobytes
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract and cache raw ML features for Stage 1.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "experiments" / "feature_cache_v1.json",
        help="Destination JSON feature cache path.",
    )
    args = parser.parse_args()

    questions, q_err = load_questions(ROOT / "data" / "processed" / "questions_ds_v1.jsonl")
    if q_err:
        print("\n".join(q_err), file=sys.stderr)
        return 1
    answers, a_err = load_answers(
        ROOT / "data" / "processed" / "answers_ds_starter_v1.jsonl", questions
    )
    if a_err:
        print("\n".join(a_err), file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    print(f"Loading bi-encoder: {DEFAULT_BI_ENCODER}")
    sem_model = SemanticSimilarityModel(DEFAULT_BI_ENCODER)
    print(f"  RSS after bi-encoder: {_rss_mb()} MB")

    print(f"Loading NLI cross-encoder: {DEFAULT_NLI_MODEL}")
    nli_model = NLIConceptVerifier(DEFAULT_NLI_MODEL)
    print(f"  Resolved NLI label map: {nli_model._label_map}")
    print(f"  RSS after NLI cross-encoder: {_rss_mb()} MB")
    load_sec = round(time.perf_counter() - t0, 2)

    q_preps = {qid: preprocess_text(q.question_text) for qid, q in questions.items()}
    r_preps = {qid: preprocess_text(q.reference_answer) for qid, q in questions.items()}

    raw_thresholds = NLIThresholds(min_sim_for_contradiction=0.0, contradiction_margin=-1.0)
    rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for i, ans in enumerate(answers, start=1):
        t_start = time.perf_counter()
        q = questions[ans.question_id]
        qp = q_preps[ans.question_id]
        rp = r_preps[ans.question_id]
        ap = preprocess_text(ans.candidate_answer)

        concept_texts = [c.text for c in q.expected_concepts]
        sem = sem_model.score_pair_and_concepts(
            question_text=qp.transformer_text,
            reference_text=rp.transformer_text,
            concept_texts=concept_texts,
            answer_text=ap.transformer_text,
            answer_sentences=ap.sentences,
        )
        nli_raw = nli_model.verify_concepts(
            concept_texts=concept_texts,
            full_answer_text=ap.transformer_text,
            per_concept_retrieval=sem["per_concept"],
            thresholds=raw_thresholds,
        )
        # Store raw NLI probabilities + top-k clause probabilities so thresholds stay tunable.
        concept_raw = [
            {
                "concept_id": c.id,
                "entailment_prob": item["entailment_prob"],
                "contradiction_prob": item["contradiction_prob"],
                "max_sim": item["max_sim"],
                "evidence_span": item["evidence_span"],
                "clause_nli": item.get("clause_nli", []),
            }
            for c, item in zip(q.expected_concepts, nli_raw, strict=True)
        ]

        a_tok = set(ap.lexical_tokens)
        struct = build_structure_indicators(ap, addresses_question=False)
        lat_ms = (time.perf_counter() - t_start) * 1000.0
        latencies_ms.append(lat_ms)

        rows.append(
            {
                "answer_id": ans.answer_id,
                "question_id": ans.question_id,
                "sim_q": sem["sim_q"],
                "sim_ref": sem["sim_ref"],
                "sim_first_q": sem["sim_first_q"],
                "max_concept_sim": sem["max_concept_sim"],
                "lexical_overlap_q": _token_overlap(set(qp.lexical_tokens), a_tok),
                "lexical_overlap_ref": _token_overlap(set(rp.lexical_tokens), a_tok),
                "word_count": ap.word_count,
                "has_example": struct.has_example,
                "repetition_ratio": struct.repetition_ratio,
                "filler_rate": struct.filler_rate,
                "is_idk": ap.is_idk_response,
                "negation_count": ap.negation_count,
                "concepts": concept_raw,
            }
        )
        if i % 64 == 0 or i == len(answers):
            med_ms = sorted(latencies_ms)[len(latencies_ms) // 2]
            print(f"  Processed {i}/{len(answers)} rows (p50={med_ms:.1f} ms)")

    latencies_ms.sort()
    p50 = round(latencies_ms[len(latencies_ms) // 2], 1)
    p95 = round(latencies_ms[int(len(latencies_ms) * 0.95)], 1)
    payload = {
        "bi_encoder_model": DEFAULT_BI_ENCODER,
        "nli_model": DEFAULT_NLI_MODEL,
        "nli_label_map": nli_model._label_map,
        "load_time_sec": load_sec,
        "peak_rss_mb": _rss_mb(),
        "latency_cpu_ms_p50": p50,
        "latency_cpu_ms_p95": p95,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {len(rows)} cached feature rows -> {args.out}")
    print(f"Peak RSS: {payload['peak_rss_mb']} MB | CPU latency p50={p50} ms, p95={p95} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
