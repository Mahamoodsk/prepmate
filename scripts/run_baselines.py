"""Run Phase 1.4 honest baselines strictly on train -> val (test stays untouched).

Usage:
    PYTHONPATH=src python scripts/run_baselines.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from validate_data import load_answers, load_questions  # noqa: E402

from ml_eval.baselines import (  # noqa: E402
    extract_baseline_features,
    make_relevance_answer_only_baseline,
    make_relevance_qa_baseline,
    make_ridge_score_baseline,
    predict_lexical_concept_status,
)
from ml_eval.preprocess import preprocess_text  # noqa: E402

LABELS = ["relevant", "partial", "irrelevant"]


def score_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    clipped = np.clip(y_pred, 0.0, 100.0)
    err = clipped - y_true
    return {
        "mae": round(float(np.mean(np.abs(err))), 2),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 2),
        "spearman_rho": round(float(spearmanr(y_true, clipped).statistic), 4),
    }


def main() -> int:
    questions, _ = load_questions(ROOT / "data" / "processed" / "questions_ds_v1.jsonl")
    answers, _ = load_answers(
        ROOT / "data" / "processed" / "answers_ds_starter_v1.jsonl", questions
    )
    splits = json.loads((ROOT / "data" / "processed" / "splits_v1.json").read_text())

    train_q = set(splits["train_question_ids"])
    val_q = set(splits["val_question_ids"])
    train_ans = [a for a in answers if a.question_id in train_q]
    val_ans = [a for a in answers if a.question_id in val_q]
    by_id = {a.answer_id: a for a in answers}

    y_rel_tr = [a.relevance_label for a in train_ans]
    y_rel_va = [a.relevance_label for a in val_ans]
    y_score_tr = np.asarray([a.quality_score for a in train_ans], dtype=float)
    y_score_va = np.asarray([a.quality_score for a in val_ans], dtype=float)

    # 1. Majority-class relevance baseline
    maj_label = Counter(y_rel_tr).most_common(1)[0][0]
    maj_preds = [maj_label] * len(y_rel_va)
    maj_f1 = round(float(f1_score(y_rel_va, maj_preds, labels=LABELS, average="macro")), 4)

    # 2. Answer-only TF-IDF baseline
    ans_only_clf = make_relevance_answer_only_baseline()
    ans_only_clf.fit(
        [preprocess_text(a.candidate_answer).lexical_text for a in train_ans], y_rel_tr
    )
    ao_preds = ans_only_clf.predict(
        [preprocess_text(a.candidate_answer).lexical_text for a in val_ans]
    )
    ao_f1 = round(float(f1_score(y_rel_va, ao_preds, labels=LABELS, average="macro")), 4)

    # 3. Lexical Q-A/Ref overlap features (fit vectorizer ONLY on train questions/answers!)
    train_questions_only = {qid: questions[qid] for qid in train_q}
    X_tr, feat_names, vec = extract_baseline_features(train_questions_only, train_ans, None)
    X_va, _, _ = extract_baseline_features(questions, val_ans, vec)

    qa_clf = make_relevance_qa_baseline()
    qa_clf.fit(X_tr, y_rel_tr)
    qa_preds = qa_clf.predict(X_va)
    qa_f1 = round(float(f1_score(y_rel_va, qa_preds, labels=LABELS, average="macro")), 4)
    qa_cm = confusion_matrix(y_rel_va, qa_preds, labels=LABELS).tolist()

    # 4. Concept coverage keyword baseline
    c_true, c_pred = [], []
    contra_true, contra_caught = 0, 0
    for a in val_ans:
        preds = predict_lexical_concept_status(questions[a.question_id], a.candidate_answer)
        for cid, truth in a.concept_labels.items():
            c_true.append(truth)
            c_pred.append(preds[cid])
            if truth == "contradicted":
                contra_true += 1
                if preds[cid] == "contradicted":
                    contra_caught += 1
    concept_f1 = round(
        float(
            f1_score(
                c_true,
                c_pred,
                labels=["covered", "partial", "missing", "contradicted"],
                average="macro",
                zero_division=0,
            )
        ),
        4,
    )

    # 5. Quality score baselines: simple formula vs Ridge
    # Formula uses tfidf_sim_ref (idx 1) + keyword_concept_cov (idx 4) + is_idk (idx 6)
    formula_pred = np.where(X_va[:, 6] > 0.5, 5.0, 15.0 + 40.0 * X_va[:, 1] + 45.0 * X_va[:, 4])
    formula_metrics = score_regression(y_score_va, formula_pred)

    ridge = make_ridge_score_baseline()
    ridge.fit(X_tr, y_score_tr)
    ridge_pred = np.clip(ridge.predict(X_va), 0.0, 100.0)
    ridge_metrics = score_regression(y_score_va, ridge_pred)

    # Adversarial contradiction error & clean-vs-noisy STT twin delta on val
    adv_idx = [i for i, a in enumerate(val_ans) if a.archetype == "adversarial_contradiction"]
    adv_mae = round(float(np.mean(np.abs(ridge_pred[adv_idx] - y_score_va[adv_idx]))), 2)
    adv_mean_pred = round(float(np.mean(ridge_pred[adv_idx])), 2)
    adv_mean_true = round(float(np.mean(y_score_va[adv_idx])), 2)

    val_pred_by_id = {a.answer_id: float(ridge_pred[i]) for i, a in enumerate(val_ans)}
    twin_deltas = [
        abs(val_pred_by_id[a.answer_id] - val_pred_by_id[a.twin_of_id])
        for a in val_ans
        if a.twin_of_id and a.twin_of_id in by_id and a.twin_of_id in val_pred_by_id
    ]
    stt_delta = round(float(np.mean(twin_deltas)), 2) if twin_deltas else None

    report = {
        "split_evaluated": "val (test untouched)",
        "n_train_rows": len(train_ans),
        "n_val_rows": len(val_ans),
        "feature_names": feat_names,
        "relevance_macro_f1": {
            "majority_class": maj_f1,
            "tfidf_answer_only_lr": ao_f1,
            "tfidf_qa_features_lr": qa_f1,
            "qa_confusion_matrix_labels": LABELS,
            "qa_confusion_matrix": qa_cm,
        },
        "concept_coverage_keyword": {
            "macro_f1_4class": concept_f1,
            "contradicted_total": contra_true,
            "contradicted_caught": contra_caught,
            "contradicted_recall": round(contra_caught / max(contra_true, 1), 4),
        },
        "quality_score": {
            "lexical_formula": formula_metrics,
            "ridge_lexical": ridge_metrics,
            "ridge_adversarial_mean_true": adv_mean_true,
            "ridge_adversarial_mean_pred": adv_mean_pred,
            "ridge_adversarial_mae": adv_mae,
            "ridge_noisy_stt_mean_delta": stt_delta,
        },
    }

    out_path = ROOT / "experiments" / "phase14_baselines.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved baseline metrics -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
