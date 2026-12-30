"""Train, calibrate, ablate, package, and evaluate Stage 1 ML Engine (Phases 1.5-1.8).

Strict leakage hygiene:
- NLI thresholds are calibrated strictly on `train` (checked on `val`).
- Relevance & scoring models are selected using 5-fold GroupKFold on `train`.
- Out-of-fold (OOF) GroupKFold relevance probabilities feed the score regressor
  during training to prevent stacking overfitting.
- The held-out `test` split (5 unseen questions / 40 answers) is touched ONCE
  at the very end for the final unbiased report.

Usage:
    PYTHONPATH=src python scripts/train_stage1.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from validate_data import load_answers, load_questions  # noqa: E402

from ml_eval.evaluator import PrepMateEvaluator  # noqa: E402
from ml_eval.nli import (  # noqa: E402
    NLIThresholds,
    classify_concept_from_probs,
    select_concept_from_clauses,
)
from ml_eval.schemas import LabeledAnswer, Question  # noqa: E402
from ml_eval.scoring import (  # noqa: E402
    FULL_SCORE_FEATURES,
    NO_NLI_FEATURES,
    RELEVANCE_FEATURES,
    build_relevance_candidates,
    build_score_candidates,
    compute_concept_aggregates,
    compute_linear_contributions,
    compute_rubric_breakdown,
)

REL_LABELS = ["relevant", "partial", "irrelevant"]
CONCEPT_LABELS = ["covered", "partial", "missing", "contradicted"]


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    clipped = np.clip(y_pred, 0.0, 100.0)
    err = clipped - y_true
    rho = float(spearmanr(y_true, clipped).statistic) if len(y_true) >= 3 else 0.0
    return {
        "mae": round(float(np.mean(np.abs(err))), 2),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 2),
        "spearman_rho": round(rho, 4),
    }


def apply_thresholds_to_row(
    q: Question,
    feat_row: dict[str, Any],
    th: NLIThresholds,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    items: list[dict[str, Any]] = []
    for c_raw in feat_row["concepts"]:
        clause_nli = c_raw.get("clause_nli")
        if clause_nli:
            sel = select_concept_from_clauses(clause_nli, c_raw["max_sim"], th)
            items.append({**c_raw, **sel})
        else:
            status = classify_concept_from_probs(
                entailment_prob=c_raw["entailment_prob"],
                contradiction_prob=c_raw["contradiction_prob"],
                max_sim=c_raw["max_sim"],
                thresholds=th,
            )
            items.append({**c_raw, "status": status})
    agg = compute_concept_aggregates(q, items)
    return items, agg


def concept_metrics(
    answers: list[LabeledAnswer],
    questions: dict[str, Question],
    cache_by_id: dict[str, dict[str, Any]],
    th: NLIThresholds,
) -> dict[str, Any]:
    y_t, y_p = [], []
    contra_t, contra_c, contra_pred = 0, 0, 0
    for a in answers:
        items, _ = apply_thresholds_to_row(questions[a.question_id], cache_by_id[a.answer_id], th)
        pred_map = {it["concept_id"]: it["status"] for it in items}
        for cid, truth in a.concept_labels.items():
            pred = pred_map[cid]
            y_t.append(truth)
            y_p.append(pred)
            if pred == "contradicted":
                contra_pred += 1
            if truth == "contradicted":
                contra_t += 1
                if pred == "contradicted":
                    contra_c += 1
    fp = contra_pred - contra_c
    non_c = max(len(y_t) - contra_t, 1)
    prec = contra_c / max(contra_pred, 1)
    rec = contra_c / max(contra_t, 1)
    f1_c = (2 * prec * rec) / max(prec + rec, 1e-9)
    f05_c = (1.25 * prec * rec) / max(0.25 * prec + rec, 1e-9)
    return {
        "macro_f1_4class": round(
            float(f1_score(y_t, y_p, labels=CONCEPT_LABELS, average="macro", zero_division=0)),
            4,
        ),
        "contradicted_total": contra_t,
        "contradicted_caught": contra_c,
        "contradicted_false_positives": fp,
        "contradicted_precision": round(prec, 4),
        "contradicted_recall": round(rec, 4),
        "contradicted_f1": round(f1_c, 4),
        "contradicted_f05": round(f05_c, 4),
        "non_contradicted_fpr": round(fp / non_c, 4),
        "confusion_matrix_labels": CONCEPT_LABELS,
        "confusion_matrix": confusion_matrix(y_t, y_p, labels=CONCEPT_LABELS).tolist(),
    }


def calibrate_nli_thresholds_on_train(
    train_ans: list[LabeledAnswer],
    questions: dict[str, Question],
    cache_by_id: dict[str, dict[str, Any]],
    mode: str = "legacy",
) -> NLIThresholds:
    """Grid-search NLI thresholds strictly on train questions."""
    best_score = -1e9
    best_th = NLIThresholds()
    if mode == "balanced_f05":
        ent_covs = (0.45, 0.55)
        ent_pars = (0.15, 0.25)
        con_flags = (0.50, 0.65, 0.75, 0.85)
        con_margins = (0.15, 0.25)
        min_sim_cons = (0.35, 0.45)
    else:
        ent_covs = (0.45, 0.55, 0.65, 0.75)
        ent_pars = (0.15, 0.25, 0.35)
        con_flags = (0.35, 0.45, 0.55, 0.65)
        con_margins = (-0.10,)
        min_sim_cons = (0.25, 0.35, 0.45)

    for ent_cov in ent_covs:
        for ent_par in ent_pars:
            if ent_par >= ent_cov:
                continue
            for con_flag in con_flags:
                for margin in con_margins:
                    for min_sim_con in min_sim_cons:
                        th = NLIThresholds(
                            entailment_covered=ent_cov,
                            entailment_partial=ent_par,
                            contradiction_flag=con_flag,
                            min_sim_for_nli_partial=0.52,
                            min_sim_for_contradiction=min_sim_con,
                            contradiction_margin=margin,
                            top_k_clauses=3 if mode == "balanced_f05" else 1,
                            top_k_sim_band=0.20,
                        )
                        m = concept_metrics(train_ans, questions, cache_by_id, th)
                        if mode == "balanced_f05":
                            obj = (
                                m["macro_f1_4class"]
                                + 0.15 * m["contradicted_f05"]
                                - 0.60 * m["non_contradicted_fpr"]
                            )
                        else:
                            obj = m["macro_f1_4class"] + 0.05 * m["contradicted_recall"]
                        if obj > best_score:
                            best_score = obj
                            best_th = th
    return best_th


def build_feature_matrix(
    answers: list[LabeledAnswer],
    questions: dict[str, Question],
    cache_by_id: dict[str, dict[str, Any]],
    th: NLIThresholds,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    x_rel_rows: list[list[float]] = []
    aggs: list[dict[str, float]] = []
    for a in answers:
        row = cache_by_id[a.answer_id]
        _, agg = apply_thresholds_to_row(questions[a.question_id], row, th)
        aggs.append(agg)
        feat = {
            "sim_q": row["sim_q"],
            "sim_ref": row["sim_ref"],
            "sim_first_q": row["sim_first_q"],
            "max_concept_sim": row["max_concept_sim"],
            "mean_entailment": agg["mean_entailment"],
            "mean_contradiction": agg["mean_contradiction"],
            "mean_nli_margin": agg["mean_nli_margin"],
            "lexical_overlap_q": row["lexical_overlap_q"],
            "lexical_overlap_ref": row["lexical_overlap_ref"],
            "log_word_count": float(np.log1p(row["word_count"])),
            "is_idk": float(row["is_idk"]),
        }
        x_rel_rows.append([feat[n] for n in RELEVANCE_FEATURES])
    return np.asarray(x_rel_rows, dtype=float), aggs


def build_score_matrix(
    answers: list[LabeledAnswer],
    cache_by_id: dict[str, dict[str, Any]],
    aggs: list[dict[str, float]],
    rel_probs: np.ndarray,
    feature_names: list[str],
) -> np.ndarray:
    rows: list[list[float]] = []
    for i, a in enumerate(answers):
        r = cache_by_id[a.answer_id]
        agg = aggs[i]
        m = {
            "rel_prob_relevant": float(rel_probs[i, 0]),
            "rel_prob_partial": float(rel_probs[i, 1]),
            "rel_prob_irrelevant": float(rel_probs[i, 2]),
            "sim_q": r["sim_q"],
            "sim_ref": r["sim_ref"],
            "sim_first_q": r["sim_first_q"],
            "max_concept_sim": r["max_concept_sim"],
            "weighted_coverage_ratio": agg["weighted_coverage_ratio"],
            "critical_covered_ratio": agg["critical_covered_ratio"],
            "contradicted_ratio": agg["contradicted_ratio"],
            "mean_entailment": agg["mean_entailment"],
            "mean_contradiction": agg["mean_contradiction"],
            "mean_nli_margin": agg["mean_nli_margin"],
            "has_example": float(r["has_example"]),
            "log_word_count": float(np.log1p(r["word_count"])),
            "repetition_ratio": r["repetition_ratio"],
            "is_idk": float(r["is_idk"]),
        }
        rows.append([m[n] for n in feature_names])
    return np.asarray(rows, dtype=float)


def align_probs(probs: np.ndarray, classes: list[str]) -> np.ndarray:
    idx = [classes.index(lbl) for lbl in REL_LABELS]
    return probs[:, idx]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and calibrate Stage 1 ML engine.")
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "experiments" / "feature_cache_v1.json",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=ROOT / "artifacts" / "v1",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "experiments" / "stage1_final_report.json",
    )
    parser.add_argument("--version", type=str, default="ml_eval-v1.1-starter")
    parser.add_argument(
        "--calibration",
        choices=("legacy", "balanced_f05"),
        default="legacy",
    )
    args = parser.parse_args()

    questions, _ = load_questions(ROOT / "data" / "processed" / "questions_ds_v1.jsonl")
    answers, _ = load_answers(
        ROOT / "data" / "processed" / "answers_ds_starter_v1.jsonl", questions
    )
    splits = json.loads((ROOT / "data" / "processed" / "splits_v1.json").read_text())
    cache_payload = json.loads(args.cache.read_text(encoding="utf-8"))
    cache_by_id = {r["answer_id"]: r for r in cache_payload["rows"]}

    train_q = set(splits["train_question_ids"])
    val_q = set(splits["val_question_ids"])
    test_q = set(splits["test_question_ids"])

    train_ans = [a for a in answers if a.question_id in train_q]
    val_ans = [a for a in answers if a.question_id in val_q]
    test_ans = [a for a in answers if a.question_id in test_q]
    groups_tr = np.asarray([a.question_id for a in train_ans])
    gkf = GroupKFold(n_splits=5)

    # 1. Calibrate NLI thresholds strictly on train
    print(f"Calibrating NLI thresholds ({args.calibration}) strictly on train questions...")
    best_th = calibrate_nli_thresholds_on_train(
        train_ans, questions, cache_by_id, mode=args.calibration
    )
    default_th = NLIThresholds()
    concept_train_default = concept_metrics(train_ans, questions, cache_by_id, default_th)
    concept_train_cal = concept_metrics(train_ans, questions, cache_by_id, best_th)
    concept_val_cal = concept_metrics(val_ans, questions, cache_by_id, best_th)
    print(f"  Calibrated thresholds: {best_th}")
    print(
        f"  Concept macro-F1 (val): {concept_val_cal['macro_f1_4class']} | "
        f"contra prec/recall: {concept_val_cal['contradicted_precision']}/"
        f"{concept_val_cal['contradicted_recall']}"
    )

    # 2. Phase 1.6 Relevance classifier (GroupKFold CV on train -> select -> eval on val)
    X_rel_tr, agg_tr = build_feature_matrix(train_ans, questions, cache_by_id, best_th)
    X_rel_va, agg_va = build_feature_matrix(val_ans, questions, cache_by_id, best_th)
    y_rel_tr = np.asarray([a.relevance_label for a in train_ans])
    y_rel_va = np.asarray([a.relevance_label for a in val_ans])

    rel_cv_results: dict[str, Any] = {}
    best_rel_name = ""
    best_rel_cv = -1.0
    oof_probs_by_name: dict[str, np.ndarray] = {}

    for name, clf in build_relevance_candidates().items():
        oof_probs_raw = cross_val_predict(
            clf, X_rel_tr, y_rel_tr, cv=gkf, groups=groups_tr, method="predict_proba"
        )
        # Fit once to inspect class ordering cleanly
        clf.fit(X_rel_tr, y_rel_tr)
        # cross_val_predict uses sorted unique y classes
        sorted_classes = sorted(set(y_rel_tr))
        oof_probs = align_probs(oof_probs_raw, sorted_classes)
        oof_preds = [REL_LABELS[int(i)] for i in np.argmax(oof_probs, axis=1)]
        cv_f1 = round(float(f1_score(y_rel_tr, oof_preds, labels=REL_LABELS, average="macro")), 4)

        val_probs = align_probs(clf.predict_proba(X_rel_va), list(clf.classes_))
        val_preds = [REL_LABELS[int(i)] for i in np.argmax(val_probs, axis=1)]
        val_f1 = round(float(f1_score(y_rel_va, val_preds, labels=REL_LABELS, average="macro")), 4)

        rel_cv_results[name] = {
            "train_groupkfold_macro_f1": cv_f1,
            "val_macro_f1": val_f1,
            "val_confusion_matrix": confusion_matrix(
                y_rel_va, val_preds, labels=REL_LABELS
            ).tolist(),
        }
        oof_probs_by_name[name] = oof_probs
        if cv_f1 > best_rel_cv:
            best_rel_cv = cv_f1
            best_rel_name = name

    best_rel_clf = build_relevance_candidates()[best_rel_name]
    best_rel_clf.fit(X_rel_tr, y_rel_tr)
    oof_rel_probs_tr = oof_probs_by_name[best_rel_name]
    val_rel_probs = align_probs(best_rel_clf.predict_proba(X_rel_va), list(best_rel_clf.classes_))

    # 3. Phase 1.7 Quality Score Regressors (using OOF rel probs on train!)
    y_score_tr = np.asarray([a.quality_score for a in train_ans], dtype=float)
    y_score_va = np.asarray([a.quality_score for a in val_ans], dtype=float)
    X_sc_tr = build_score_matrix(
        train_ans, cache_by_id, agg_tr, oof_rel_probs_tr, FULL_SCORE_FEATURES
    )
    X_sc_va = build_score_matrix(val_ans, cache_by_id, agg_va, val_rel_probs, FULL_SCORE_FEATURES)

    # Deterministic RUBRIC_V1 formula using predicted NLI signals
    val_rel_labels = [REL_LABELS[int(i)] for i in np.argmax(val_rel_probs, axis=1)]
    formula_va = np.asarray(
        [
            compute_rubric_breakdown(
                rel_label=val_rel_labels[i],
                sim_first_q=cache_by_id[a.answer_id]["sim_first_q"],
                weighted_cov_ratio=agg_va[i]["weighted_coverage_ratio"],
                contradicted_ratio=agg_va[i]["contradicted_ratio"],
                has_example=cache_by_id[a.answer_id]["has_example"],
                word_count=cache_by_id[a.answer_id]["word_count"],
                repetition_ratio=cache_by_id[a.answer_id]["repetition_ratio"],
                is_idk=cache_by_id[a.answer_id]["is_idk"],
            ).total
            for i, a in enumerate(val_ans)
        ],
        dtype=float,
    )
    formula_val_metrics = reg_metrics(y_score_va, formula_va)

    score_cv_results: dict[str, Any] = {"rubric_formula_nli": {"val": formula_val_metrics}}
    best_reg_name = ""
    best_reg_mae = 1e9
    for name, reg in build_score_candidates().items():
        oof_pred = cross_val_predict(reg, X_sc_tr, y_score_tr, cv=gkf, groups=groups_tr)
        cv_m = reg_metrics(y_score_tr, oof_pred)
        reg.fit(X_sc_tr, y_score_tr)
        va_pred = np.clip(reg.predict(X_sc_va), 0.0, 100.0)
        va_m = reg_metrics(y_score_va, va_pred)
        score_cv_results[name] = {"train_groupkfold_cv": cv_m, "val": va_m}
        if cv_m["mae"] < best_reg_mae:
            best_reg_mae = cv_m["mae"]
            best_reg_name = name

    best_reg = build_score_candidates()[best_reg_name]
    best_reg.fit(X_sc_tr, y_score_tr)
    best_va_pred = np.clip(best_reg.predict(X_sc_va), 0.0, 100.0)
    # Use IDK safety floor consistent with evaluator.py
    for i, a in enumerate(val_ans):
        if cache_by_id[a.answer_id]["is_idk"]:
            best_va_pred[i] = min(best_va_pred[i], 5.0)

    # 4. Ablation: bi-encoder ONLY (drop NLI features!)
    X_no_nli_tr = build_score_matrix(
        train_ans, cache_by_id, agg_tr, oof_rel_probs_tr, NO_NLI_FEATURES
    )
    X_no_nli_va = build_score_matrix(val_ans, cache_by_id, agg_va, val_rel_probs, NO_NLI_FEATURES)
    no_nli_reg = build_score_candidates()[best_reg_name]
    no_nli_reg.fit(X_no_nli_tr, y_score_tr)
    no_nli_va_pred = np.clip(no_nli_reg.predict(X_no_nli_va), 0.0, 100.0)
    no_nli_val_metrics = reg_metrics(y_score_va, no_nli_va_pred)
    adv_va_idx = [i for i, a in enumerate(val_ans) if a.archetype == "adversarial_contradiction"]
    adv_no_nli_mae = round(
        float(np.mean(np.abs(no_nli_va_pred[adv_va_idx] - y_score_va[adv_va_idx]))), 2
    )
    adv_full_mae = round(
        float(np.mean(np.abs(best_va_pred[adv_va_idx] - y_score_va[adv_va_idx]))), 2
    )
    adv_full_mean_pred = round(float(np.mean(best_va_pred[adv_va_idx])), 2)

    # Learning curve (question count vs val MAE across 5 random subsets)
    rng = np.random.default_rng(42)
    train_q_list = sorted(train_q)
    learning_curve: list[dict[str, Any]] = []
    for n_q in (6, 11, 16, len(train_q_list)):
        maes = []
        trials = 1 if n_q == len(train_q_list) else 5
        for _ in range(trials):
            chosen_q = set(rng.choice(train_q_list, size=n_q, replace=False))
            idx = [i for i, a in enumerate(train_ans) if a.question_id in chosen_q]
            m = build_score_candidates()[best_reg_name]
            m.fit(X_sc_tr[idx], y_score_tr[idx])
            p = np.clip(m.predict(X_sc_va), 0.0, 100.0)
            maes.append(float(np.mean(np.abs(p - y_score_va))))
        learning_curve.append(
            {"n_train_questions": n_q, "val_mae_mean": round(float(np.mean(maes)), 2)}
        )

    # Length bias & STT twin delta on val
    complete_scores = [
        float(best_va_pred[i]) for i, a in enumerate(val_ans) if a.archetype == "complete"
    ]
    concise_scores = [
        float(best_va_pred[i]) for i, a in enumerate(val_ans) if a.archetype == "concise_paraphrase"
    ]
    val_pred_map = {a.answer_id: float(best_va_pred[i]) for i, a in enumerate(val_ans)}
    twin_deltas_va = [
        abs(val_pred_map[a.answer_id] - val_pred_map[a.twin_of_id])
        for a in val_ans
        if a.twin_of_id and a.twin_of_id in val_pred_map
    ]

    # Ridge explainability sample (exact linear contributions!)
    ridge_for_explain = build_score_candidates()["ridge"]
    ridge_for_explain.fit(X_sc_tr, y_score_tr)
    sample_contribs = compute_linear_contributions(
        ridge_for_explain, X_sc_va[0], FULL_SCORE_FEATURES
    )[:6]

    # 5. Save artifacts to target artifact directory
    artifact_dir = args.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_rel_clf, artifact_dir / "relevance_clf.joblib")
    joblib.dump(best_reg, artifact_dir / "score_reg.joblib")

    metadata = {
        "model_version": args.version,
        "dataset_note": (
            "Trained on synthetic/noisy_stt seed_draft starter set (256 rows). "
            "Re-train after adding real human answers."
        ),
        "bi_encoder_model": cache_payload["bi_encoder_model"],
        "nli_model": cache_payload["nli_model"],
        "nli_thresholds": best_th.__dict__,
        "relevance_model_name": best_rel_name,
        "score_model_name": best_reg_name,
        "relevance_classes": REL_LABELS,
        "uncertainty_band_mae": round(
            float(score_cv_results[best_reg_name]["train_groupkfold_cv"]["mae"]), 2
        ),
    }
    (artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    # 6. Phase 1.8 — SINGLE FINAL EVALUATION ON UNTOUCHED TEST SPLIT via packaged PrepMateEvaluator!
    print(
        "\nRunning FINAL end-to-end evaluation on untouched test split "
        "(5 unseen questions / 40 rows)..."
    )
    evaluator = PrepMateEvaluator(artifact_dir)
    test_rel_true, test_rel_pred = [], []
    test_score_true, test_score_pred = [], []
    test_c_true, test_c_pred = [], []
    contra_t_test, contra_c_test, contra_pred_test = 0, 0, 0
    test_errors: list[dict[str, Any]] = []
    test_pred_map: dict[str, float] = {}

    for a in test_ans:
        sig = evaluator.evaluate(questions[a.question_id], a.candidate_answer)
        test_rel_true.append(a.relevance_label)
        test_rel_pred.append(sig.relevance.label)
        test_score_true.append(a.quality_score)
        test_score_pred.append(sig.quality_score.score)
        test_pred_map[a.answer_id] = sig.quality_score.score

        p_map = {ci.concept_id: ci.status for ci in sig.concept_coverage}
        for cid, truth in a.concept_labels.items():
            pred_st = p_map[cid]
            test_c_true.append(truth)
            test_c_pred.append(pred_st)
            if pred_st == "contradicted":
                contra_pred_test += 1
            if truth == "contradicted":
                contra_t_test += 1
                if pred_st == "contradicted":
                    contra_c_test += 1

        test_errors.append(
            {
                "answer_id": a.answer_id,
                "question_id": a.question_id,
                "archetype": a.archetype,
                "true_score": a.quality_score,
                "pred_score": sig.quality_score.score,
                "abs_err": round(abs(sig.quality_score.score - a.quality_score), 2),
                "true_rel": a.relevance_label,
                "pred_rel": sig.relevance.label,
                "next_move": sig.next_move_hint.action,
                "snippet": a.candidate_answer[:90],
            }
        )

    y_st = np.asarray(test_score_true, dtype=float)
    y_sp = np.asarray(test_score_pred, dtype=float)
    test_score_metrics = reg_metrics(y_st, y_sp)
    test_rel_f1 = round(
        float(f1_score(test_rel_true, test_rel_pred, labels=REL_LABELS, average="macro")), 4
    )
    test_rel_cm = confusion_matrix(test_rel_true, test_rel_pred, labels=REL_LABELS).tolist()
    test_concept_f1 = round(
        float(
            f1_score(
                test_c_true, test_c_pred, labels=CONCEPT_LABELS, average="macro", zero_division=0
            )
        ),
        4,
    )
    test_fp_con = contra_pred_test - contra_c_test
    test_non_con = max(len(test_c_true) - contra_t_test, 1)
    test_prec_con = contra_c_test / max(contra_pred_test, 1)
    adv_test_idx = [i for i, a in enumerate(test_ans) if a.archetype == "adversarial_contradiction"]
    adv_test_mae = round(float(np.mean(np.abs(y_sp[adv_test_idx] - y_st[adv_test_idx]))), 2)
    adv_test_mean_pred = round(float(np.mean(y_sp[adv_test_idx])), 2)
    adv_test_mean_true = round(float(np.mean(y_st[adv_test_idx])), 2)

    twin_deltas_test = [
        abs(test_pred_map[a.answer_id] - test_pred_map[a.twin_of_id])
        for a in test_ans
        if a.twin_of_id and a.twin_of_id in test_pred_map
    ]
    test_errors.sort(key=lambda x: x["abs_err"], reverse=True)

    # Check Phase 1.4 baseline report for side-by-side comparison
    baseline_report = json.loads((ROOT / "experiments" / "phase14_baselines.json").read_text())

    final_report = {
        "model_version": metadata["model_version"],
        "honesty_notice": metadata["dataset_note"],
        "hardware_metrics": {
            "peak_rss_mb": cache_payload["peak_rss_mb"],
            "load_time_sec": cache_payload["load_time_sec"],
            "cpu_latency_ms_p50": cache_payload["latency_cpu_ms_p50"],
            "cpu_latency_ms_p95": cache_payload["latency_cpu_ms_p95"],
        },
        "nli_calibration": {
            "calibration_mode": args.calibration,
            "default_thresholds": default_th.__dict__,
            "calibrated_thresholds": best_th.__dict__,
            "train_default": concept_train_default,
            "train_calibrated": concept_train_cal,
            "val_calibrated": concept_val_cal,
        },
        "phase16_relevance": {
            "selected_model": best_rel_name,
            "candidates": rel_cv_results,
            "baseline_val_tfidf_qa_f1": baseline_report["relevance_macro_f1"][
                "tfidf_qa_features_lr"
            ],
        },
        "phase17_scoring_and_ablations": {
            "selected_model": best_reg_name,
            "candidates": score_cv_results,
            "ablation_val": {
                "baseline_lexical_ridge": baseline_report["quality_score"]["ridge_lexical"],
                "biencoder_no_nli": no_nli_val_metrics,
                "full_biencoder_plus_nli": score_cv_results[best_reg_name]["val"],
                "adv_mae_baseline_ridge": baseline_report["quality_score"]["ridge_adversarial_mae"],
                "adv_mae_no_nli": adv_no_nli_mae,
                "adv_mae_full_with_nli": adv_full_mae,
                "adv_mean_pred_full": adv_full_mean_pred,
            },
            "learning_curve_val": learning_curve,
            "length_bias_val": {
                "complete_mean_pred": round(float(np.mean(complete_scores)), 2),
                "concise_paraphrase_mean_pred": round(float(np.mean(concise_scores)), 2),
            },
            "noisy_stt_val_mean_delta": round(float(np.mean(twin_deltas_va)), 2),
            "sample_ridge_feature_contributions_val0": sample_contribs,
        },
        "phase18_untouched_test_final": {
            "n_test_questions": len(test_q),
            "n_test_rows": len(test_ans),
            "relevance_macro_f1": test_rel_f1,
            "relevance_confusion_matrix_labels": REL_LABELS,
            "relevance_confusion_matrix": test_rel_cm,
            "concept_macro_f1_4class": test_concept_f1,
            "contradicted_total": contra_t_test,
            "contradicted_caught": contra_c_test,
            "contradicted_false_positives": test_fp_con,
            "contradicted_precision": round(test_prec_con, 4),
            "contradicted_recall": round(contra_c_test / max(contra_t_test, 1), 4),
            "non_contradicted_fpr": round(test_fp_con / test_non_con, 4),
            "score_metrics": test_score_metrics,
            "adversarial_mean_true": adv_test_mean_true,
            "adversarial_mean_pred": adv_test_mean_pred,
            "adversarial_mae": adv_test_mae,
            "noisy_stt_mean_delta": round(float(np.mean(twin_deltas_test)), 2),
            "top_10_worst_errors": test_errors[:10],
        },
    }

    out_report = args.report
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete report -> {out_report}")
    print(json.dumps(final_report["phase18_untouched_test_final"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
