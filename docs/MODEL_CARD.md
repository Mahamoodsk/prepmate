# PrepMate ML Evaluation Engine — Model Card (`ml_eval-v1.1-starter`)

> [!IMPORTANT]
> **Data Provenance & Honesty Notice**  
> All metrics below were measured on PrepMate's **256-row starter seed dataset** (`answers_ds_starter_v1.jsonl`: 32 original Data Scientist questions × 8 archetypes). Those rows are **honestly tagged `synthetic` (`224`) and `noisy_stt` (`32`), `annotator_id: "seed_draft"`** — **not** real student answers yet.  
> Treat these numbers as **engineering proof-of-pipeline benchmarks**, **not** production accuracy claims. Before citing final metrics on a resume or deploying to students, collect real `human` answers (especially for validation & test) and run the **60-row blind peer agreement check** (`scripts/compute_agreement.py`).

---

## 1. Model Architecture

Stateless, deterministic pipeline (`src/ml_eval/evaluator.py`) with **zero LLM grading calls**:

* **Dual-Track Preprocessing:** `spaCy` `en_core_web_sm` (NER & parser disabled for low RAM). Lexical track preserves negations and technical tokens (`C++`, `O(n log n)`, `p-value`, `ROC-AUC`, `k-NN`, `R²`); transformer track preserves punctuation/stopwords and runs conservative STT cleanup (`"in sequel"` → `"in SQL"`, `"to pulls"` → `"tuples"`).
* **Bi-Encoder Retrieval:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU) with contrastive clause splitting (`whereas`, `while`, `however`, `but`, `;`, sentence boundaries).
* **NLI Concept Verification:** `cross-encoder/nli-roberta-base` scoring `(top_1_matched_clause, expected_concept)` — dynamically reads `model.config.id2label` (`{'contradiction': 0, 'entailment': 1, 'neutral': 2}`). Never mixes `max(entailment)` from one clause with `max(contradiction)` from a different clause.
* **Relevance Classifier:** StandardScaler + balanced `LogisticRegression` over 11 Q-A/Ref semantic, NLI, lexical overlap, length, and IDK features (selected via 5-fold `GroupKFold` CV on `train`).
* **Quality Score Regressor (0–100):** Regularized `RandomForestRegressor` (`n_estimators=200`, `max_depth=4`, `min_samples_leaf=4`) trained on 17 interpretable features using **out-of-fold (`GroupKFold`) relevance probabilities** to avoid stacking leakage. `filler_rate` is **excluded** from technical scoring by design.
* **Deterministic Policy & Breakdown:** Emits `RubricBreakdown` (0–15 / 0–50 / 0–20 / 0–15), `misconception_flags`, and `next_move_hint` (`deepen` / `clarify` / `scaffold` / `advance`, capped at 2 follow-ups).

---

## 2. Experimental Splits (Zero Question Leakage)

Frozen in `data/processed/splits_v1.json` (topic-balanced, grouped strictly by `question_id`):

* **Train:** `22` questions / `176` answers (all 8 original topics)
* **Validation:** `5` questions / `40` answers (5 distinct topics)
* **Untouched Final Test:** `5` questions / `40` answers (5 distinct topics)

NLI thresholds calibrated strictly on **`train`**: `entailment_covered=0.45`, `entailment_partial=0.15`, `contradiction_flag=0.35`, `min_sim_for_nli_partial=0.52`, `min_sim_for_contradiction=0.35`.

---

## 3. Verified Results — Progression Across Iterations

### A. Validation Split Comparison (Baselines → Ablation)

| System / Ablation (`val`: 5 unseen questions, 40 rows) | Relevance Macro-F1 | Score MAE | Score RMSE | Spearman ρ | Adversarial Contradiction MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Majority class baseline | `0.2564` | — | — | — | — |
| TF-IDF answer-only LR | `0.6442` | — | — | — | — |
| TF-IDF Q-A features LR / Lexical formula | `0.8214` | `20.20` | `25.03` | `0.8226` | — |
| Lexical Ridge baseline (`phase14_baselines.json`) | — | `19.00` | `26.74` | `0.7683` | **`60.19`** *(pred `80.19` vs `20.0`)* |
| Bi-encoder only (NO NLI, `RandomForest`) | — | `10.23` | `17.21` | `0.9181` | `36.38` |
| **Full Bi-encoder + NLI (`v1.1`, `RandomForest`)** | **`0.9522`** | **`10.37`** | **`15.34`** | **`0.9074`** | **`20.93`** *(pred `40.93` vs `20.0`)* |

*(Note: Adding NLI slashed adversarial contradiction MAE on `val` from `60.19` → `36.38` → `20.93`, while keeping RMSE lowest at `15.34`. Also note: `calibrated_linear_svm` hit `1.0` on tiny 40-row `val`, but `logistic_regression` won on 5-fold `GroupKFold` CV (`0.8918` vs `0.8430`), so `logistic_regression` was selected strictly by CV.)*

### B. Untouched Final Test Split (`v1.0` Bug Fix → `v1.1`)

Both full runs are preserved in `experiments/stage1_v1_0_report.json` and `experiments/stage1_final_report.json` for transparency:

| Metric (`test`: 5 unseen questions, 40 rows) | `v1.0` (`nli-MiniLM2`, cross-clause mixing bug) | **`v1.1` (`nli-roberta-base`, atomic top-1 clause + `mean_nli_margin`)** |
| :--- | :---: | :---: |
| Relevance Macro-F1 | `0.8391` | **`0.9201`** |
| Concept 4-Class Macro-F1 | `0.4969` | **`0.5560`** |
| `contradicted` Recall (15 total) | `33.3%` (`5/15`) | **`60.0%` (`9/15`)** |
| Quality Score MAE (0–100) | `15.00` | **`9.17`** |
| Quality Score RMSE | `21.84` | **`17.44`** |
| Spearman ρ | `0.8915` | **`0.9410`** |
| Adversarial Contradiction MAE *(mean true `20.2`)* | `51.20` *(pred `71.40`)* | **`41.28`** *(pred `61.48`)* |
| Clean vs. Noisy-STT Twin Mean Δ | `13.76` | **`5.36`** |

### C. Learning Curve & Length Check (`val`)

* **Learning curve (`val` MAE by # train questions):**
  * `6` questions → `16.16`
  * `11` questions → `12.73`
  * `16` questions → `12.48`
  * `22` questions → `10.37` *(still improving — adding more real diverse questions will help!)*
* **Length fairness check (`val` mean predicted score):** `complete` = `91.32` vs. `concise_paraphrase` = `82.20` (reflects rubric `depth` difference without crushing concise answers).

---

## 4. Hardware Profile (8 GB RAM Laptop Target)

Measured on CPU (no GPU required) during `scripts/extract_features.py`:

* **Model Load Time:** `9.21 s` (one-time startup)
* **Peak RSS Memory:** **`1,137.0 MB` (~1.11 GB)** — leaves generous headroom on 8 GB RAM laptops
* **Single-Turn Inference Latency:** **`p50 = 277.3 ms`**, **`p95 = 388.1 ms`** (well under real-time interview targets)

*Deployment note:* For free/512 MB cloud containers, `1.11 GB` RSS will OOM. Plan a **2–4 GB container** or quantize models to **ONNX Runtime** before Stage 2 cloud hosting.

---

## 5. Known Failure Modes & Honest Limitations

1. **Symbolic / Formula Inversions (Worst Error):** `ds_eval_001_s05` (*"Precision is TP/(TP+FN)..."*) scored `89.6` instead of `20.0` (`abs_err = 69.6`). General-domain SNLI/MNLI cross-encoders struggle to distinguish swapped math symbols (`TP/(TP+FN)` vs `TP/(TP+FP)`). *Fix for v2:* add a lightweight symbolic/formula check for equation-heavy concepts.
2. **Entity-Swap Contradictions on Unseen Questions:** `ds_fe_001_s05` (*"Tree models break without scaling..."*) scored `77.6` vs `20.0`. Test adversarial MAE (`41.28`) lags `val` (`20.93`), showing high variance across only 5 unseen questions.
3. **Small Holdouts (Wide Variance):** 5 `val` + 5 `test` questions (40 rows each) cannot give tight confidence intervals. Expand real labeled coverage across the remaining **24 unused questions** in `questions_ds_v2.jsonl`!
4. **No Real Human Double-Labeling Yet:** Starter labels are deterministic seed drafts; `source_type="human"` answers + peer Cohen's κ remain mandatory before claiming real-world validity.
5. **DeBERTa-v2 Compatibility Note:** `cross-encoder/nli-deberta-v3-xsmall` hit a `@torch.jit.script` incompatibility with the installed PyTorch CPU build under `transformers 4.x`; `nli-roberta-base` was chosen for compatibility, separation, and modest RAM.
6. **Dataset Bias Risk:** `partial` concept status (`2` true rows on `val`) is under-represented in the starter set — collect more genuinely half-formed real student answers.
7. **Cross-Role Transfer (`SDE`, `AI Engineer`, `ML Engineer`):** Because `ml_eval-v1.1-starter` is trained solely on Data Scientist starter data, non-DS roles currently rely on zero-shot transfer of `all-MiniLM-L6-v2` + `nli-roberta-base` + domain-agnostic features. Spot checks on unseen prompts (`sde_os_001`, `ai_rag_001`, `mle_ops_002`) correctly separated strong answers (`95.8`, `73.2`, `88.4`) from contradicted answers (`62.2`, `40.4`, `58.2`, each flagging `1` misconception) and IDK (`3.1`, `2.9`, `2.8`). A rubric-phrasing sanity check across all `90` SDE/AI/ML questions ([role_bank_nli_diagnostics.json](../experiments/role_bank_nli_diagnostics.json)) also caught and resolved compound `"while"`/`"but"` rubric phrasing traps, bringing reference-answer `missing` and false-`contradicted` counts to **`0`/`280`** across all 90 questions (`0` off-topic false positives; mean reference scores `97.47` SDE / `94.22` AI / `92.51` MLE). Contradiction severity and `top_clauses[0]`-only NLI lookup (which can miss `top_clauses[1]` matches) remain targets for Stage 1 `v1.2` once real human labels are collected across roles.
8. **438-Row 4-Role Synthetic Workbook Stress Test (`ai_synthetic_01..03`):** Running `ml_eval-v1.1-starter` across `438` AI-generated synthetic answers covering all `146` questions (`56` DS, `27` SDE, `33` AI Engineer, `30` ML Engineer; [synthetic_workbook_stress_test.json](../experiments/synthetic_workbook_stress_test.json)) — strictly a robustness diagnostic, **not** human student validation — quantified three `v1.1-starter` weaknesses for `v1.2`:
   - **Variant & Role Separation:** Mean quality scores across clean (`ai_synthetic_01`), discourse-prefixed (`ai_synthetic_02`), and truncated (`ai_synthetic_03`) triplets were `71.58` / `71.45` / `69.46` (mean coverage `0.3663` / `0.3731` / `0.3252`); `78`/`146` (`53.4%`) truncated answers scored lower than their clean counterparts (mean drop `2.12` pts). Per-role `ai_synthetic_01` means were higher on DS (`76.93`, cov `0.4637`) and SDE (`74.62`, cov `0.43`) than AI Engineer (`65.62`, cov `0.2743`) and ML Engineer (`65.42`, cov `0.2284`).
   - **Prefix Sensitivity (`top_clauses[0]` Fragility):** `90.4%` of `ai_synthetic_02` vs `ai_synthetic_01` pairs stayed within `5.0` pts (median `|Δ| = 0.7`, mean `|Δ| = 1.92`, `p95 = 9.8`), but outlier swings (`ds_ml_001`: `97.4 -> 74.9`, `-22.5`; `ds_nlp_001`: `97.4 -> 79.9`, `-17.5`; `sde_lang_001`: `73.0 -> 89.0`, `+16.0`) confirmed that a leading filler phrase can alter `top_clauses[0]` selection or flip borderline NLI probabilities.
   - **Clean-Paraphrase False Contradictions & False Irrelevance:** `53`/`146` clean `ai_synthetic_01` rows triggered `57` false contradiction flags (`18` DS, `14` AI Engineer, `11` SDE, `10` ML Engineer), caused by `top_clauses[0]` selecting an adjacent contrast clause (`ds_dl_004` `0.9618`, `ds_sql_002` `0.92`, `ds_nlp_002` `0.9082`) or `nli-roberta-base` oversensitivity on concise paraphrases (`sde_dsa_001` `0.9721`, `ds_sql_003` `0.9713`, `sde_os_003` `0.9539`). Three on-topic `ai_synthetic_01` answers (`ds_nlp_003` -> `23.2`, `ai_pe_001` -> `10.9`, `mle_eval_001` -> `11.3`) were also misclassified as `irrelevant` (`P(irrelevant) = 0.5977`, `0.995`, `0.9786`), reinforcing that multi-role real student labels + top-`k` NLI clause matching (`k >= 2`) + contradiction threshold recalibration are essential for `v1.2`.
9. **`ml_eval-v1.2-nli-ablation` Experiment (`artifacts/v1_2`, frozen `v1.1-starter` preserved in `artifacts/v1`):** Implemented similarity-bounded `top-3` clause verification ([`select_concept_from_clauses`](../src/ml_eval/nli.py), `top_k_sim_band = 0.20`), hybrid lexical-semantic clause ordering (`+0.15 * token_recall` while keeping cosine features pure), comma sub-clause slicing for dense enumerations (`>= 14` words), and `train`-calibrated `balanced_f05` thresholds (`contradiction_flag = 0.85`, `contradiction_margin = 0.15`, `min_sim_for_contradiction = 0.45`; `1119.0 MB` peak RSS):
   - **438-Row Synthetic Stress Test ([synthetic_workbook_stress_test_v1_2.json](../experiments/synthetic_workbook_stress_test_v1_2.json)):** False contradictions on clean `ai_synthetic_01` answers dropped **75.5%** (`53` -> `13` rows; `57` -> `14` flags), mean concept coverage rose `0.3663` -> `0.4454` (mean score `71.58` -> `75.28`, median `70.6` -> `77.2`), prefix stability tightened (`within_5_pts_pct` `90.4%` -> `93.2%`; `p95 |Δ|` `9.8` -> `5.8`), and truncation sensitivity rose (`53.4%` -> `82.9%` lower on `s03`, mean drop `3.73`). Per-role `ai_synthetic_01` means reached `79.17` SDE, `78.74` DS, `71.78` AI Engineer, `69.17` ML Engineer; on the 90-question reference-answer sanity check ([role_bank_nli_diagnostics_v1_2.json](../experiments/role_bank_nli_diagnostics_v1_2.json)), role means rose to `98.14` SDE / `94.42` AI / `95.34` MLE (`0` off-topic FPs; `1` `ai_nn_001` false contradiction caused by `"instead of"` splitting).
   - **Starter Holdout Comparison ([stage1_v1_2_report.json](../experiments/stage1_v1_2_report.json)):** Untouched `test` achieved `0.60` contradiction precision (`6/15` caught, `4` FPs, `non_contradicted_fpr = 0.031`), `0.9201` relevance macro-F1, `0.5521` 4-class concept macro-F1, and `40.86` adversarial MAE (vs `41.28` in `v1.1`). Notably, `train` GroupKFold CV selected `ridge` (`14.07` CV MAE) over `random_forest` (`14.11` CV MAE, even though `random_forest` improved on `val` from `10.37` -> `9.90` MAE and `0.9282` Spearman ρ), so overall untouched `test` MAE moved `9.17` -> `11.68` (`spearman_rho = 0.9382`), while `artifacts/v1/` remains preserved until real student Data Gate retraining.
