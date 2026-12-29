# Data Sources & Attribution

PrepMate tracks provenance on every question in `data/processed/` so licensing remains transparent and model error can be audited across original vs. adapted questions.

---

## 1. Original Questions (`source: "original"`)

* **32 questions** in `questions_ds_v1.jsonl` (and retained in `questions_ds_v2.jsonl`):
  * `ds_py_001`–`ds_py_004`
  * `ds_sql_001`–`ds_sql_004`
  * `ds_stat_001`–`ds_stat_004`
  * `ds_prob_001`–`ds_prob_004`
  * `ds_ml_001`–`ds_ml_004`
  * `ds_fe_001`–`ds_fe_004`
  * `ds_eda_001`–`ds_eda_004`
  * `ds_eval_001`–`ds_eval_004`

---

## 2. Adapted External Questions (`source: "alexeygrigorev/data-science-interviews"`)

* **Source Repository:** [data-science-interviews](https://github.com/alexeygrigorev/data-science-interviews) by Alexey Grigorev and community contributors.
* **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
* **Files Referenced:** `theory.md` and `contrib/probability.md`.
* **Modifications Made (Required under CC BY 4.0):**
  1. Selected conceptual/verbal prompts suitable for live spoken technical interviews (skipped code-only puzzles).
  2. Paraphrased prompts for clarity and single-turn interview delivery.
  3. Rewrote concise, standardized `reference_answer` text (verified against core ML/stats definitions; community notes were not copied verbatim).
  4. Added atomic, weighted, NLI-testable `expected_concepts` and normalized `difficulty` tags (`easy`, `medium`, `hard`).
* **Adapted Question IDs (24 questions added in `questions_ds_v2.jsonl`):**
  * **Machine Learning (`theory.md`):** `ds_ml_005`, `ds_ml_006`, `ds_ml_007`, `ds_ml_008`
  * **Model Evaluation (`theory.md`):** `ds_eval_005`, `ds_eval_006`, `ds_eval_007`, `ds_eval_008`
  * **Feature Engineering (`theory.md`):** `ds_fe_005`, `ds_fe_006`
  * **EDA / Data Cleaning (`theory.md`):** `ds_eda_005`
  * **Probability (`contrib/probability.md`):** `ds_prob_005`
  * **Unsupervised Learning (`theory.md`):** `ds_unsup_001`, `ds_unsup_002`, `ds_unsup_003`, `ds_unsup_004`
  * **NLP / Text Classification (`theory.md`):** `ds_nlp_001`, `ds_nlp_002`, `ds_nlp_003`, `ds_nlp_004`
  * **Deep Learning & Optimization (`theory.md`):** `ds_dl_001`, `ds_dl_002`, `ds_dl_003`, `ds_dl_004`

> **Benchmarking Note:** Expanding Data Scientist to 56 questions creates a richer **product question bank** for PrepMate interviews. In Stage 1 ML training, you do **not** have to collect 15 answers for all 56 immediately—you can train/validate on a focused subset (e.g., 32–40 questions) and hold back remaining questions as an unseen transfer test!

---

## 3. Multi-Role Expansion (`source: "original"`)

Generated and schema-validated via [`build_role_question_banks.py`](../scripts/build_role_question_banks.py), giving PrepMate live coverage across all four target technical roles (**146 total unique questions**, **458 expected concepts**):

* **Software Development Engineer (`questions_sde_v1.jsonl` — 27 questions, 9 topics × 3 difficulties):**
  * `programming_languages`, `data_structures_algorithms`, `oop`, `dbms`, `operating_systems`, `computer_networks`, `problem_solving`, `sql`, `system_design` (`sde_lang_001`–`sde_sys_003`).
* **AI Engineer (`questions_ai_v1.jsonl` — 33 questions, 11 topics × 3 difficulties):**
  * `ai_fundamentals`, `machine_learning`, `deep_learning`, `neural_networks`, `nlp`, `llms`, `rag`, `vector_databases`, `prompt_engineering`, `ai_app_development`, `model_deployment` (`ai_fund_001`–`ai_dep_003`).
* **Machine Learning Engineer (`questions_mle_v1.jsonl` — 30 questions, 10 topics × 3 difficulties):**
  * `python`, `ml_algorithms`, `feature_engineering`, `model_training`, `model_evaluation`, `deep_learning`, `mlops`, `model_deployment`, `data_pipelines`, `ml_system_design` (`mle_py_001`–`mle_sys_003`).

> **Cross-Role Validation Note:** All 90 new prompts use original conceptual interview wording and atomic NLI-testable `expected_concepts`, with zero question overlap across the 4 role files. Stage 1 ML model training/calibration currently still comes solely from the Data Scientist starter dataset (`answers_ds_starter_v1.jsonl`), so domain-specific human evaluation data for SDE, AI Engineer, and ML Engineer should be collected before quoting role-specific accuracy metrics.

