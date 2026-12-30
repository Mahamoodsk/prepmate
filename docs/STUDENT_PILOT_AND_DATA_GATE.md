# PrepMate Data Gate & Student Pilot Playbook

Use this guide to run **Stage 1's Data Gate** (real human answer collection + 60-row blind peer double-labeling) and **Section 16 Real User Testing** with 3–5 classmates or friends.

> **Why this matters:** `ml_eval-v1.1-starter` is currently trained and evaluated on 256 starter rows (`synthetic` / `noisy_stt`, `seed_draft`). Before putting model metrics on a resume or portfolio, replace/augment those with genuine human student answers and verify inter-annotator agreement (`compute_agreement.py`).

---

## Part 1 — Collect Real Human Answers (Google Sheet & Candidate-Safe CSVs)

Share the **[PrepMate Data Gate Google Sheet](https://docs.google.com/spreadsheets/d/1e83tRbWAh8yV37E3fjefH0UGTyyMLTJKieqkLM-mw9k/edit)** or the standalone **candidate-safe** CSVs (all omit `reference_answer` and `expected_concepts` so classmates answer naturally without copying):

| Role | Questions | Rows (3 per Q) | File |
| :--- | :---: | :---: | :--- |
| **Data Scientist** | `56` | `168` | [`answer_collection_sheet.csv`](../data/annotation/answer_collection_sheet.csv) |
| **SDE** | `27` | `81` | [`answer_collection_sde.csv`](../data/annotation/answer_collection_sde.csv) |
| **AI Engineer** | `33` | `99` | [`answer_collection_ai.csv`](../data/annotation/answer_collection_ai.csv) |
| **ML Engineer** | `30` | `90` | [`answer_collection_mle.csv`](../data/annotation/answer_collection_mle.csv) |

### Instructions for Classmates / Contributors
1. Assign each contributor an anonymous ID (e.g., `peer_01`, `peer_02` — avoid storing personal emails inside datasets; `sheet-status` flags email-like IDs automatically).
2. Ask them to write natural spoken-style technical answers in `candidate_answer` **without** looking up textbook definitions.
3. Encourage variety: a mix of strong answers, partial/incomplete recollections, and honest *"Not sure / don't remember"* responses on unfamiliar questions.
4. Check live collection progress anytime or export the workbook directly (no manual CSV copying required):

```bash
# Option A: Pull directly from the authenticated Google Sheet & check Data Gate milestones
PYTHONPATH=src python scripts/human_annotation_kit.py pull-sheet

# Option B: Check a manually downloaded Excel workbook or completed CSVs
PYTHONPATH=src python scripts/human_annotation_kit.py sheet-status \
  data/annotation/live_data_gate.xlsx
```

> **Scope tip for a quick 1-week Data Gate:** Start with **Data Scientist first** (`questions_ds_v2.jsonl`) — even `120–160` real human answers across `30–40` DS questions gives a strong real validation/test foundation before repeating for SDE/AI/ML.

---

## Part 2 — Grade Real Answers & Run the 60-Row Blind Peer Check

### Step 1: Prepare the Grader Sheet (Author Eyes Only)
`prepare-grading` accepts either the multi-tab `.xlsx` export or role CSVs, skips `Instructions`/`Pilot Feedback`, and attaches `reference_answer`, `expected_concepts`, and rubric columns strictly to rows where `candidate_answer` is non-empty:

```bash
PYTHONPATH=src python scripts/human_annotation_kit.py prepare-grading \
  data/annotation/live_data_gate.xlsx \
  --questions data/processed/questions_ds_v2.jsonl \
  --out data/annotation/grading_ds_completed.csv
```

Open `grading_ds_completed.csv` and grade each answer strictly using [`RUBRIC_V1.md`](RUBRIC_V1.md):
- `relevance_label`: `relevant`, `partial`, or `irrelevant`
- `concept_labels_json`: accepts full JSON (`{"c1": "covered", "c2": "missing"}`), `c1=covered; c2=missing`, OR comma-separated statuses matching concept order (`covered, missing, partial`)
- `rubric_relevance` (`0–15`), `rubric_concepts` (`0–50`), `rubric_depth` (`0–20`), `rubric_structure` (`0–15`)
- `quality_score` (leave blank to auto-sum the 4 rubric columns, or enter total within ±0.5)

### Step 2: Validate into `LabeledAnswer` JSONL & Export Blind 60-Row Peer Sheet
```bash
PYTHONPATH=src python scripts/human_annotation_kit.py to-jsonl \
  data/annotation/grading_ds_completed.csv \
  --questions data/processed/questions_ds_v2.jsonl \
  --out data/processed/answers_ds_human_v1.jsonl \
  --blind-out data/annotation/peer_blind_60_human_completed.csv
```

### Step 3: Blind Double-Labeling Agreement Check (60 Rows)
Ask **1 peer** to grade the 60 rows in `peer_blind_60_human_completed.csv` (which hides your scores and labels) using [`RUBRIC_V1.md`](RUBRIC_V1.md) (`peer_relevance`, `peer_concept_labels_json`, `peer_quality_score`), then measure agreement:

```bash
PYTHONPATH=src python scripts/compute_agreement.py \
  data/processed/questions_ds_v2.jsonl \
  data/processed/answers_ds_human_v1.jsonl \
  data/annotation/peer_blind_60_human_completed.csv
```

**Target Agreement Benchmarks:**
- **Relevance Cohen's κ:** `≥ 0.75`
- **Score MAE:** `≤ 8` points (with Spearman ρ `≥ 0.85`)
- Inspect the top 5 printed disagreements together and tighten rubric rules if gaps exceed 15 points.

### Step 4: Freeze Splits & Retrain on Real Human Labels
```bash
PYTHONPATH=src python scripts/make_splits.py \
  data/processed/questions_ds_v2.jsonl \
  --answers data/processed/answers_ds_human_v1.jsonl \
  --out data/processed/splits_human_v1.json
```
Then update/run `scripts/extract_features.py` and `scripts/train_stage1.py` against `answers_ds_human_v1.jsonl` + `splits_human_v1.json` (evaluate `test` **once** at the end!).

---

## Part 3 — Real Student Pilot Testing (3–5 Students)

Before each student starts a live mock interview on PrepMate:

1. **Read the 30-second briefing aloud:**
   - PrepMate is a practice simulation; browser Focus Mode tracks tab visibility/blur only and cannot lock their OS.
   - Camera preview stays strictly local in the browser; raw audio/video are never saved.
   - Transcripts are stored **only** if they explicitly check the optional save-transcript box (otherwise scores/counts only).
   - If using browser speech dictation (instead of local `faster-whisper`), disclose that the browser's speech vendor processes voice transiently.
2. **Run a 15–30 minute session (`live_mock` mode):**
   - Ask them to switch tabs at least once (or keep focus) to test warnings naturally, then open their **Post-Interview Report**.
3. **Collect structured feedback in [`student_pilot_feedback_template.csv`](../data/annotation/student_pilot_feedback_template.csv):**
   - Perceived score fairness (`1–5`), question quality (`1–5`), follow-up realism (`1–5`), any specific inaccurate question IDs, voice vs. text experience, latency comfort, and suggested improvements.
4. **Act on pilot findings:**
   - Inspect every `inaccurate_question_ids` report against `RUBRIC_V1.md` and `EvaluationSignal` coverage details.
   - Never fabricate or inflate user/student counts when documenting results.
