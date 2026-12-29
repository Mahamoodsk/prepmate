# PrepMate 2.0 — Architecture & Locked Stage 1 Blueprint

## 1. Scope Decisions (Locked)

* **Primary Stage 1 Role:** `data_scientist` (100% focus first). Schema natively supports `sde`, `ai_engineer`, and `ml_engineer` as pure data additions later.
* **Hardware Target:** **8 GB RAM laptop (CPU-first)**. Avoid oversized transformers and never run multiple heavy runtimes unnecessarily. Plan compact models (`all-MiniLM-L6-v2` + compact NLI cross-encoder such as `nli-MiniLM2-L6-H768` or `nli-deberta-v3-xsmall`), plus ONNX quantization if needed before cloud deployment.
* **Dataset Strategy:** ~30–35 curated Data Scientist questions × ~14–15 labeled answers ≈ **450–525 rows** across 8 answer archetypes (complete, concise paraphrase, partial, vague, adversarial keyword-stuffed/inverted, topic drift, irrelevant/"I don't know", and noisy spoken-style twins).
* **Quality Check:** Optional/planned **60-row blind peer double-labeling check** to measure inter-annotator agreement (Cohen's κ on relevance, MAE on quality score).

---

## 2. Decoupled Dual-Engine Architecture

| Engine | Responsibility | Strict Boundary |
| :--- | :--- | :--- |
| **ML Evaluation Engine (`src/ml_eval/`)** | Preprocess text, classify relevance, compute semantic similarity, verify concept coverage/contradiction via NLI, score quality (0–100), extract structure indicators, emit `next_move_hint`. | **Stateless & deterministic. Zero LLM grading calls.** |
| **AI Interview Engine *(Stage 2)*** | Manage interview plan, turn count (**max 2 follow-ups per main question**), tone, and natural follow-up wording. | **Consumes read-only `EvaluationSignal`. Never invents grades or reveals answers in `live_mock` mode.** |

The exact JSON contract is implemented in `src/ml_eval/schemas.py` (`EvaluationSignal`).

---

## 3. Target System Architecture (Stages 2–3)

* **Frontend:** React + TypeScript + Vite + Tailwind (local-only `getUserMedia` preview, WebSocket client, debounced `FocusMonitor`, timer, consent modal, results dashboard).
* **Backend:** FastAPI + REST (auth, roles, sessions, results, data deletion) + WebSocket (`/ws/interview/{session_id}`). Models loaded once at startup (or isolated worker).
* **Storage:** PostgreSQL (JSONB `expected_concepts` and `evaluation_json`, nullable `transcript` honoring opt-in consent, `model_version`, hard cascade delete endpoint `DELETE /account/data`).
* **Deployment Note:** PyTorch + spaCy + transformers require more than 512 MB free-tier containers. Plan either **ONNX Runtime quantized models** or a **2–4 GB container**.

---

## 4. Five-Warning Focus Mode Policy (Distraction-Aware, Not Lockdown)

Browser events cannot stop users from switching apps, using a second device, or checking OS popups. PrepMate tracks supported events transparently:

* **Warning events:** `visibilitychange` (`hidden`) and `window.blur` — **merged with a 2s deduplication window** so one `Alt+Tab` counts as **1 warning**, plus a **2s grace window** (ignores permission dialogs & accidental micro-clicks) and a **5s cooldown**.
* **Non-warning alerts:** `beforeunload` confirm prompt, mic disconnect pause prompt, and neutral sustained background-noise banner (Web Audio RMS).
* **Ladder:**
  * `1/5`: Info toast
  * `2/5`: Amber reminder banner
  * `3/5`: Orange modal (click *Resume*)
  * `4/5`: Red final-warning modal (*I Understand, Resume*)
  * `5/5`: In `live_mock`, pause & mark `ended_focus_limit` (preserving partial report for answered questions). In `practice`, warn-only.

---

## 5. Privacy Boundaries

* **Stored:** Account metadata (`argon2` password hash), config, numeric ML scores, concept statuses, focus event counts/types/timestamps, recommendations. Transcripts **only when user explicitly opts in**.
* **Transient (RAM only):** Audio bytes during STT (discarded immediately after transcription); de-identified Q+A text sent to LLM.
* **Never collected or stored:** Raw audio/video files, server-side camera frames, screen captures, keystrokes, clipboard, tab titles/URLs, or "cheating probability" labels.
* **Retention & deletion:** Self-serve transcript wipe and account cascade delete. Stage 3 STT prefers self-hosted `faster-whisper` or verified zero-retention API; browser Web Speech API is prototype-only with clear disclosure.

---

## 6. Stage 1 → Stage 2 Exit Gates (Targets to Measure, Not Claims)

1. Beats TF-IDF, keyword-coverage, and formula/Ridge baselines on **unseen questions** (`GroupKFold` / held-out `question_id` test split).
2. Relevance macro-F1 approaches human agreement ceiling.
3. Quality Score MAE lands close to human inter-annotator MAE with strong Spearman ρ.
4. Catches majority of adversarial keyword-stuffed contradiction cases.
5. Clean vs. noisy-STT twin answers produce closely matching scores (no heavy filler penalty).
6. CPU latency and peak RAM measured on target budget (8 GB RAM compatibility verified).
7. Honest `MODEL_CARD.md` documenting real metrics, error analysis, and limitations.
