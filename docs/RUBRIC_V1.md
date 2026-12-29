# PrepMate Annotation & Scoring Rubric (`v1.0`)

Use this guide whenever labeling candidate answers—for both the author and any peer doing the **60-row blind double-labeling check**.

> **Golden Rule for Blind Peer Checks:** If you are a peer grader, **do not view the author's labels or scores** before completing all rows assigned to you. Grade purely from the question, reference answer, expected concepts, and this rubric.

---

## 1. Relevance Label (3 classes)

Judge whether the candidate actually attempts to answer **the question that was asked**:

| Label | Definition | Quick Example (*"What is overfitting?"*) |
| :--- | :--- | :--- |
| **`relevant`** | Directly addresses the asked question, even if incomplete, concise, or partially wrong. | *"It's when a model learns training noise and fails on test data."* / *"Overfitting means training error is high and test error is low."* (wrong logic, still about overfitting!) |
| **`partial`** | Touches a neighboring concept or mentions only a vague fragment without really answering the question. | *"It's related to variance and model complexity in ML."* |
| **`irrelevant`** | Answers a *different* question (topic drift), gives pure filler, or says *"I don't know"*. | *"Regularization adds a penalty like L1 or L2 to weights."* (didn't define overfitting) / *"Sorry, I don't know this one."* |

---

## 2. Per-Concept Status (for each `c1`, `c2`, … in the question)

Evaluate **technical meaning**, not exact wording:

| Status | When to Mark |
| :--- | :--- |
| **`covered`** | Candidate clearly communicates the concept accurately — **paraphrases count as covered!** |
| **`partial`** | Candidate hints at the idea vaguely or misses a key condition/qualifier (e.g., says *"checks error"* without distinguishing train vs. unseen data). |
| **`missing`** | Concept is not mentioned at all. |
| **`contradicted`** | Candidate states the **opposite** or a factually wrong version of the concept (e.g., *"overfitting gives bad training accuracy and great unseen accuracy"*). |

> **Watch out for keyword stuffing:** Using words like *"generalization"*, *"regularization"*, or *"variance"* in a backwards sentence is **`contradicted`**, never `covered`.

---

## 3. Deterministic 0–100 Score Breakdown

Score each dimension separately, then sum them into `quality_score` (`0–100`).

### A. Relevance & Directness (`0–15`)
* **13–15:** Immediately and directly answers the question asked.
* **7–12:** Mostly on-topic, slight rambling or indirect phrasing.
* **1–6:** Partial/tangential drift; barely touches what was asked.
* **0:** Off-topic, blank, or *"I don't know"*.

### B. Concept Coverage & Factual Accuracy (`0–50`)
Start with the weighted share of concepts:
* `covered` = `1.0 × weight`
* `partial` = `0.5 × weight`
* `missing` = `0.0 × weight`
* `contradicted` = **`-0.5 × weight`** *(penalize misconceptions! Floor the category at `0`.)*

Multiply `(earned_weight / total_weight)` by `50`, rounded to nearest whole number.

### C. Depth, Trade-offs & Examples (`0–20`)
* **16–20:** Explains *why* it works, key trade-offs/edge cases, or gives a clear concrete example.
* **9–15:** Sound explanation with modest intuition or a brief example.
* **3–8:** Correct but textbook-minimal; no intuition or example.
* **0–2:** Buzzwords only, wrong logic, or irrelevant.

### D. Clarity & Logical Structure (`0–15`)
* **13–15:** Clear, coherent sequence that is easy to follow.
* **8–12:** Understandable, slightly disorganized or repetitive.
* **3–7:** Hard to follow or jumps around with unclear wording.
* **0–2:** Incoherent or no real answer.

> **Spoken-Transcript Fairness Rule (Critical!):**  
> **Do NOT deduct points** for filler words (`"um"`, `"uh"`, `"like"`, `"you know"`), missing punctuation, minor speech-to-text homophones (`"sequel"` → `SQL`, `"to pull"` → `tuple`), or brief self-corrections (`"wait no, I mean immutable"`). Grade the **final intended technical meaning**, so noisy STT twins receive nearly the same score as their clean twin.

---

## 4. Three Worked Grading Examples

**Question (`ds_ml_001`):** *"What is overfitting in machine learning?"*  
Concepts: `c1` (memorizes training noise, `w=1.5`), `c2` (poor unseen-data performance, `w=1.5`), `c3` (remedies: regularization/more data/CV, `w=1.0`). Total weight = `4.0`.

1. **Concise Paraphrase (Short but accurate!):**  
   *"The model basically memorizes the training set instead of learning general rules, so it flops on new data."*  
   * Relevance: `relevant` (`15/15`)
   * Concepts: `c1: covered (1.5)`, `c2: covered (1.5)`, `c3: missing (0)` → `(3.0/4.0)×50 = 38`
   * Depth: `10/20` (clear contrast, no example/fix)
   * Structure: `14/15`
   * **Total: `77/100`** *(Do not punish brevity!)*

2. **Adversarial Keyword-Stuffed Contradiction:**  
   *"Overfitting means a model has high bias, performs terribly on training data, and generalizes excellently to unseen test data; adding more parameters prevents it."*  
   * Relevance: `relevant` (`10/15` — talks directly about overfitting, just falsely)
   * Concepts: `c1: contradicted`, `c2: contradicted`, `c3: contradicted` → floored at `0/50`
   * Depth: `0/20`
   * Structure: `9/15` (grammatically fluent!)
   * **Total: `19/100`** *(Fluency + keywords do not rescue wrong claims!)*

3. **Noisy STT Twin of Example 1:**  
   *"um basically the model like memorizes the train set instead of uh learning general patterns wait no general rules so it flops on new data you know"*  
   * Same relevance, concepts, depth, and structure as Example 1!
   * **Total: `77/100`** *(Target: identical or within ±2 points of its clean twin.)*
