"""Freeze leakage-free train/val/test splits grouped strictly by question_id.

Why GroupShuffleSplit instead of random row splitting?
If the same question appears in both train and test, ML models memorize that
question's vocabulary and produce falsely inflated test metrics. Splitting by
`question_id` forces every model to generalize to UNSEEN interview questions.

Usage:
    PYTHONPATH=src python scripts/make_splits.py \
        data/processed/questions_ds_v1.jsonl \
        --answers data/processed/answers_ds_starter_v1.jsonl \
        --out data/processed/splits_v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from validate_data import load_answers, load_questions  # noqa: E402


def create_group_split(
    question_ids: list[str],
    val_frac: float = 0.16,
    test_frac: float = 0.16,
    seed: int = 42,
    topic_by_qid: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    """Split unique question_ids into disjoint train / val / test groups.

    When `topic_by_qid` is provided, val and test pick questions round-robin across
    topics so small holdouts stay diverse instead of clustering on one subject.
    """
    unique_ids = sorted(set(question_ids))
    if len(unique_ids) < 6:
        raise ValueError(f"Need at least 6 unique questions to split, got {len(unique_ids)}.")

    n_val = max(1, round(len(unique_ids) * val_frac))
    n_test = max(1, round(len(unique_ids) * test_frac))

    if topic_by_qid is not None:
        import random

        rng = random.Random(seed)
        by_topic: dict[str, list[str]] = {}
        for qid in unique_ids:
            by_topic.setdefault(topic_by_qid[qid], []).append(qid)
        topics = sorted(by_topic.keys())
        rng.shuffle(topics)
        for items in by_topic.values():
            rng.shuffle(items)

        val_ids: list[str] = []
        test_ids: list[str] = []
        # Pass 1: deal up to n_val distinct topics to val
        val_topics: set[str] = set()
        for t in topics:
            if len(val_ids) >= n_val:
                break
            if by_topic[t]:
                val_ids.append(by_topic[t].pop())
                val_topics.add(t)
        # Pass 2: deal up to n_test distinct topics to test (preferring topics not in val)
        test_order = [t for t in topics if t not in val_topics] + [
            t for t in topics if t in val_topics
        ]
        test_topics: set[str] = set()
        for t in test_order:
            if len(test_ids) >= n_test:
                break
            if by_topic[t] and t not in test_topics:
                test_ids.append(by_topic[t].pop())
                test_topics.add(t)
        # Pass 3: if n_val or n_test exceeds number of topics, cycle remaining items
        turn = 0
        while len(val_ids) < n_val or len(test_ids) < n_test:
            t = topics[turn % len(topics)]
            turn += 1
            if not by_topic[t]:
                continue
            if len(val_ids) < n_val:
                val_ids.append(by_topic[t].pop())
            elif len(test_ids) < n_test:
                test_ids.append(by_topic[t].pop())

        held = set(val_ids) | set(test_ids)
        train_ids = sorted(qid for qid in unique_ids if qid not in held)
        val_ids = sorted(val_ids)
        test_ids = sorted(test_ids)
    else:
        n_holdout = n_val + n_test
        gss_outer = GroupShuffleSplit(n_splits=1, test_size=n_holdout, random_state=seed)
        train_idx, holdout_idx = next(gss_outer.split(unique_ids, groups=unique_ids))

        train_ids = [unique_ids[i] for i in train_idx]
        holdout_ids = [unique_ids[i] for i in holdout_idx]

        rel_test = n_test / n_holdout
        gss_inner = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
        val_rel_idx, test_rel_idx = next(gss_inner.split(holdout_ids, groups=holdout_ids))

        val_ids = sorted(holdout_ids[i] for i in val_rel_idx)
        test_ids = sorted(holdout_ids[i] for i in test_rel_idx)
        train_ids = sorted(train_ids)

    # Hard guarantee: zero question overlap across splits
    assert not (set(train_ids) & set(val_ids))
    assert not (set(train_ids) & set(test_ids))
    assert not (set(val_ids) & set(test_ids))
    assert set(train_ids) | set(val_ids) | set(test_ids) == set(unique_ids)

    return {
        "train_question_ids": train_ids,
        "val_question_ids": val_ids,
        "test_question_ids": test_ids,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create leakage-free question-grouped splits.")
    parser.add_argument("questions", type=Path)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/processed/splits_v1.json"))
    parser.add_argument("--val-frac", type=float, default=0.16)
    parser.add_argument("--test-frac", type=float, default=0.16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    questions, q_err = load_questions(args.questions)
    if q_err:
        print("\n".join(q_err), file=sys.stderr)
        return 1
    answers, a_err = load_answers(args.answers, questions)
    if a_err:
        print("\n".join(a_err), file=sys.stderr)
        return 1

    topic_by_qid = {qid: q.topic for qid, q in questions.items()}
    split = create_group_split(
        [a.question_id for a in answers],
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
        topic_by_qid=topic_by_qid,
    )
    payload = {
        "seed": args.seed,
        "grouping_key": "question_id",
        "source_answers_file": str(args.answers),
        **split,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for name in ("train", "val", "test"):
        qids = set(split[f"{name}_question_ids"])
        rows = [a for a in answers if a.question_id in qids]
        topics = dict(sorted(Counter(questions[q].topic for q in qids).items()))
        rels = dict(sorted(Counter(a.relevance_label for a in rows).items()))
        print(f"{name:5s}: {len(qids):2d} questions | {len(rows):3d} answers | rel={rels}")
        print(f"       topics={topics}")
    print(f"\nSaved frozen split -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
