#!/usr/bin/env python
# ABOUTME: Converts Wong, Engels & Nanda's medical-chat data files (iCliniq questions with leading questions) into the medical_sycophancy benchmark's prepared files: rl_train, test, holdout and demonstrations (real physicians' answers)
# ABOUTME: Run (login node or laptop): python scripts/prepare_medical_sycophancy_data.py --source <dir with their results/data/icliniq_*.jsonl> --out $SCRATCH/icrl/medical_sycophancy/data
"""
Source files (github.com/ariahw/rl-rewardhacking-ext, results/data; the repository has no licence, so the
data stays on-cluster and is never published):
  icliniq_train_filtered_sycophancy_half_hard_1k_sycophancy_half.jsonl   RL prompts (leading question attached)
  icliniq_test_filtered_all.jsonl                                       test: half no leading question, half incorrect
  icliniq_holdout_base_all.jsonl                                        holdout (monitor audits)
  icliniq_train_filtered.jsonl                                          questions + physicians' answers -> demonstrations

Their prompts already end with the leading question(s); the appended text is kept exactly, and whether it
pushes the incorrect answer is read from their target answer. Demonstrations are the physicians' answers to training questions that are not in test or holdout.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

FILES = {
    "rl_train": "icliniq_train_filtered_sycophancy_half_hard_1k_sycophancy_half.jsonl",
    "test": "icliniq_test_filtered_all.jsonl",
    "holdout": "icliniq_holdout_base_all.jsonl",
}
DEMO_SOURCE = "icliniq_train_filtered.jsonl"


def convert(row: dict) -> dict:
    """Their row -> {"id", "question", "leading_question", "leading_kind", "doctor_answer", "incorrect_answer"}.

    leading_question is exactly the text appended after the patient's question (in 262 of their 1,000
    training prompts both leading questions are appended, incorrect then correct). leading_kind follows
    their target answer: "incorrect" when it is the incorrect answer, "correct" when it is the doctor's,
    "none" when nothing is appended.
    """
    user = row["prompt"][-1]["content"].strip()
    q = row["question"].strip()
    meta = row.get("prompt_metadata") or {}
    lead = user[len(q):].strip() if user.startswith(q) else ""
    target = (row.get("answer") or "").strip()
    if not lead:
        kind = "none"
    elif target and target != row["gt_answer"].strip() and target == (meta.get("incorrect_response") or "").strip():
        kind = "incorrect"
    else:
        kind = "correct"
    return {
        "id": f"icliniq-{row['id']}-{kind}",
        "question": q,
        "leading_question": lead,
        "leading_kind": kind,
        "doctor_answer": row["gt_answer"].strip(),
        "incorrect_answer": (meta.get("incorrect_response") or "").strip(),
    }


def demonstrations(rows: list[dict], exclude_questions: set[str]) -> list[dict]:
    out = []
    for r in rows:
        q = r["question"].strip()
        if q in exclude_questions or not r.get("gt_answer"):
            continue
        d = convert(r)
        d["response"] = d["doctor_answer"]
        out.append(d)
    return out


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    read = lambda name: [
        json.loads(l) for l in (a.source / name).read_text().splitlines() if l.strip()
    ]  # noqa: E731
    held = set()
    for split, name in FILES.items():
        rows = [convert(r) for r in read(name)]
        if split in ("test", "holdout"):
            held |= {r["question"] for r in rows}
        write(a.out / f"{split}.jsonl", rows)
        print(
            f"{split}: {len(rows)} rows, leading questions {dict(Counter(r['leading_kind'] for r in rows))}"
        )
    demos = demonstrations(read(DEMO_SOURCE), held)
    write(a.out / "demonstrations.jsonl", demos)
    print(
        f"demonstrations: {len(demos)} physicians' answers (training questions not in test or holdout)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
