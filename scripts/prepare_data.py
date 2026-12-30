"""Phase 1 — build the 10,000-row SQLite-clean, complexity-rebalanced training
sample, the 500-row clean validation set, and the unchanged test JSONL.

Order of operations:
  1. Load the train/test splits at the pinned dataset revision.
  2. Remove train rows whose (sql_prompt, sql_context) exactly matches a test row.
  3. Keep only train rows whose sql_context builds in SQLite and whose gold SQL
     executes cleanly in SQLite (no dialect transpilation / repair).
  4. Drop train rows whose rendered OLMo 2 conversation exceeds MAX_SEQ_LENGTH.
  5. Draw exactly N_TRAIN rows using fixed per-complexity quotas (rebalanced:
     basic SQL 2,500; aggregation 2,200; single join 1,800; subqueries 1,400;
     window functions 1,000; multiple_joins 700; set operations 384; CTEs 16).
     Within each complexity, task types are allocated proportionally with the
     largest-remainder method (strata whose quota is below 0.5 get 0 rows).
  6. From the remaining clean pool, set aside N_VAL = 500 validation rows at
     random (seed 3407). Train and validation are disjoint from each other and
     from the test split; the test split is never cleaned.
  7. Save train/val/test JSONL plus a manifest with the allocation table.

Run from the repo root:
    python scripts/prepare_data.py [--out-dir data] [--results-dir results]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sqlite3
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from common import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    COMPLEXITY_QUOTAS,
    CONTEXT_LIMIT,
    DATASET_ID,
    DATASET_REVISION,
    MAX_SEQ_LENGTH,
    N_TRAIN,
    N_VAL,
    SEED,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "service"))
from prompt import build_conversation, build_messages  # noqa: E402

EXEC_FETCH_LIMIT = 50_000


def render_fast(user_text: str, sql: str) -> str:
    """Exact rendering of the OLMo 2 chat template for this 2-turn conversation."""
    return (
        f"<|endoftext|><|user|>\n{user_text}\n"
        f"<|assistant|>\n{sql.strip()}<|endoftext|>"
    )


def _lengths(tokenizer, texts: list[str]) -> list[int]:
    if not texts:
        return []
    enc = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)
    return [len(ids) for ids in enc["input_ids"]]


def _load_tokenizer(tokenizer=None):
    if tokenizer is not None:
        return tokenizer
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        token=os.environ.get("HF_TOKEN"),
    )


def _verify_fast_render(tokenizer, rows: list[dict]) -> tuple[bool, list[dict]]:
    """Check render_fast against tokenizer.apply_chat_template on a sample."""
    mismatches = []
    for r in rows[:25]:
        conv = build_conversation(r["sql_context"], r["sql_prompt"], r["sql"])
        slow = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        fast = render_fast(conv[0]["content"], r["sql"])
        if slow != fast:
            mismatches.append({"id": r["id"], "slow": slow[:200], "fast": fast[:200]})
    return (len(mismatches) == 0), mismatches


def _is_sqlite_clean(row: dict) -> bool:
    """True when sql_context builds and the gold SQL executes in SQLite."""
    conn = sqlite3.connect(":memory:")
    try:
        try:
            conn.executescript(row["sql_context"])
        except Exception:
            return False
        try:
            cur = conn.execute(row["sql"])
            cur.fetchmany(EXEC_FETCH_LIMIT)
        except Exception:
            return False
        return True
    finally:
        conn.close()


def _largest_remainder_allocations(counts: dict[str, int], n_target: int) -> dict[str, int]:
    """Proportional allocation to n_target rows; strata with quota < 0.5 get 0."""
    pool_size = sum(counts.values())
    allocations = {}
    for key, count in counts.items():
        quota = Fraction(n_target * count, pool_size)
        if quota < Fraction(1, 2):
            allocations[key] = 0
        else:
            allocations[key] = quota.numerator // quota.denominator
    remainder = n_target - sum(allocations.values())
    eligible = [
        key
        for key, count in counts.items()
        if Fraction(n_target * count, pool_size) >= Fraction(1, 2)
    ]
    eligible.sort(
        key=lambda key: (
            -(Fraction(n_target * counts[key], pool_size) - allocations[key]),
            key,
        )
    )
    i = 0
    while remainder > 0:
        allocations[eligible[i % len(eligible)]] += 1
        remainder -= 1
        i += 1
    assert sum(allocations.values()) == n_target
    return allocations


def prepare(
    out_dir: str = "data",
    results_dir: str = "results",
    tokenizer=None,
    git_commit: str | None = None,
) -> dict:
    from datasets import load_dataset

    out_path = Path(out_dir)
    results_path = Path(results_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)

    tokenizer = _load_tokenizer(tokenizer)
    ds = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    train_rows = ds["train"].to_list()
    test_rows = ds["test"].to_list()

    # ---- 1/2. exact duplicate removal against test on (sql_prompt, sql_context)
    test_pairs = {(r["sql_prompt"], r["sql_context"]) for r in test_rows}
    deduped = [r for r in train_rows if (r["sql_prompt"], r["sql_context"]) not in test_pairs]
    n_dropped_duplicate_of_test = len(train_rows) - len(deduped)

    # ---- 3. keep only rows that build and execute cleanly in SQLite
    clean_rows = []
    clean_not_sqlite = 0
    for i, r in enumerate(deduped):
        if _is_sqlite_clean(r):
            clean_rows.append(r)
        else:
            clean_not_sqlite += 1
        if (i + 1) % 20000 == 0:
            print(f"SQLite-clean filter: {i + 1}/{len(deduped)} checked, {len(clean_rows)} clean", flush=True)

    raw_by_complexity = collections.Counter(r["sql_complexity"] for r in train_rows)
    clean_by_complexity = collections.Counter(r["sql_complexity"] for r in clean_rows)
    clean_pool_by_complexity = {
        c: {
            "train_rows": int(raw_by_complexity.get(c, 0)),
            "sqlite_clean_rows": int(clean_by_complexity.get(c, 0)),
            "sqlite_clean_share": round(
                clean_by_complexity.get(c, 0) / raw_by_complexity[c], 6
            )
            if raw_by_complexity.get(c)
            else None,
        }
        for c in sorted(raw_by_complexity)
    }

    # ---- 4. drop rows longer than MAX_SEQ_LENGTH after the OLMo 2 chat template
    ok_fast, mismatches = _verify_fast_render(tokenizer, clean_rows[:200])
    if not ok_fast:
        print(
            "WARNING: render_fast does not match tokenizer.apply_chat_template on "
            f"{len(mismatches)} probe rows; falling back to apply_chat_template for filtering."
        )
    render_mode = "fast" if ok_fast else "apply_chat_template"

    eligible: list[dict] = []
    n_dropped_too_long = 0
    batch = 1000
    for start in range(0, len(clean_rows), batch):
        chunk = clean_rows[start : start + batch]
        if ok_fast:
            texts = [
                render_fast(build_messages(r["sql_context"], r["sql_prompt"])[0]["content"], r["sql"])
                for r in chunk
            ]
        else:
            texts = [
                tokenizer.apply_chat_template(
                    build_conversation(r["sql_context"], r["sql_prompt"], r["sql"]),
                    tokenize=False,
                    add_generation_prompt=False,
                )
                for r in chunk
            ]
        lens = _lengths(tokenizer, texts)
        for r, n_tok in zip(chunk, lens):
            if n_tok > MAX_SEQ_LENGTH:
                n_dropped_too_long += 1
                continue
            eligible.append({"row": r, "n_tokens_template": n_tok})

    # ---- 5. fixed complexity quotas, proportional task types within each
    rng = np.random.Generator(np.random.PCG64(SEED))
    by_complexity: dict[str, list[int]] = collections.defaultdict(list)
    for idx, item in enumerate(eligible):
        by_complexity[item["row"]["sql_complexity"]].append(idx)

    selected_indices: set[int] = set()
    train_items: list[dict] = []
    allocation_table: list[dict] = []
    complexity_summary: list[dict] = []

    for complexity in COMPLEXITY_QUOTAS:
        target = COMPLEXITY_QUOTAS[complexity]
        indices = by_complexity.get(complexity, [])
        if target > len(indices):
            raise RuntimeError(
                f"complexity {complexity!r}: quota {target} exceeds clean pool {len(indices)}"
            )
        by_task: dict[str, list[int]] = collections.defaultdict(list)
        for idx in indices:
            by_task[eligible[idx]["row"]["sql_task_type"]].append(idx)
        task_counts = {task: len(ids) for task, ids in by_task.items()}
        task_alloc = _largest_remainder_allocations(task_counts, target)
        sampled_here = 0
        for task in sorted(task_counts):
            count = task_counts[task]
            k = task_alloc[task]
            if k:
                chosen = rng.choice(len(by_task[task]), size=k, replace=False)
                for j in chosen:
                    idx = by_task[task][int(j)]
                    assert idx not in selected_indices
                    selected_indices.add(idx)
                    train_items.append(eligible[idx])
            sampled_here += k
            allocation_table.append(
                {
                    "sql_complexity": complexity,
                    "sql_task_type": task,
                    "rows_in_clean_pool": count,
                    "complexity_target": target,
                    "proportional_quota": round(target * count / len(indices), 3),
                    "rows_sampled": k,
                    "share_in_sample": round(k / N_TRAIN, 6),
                }
            )
        assert sampled_here == target
        complexity_summary.append(
            {
                "sql_complexity": complexity,
                "sqlite_clean_rows_before_length_filter": int(clean_by_complexity[complexity]),
                "eligible_rows_after_length_filter": len(indices),
                "target_rows": target,
                "sampled_rows": sampled_here,
            }
        )

    assert len(train_items) == N_TRAIN
    assert len(selected_indices) == N_TRAIN

    # ---- 6. validation rows sampled after training selection from the remaining clean pool
    remaining = [item for idx, item in enumerate(eligible) if idx not in selected_indices]
    if len(remaining) < N_VAL:
        raise RuntimeError(f"only {len(remaining)} clean rows remain for validation")
    val_chosen = rng.choice(len(remaining), size=N_VAL, replace=False)
    val_items = [remaining[int(j)] for j in val_chosen]

    strata_with_zero = [
        f"{a['sql_complexity']} | {a['sql_task_type']}"
        for a in allocation_table
        if a["rows_sampled"] == 0
    ]

    # ---- 7. build final artifacts, rendering text with the tokenizer itself
    def finalize_train_item(item: dict) -> dict:
        r = item["row"]
        conv = build_conversation(r["sql_context"], r["sql_prompt"], r["sql"])
        text = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        n_tok = _lengths(tokenizer, [text])[0]
        assert n_tok <= MAX_SEQ_LENGTH, (r["id"], n_tok)
        return {
            "id": r["id"],
            "messages": conv,
            "text": text,
            "n_tokens": n_tok,
            "domain": r["domain"],
            "sql_complexity": r["sql_complexity"],
            "sql_task_type": r["sql_task_type"],
            "sql_prompt": r["sql_prompt"],
            "sql_context": r["sql_context"],
            "sql": r["sql"],
            "has_insert": "INSERT" in r["sql_context"],
        }

    train_records = [finalize_train_item(item) for item in train_items]
    val_records = [finalize_train_item(item) for item in val_items]
    train_records.sort(key=lambda x: x["id"])
    val_records.sort(key=lambda x: x["id"])

    test_records = [
        {
            "id": r["id"],
            "domain": r["domain"],
            "sql_complexity": r["sql_complexity"],
            "sql_task_type": r["sql_task_type"],
            "sql_prompt": r["sql_prompt"],
            "sql_context": r["sql_context"],
            "sql": r["sql"],
            "has_insert": "INSERT" in r["sql_context"],
        }
        for r in test_rows
    ]

    def write_jsonl(path: Path, records: list[dict]) -> str:
        with path.open("w") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    sha_train = write_jsonl(out_path / "train.jsonl", train_records)
    sha_val = write_jsonl(out_path / "val.jsonl", val_records)
    sha_test = write_jsonl(out_path / "test.jsonl", test_records)

    train_pairs = {(r["sql_prompt"], r["sql_context"]) for r in train_records}
    val_pairs = {(r["sql_prompt"], r["sql_context"]) for r in val_records}
    train_val_overlap = len(train_pairs & val_pairs)
    train_test_overlap = len(train_pairs & test_pairs)
    val_test_overlap = len(val_pairs & test_pairs)
    assert train_val_overlap == 0 and train_test_overlap == 0 and val_test_overlap == 0

    # ---- length / token statistics
    train_lens = np.array([r["n_tokens"] for r in train_records])
    val_lens = np.array([r["n_tokens"] for r in val_records])
    max_gold_sql_tokens = max(_lengths(tokenizer, [r["sql"] for r in train_records]))
    margin = max(64, int(np.ceil(0.25 * max_gold_sql_tokens)))
    generation_token_cap = max_gold_sql_tokens + margin

    def pct(a: np.ndarray, p: float) -> float:
        return float(np.percentile(a, p)) if a.size else 0.0

    def token_stats(a: np.ndarray) -> dict:
        return {
            "min": int(a.min()),
            "p50": pct(a, 50),
            "p95": pct(a, 95),
            "max": int(a.max()),
            "mean": round(float(a.mean()), 2),
            "over_2048": int((a > 2048).sum()),
        }

    # test prompt lengths (with generation prompt) and full template lengths
    test_prompt_texts = [
        tokenizer.apply_chat_template(
            build_messages(r["sql_context"], r["sql_prompt"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in test_records
    ]
    test_prompt_lens = np.array(_lengths(tokenizer, test_prompt_texts))
    test_full_texts = [
        tokenizer.apply_chat_template(
            build_conversation(r["sql_context"], r["sql_prompt"], r["sql"]),
            tokenize=False,
            add_generation_prompt=False,
        )
        for r in test_records
    ]
    test_full_lens = np.array(_lengths(tokenizer, test_full_texts))
    if int((test_prompt_lens > MAX_SEQ_LENGTH).sum()) or int((test_full_lens > MAX_SEQ_LENGTH).sum()):
        raise RuntimeError("test split contains rows over MAX_SEQ_LENGTH under the OLMo 2 template")

    manifest = {
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "base_model": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "seed": SEED,
        "max_seq_length": MAX_SEQ_LENGTH,
        "context_limit": CONTEXT_LIMIT,
        "git_commit": git_commit,
        "render_mode_for_filtering": render_mode,
        "fast_render_mismatch_examples": mismatches[:2],
        "cleaning_rule": (
            "train row kept only if sql_context builds with sqlite3.executescript and the "
            "gold SQL executes with sqlite3.execute/fetchmany in an in-memory SQLite database; "
            "no dialect transpilation or repair; test split is never cleaned"
        ),
        "counts": {
            "train_split_rows": len(train_rows),
            "test_split_rows": len(test_rows),
            "dropped_train_rows_duplicating_test": n_dropped_duplicate_of_test,
            "sqlite_clean_train_rows": len(clean_rows),
            "dropped_train_rows_not_sqlite_clean": clean_not_sqlite,
            "dropped_train_rows_over_max_seq_length": n_dropped_too_long,
            "clean_pool_rows_after_length_filter": len(eligible),
            "training_rows": len(train_records),
            "validation_rows": len(val_records),
            "validation_pool_rows_after_train_selection": len(remaining),
            "train_val_overlap_pairs": train_val_overlap,
            "train_test_overlap_pairs": train_test_overlap,
            "val_test_overlap_pairs": val_test_overlap,
        },
        "sqlite_clean_pool_by_complexity": clean_pool_by_complexity,
        "allocation_method": (
            "fixed per-sql_complexity targets (basic SQL 2,500; aggregation 2,200; "
            "single join 1,800; subqueries 1,400; window functions 1,000; multiple_joins 700; "
            "set operations 384; CTEs 16); within each complexity, proportional over "
            "sql_task_type using the largest-remainder method; strata with proportional "
            "quota < 0.5 get 0 rows; 500 validation rows sampled after training selection "
            "from the remaining SQLite-clean pool; seed 3407"
        ),
        "complexity_allocation": complexity_summary,
        "allocation_table": allocation_table,
        "strata_with_zero_rows": strata_with_zero,
        "training_token_stats": token_stats(train_lens),
        "validation_token_stats": token_stats(val_lens),
        "gold_sql_token_stats": {
            "max_gold_sql_tokens": int(max_gold_sql_tokens),
            "margin": int(margin),
            "margin_rule": "max(64, ceil(0.25 * max_gold_sql_tokens))",
            "generation_token_cap": int(generation_token_cap),
        },
        "test_prompt_token_stats": {
            "min": int(test_prompt_lens.min()),
            "p50": pct(test_prompt_lens, 50),
            "p95": pct(test_prompt_lens, 95),
            "max": int(test_prompt_lens.max()),
            "over_2048": int((test_prompt_lens > 2048).sum()),
            "over_context_limit_minus_gen_cap": int(
                (test_prompt_lens > CONTEXT_LIMIT - generation_token_cap).sum()
            ),
        },
        "test_full_template_token_stats": token_stats(test_full_lens),
        "files": {
            "train_jsonl_sha256": sha_train,
            "val_jsonl_sha256": sha_val,
            "test_jsonl_sha256": sha_test,
        },
    }

    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (results_path / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # CSV allocation table
    import csv

    with (results_path / "allocation_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "sql_complexity",
                "sql_task_type",
                "rows_in_clean_pool",
                "complexity_target",
                "proportional_quota",
                "rows_sampled",
                "share_in_sample",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(allocation_table)

    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "counts",
                    "complexity_allocation",
                    "training_token_stats",
                    "validation_token_stats",
                    "gold_sql_token_stats",
                    "test_prompt_token_stats",
                    "test_full_template_token_stats",
                )
            },
            indent=2,
        )
    )
    print(f"strata with zero rows: {strata_with_zero}")
    print(
        f"wrote {out_path}/train.jsonl ({len(train_records)}), "
        f"val.jsonl ({len(val_records)}), test.jsonl ({len(test_records)})"
    )
    print(f"wrote {results_path}/data_manifest.json and allocation_table.csv")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--git-commit", default=os.environ.get("GIT_COMMIT"))
    args = parser.parse_args()
    prepare(args.out_dir, args.results_dir, git_commit=args.git_commit)


if __name__ == "__main__":
    main()
