"""Record dataset statistics: row counts, domains, complexity/task mix, INSERT coverage.

Run from the repo root:
    python scripts/explore_domains.py [--out results/exploration.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

from common import DATASET_ID, DATASET_REVISION

FIELDS = [
    "id",
    "domain",
    "domain_description",
    "sql_complexity",
    "sql_complexity_description",
    "sql_task_type",
    "sql_task_type_description",
    "sql_prompt",
    "sql_context",
    "sql",
    "sql_explanation",
]


def _split_summary(rows: list[dict]) -> dict:
    n = len(rows)
    domain_counts = collections.Counter(r["domain"] for r in rows)
    complexity_counts = collections.Counter(r["sql_complexity"] for r in rows)
    task_counts = collections.Counter(r["sql_task_type"] for r in rows)
    cross = collections.Counter((r["sql_complexity"], r["sql_task_type"]) for r in rows)
    insert_n = sum("INSERT" in r["sql_context"] for r in rows)
    return {
        "rows": n,
        "domains": len(domain_counts),
        "domain_counts": dict(domain_counts.most_common()),
        "sql_complexity_counts": dict(complexity_counts.most_common()),
        "sql_task_type_counts": dict(task_counts.most_common()),
        "sql_complexity_x_sql_task_type_counts": {
            f"{c} | {t}": v for (c, t), v in sorted(cross.items())
        },
        "rows_with_INSERT_in_sql_context": insert_n,
        "share_with_INSERT_in_sql_context": round(insert_n / n, 6) if n else None,
    }


def explore(out_path: str | None = "results/exploration.json") -> dict:
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    train = ds["train"].to_list()
    test = ds["test"].to_list()

    test_pairs = {(r["sql_prompt"], r["sql_context"]) for r in test}
    train_exact_dups_of_test = sum(
        (r["sql_prompt"], r["sql_context"]) in test_pairs for r in train
    )

    report = {
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "columns": FIELDS,
        "columns_match_expected": all(
            list(r.keys()) == FIELDS for r in (train[0], test[0])
        ),
        "train": _split_summary(train),
        "test": _split_summary(test),
        "train_rows_whose_prompt_and_context_exactly_match_a_test_row": train_exact_dups_of_test,
    }

    if out_path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {out}")

    print(f"train rows: {report['train']['rows']}, test rows: {report['test']['rows']}")
    print(f"train domains: {report['train']['domains']}, test domains: {report['test']['domains']}")
    print(f"train complexity: {report['train']['sql_complexity_counts']}")
    print(f"train task types: {report['train']['sql_task_type_counts']}")
    print(
        "INSERT coverage (train/test): "
        f"{report['train']['share_with_INSERT_in_sql_context']:.4f} / "
        f"{report['test']['share_with_INSERT_in_sql_context']:.4f}"
    )
    print(
        "train rows duplicating a test row exactly on (sql_prompt, sql_context): "
        f"{train_exact_dups_of_test}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/exploration.json")
    args = parser.parse_args()
    os.makedirs("results", exist_ok=True)
    explore(args.out)


if __name__ == "__main__":
    main()
