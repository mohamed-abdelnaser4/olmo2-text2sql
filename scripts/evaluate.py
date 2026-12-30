"""Phase 3 — evaluate base / fine-tuned / quantized models on the full Gretel test split.

Runs only on Colab (never on Azure, never inside the service image).
The notebook imports the functions below; a small CLI handles the llama.cpp
backend and re-scoring from saved chunks:

    python scripts/evaluate.py --mode llama --label gguf \
        --server-url http://127.0.0.1:8081 --parallel 4
    python scripts/evaluate.py --mode score --label gguf

Design:
  * Greedy decoding only (temperature 0 / do_sample False).
  * Predictions are written in 250-row chunks keyed by the dataset `id`, saved
    locally and pushed to the public HF checkpoints repo; a restarted runtime
    downloads existing chunks and skips rows that are already done.
  * Before a fresh run, 2 warm-up rows run and then the first 100 test rows are
    timed; the extrapolation to all 5,851 rows is saved and pushed.
  * Metrics: valid SQL % (sqlglot, sqlite dialect), normalized exact match
    (sqlglot + normalized identifiers), execution match in in-memory SQLite
    for rows whose sql_context includes INSERT (with explicit exclusion
    counts), breakdowns by sql_complexity and sql_task_type with Wilson 95%
    CIs, and an ordered-vs-unordered result-set comparison (order-sensitive
    only when the gold query has ORDER BY).
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from common import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    CHECKPOINTS_REPO,
    DATASET_ID,
    DATASET_REVISION,
    MAX_SEQ_LENGTH,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "service"))
from prompt import build_messages  # noqa: E402

logging.getLogger("sqlglot").setLevel(logging.ERROR)

CHUNK_SIZE = 250
SQL_DIALECT = "sqlite"
EXEC_FETCH_LIMIT = 50_000
FENCE_RE = re.compile(r"^```[a-zA-Z0-9_+-]*\s*\n?(.*?)\n?```\s*$", re.S)


# --------------------------------------------------------------------------- #
# SQL helpers
# --------------------------------------------------------------------------- #
def strip_code_fences(text: str) -> str:
    t = (text or "").strip()
    m = FENCE_RE.match(t)
    if m:
        return m.group(1).strip()
    if t.startswith("```"):
        lines = t.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return t


def parse_sqlite(sql: str):
    """Return the single parsed statement, or None if sqlglot(sqlite) cannot parse it."""
    import sqlglot

    if not sql or not sql.strip():
        return None
    try:
        stmts = [s for s in sqlglot.parse(sql, read=SQL_DIALECT) if s is not None]
    except Exception:
        return None
    if len(stmts) != 1:
        return None
    return stmts[0]


def normalize_sql(sql: str) -> str | None:
    from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

    expr = parse_sqlite(sql)
    if expr is None:
        return None
    try:
        expr = normalize_identifiers(expr, dialect=SQL_DIALECT)
        return expr.sql(dialect=SQL_DIALECT)
    except Exception:
        return None


def _has_order_by(sql: str) -> bool:
    try:
        import sqlglot.expressions as exp

        expr = parse_sqlite(sql)
        if expr is not None:
            return any(isinstance(node, exp.Order) for node in expr.walk())
    except Exception:
        pass
    return bool(re.search(r"\border\s+by\b", sql or "", re.I))


def _canon_value(v):
    if isinstance(v, bool):
        return ("b", v)
    if isinstance(v, (int, float)):
        if isinstance(v, float) and math.isnan(v):
            return ("nan",)
        return ("n", round(float(v), 6))
    if isinstance(v, bytes):
        return ("x", v.hex())
    return ("s", v)


def _canon_rows(rows):
    return [tuple(_canon_value(v) for v in row) for row in rows]


def _read_db_state(conn) -> list:
    """Canonical snapshot of every user table (catches DML side effects that return no rows)."""
    tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    state = []
    for table in tables:
        quoted = table.replace('"', '""')
        try:
            trows = conn.execute(f'SELECT * FROM "{quoted}"').fetchall()
            canon = sorted(_canon_rows(trows), key=repr)
            state.append([table, canon])
        except Exception as e:  # e.g. virtual tables
            state.append([table, ["__state_error__", f"{type(e).__name__}: {e}"]])
    return state


def _run_sqlite(context: str, sql: str):
    """Run one statement after building the schema/data in a fresh in-memory SQLite DB."""
    conn = sqlite3.connect(":memory:")
    try:
        try:
            conn.executescript(context)
        except Exception as e:  # context build failure
            return {"ok": False, "phase": "context", "error": f"{type(e).__name__}: {e}"}
        try:
            cur = conn.execute(sql)
            rows = cur.fetchmany(EXEC_FETCH_LIMIT + 1)
            truncated = len(rows) > EXEC_FETCH_LIMIT
            state = _read_db_state(conn)
            return {
                "ok": True,
                "phase": "query",
                "rows": rows[:EXEC_FETCH_LIMIT],
                "truncated": truncated,
                "state": state,
            }
        except Exception as e:
            return {"ok": False, "phase": "query", "error": f"{type(e).__name__}: {e}"}
    finally:
        conn.close()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def _rate(k: int, n: int) -> dict:
    return {
        "count": k,
        "of": n,
        "pct": round(100.0 * k / n, 3) if n else None,
        "ci95_pct": [round(100 * v, 2) if v is not None else None for v in wilson_ci(k, n)],
    }


def score_predictions(records: list[dict], predictions: dict) -> dict:
    """Score predictions keyed by dataset id (values: {"raw": str, "sql": str})."""
    rows = len(records)
    assert len(predictions) == rows, (len(predictions), rows)

    n_valid = 0
    n_exact = 0

    # execution-match counters
    n_with_insert = 0
    n_excl_not_insert = 0
    n_excl_context_failed = 0
    n_excl_gold_failed = 0
    n_evaluated = 0
    n_matched = 0
    n_pred_invalid = 0
    n_pred_exec_error = 0
    n_truncated = 0

    groups: dict[str, dict[str, list[int]]] = {
        "sql_complexity": collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0]),
        "sql_task_type": collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0]),
    }
    # group vector: [rows, valid, exact, exec_evaluated, exec_matched, excl_context_or_gold]

    def bump(group: str, key: str, idx: int):
        groups[group][key][idx] += 1

    for r in records:
        pred = predictions[str(r["id"])]
        raw_sql = pred.get("sql")
        if raw_sql is None:
            raw_sql = strip_code_fences(pred.get("raw", ""))
        pred_expr = parse_sqlite(raw_sql)
        gold_expr = parse_sqlite(r["sql"])

        valid = pred_expr is not None
        n_valid += int(valid)
        exact = False
        if valid:
            pn = normalize_sql(raw_sql)
            gn = normalize_sql(r["sql"])
            exact = pn is not None and gn is not None and pn == gn
            n_exact += int(exact)

        for gname, gval in (("sql_complexity", r["sql_complexity"]), ("sql_task_type", r["sql_task_type"])):
            bump(gname, gval, 0)
            bump(gname, gval, 1) if valid else None
            bump(gname, gval, 2) if exact else None

        has_insert = "INSERT" in r["sql_context"]
        if not has_insert:
            n_excl_not_insert += 1
            continue

        n_with_insert += 1
        gold_run = _run_sqlite(r["sql_context"], r["sql"])
        if not gold_run["ok"] and gold_run["phase"] == "context":
            n_excl_context_failed += 1
            for gname, gval in (("sql_complexity", r["sql_complexity"]), ("sql_task_type", r["sql_task_type"])):
                bump(gname, gval, 5)
            continue
        if not gold_run["ok"]:
            n_excl_gold_failed += 1
            for gname, gval in (("sql_complexity", r["sql_complexity"]), ("sql_task_type", r["sql_task_type"])):
                bump(gname, gval, 5)
            continue

        n_evaluated += 1
        for gname, gval in (("sql_complexity", r["sql_complexity"]), ("sql_task_type", r["sql_task_type"])):
            bump(gname, gval, 3)

        matched = False
        if not valid:
            n_pred_invalid += 1
        else:
            pred_run = _run_sqlite(r["sql_context"], raw_sql)
            if not pred_run["ok"]:
                n_pred_exec_error += 1
            else:
                trunc = bool(gold_run.get("truncated")) or bool(pred_run.get("truncated"))
                if trunc:
                    n_truncated += 1
                gold_rows, pred_rows = gold_run["rows"], pred_run["rows"]
                if _has_order_by(r["sql"]):
                    rows_match = _canon_rows(gold_rows) == _canon_rows(pred_rows)
                else:
                    rows_match = collections.Counter(_canon_rows(gold_rows)) == collections.Counter(
                        _canon_rows(pred_rows)
                    )
                # Result rows plus final database state: DML statements (DELETE/UPDATE/INSERT)
                # return no rows, so their effect is compared through the table contents.
                matched = rows_match and gold_run.get("state") == pred_run.get("state")
        if matched:
            n_matched += 1
            for gname, gval in (("sql_complexity", r["sql_complexity"]), ("sql_task_type", r["sql_task_type"])):
                bump(gname, gval, 4)

    excluded = n_excl_not_insert + n_excl_context_failed + n_excl_gold_failed

    breakdowns = {}
    for gname, data in groups.items():
        breakdowns[gname] = {}
        for key in sorted(data):
            rows_n, valid_n, exact_n, eval_n, match_n, _ = data[key]
            breakdowns[gname][key] = {
                "rows": rows_n,
                "valid_sql": _rate(valid_n, rows_n),
                "normalized_exact_match": _rate(exact_n, rows_n),
                "execution_match": {
                    "evaluated": eval_n,
                    "matched": match_n,
                    "pct_of_evaluated": round(100.0 * match_n / eval_n, 3) if eval_n else None,
                    "ci95_pct_of_evaluated": [
                        round(100 * v, 2) if v is not None else None for v in wilson_ci(match_n, eval_n)
                    ],
                },
            }

    return {
        "rows": rows,
        "dialect": SQL_DIALECT,
        "valid_sql": _rate(n_valid, rows),
        "normalized_exact_match": _rate(n_exact, rows),
        "execution_match": {
            "rows_total": rows,
            "rows_with_insert": n_with_insert,
            "rows_evaluated": n_evaluated,
            "rows_matched": n_matched,
            "pct_of_evaluated": round(100.0 * n_matched / n_evaluated, 3) if n_evaluated else None,
            "ci95_pct_of_evaluated": [
                round(100 * v, 2) if v is not None else None for v in wilson_ci(n_matched, n_evaluated)
            ],
            "pct_of_all_rows": round(100.0 * n_matched / rows, 3) if rows else None,
            "excluded_total": excluded,
            "excluded_not_insert": n_excl_not_insert,
            "excluded_context_build_failed": n_excl_context_failed,
            "excluded_gold_exec_failed": n_excl_gold_failed,
            "pred_invalid_among_evaluated": n_pred_invalid,
            "pred_exec_error_among_evaluated": n_pred_exec_error,
            "truncated_result_sets": n_truncated,
        },
        "breakdowns": breakdowns,
    }


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_test_records(workspace: str = ".") -> list[dict]:
    path = Path(workspace) / "data" / "test.jsonl"
    if path.exists():
        return [json.loads(line) for line in path.open()]
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, revision=DATASET_REVISION, split="test")
    return [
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
        for r in ds
    ]


def load_manifest(workspace: str = ".") -> dict:
    path = Path(workspace) / "data" / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run scripts/prepare_data.py first (the notebook does this)"
        )
    return json.loads(path.read_text())


def load_validation_records(workspace: str = ".") -> list[dict]:
    path = Path(workspace) / "data" / "val.jsonl"
    return [json.loads(line) for line in path.open()]


# --------------------------------------------------------------------------- #
# Chunk persistence (local + HF checkpoints repo)
# --------------------------------------------------------------------------- #
def _api(token: str | None = None):
    from huggingface_hub import HfApi

    return HfApi(token=token or os.environ.get("HF_TOKEN"))


def _upload(api, hf_repo: str | None, local_path: Path, path_in_repo: str) -> None:
    if not hf_repo:
        return
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        repo_id=hf_repo,
        repo_type="model",
    )


def _download_remote_file(api, hf_repo: str | None, path_in_repo: str, local_path: Path) -> bool:
    if not hf_repo:
        return False
    from huggingface_hub import hf_hub_download

    try:
        cached = hf_hub_download(
            repo_id=hf_repo,
            filename=path_in_repo,
            repo_type="model",
            token=api.token,
        )
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(Path(cached).read_bytes())
        return True
    except Exception:
        return False


def _load_chunks(
    label: str,
    workspace: str,
    hf_repo: str | None,
    api,
    records: list[dict],
) -> dict[int, dict[str, dict]]:
    chunk_dir = Path(workspace) / "eval_chunks" / label
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks: dict[int, dict[str, dict]] = collections.defaultdict(dict)

    # 1) remote chunks first, so newer local chunks win
    for ci in range(math.ceil(len(records) / CHUNK_SIZE)):
        name = f"chunk_{ci:04d}.jsonl"
        remote_local = chunk_dir / name
        if not remote_local.exists():
            _download_remote_file(api, hf_repo, f"eval/{label}/{name}", remote_local)

    for ci in range(math.ceil(len(records) / CHUNK_SIZE)):
        name = f"chunk_{ci:04d}.jsonl"
        p = chunk_dir / name
        if p.exists():
            for line in p.open():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                chunks[ci][str(rec["id"])] = rec
    return chunks


def _write_chunk(chunk_dir: Path, ci: int, chunk_records: list[dict], preds: dict[str, dict]) -> Path:
    path = chunk_dir / f"chunk_{ci:04d}.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for r in chunk_records:
            rid = str(r["id"])
            if rid in preds:
                f.write(json.dumps(preds[rid], ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------- #
# Generation backends
# --------------------------------------------------------------------------- #
def predict_hf(model, tokenizer, records: list[dict], gen_cap: int, batch_size: int = 4) -> list[str]:
    """Greedy batched generation with an HF/Unsloth model already in memory.

    `tokenizer.apply_chat_template(..., tokenize=False)` renders the OLMo 2
    conversation with the built-in chat template; tokenization/decoding uses
    the underlying text tokenizer (`tokenizer.tokenizer` if a wrapper is returned).
    """
    import torch

    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    if text_tokenizer.pad_token_id is None:
        text_tokenizer.pad_token = text_tokenizer.eos_token
    pad_id = text_tokenizer.pad_token_id
    eos_id = text_tokenizer.eos_token_id

    raw_outputs: list[str] = []

    def run_chunk(chunk: list[dict]) -> list[str]:
        prompt_texts = [
            tokenizer.apply_chat_template(
                build_messages(r["sql_context"], r["sql_prompt"]),
                add_generation_prompt=True,
                tokenize=False,
            )
            for r in chunk
        ]
        prompts = [text_tokenizer(t, add_special_tokens=False)["input_ids"] for t in prompt_texts]
        maxlen = max(len(ids) for ids in prompts)
        input_ids = torch.full((len(prompts), maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((len(prompts), maxlen), dtype=torch.long)
        for i, ids in enumerate(prompts):
            n = len(ids)
            input_ids[i, maxlen - n :] = torch.tensor(ids, dtype=torch.long)
            attn[i, maxlen - n :] = 1
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_ids = input_ids.to(device)
        attn = attn.to(device)
        try:
            with torch.no_grad():
                out = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn,
                    do_sample=False,
                    max_new_tokens=gen_cap,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and len(chunk) > 1:
                torch.cuda.empty_cache()
                mid = len(chunk) // 2
                return run_chunk(chunk[:mid]) + run_chunk(chunk[mid:])
            raise
        gen = out[:, maxlen:]
        return text_tokenizer.batch_decode(gen, skip_special_tokens=True)

    for start in range(0, len(records), batch_size):
        raw_outputs.extend(run_chunk(records[start : start + batch_size]))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return raw_outputs


def _llama_request(server_url: str, record: dict, gen_cap: int, timeout: int = 600) -> str:
    import urllib.error
    import urllib.request

    payload = {
        "messages": build_messages(record["sql_context"], record["sql_prompt"]),
        "temperature": 0,
        "max_tokens": gen_cap,
        "stream": False,
    }
    data = json.dumps(payload).encode()
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                server_url.rstrip("/") + "/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode())
            return body["choices"][0]["message"].get("content") or ""
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"llama-server request failed for id {record['id']}: {last_err}")


def predict_llama(server_url: str, records: list[dict], gen_cap: int, parallel: int = 4) -> list[str]:
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        return list(pool.map(lambda r: _llama_request(server_url, r, gen_cap), records))


# --------------------------------------------------------------------------- #
# Unified evaluation runner (resume, chunking, timing, scoring)
# --------------------------------------------------------------------------- #
def _pred_record(record: dict, raw: str) -> dict:
    return {"id": record["id"], "raw": raw, "sql": strip_code_fences(raw)}


def run_eval(
    *,
    label: str,
    predict_fn,
    records: list[dict],
    gen_cap: int,
    workspace: str = ".",
    hf_repo: str | None = CHECKPOINTS_REPO,
    token: str | None = None,
    backend_desc: str = "",
    run_parity: bool = False,
) -> dict:
    api = _api(token)
    chunk_dir = Path(workspace) / "eval_chunks" / label
    results_dir = Path(workspace) / "eval_results"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    chunks = _load_chunks(label, workspace, hf_repo, api, records)
    id_to_chunk = {str(r["id"]): i // CHUNK_SIZE for i, r in enumerate(records)}
    done_ids = {rid for c in chunks.values() for rid in c}
    print(f"[{label}] resumed with {len(done_ids)}/{len(records)} predictions already done")

    # ---- timing: 2 warm-up rows + first 100 test rows, only on a fresh run
    timing_path = results_dir / f"timing_{label}.json"
    if not timing_path.exists():
        _download_remote_file(api, hf_repo, f"results/timing_{label}.json", timing_path)
    if not timing_path.exists() and len(done_ids) == 0:
        warm_recs = records[:2]
        warm_raw = predict_fn(warm_recs)
        for r, raw in zip(warm_recs, warm_raw):
            ci = id_to_chunk[str(r["id"])]
            chunks[ci][str(r["id"])] = _pred_record(r, raw)
        timed_recs = records[2:102]
        t0 = time.time()
        timed_raw = predict_fn(timed_recs)
        elapsed = time.time() - t0
        for r, raw in zip(timed_recs, timed_raw):
            ci = id_to_chunk[str(r["id"])]
            chunks[ci][str(r["id"])] = _pred_record(r, raw)
        # persist the partially filled chunks
        for ci in sorted({id_to_chunk[str(r["id"])] for r in records[:102]}):
            chunk_records = records[ci * CHUNK_SIZE : (ci + 1) * CHUNK_SIZE]
            p = _write_chunk(chunk_dir, ci, chunk_records, chunks[ci])
            _upload(api, hf_repo, p, f"eval/{label}/{p.name}")
        est_total = elapsed / len(timed_recs) * len(records)
        timing = {
            "model": label,
            "backend": backend_desc,
            "warmup_rows": len(warm_recs),
            "timed_rows": len(timed_recs),
            "timed_elapsed_seconds": round(elapsed, 2),
            "estimated_total_seconds": round(est_total, 1),
            "estimated_total_minutes": round(est_total / 60, 1),
            "total_rows": len(records),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        timing_path.write_text(json.dumps(timing, indent=2) + "\n")
        _upload(api, hf_repo, timing_path, f"results/timing_{label}.json")
        print(f"[{label}] timing: {timing['timed_elapsed_seconds']}s for 100 rows -> "
              f"est {timing['estimated_total_minutes']} min for {len(records)} rows")
        done_ids = {rid for c in chunks.values() for rid in c}
    elif timing_path.exists():
        timing = json.loads(timing_path.read_text())
        print(f"[{label}] existing timing estimate: {timing.get('estimated_total_minutes')} min")
    else:
        timing = None
        print(f"[{label}] WARNING: resuming a run with no timing file; timing estimate unavailable")

    # ---- remaining rows, chunk by chunk
    total = len(records)
    started = time.time()
    for ci in range(math.ceil(total / CHUNK_SIZE)):
        chunk_records = records[ci * CHUNK_SIZE : (ci + 1) * CHUNK_SIZE]
        pending = [r for r in chunk_records if str(r["id"]) not in chunks[ci]]
        if not pending:
            continue
        raw_outputs = predict_fn(pending)
        for r, raw in zip(pending, raw_outputs):
            chunks[ci][str(r["id"])] = _pred_record(r, raw)
        p = _write_chunk(chunk_dir, ci, chunk_records, chunks[ci])
        _upload(api, hf_repo, p, f"eval/{label}/{p.name}")
        done_now = sum(len(c) for c in chunks.values())
        elapsed = time.time() - started
        print(
            f"[{label}] chunk {ci + 1}/{math.ceil(total / CHUNK_SIZE)} done; "
            f"{done_now}/{total} predictions; {elapsed:.0f}s this session",
            flush=True,
        )

    predictions = {rid: rec for c in chunks.values() for rid, rec in c.items()}
    missing = [str(r["id"]) for r in records if str(r["id"]) not in predictions]
    if missing:
        raise RuntimeError(f"[{label}] missing predictions for {len(missing)} rows, e.g. {missing[:5]}")

    metrics = score_predictions(records, predictions)
    out = {
        "model": label,
        "backend": backend_desc,
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }
    metrics_path = results_dir / f"eval_{label}.json"
    metrics_path.write_text(json.dumps(out, indent=2) + "\n")
    _upload(api, hf_repo, metrics_path, f"results/eval_{label}.json")
    m = metrics
    print(f"[{label}] valid SQL: {m['valid_sql']['pct']}% | normalized exact: "
          f"{m['normalized_exact_match']['pct']}% | execution match: "
          f"{m['execution_match']['pct_of_evaluated']}% "
          f"({m['execution_match']['rows_matched']}/{m['execution_match']['rows_evaluated']})")
    return out


def run_hf_eval(
    model,
    tokenizer,
    *,
    label: str,
    gen_cap: int,
    workspace: str = ".",
    batch_size: int = 4,
    hf_repo: str | None = CHECKPOINTS_REPO,
    token: str | None = None,
) -> dict:
    records = load_test_records(workspace)
    return run_eval(
        label=label,
        predict_fn=lambda recs: predict_hf(model, tokenizer, recs, gen_cap, batch_size=batch_size),
        records=records,
        gen_cap=gen_cap,
        workspace=workspace,
        hf_repo=hf_repo,
        token=token,
        backend_desc=f"hf greedy (do_sample=False), batch_size={batch_size}",
    )


def run_llama_eval(
    *,
    server_url: str,
    label: str,
    gen_cap: int,
    parallel: int = 4,
    workspace: str = ".",
    hf_repo: str | None = CHECKPOINTS_REPO,
    token: str | None = None,
) -> dict:
    records = load_test_records(workspace)
    return run_eval(
        label=label,
        predict_fn=lambda recs: predict_llama(server_url, recs, gen_cap, parallel=parallel),
        records=records,
        gen_cap=gen_cap,
        workspace=workspace,
        hf_repo=hf_repo,
        token=token,
        backend_desc=f"llama.cpp llama-server greedy (temperature 0), parallel={parallel}",
    )


def score_label(
    label: str,
    *,
    workspace: str = ".",
    hf_repo: str | None = CHECKPOINTS_REPO,
    token: str | None = None,
) -> dict:
    """Re-score saved chunks without generating anything."""
    api = _api(token)
    records = load_test_records(workspace)
    chunks = _load_chunks(label, workspace, hf_repo, api, records)
    predictions = {rid: rec for c in chunks.values() for rid, rec in c.items()}
    missing = [str(r["id"]) for r in records if str(r["id"]) not in predictions]
    if missing:
        raise RuntimeError(f"[{label}] missing predictions for {len(missing)} rows")
    metrics = score_predictions(records, predictions)
    out = {
        "model": label,
        "backend": "rescored from saved chunks",
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }
    results_dir = Path(workspace) / "eval_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    p = results_dir / f"eval_{label}.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    _upload(api, hf_repo, p, f"results/eval_{label}.json")
    return out


# --------------------------------------------------------------------------- #
# Parity check: fine-tuned HF model vs GGUF through llama-server (greedy)
# --------------------------------------------------------------------------- #
def parity_check(
    model,
    tokenizer,
    *,
    server_url: str,
    gen_cap: int,
    n: int = 50,
    workspace: str = ".",
    hf_repo: str | None = CHECKPOINTS_REPO,
    token: str | None = None,
    batch_size: int = 4,
) -> dict:
    val = load_validation_records(workspace)[:n]
    hf_raw = predict_hf(model, tokenizer, val, gen_cap, batch_size=batch_size)
    gguf_raw = predict_llama(server_url, val, gen_cap, parallel=1)
    exact_raw = 0
    exact_norm = 0
    mismatches = []
    for r, h, g in zip(val, hf_raw, gguf_raw):
        hs, gs = strip_code_fences(h), strip_code_fences(g)
        if hs == gs:
            exact_raw += 1
        hn, gn = normalize_sql(hs), normalize_sql(gs)
        norm_ok = hs == gs or (hn is not None and hn == gn)
        if norm_ok:
            exact_norm += 1
        elif len(mismatches) < 8:
            mismatches.append({"id": r["id"], "unsloth_sql": hs, "gguf_sql": gs})
    out = {
        "n": len(val),
        "identical_raw": exact_raw,
        "identical_after_normalization": exact_norm,
        "mismatch_examples": mismatches,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    results_dir = Path(workspace) / "eval_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    p = results_dir / "parity.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    _upload(_api(token), hf_repo, p, "results/parity.json")
    print(f"[parity] raw identical {exact_raw}/{len(val)}, normalized {exact_norm}/{len(val)}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["llama", "score"], required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--server-url", default="http://127.0.0.1:8081")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--gen-cap", type=int, default=None)
    parser.add_argument("--hf-repo", default=CHECKPOINTS_REPO)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if args.mode == "score":
        score_label(args.label, workspace=args.workspace, hf_repo=args.hf_repo, token=token)
        return
    manifest = load_manifest(args.workspace)
    gen_cap = args.gen_cap or manifest["gold_sql_token_stats"]["generation_token_cap"]
    run_llama_eval(
        server_url=args.server_url,
        label=args.label,
        gen_cap=gen_cap,
        parallel=args.parallel,
        workspace=args.workspace,
        hf_repo=args.hf_repo,
        token=token,
    )


if __name__ == "__main__":
    main()
