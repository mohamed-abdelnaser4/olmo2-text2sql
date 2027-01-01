# OLMo 2 1B Text-to-SQL on Azure Container Apps

A small portfolio project that fine-tunes `unsloth/OLMo-2-0425-1B-Instruct` on a
10,000-row SQLite-clean, complexity-rebalanced slice of the Gretel synthetic
text-to-SQL dataset, exports a single Q5_K_M GGUF with stock Unsloth, and serves
it through `llama.cpp` + FastAPI on Azure Container Apps with a vanilla HTML/JS
demo page.

The model is **not** baked into the container image. `llama-server` downloads
the single GGUF file from Hugging Face (`-hf <repo>:Q5_K_M`) on every cold start,
with one slot and the full 4,096-token context.

## Live demo

<https://ca-olmo2-sql-r5px3h7o6cbeg.grayrock-71593a75.uaenorth.azurecontainerapps.io/>

Deployed with `infra/deploy.sh` (`azd`) in `uaenorth`; the ARM read-back and
smoke test output is saved in `results/azure_smoke.json`. The app scales to zero
between requests, so the first visit wakes it and may show the "waking up" state
while the GGUF downloads and loads. There is no API key.

## Results

Only numbers produced by actual runs are recorded here; raw outputs are in
`results/` (eval JSON files are copied from the checkpoints repo after the Colab
run).

| Model | How it was evaluated | Valid SQL | Normalized exact match | Execution match (evaluated rows) | Execution match (all rows) |
| --- | --- | --- | --- | --- | --- |
| Base `unsloth/OLMo-2-0425-1B-Instruct` | HF Transformers, greedy, 5,851 test rows | 97.898% (5,728/5,851) | 18.305% (1,071/5,851) | 40.818% (1,427/3,496) | 24.389% |
| Fine-tuned (16-bit LoRA adapter, selected by clean validation loss) | HF Transformers, greedy, 5,851 test rows | 99.453% (5,819/5,851) | 28.508% (1,668/5,851) | 67.849% (2,372/3,496) | 40.540% |
| Fine-tuned Q5_K_M GGUF | `llama-server` (pinned `b13721`), greedy, 5,851 test rows | 99.470% (5,820/5,851) | 28.217% (1,651/5,851) | 67.506% (2,360/3,496) | 40.335% |

All rows are the full unchanged 5,851-row `test` split at dataset revision
`740ab236e64503fba51be1101df7a1be83bf455d`. The base/fine-tuned/GGUF models
generate with the same prompt template and generation cap used for training;
metric definitions live in `scripts/evaluate.py`.

Sanity check recorded in `results/gold_as_pred.json`: with the gold SQL scored
as predictions on the unchanged test split, 5,830/5,851 (99.641%) parse and
normalize as SQLite, and execution match is 3,496/3,496 of the 3,496 evaluated
rows (59.750% of all rows). The remaining 2,355 rows are excluded from execution
match because the context has no `INSERT` sample data (1,422), the context fails
to build in SQLite (138), or the gold SQL fails to execute (795). Excluded rows
remain in the 5,851-row `valid_sql` and `normalized_exact_match` metrics but are
not in the execution-match denominator; the execution-match "all rows" column
divides by all 5,851 rows, treating excluded rows as non-matches.

A parity check between the GGUF served by `llama-server` and the fine-tuned
adapter is run on the first 50 validation prompts (greedy) and saved in
`results/parity.json`: 42/50 outputs are identical raw and after normalization;
the remaining 8 differ despite matching prompt tokenization, reflecting
quantized-model generation differences (e.g. different SQL phrasing or
formatting).

Error analysis in `results/error_candidates.json` classifies all 5,851 rows:
for the fine-tuned model, 32 predictions are invalid SQL, 135 raise SQLite
execution errors, 980 execute with different results, 1,085 match execution
with format-only differences, and 1,287 match execution with normalized exact
SQL (the remaining 2,332 rows have no `INSERT` data or excluded gold/context
failures). The Q5_K_M GGUF shows a similar breakdown: 31 invalid SQL, 121
execution errors, 1,001 execution mismatches, 1,081 format-only differences, and
1,279 normalized exact matches; the base model has 123 invalid SQL, 560
execution errors, 1,456 execution mismatches, 632 format-only differences, and
795 normalized exact matches.

## Deployment configuration

| Item | Value |
| --- | --- |
| GGUF repo / file | `m-saied-58/olmo2-text2sql` / `olmo2-text2sql-Q5_K_M.gguf` |
| GGUF quantization | Q5_K_M |
| Model file size | 1,074,454,112 bytes (1.001 GiB), recorded in `results/gguf_export.json` |
| GGUF SHA-256 | `37ae1646fcec12fa94b3f3ac6999f1dfbb0ec0fdad768f173617f9900aa260bb` |
| Serving repo contents | exactly one GGUF (`olmo2-text2sql-Q5_K_M.gguf`), no `preset.ini` |
| llama.cpp release | `b13721` (`9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe`) |
| llama-server flags | `-hf m-saied-58/olmo2-text2sql:Q5_K_M -c 4096 --parallel 1 --cache-ram 0` |
| Context window | 4,096 tokens (OLMo 2 native context; the single slot gets the full window; startup log shows `n_slots = 1, n_ctx_slot = 4096`) |
| Generation cap | 220 tokens (`max(64, ceil(0.25 * longest gold SQL 156))`) |
| Input limits | Prompt tokens + 220 <= 4,096 (counted with `/apply-template` + `/tokenize`); schema <= 32,000 chars, question <= 4,000 chars; request timeout 180 s |
| Azure environment | Container Apps **Workload profiles** environment, default **Consumption** profile |
| Container app | 4 vCPU / 8 GiB, external HTTPS ingress on port 8080 |
| Scaling | min replicas **0**, max replicas **1**, HTTP scale rule concurrency 1 |
| Probes | Startup `GET /health` (initial delay 60 s, period 60 s, timeout 5 s, failure threshold 10); Readiness (5 s / 10 s / 5 s / 3); Liveness (60 s / 60 s / 5 s / 10) |
| Rate limit | 10 requests/minute per client IP; second concurrent request gets `429` |
| API key | none (public portfolio demo) |
| Container image | `ghcr.io/mohamed-abdelnaser4/olmo2-text2sql:v1` (public, built locally, pushed manually by the user) |
| Image size | 223.2 MiB (local `linux/amd64` build; no model files in the image) |

The replica's local disk is ephemeral: with min replicas 0, every cold start
downloads the GGUF from Hugging Face into `/tmp/llama-cache` and then loads it.
No persistent volume is attached. The serving repo is treated as immutable
once deployed (new file name or repo + new image/env change for a new model).
No latency, throughput, memory, or cold-start measurements are reported, and
the demo page shows a "waking up" state while `/health` is not yet 200.

Probe limits used above are the Azure Container Apps bounds (initial delay
1-60 s, period 1-240 s, timeout 1-240 s, failure threshold 1-10). The startup
probe tolerates about 11 minutes of model download + load.

## Service API

- `GET /` - single-file demo page (inline CSS/JS, no dependencies): schema box,
  question box, three presets from the test split, output box with copy button,
  latency and `parses` flag, "SQL is not executed" notice, busy (`429`), rate
  limit, and waking-up handling.
- `GET /health` - `200` only after `llama-server` has downloaded and loaded the
  model; `503` while starting or on failure (includes the failure reason).
- `POST /generate` - body `{"schema": str, "question": str}`; response
  `{"sql": str, "parses": bool, "latency_ms": int, "model": str, "raw": str,
  "prompt_tokens": int}`. Code fences are stripped from `sql`; `raw` keeps the
  model output. `400` for invalid/too-long input, `429` when busy or rate
  limited, `503` while the model is loading or failed.

The prompt is built by `service/prompt.py`, shared with
`scripts/prepare_data.py` and `scripts/evaluate.py`, and rendered with the OLMo 2
tokenizer's built-in chat template (no template override): one user turn with
the fixed instruction, schema and question; the assistant turn is the SQL only.

## Training details

- Dataset: `gretelai/synthetic_text_to_sql` at revision
  `740ab236e64503fba51be1101df7a1be83bf455d` (100,000 train rows, 5,851 test
  rows; test is evaluated but never cleaned or trained on).
- Cleaning: a train row is kept only if its `sql_context` builds in SQLite and
  its gold SQL executes cleanly in SQLite (in-memory `sqlite3` execution, no
  dialect transpilation or repair). **76,307 / 100,000** train rows pass; 23,693
  are dropped. Clean counts by complexity:

  | Complexity | Train rows | SQLite-clean rows | Clean share | Training rows |
  | --- | ---: | ---: | ---: | ---: |
  | basic SQL | 48,466 | 40,748 | 84.1% | 2,500 |
  | aggregation | 22,015 | 16,682 | 75.8% | 2,200 |
  | single join | 14,932 | 10,044 | 67.3% | 1,800 |
  | subqueries | 6,719 | 4,030 | 60.0% | 1,400 |
  | window functions | 3,596 | 2,364 | 65.7% | 1,000 |
  | multiple_joins | 2,949 | 1,647 | 55.8% | 700 |
  | set operations | 1,050 | 776 | 73.9% | 384 |
  | CTEs | 273 | 16 | 5.9% | 16 |

- Sampling: seed `3407`. After dropping train rows that duplicate the test split
  on `(sql_prompt, sql_context)` (0 dropped) and train rows over 2,048 rendered
  OLMo 2 tokens (0 dropped), exactly 10,000 training rows are sampled with the
  fixed complexity quotas above (complexity-rebalanced: aggregation, subqueries,
  window functions, joins and set operations are boosted, basic SQL is reduced).
  Within each complexity, `sql_task_type` rows are allocated proportionally with
  the largest-remainder method; strata whose proportional quota is below 0.5 get
  0 rows (only `multiple_joins | data manipulation`). 500 clean validation rows
  are sampled at random from the remaining clean pool *after* training selection
  so they are disjoint from train and test and all 16 clean CTEs can be included
  in training. Train/validation/test pair overlaps are 0. Full task-level table:
  `results/allocation_table.csv` and `results/data_manifest.json`.
- Training tokens (rendered OLMo 2 conversation): min 80, p50 188, p95 312, max
  595; validation: min 91, p50 169, p95 282, max 431. Test prompts (with
  generation prefix): min 66, p50 147, p95 243, max 421; full test conversations
  max 453. Every train, validation and test row is <= 2,048 tokens under the
  OLMo 2 template; none exceeds 4,096 - 220.
- Model: `unsloth/OLMo-2-0425-1B-Instruct` at revision
  `614e28057b8f25c2088c818ce761fedb3315d5cf`, loaded in **fp16**
  (`dtype=torch.float16`, `load_in_4bit=False`) on a T4, `max_seq_length=2048`.
  Before training, all weight matrices/embeddings (1,484,783,616 parameters) are
  asserted to be float16 on CUDA; the 65 RMSNorm vectors (133,120 parameters)
  stay float32 as loaded by Unsloth, and no other dtypes are present.
- Chat template: the built-in OLMo 2 tokenizer template is used directly (no
  `get_chat_template` override): training text is
  `<|endoftext|><|user|>\n{prompt}\n<|assistant|>\n{sql}<|endoftext|>` and the
  generation prefix ends with `<|assistant|>\n`; tokenization is checked to have
  a single leading `<|endoftext|>` (no double bos).
- Tokenizer: training, export and evaluation all use the fast tokenizer built
  from the base repo's `tokenizer.json` (`AutoTokenizer.from_pretrained`, which
  defaults to `use_fast=True`), matching the pre-tokenization used by the
  pretrained model and by llama.cpp/GGUF (e.g. `>\n` is token 397). In
  Transformers 5.5 the legacy `GPT2Tokenizer` class named in
  `tokenizer_config.json` is fast-backed, but its constructor overwrites
  `tokenizer.json`'s OLMo pre-tokenization regex with GPT-2's default
  `ByteLevel(use_regex=True)` pre-tokenizer, changing chat-marker token ids
  while preserving decoded text. The notebook verifies the `tokenizer.json`
  fast tokenizer's marker ids and uses it consistently instead.
- Adapter: LoRA `r=16`, `lora_alpha=16`, explicit `target_modules =
  [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`,
  `lora_dropout=0`, `bias="none"`, `use_gradient_checkpointing="unsloth"`,
  `random_state=3407`.
- Optimizer schedule: 2 epochs (a third epoch is optional via `NUM_EPOCHS=3`
  only if clean validation loss is still clearly decreasing at the end of epoch
  2), per-device batch size 1, gradient accumulation 16 (effective batch 16;
  dataset packing disabled, one rendered conversation per row, 625 optimizer
  steps/epoch, 1,250 optimizer steps for 2 epochs), learning rate
  `2e-4` linear with 5 warm-up steps, `adamw_8bit`, weight decay `0.001`, seed
  `3407`.
- Response-only loss masking: `train_on_responses_only` from Unsloth with the
  explicit OLMo 2 markers `instruction_part="<|user|>\n"`,
  `response_part="<|assistant|>\n"`; verified on smoke-test and training rows
  that only assistant SQL tokens are unmasked, the instruction/question are
  masked, and the trailing `<|endoftext|>` id 100257 is unmasked without a
  duplicate eos.
- Checkpoint selection: validation loss is evaluated on the clean 500-row
  validation set every 125 optimizer steps; checkpoints are uploaded to the
  checkpoints repo; the checkpoint with the lowest validation loss is selected
  and uploaded as `adapter/best`. Run details actually used are in
  `results/training_summary.json`, `results/training_history.json` and
  `results/colab_env.json`. In the recorded run, validation loss fell from
  0.2585 (step 125) to 0.20001 (step 1,250), the lowest of the 10 evaluations
  (0.20023 at step 1,125); training completed all 2 epochs (1,250 steps) and no
  third epoch was run because validation loss had plateaued.

## Limitations

- Training data is synthetic, from a single generator (Gretel); results do not
  establish real-world text-to-SQL accuracy.
- The SQLite-clean filter removes 23.7% of the train split, and CTE examples are
  extremely scarce (16 clean out of 273; all 16 are included in training). CTE
  and low-count per-category test results should be read with that in mind.
- Examples use toy, single-schema contexts; multi-table or very large real
  schemas are out of distribution.
- The demo does not execute SQL; `parses` only reports whether the output is a
  single statement that parses as SQLite.
- Execution match only covers rows whose sample `sql_context` contains `INSERT`
  data and whose gold SQL executes in SQLite (3,496 of 5,851 rows, 59.750%).
  For DML statements (which return no rows), the comparison includes the final
  SQLite table state as well as the result set.
- Per-category breakdowns (complexity / task type) have small test counts;
  treat them as indicative only.
- Inputs longer than 2,048 tokens (up to the 4,096-token context limit) were not
  part of training or evaluation.
- Only one request is served at a time (single replica, single slot); a second
  concurrent visitor gets `429` with a "busy" message. The first request after
  idle waits for a cold start that downloads and loads the model.
- No latency, throughput, memory, or cold-start measurements are reported.

## Attribution

- Dataset: [Gretel AI Synthetic Text-to-SQL](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
  (Apache-2.0).
- Base model: `unsloth/OLMo-2-0425-1B-Instruct` / AllenAI OLMo 2 1B Instruct
  (Apache-2.0).
- Training and GGUF export: [Unsloth](https://github.com/unslothai/unsloth)
  (Apache-2.0); serving: [llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT).

## Repository layout

```
README.md
azure.yaml                 # azd project (infra provider: bicep)
infra/
  main.bicep               # Workload profiles env + container app
  main.parameters.json     # azd env substitutions
  deploy.sh                # azd provision + ARM read-back + smoke test
notebooks/train.ipynb      # Colab notebook (Phases 0-3)
scripts/
  common.py                # pinned constants
  explore_domains.py
  prepare_data.py          # SQLite-clean, complexity-rebalanced split
  evaluate.py              # run from Colab only; never in the image or on Azure
service/
  app.py                   # FastAPI wrapper + llama-server supervisor
  prompt.py                # shared prompt builder
  static/index.html        # demo page (inline CSS/JS)
  Dockerfile
  requirements.txt         # pinned Python dependencies
results/                   # raw metric JSON and evidence (committed)
```

## Reproduction

### 1. Train and evaluate on Google Colab (from VS Code)

The notebook is designed to run in Google Colab through the VS Code Colab
extension:

1. Open the repo in VS Code, open `notebooks/train.ipynb`, and connect a Colab
   runtime with a GPU (T4 is enough; the notebook checks `torch.cuda`).
2. Run all cells and paste a Hugging Face token with write access when
   prompted (`getpass`, never stored in the notebook), or inject it into the
   runtime environment as `HF_TOKEN` (for example from a local gitignored
   `.env` with `colab exec --env HF_TOKEN=...` when driving a session with
   `google-colab-cli`). The token must belong to the user that owns the repos
   in `scripts/common.py` (`m-saied-58`).
3. The notebook: runs the Phase 0 smoke test (fp16 weight assertion, explicit
   OLMo 2 response masking verification, 15 steps, smoke adapter upload, stock
   `save_pretrained_gguf(..., quantization_method="q5_k_m")` export plus
   `gguf.GGUFReader` check that `tokenizer.chat_template` is embedded and
   `general.architecture == olmo2`), runs Phase 1 (`scripts/explore_domains.py`,
   `scripts/prepare_data.py`), trains Phase 2 with checkpoints uploaded every
   125 steps (`checkpoints/step-N`), selects the best clean-validation-loss
   checkpoint and uploads `adapter/best`, exports the GGUF with stock Unsloth
   and publishes the single `olmo2-text2sql-Q5_K_M.gguf` to the serving repo,
   then runs Phase 3 evaluation (base, fine-tuned, GGUF) and parity check and
   emits `results/`. Training resumes automatically from the latest uploaded
   checkpoint if Colab disconnects.
4. Copy the generated `results/*.json` / `*.csv` / `*.png` from the checkpoints
   repo (`results/` folder) into the local `results/` folder and commit them.

Pinned versions: dataset revision
`740ab236e64503fba51be1101df7a1be83bf455d`, model revision
`614e28057b8f25c2088c818ce761fedb3315d5cf`, llama.cpp `b13721`
(`9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe`), base image
`ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09`,
Python dependencies in `service/requirements.txt`. Colab package versions are
recorded in `results/colab_env.json`; the notebook clones `main`, so the commit
it ran is recorded in `results/`.

### 2. Build and test the image locally (agent/user), push manually (user)

```bash
# Build for Azure's architecture and load it into the local Docker daemon.
# Do NOT add --push here.
docker buildx build --platform linux/amd64 -f service/Dockerfile \
  -t ghcr.io/mohamed-abdelnaser4/olmo2-text2sql:v1 --load .

# Must print linux/amd64. If Container Apps rejects the manifest,
# rebuild adding --provenance=false.
docker image inspect ghcr.io/mohamed-abdelnaser4/olmo2-text2sql:v1 \
  --format '{{.Os}}/{{.Architecture}}'

# Run it locally (downloads the GGUF on first start; needs internet).
docker run --cpus=4 --memory=8g -p 8080:8080 \
  ghcr.io/mohamed-abdelnaser4/olmo2-text2sql:v1

curl -s http://localhost:8080/health
curl -s -X POST http://localhost:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{"schema":"CREATE TABLE t (a INTEGER); INSERT INTO t VALUES (1),(2);","question":"How many rows are in t?"}'
```

Push the image manually (the user does this; GHCR accepts a **personal access
token (classic)** with `write:packages` only - create it at
`https://github.com/settings/tokens/new?scopes=write:packages`). Never commit
the token:

```bash
echo $CR_PAT | docker login ghcr.io -u mohamedabdelnaser4 --password-stdin
docker push ghcr.io/mohamed-abdelnaser4/olmo2-text2sql:v1
```

The image is public, so Container Apps pulls it without credentials. If the
image were private, create a separate `read:packages`-only token and store it
as an ACA registry secret; never reuse the push token.

### 3. Deploy to Azure Container Apps (`azd`)

Prerequisites: `azd` logged in (`azd auth login`), a subscription with quota
for 4 vCPU / 8 GiB in `uaenorth`, and the image already pushed. The deploy
script uses `azd` (not the `az` CLI) and reads the deployed resources back via
the ARM REST API with `azd auth token`:

```bash
AZURE_ENV_NAME=olmo2-sql \
AZURE_LOCATION=uaenorth \
AZURE_SUBSCRIPTION_ID=<subscription-id> \
CONTAINER_IMAGE=ghcr.io/mohamed-abdelnaser4/olmo2-text2sql:v1 \
bash infra/deploy.sh
```

`infra/deploy.sh` is idempotent: it creates/reuses the azd environment, sets
the parameters (`HF_REPO`, `HF_QUANT`, `MODEL_LABEL`, `CONTEXT_TOKENS`,
`GEN_MAX_TOKENS`, `RATE_LIMIT_PER_MIN`, `APP_PORT`), runs
`azd provision --no-prompt`, verifies through ARM that the environment is a
Workload profiles environment with a Consumption profile and that the app is
4 vCPU / 8 GiB with min 0 / max 1 replicas, HTTP concurrency 1, external
ingress on port 8080, and the three `/health` probes, then polls `GET /health`
until 200, calls `POST /generate` and `GET /`, and writes the result to
`results/azure_smoke.json`. If Azure refuses the size or quota in the region,
the script fails and reports the error.

How the pieces reach Azure: the GGUF lives in the public Hugging Face repo
`m-saied-58/olmo2-text2sql` and is pulled by `llama-server -hf
m-saied-58/olmo2-text2sql:Q5_K_M` at container start; the app image is built
locally from `service/Dockerfile` and pushed manually to GHCR; `infra/main.bicep`
creates the Container Apps environment and app pointing at that image.

## Local checks (no Azure)

```bash
python3 -m venv .venv && .venv/bin/pip install -r service/requirements.txt
.venv/bin/python -m py_compile scripts/*.py service/*.py
# Gold-as-predictions scoring sanity check (needs data/test.jsonl from prepare_data.py):
.venv/bin/python - <<'PY'
import json, sys
sys.path.insert(0, "scripts")
import evaluate
rows = [json.loads(l) for l in open("data/test.jsonl")]
preds = {str(r["id"]): {"raw": r["sql"], "sql": r["sql"]} for r in rows}
print(evaluate.score_predictions(rows, preds))
PY
```
