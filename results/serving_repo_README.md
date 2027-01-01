---
license: apache-2.0
base_model: unsloth/OLMo-2-0425-1B-Instruct
datasets:
- gretelai/synthetic_text_to_sql
language:
- en
library_name: llama.cpp
pipeline_tag: text-generation
---

# olmo2-text2sql (Q5_K_M)

Fine-tuned derivative of `unsloth/OLMo-2-0425-1B-Instruct` (revision `614e28057b8f25c2088c818ce761fedb3315d5cf`) for
text-to-SQL: given a SQLite schema (`sql_context`) and a natural-language question,
return one SQL query.

- Base model licence: Apache-2.0 (see the base model card). Dataset:
  `gretelai/synthetic_text_to_sql` (Apache-2.0).
- Training data: 10,000 SQLite-clean, complexity-rebalanced rows from the dataset
  train split (basic SQL 2,500; aggregation 2,200; single join 1,800; subqueries
  1,400; window functions 1,000; multiple_joins 700; set operations 384; CTEs 16;
  all 16 clean CTEs are included). Cleaning kept train rows whose `sql_context`
  builds and gold SQL executes in SQLite (76307
  of 100000 rows); 500 clean validation rows were
  held out disjointly. The 5,851-row test split is unchanged and never trained on.
- Training: 16-bit LoRA (`load_in_4bit=False`, fp16), `r = 16`,
  `lora_alpha = 16`, targets `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, 2 epochs, effective batch
  16, seed 3407, loss on assistant SQL tokens only. The exported adapter is the
  checkpoint with the lowest clean 500-row validation loss.
- Quantization: single `Q5_K_M` GGUF file, `olmo2-text2sql-Q5_K_M.gguf`, exported with
  stock Unsloth `save_pretrained_gguf(..., quantization_method="q5_k_m")`.
  This repo intentionally contains exactly one `.gguf` and no `preset.ini`.
- Tokenizer: fast tokenizer from the base repo's `tokenizer.json`
  (`AutoTokenizer.from_pretrained(..., use_fast=True)`), matching the
  pretrained model and llama.cpp/GGUF pre-tokenization.
- Serving: llama.cpp release `b13721` `llama-server` with
  `-hf m-saied-58/olmo2-text2sql:Q5_K_M -c 4096 --parallel 1 --cache-ram 0` (greedy decoding).
- Code / full write-up: https://github.com/mohamed-abdelnaser4/olmo2-text2sql

## Test-split metrics (Gretel test split, n = 5,851, greedy decoding)

| model | valid SQL | normalized exact match | execution match (evaluable rows) | execution match (all rows) |
|---|---|---|---|---|
| base | 97.898% (5728/5851) | 18.305% (1071/5851) | 40.818% (1427/3496) | 24.389% |
| finetuned | 99.453% (5819/5851) | 28.508% (1668/5851) | 67.849% (2372/3496) | 40.540% |
| gguf | 99.47% (5820/5851) | 28.217% (1651/5851) | 67.506% (2360/3496) | 40.335% |

Execution match is computed on test rows whose `sql_context` includes `INSERT`;
rows that cannot be built or executed in SQLite are excluded and reported in the
project README. Full per-complexity / per-task breakdowns and raw prediction chunks
are in `m-saied-58/olmo2-text2sql-checkpoints`.
