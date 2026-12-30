"""Shared constants for the data scripts (pinned dataset and model revisions)."""

DATASET_ID = "gretelai/synthetic_text_to_sql"
DATASET_REVISION = "740ab236e64503fba51be1101df7a1be83bf455d"

BASE_MODEL_ID = "unsloth/OLMo-2-0425-1B-Instruct"
BASE_MODEL_REVISION = "614e28057b8f25c2088c818ce761fedb3315d5cf"

HF_USER = "m-saied-58"
SERVE_REPO = "m-saied-58/olmo2-text2sql"
CHECKPOINTS_REPO = "m-saied-58/olmo2-text2sql-checkpoints"
GGUF_FILENAME = "olmo2-text2sql-Q5_K_M.gguf"

SEED = 3407
MAX_SEQ_LENGTH = 2048
N_TRAIN = 10000
N_VAL = 500
CONTEXT_LIMIT = 4096

# Complexity-rebalanced training allocation (sums to N_TRAIN).
COMPLEXITY_QUOTAS = {
    "basic SQL": 2500,
    "aggregation": 2200,
    "single join": 1800,
    "subqueries": 1400,
    "window functions": 1000,
    "multiple_joins": 700,
    "set operations": 384,
    "CTEs": 16,
}

# 16-bit LoRA on OLMo 2 (attention + MLP projections).
LORA_R = 16
LORA_ALPHA = 16
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
