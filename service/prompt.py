"""Shared prompt template for training, evaluation and serving.

Single source of truth: `scripts/prepare_data.py` imports this module when
building the training JSONL, `scripts/evaluate.py` imports it for evaluation,
and `service/app.py` imports it for the API. The model's built-in OLMo 2 chat
template renders the conversation as
`<|endoftext|><|user|>\n...\n<|assistant|>\n...<|endoftext|>`.
"""

INSTRUCTION = (
    "You are a SQLite expert. Given a database schema and a question, "
    "write one SQL query that answers the question. "
    "Return only the SQL query, with no explanation and no markdown fences."
)

SCHEMA_HEADER = "### Schema"
QUESTION_HEADER = "### Question"


def build_user_text(schema: str, question: str) -> str:
    """Render the user turn text: fixed instruction, schema, then question."""
    return (
        f"{INSTRUCTION}\n\n"
        f"{SCHEMA_HEADER}\n{schema.strip()}\n\n"
        f"{QUESTION_HEADER}\n{question.strip()}"
    )


def build_messages(schema: str, question: str) -> list[dict]:
    """Chat messages for inference (user turn only; template adds model turn)."""
    return [{"role": "user", "content": build_user_text(schema, question)}]


def build_conversation(schema: str, question: str, sql: str) -> list[dict]:
    """Chat messages for training: user turn plus the gold SQL as assistant turn."""
    messages = build_messages(schema, question)
    messages.append({"role": "assistant", "content": sql.strip()})
    return messages
