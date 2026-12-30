"""Text-to-SQL service: FastAPI wrapper around a single llama.cpp llama-server slot.

The GGUF model is NOT baked into the image. On start-up this process launches:

    llama-server -hf <HF_REPO>:<HF_QUANT> -c 4096 --parallel 1 --cache-ram 0

so llama.cpp downloads the Q5_K_M GGUF from Hugging Face into LLAMA_CACHE and
serves exactly one slot with the full 4,096-token window. /health returns 200
only after the model has been downloaded and loaded by llama-server.

Environment variables (all optional, defaults match the deployment):
    LLAMA_SERVER_BIN=/opt/llama/llama-server
    LLAMA_CACHE=/tmp/llama-cache
    LLAMA_INTERNAL_PORT=8081
    HF_REPO=m-saied-58/olmo2-text2sql
    HF_QUANT=Q5_K_M
    HF_TOKEN            (only needed if the HF repo is private)
    CONTEXT_TOKENS=4096
    GEN_MAX_TOKENS=220
    MODEL_LABEL=olmo2-text2sql-Q5_K_M
    RATE_LIMIT_PER_MIN=10
    REQUEST_TIMEOUT_SECONDS=180
    APP_PORT=8080
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

logging.getLogger("sqlglot").setLevel(logging.ERROR)
logger = logging.getLogger("text2sql")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import build_messages  # noqa: E402

LLAMA_SERVER_BIN = os.environ.get("LLAMA_SERVER_BIN", "/opt/llama/llama-server")
LLAMA_CACHE = os.environ.get("LLAMA_CACHE", "/tmp/llama-cache")
LLAMA_INTERNAL_PORT = int(os.environ.get("LLAMA_INTERNAL_PORT", "8081"))
HF_REPO = os.environ.get("HF_REPO", "m-saied-58/olmo2-text2sql")
HF_QUANT = os.environ.get("HF_QUANT", "Q5_K_M")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
CONTEXT_TOKENS = int(os.environ.get("CONTEXT_TOKENS", "4096"))
GEN_MAX_TOKENS = int(os.environ.get("GEN_MAX_TOKENS", "220"))
MODEL_LABEL = os.environ.get("MODEL_LABEL", "olmo2-text2sql-Q5_K_M")
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "10"))
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "180"))
APP_PORT = int(os.environ.get("APP_PORT", "8080"))

MAX_SCHEMA_CHARS = 32_000
MAX_QUESTION_CHARS = 4_000

LLAMA_BASE_URL = f"http://127.0.0.1:{LLAMA_INTERNAL_PORT}"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _fetch_gguf_filename() -> str | None:
    """Look up the single GGUF file name in the serving repo (for logging only)."""
    try:
        r = httpx.get(
            f"https://huggingface.co/api/models/{HF_REPO}/tree/main",
            timeout=15,
            headers=({"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}),
        )
        if r.status_code == 200:
            files = [f["path"] for f in r.json() if f.get("path", "").lower().endswith(".gguf")]
            return ", ".join(files) if files else None
    except Exception:
        pass
    return None


class LlamaServer:
    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.state = "starting"
        self.error: str | None = None
        self.log_tail: collections.deque[str] = collections.deque(maxlen=60)

    def _reader(self, stream):
        for line in iter(stream.readline, b""):
            text = line.decode("utf-8", errors="replace").rstrip()
            self.log_tail.append(text)
            print(text, flush=True)  # forward llama-server logs to container logs

    def start(self):
        Path(LLAMA_CACHE).mkdir(parents=True, exist_ok=True)
        cmd = [
            LLAMA_SERVER_BIN,
            "-hf",
            f"{HF_REPO}:{HF_QUANT}",
            "-c",
            str(CONTEXT_TOKENS),
            "--parallel",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(LLAMA_INTERNAL_PORT),
            "--alias",
            MODEL_LABEL,
            # Disable llama.cpp's default 8 GiB host-RAM prompt cache so the
            # 8 GiB container cannot be exhausted by cached prompts over time.
            "--cache-ram",
            "0",
        ]
        env = os.environ.copy()
        env["LLAMA_CACHE"] = LLAMA_CACHE
        logger.info("starting llama-server: %s", " ".join(cmd))
        logger.info("LLAMA_CACHE=%s", LLAMA_CACHE)
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                bufsize=0,
            )
        except Exception as e:  # noqa: BLE001
            self.state = "error"
            self.error = f"failed to start llama-server: {e}"
            logger.error(self.error)
            return
        threading.Thread(target=self._reader, args=(self.proc.stdout,), daemon=True).start()

    def poll_exit(self):
        if self.proc is not None and self.proc.poll() is not None:
            self.state = "error"
            self.error = (
                f"llama-server exited with code {self.proc.returncode}. "
                f"Last log lines: {' | '.join(list(self.log_tail)[-6:])}"
            )
            logger.error(self.error)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


llama = LlamaServer()
generate_lock = asyncio.Lock()
rate_buckets: dict[str, collections.deque[float]] = collections.defaultdict(collections.deque)
http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client
    http_client = httpx.AsyncClient(
        base_url=LLAMA_BASE_URL,
        timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=10.0),
    )
    gguf = await asyncio.to_thread(_fetch_gguf_filename)
    logger.info("serving repo %s contains GGUF file(s): %s", HF_REPO, gguf)
    llama.start()
    yield
    llama.stop()
    if http_client is not None:
        await http_client.aclose()


app = FastAPI(title="OLMo 2 Text-to-SQL demo API", lifespan=lifespan)


class GenerateRequest(BaseModel):
    schema: str = Field(..., min_length=1, max_length=MAX_SCHEMA_CHARS)
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)


def _strip_code_fences(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return t


def _parses_sqlite(sql: str) -> bool:
    import sqlglot

    if not sql.strip():
        return False
    try:
        stmts = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except Exception:
        return False
    return len(stmts) == 1


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _rate_limited(ip: str) -> bool:
    now = time.monotonic()
    bucket = rate_buckets[ip]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        return True
    bucket.append(now)
    if len(rate_buckets) > 10_000:  # avoid unbounded growth
        cutoff = now - 60.0
        for k in [k for k, v in rate_buckets.items() if not v or v[-1] < cutoff]:
            rate_buckets.pop(k, None)
    return False


@app.get("/health")
async def health():
    llama.poll_exit()
    if llama.state == "error":
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": llama.error, "model": MODEL_LABEL},
        )
    if http_client is None:
        return JSONResponse(status_code=503, content={"status": "starting", "model": MODEL_LABEL})
    try:
        r = await http_client.get("/health", timeout=5.0)
    except Exception:
        return JSONResponse(
            status_code=503,
            content={
                "status": "starting",
                "detail": "llama-server is not reachable yet (downloading or loading the model)",
                "model": MODEL_LABEL,
            },
        )
    if r.status_code == 200:
        llama.state = "ready"
        return {"status": "ok", "model": MODEL_LABEL, "context_tokens": CONTEXT_TOKENS, "slots": 1}
    return JSONResponse(
        status_code=503,
        content={
            "status": "starting",
            "detail": "llama-server is still loading the model",
            "model": MODEL_LABEL,
        },
    )


@app.post("/generate")
async def generate(body: GenerateRequest, request: Request):
    if llama.state == "error":
        llama.poll_exit()
    if llama.state == "error" or http_client is None:
        return JSONResponse(
            status_code=503,
            content={"error": "model_unavailable", "detail": llama.error or "starting up"},
        )
    ip = _client_ip(request)
    if _rate_limited(ip):
        return JSONResponse(
            status_code=429,
            content={"error": "rate_limited", "detail": "Too many requests, try again in a minute."},
        )
    if generate_lock.locked():
        return JSONResponse(
            status_code=429,
            content={"error": "busy", "detail": "The server is busy with another request, try again."},
        )
    async with generate_lock:
        started = time.monotonic()
        messages = build_messages(body.schema, body.question)
        try:
            # Render the prompt with the model's embedded chat template and count tokens.
            tpl = await http_client.post(
                "/apply-template",
                json={"messages": messages},
            )
            if tpl.status_code != 200:
                return JSONResponse(
                    status_code=502,
                    content={"error": "template_failed", "detail": tpl.text[:500]},
                )
            prompt_text = tpl.json().get("prompt", "")
            tok = await http_client.post(
                "/tokenize", json={"content": prompt_text, "add_special": False}
            )
            if tok.status_code != 200:
                return JSONResponse(
                    status_code=502,
                    content={"error": "tokenize_failed", "detail": tok.text[:500]},
                )
            prompt_tokens = len(tok.json().get("tokens", []))
            if prompt_tokens + GEN_MAX_TOKENS > CONTEXT_TOKENS:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": "prompt_too_long",
                        "detail": (
                            f"The prompt is {prompt_tokens} tokens and the generation cap is "
                            f"{GEN_MAX_TOKENS} tokens; together they exceed the {CONTEXT_TOKENS}-token "
                            f"context limit. Shorten the schema or the question "
                            f"(prompt must be at most {CONTEXT_TOKENS - GEN_MAX_TOKENS} tokens)."
                        ),
                        "prompt_tokens": prompt_tokens,
                        "generation_cap": GEN_MAX_TOKENS,
                        "context_limit": CONTEXT_TOKENS,
                    },
                )
            payload = {
                "messages": messages,
                "temperature": 0,
                "max_tokens": GEN_MAX_TOKENS,
                "stream": False,
            }
            try:
                resp = await http_client.post("/v1/chat/completions", json=payload)
            except httpx.TimeoutException:
                return JSONResponse(
                    status_code=504,
                    content={"error": "timeout", "detail": "The model took too long to respond."},
                )
            if resp.status_code != 200:
                return JSONResponse(
                    status_code=502 if resp.status_code >= 500 else 400,
                    content={"error": "model_error", "detail": resp.text[:500]},
                )
            data = resp.json()
            raw = data["choices"][0]["message"].get("content") or ""
            sql = _strip_code_fences(raw)
            parses = _parses_sqlite(sql)
            latency_ms = int((time.monotonic() - started) * 1000)
            return {
                "sql": sql,
                "parses": parses,
                "latency_ms": latency_ms,
                "model": MODEL_LABEL,
                "raw": raw,
                "prompt_tokens": prompt_tokens,
            }
        except httpx.RequestError as e:
            return JSONResponse(
                status_code=503,
                content={"error": "model_unavailable", "detail": f"llama-server unreachable: {e}"},
            )


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=APP_PORT, log_level="info")
