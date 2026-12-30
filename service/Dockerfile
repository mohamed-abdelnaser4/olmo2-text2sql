# App image for the OLMo 2 Text-to-SQL service.
# The Q5_K_M GGUF model is NOT baked into this image: llama-server downloads it from
# Hugging Face into LLAMA_CACHE when the container starts.
# Build from the repository root (see README):
#   docker buildx build --platform linux/amd64 -t ghcr.io/<user>/olmo2-text2sql:<version> --load .
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Runtime dependencies: Python for the FastAPI wrapper, libgomp for the prebuilt llama.cpp
# binaries, ca-certificates/curl for the download and the Hugging Face HTTPS API.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        python3 \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

# llama.cpp prebuilt CPU server, pinned release + verified sha256 (no CPU-specific tuning).
ARG LLAMA_RELEASE=b13721
ARG LLAMA_ASSET=llama-b13721-bin-ubuntu-x64.tar.gz
ARG LLAMA_SHA256=c88b424a2f51751706c078811b5927c11c2d7d22b720678470d06caf86cad8ac
RUN set -eux; \
    curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_RELEASE}/${LLAMA_ASSET}" -o /tmp/llama.tar.gz; \
    echo "${LLAMA_SHA256}  /tmp/llama.tar.gz" | sha256sum -c -; \
    mkdir -p /opt/llama; \
    tar -xzf /tmp/llama.tar.gz -C /opt/llama --strip-components=1; \
    rm -f /tmp/llama.tar.gz; \
    /opt/llama/llama-server --version

# Python dependencies (fully pinned).
COPY service/requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --break-system-packages --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

# Application code last so code changes do not invalidate the layers above.
WORKDIR /app
COPY service/app.py service/prompt.py /app/service/
COPY service/static/index.html /app/service/static/index.html

ENV LLAMA_SERVER_BIN=/opt/llama/llama-server \
    LLAMA_CACHE=/tmp/llama-cache \
    LLAMA_INTERNAL_PORT=8081 \
    HF_REPO=m-saied-58/olmo2-text2sql \
    HF_QUANT=Q5_K_M \
    CONTEXT_TOKENS=4096 \
    GEN_MAX_TOKENS=220 \
    APP_PORT=8080

EXPOSE 8080

CMD ["python3", "/app/service/app.py"]
