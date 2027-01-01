#!/usr/bin/env bash
# Provision (and re-run idempotently) the Azure Container Apps deployment with azd,
# verify the deployed configuration through the ARM REST API (azd auth token),
# then smoke-test /health and /generate on the public HTTPS endpoint.
#
# Everything is parameterized through environment variables with defaults that
# match the project defaults. No secrets are stored in the repo.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PATH="$HOME/.local/bin:$PATH"

AZURE_ENV_NAME="${AZURE_ENV_NAME:-olmo2-sql}"
AZURE_LOCATION="${AZURE_LOCATION:-uaenorth}"
AZURE_SUBSCRIPTION_ID="${AZURE_SUBSCRIPTION_ID:-}"
AZURE_RESOURCE_GROUP="${AZURE_RESOURCE_GROUP:-}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-ghcr.io/mohamed-abdelnaser4/olmo2-text2sql:v1}"
HF_REPO="${HF_REPO:-m-saied-58/olmo2-text2sql}"
HF_QUANT="${HF_QUANT:-Q5_K_M}"
MODEL_LABEL="${MODEL_LABEL:-olmo2-text2sql-Q5_K_M}"
CONTEXT_TOKENS="${CONTEXT_TOKENS:-4096}"
GEN_MAX_TOKENS="${GEN_MAX_TOKENS:-220}"
RATE_LIMIT_PER_MIN="${RATE_LIMIT_PER_MIN:-10}"
APP_PORT="${APP_PORT:-8080}"
HEALTH_TIMEOUT_SECONDS="${HEALTH_TIMEOUT_SECONDS:-900}"

if ! command -v azd >/dev/null 2>&1; then
  echo "azd not found on PATH (expected at ~/.local/bin/azd)" >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required for the ARM read-back and smoke test" >&2
  exit 1
fi

azd_env_get() {
  azd env get-value "$1" -e "$AZURE_ENV_NAME" 2>/dev/null || true
}

# 1. Create or re-select the azd environment (idempotent).
if [[ ! -f "$ROOT/.azure/$AZURE_ENV_NAME/.env" ]]; then
  echo "creating azd environment '$AZURE_ENV_NAME' in $AZURE_LOCATION"
  new_args=(env new "$AZURE_ENV_NAME" --location "$AZURE_LOCATION" --no-prompt)
  if [[ -n "$AZURE_SUBSCRIPTION_ID" ]]; then
    new_args+=(--subscription "$AZURE_SUBSCRIPTION_ID")
  fi
  azd "${new_args[@]}"
else
  echo "reusing azd environment '$AZURE_ENV_NAME'"
fi
azd env select "$AZURE_ENV_NAME" >/dev/null

set_args=(
  "AZURE_LOCATION=$AZURE_LOCATION"
  "CONTAINER_IMAGE=$CONTAINER_IMAGE"
  "HF_REPO=$HF_REPO"
  "HF_QUANT=$HF_QUANT"
  "MODEL_LABEL=$MODEL_LABEL"
  "CONTEXT_TOKENS=$CONTEXT_TOKENS"
  "GEN_MAX_TOKENS=$GEN_MAX_TOKENS"
  "RATE_LIMIT_PER_MIN=$RATE_LIMIT_PER_MIN"
  "APP_PORT=$APP_PORT"
)
if [[ -n "$AZURE_SUBSCRIPTION_ID" ]]; then
  set_args+=("AZURE_SUBSCRIPTION_ID=$AZURE_SUBSCRIPTION_ID")
fi
azd env set -e "$AZURE_ENV_NAME" "${set_args[@]}" >/dev/null

# 2. Provision with azd (Bicep in infra/main.bicep + infra/main.parameters.json).
echo "provisioning with azd (image: $CONTAINER_IMAGE)"
azd provision -e "$AZURE_ENV_NAME" --no-prompt

# 3. Resolve names and read the deployment back via ARM REST (no az CLI).
SUB="$(azd_env_get AZURE_SUBSCRIPTION_ID)"
if [[ -z "$SUB" && -n "$AZURE_SUBSCRIPTION_ID" ]]; then
  SUB="$AZURE_SUBSCRIPTION_ID"
fi
if [[ -z "$SUB" ]]; then
  echo "could not determine the Azure subscription id (set AZURE_SUBSCRIPTION_ID)" >&2
  exit 1
fi
RG="${AZURE_RESOURCE_GROUP:-$(azd_env_get AZURE_RESOURCE_GROUP)}"
if [[ -z "$RG" || "$RG" == "<nil>" ]]; then
  RG="rg-${AZURE_ENV_NAME}"
fi
ARM_TOKEN="$(azd auth token --scope https://management.azure.com/.default)"
export ARM_TOKEN
export SUB RG CONTAINER_IMAGE HF_REPO HF_QUANT MODEL_LABEL CONTEXT_TOKENS GEN_MAX_TOKENS RATE_LIMIT_PER_MIN APP_PORT HEALTH_TIMEOUT_SECONDS

echo "verifying deployed resources in resource group '$RG'"
python3 - <<'PY'
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ARM = "https://management.azure.com"
API = "2025-01-01"
SUB = os.environ["SUB"]
RG = os.environ["RG"]
TOKEN = os.environ["ARM_TOKEN"]
EXPECTED_IMAGE = os.environ["CONTAINER_IMAGE"]
EXPECTED = {
    "HF_REPO": os.environ["HF_REPO"],
    "HF_QUANT": os.environ["HF_QUANT"],
    "MODEL_LABEL": os.environ["MODEL_LABEL"],
    "CONTEXT_TOKENS": os.environ["CONTEXT_TOKENS"],
    "GEN_MAX_TOKENS": os.environ["GEN_MAX_TOKENS"],
    "RATE_LIMIT_PER_MIN": os.environ["RATE_LIMIT_PER_MIN"],
    "APP_PORT": os.environ["APP_PORT"],
}


def arm_get(path):
    req = urllib.request.Request(
        ARM + path,
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())


def main():
    base = f"/subscriptions/{SUB}/resourceGroups/{RG}"
    envs = arm_get(f"{base}/providers/Microsoft.App/managedEnvironments?api-version={API}")["value"]
    apps = arm_get(f"{base}/providers/Microsoft.App/containerApps?api-version={API}")["value"]
    if len(envs) != 1:
        sys.exit(f"expected exactly 1 managed environment in {RG}, found {[e['name'] for e in envs]}")
    if len(apps) != 1:
        sys.exit(f"expected exactly 1 container app in {RG}, found {[a['name'] for a in apps]}")
    env_name = envs[0]["name"]
    app_name = apps[0]["name"]
    env_res = arm_get(f"{base}/providers/Microsoft.App/managedEnvironments/{env_name}?api-version={API}")
    app_res = arm_get(f"{base}/providers/Microsoft.App/containerApps/{app_name}?api-version={API}")

    errors = []
    env_props = env_res.get("properties", {})
    profiles = env_props.get("workloadProfiles") or []
    consumption = [p for p in profiles if p.get("name") == "Consumption" and p.get("workloadProfileType") == "Consumption"]
    if not consumption:
        errors.append(f"environment {env_name} is not a Workload profiles environment with a Consumption profile: {profiles}")

    app_props = app_res.get("properties", {})
    if app_props.get("workloadProfileName") != "Consumption":
        errors.append(f"app workloadProfileName is {app_props.get('workloadProfileName')!r}, expected 'Consumption'")
    template = app_props.get("template", {})
    containers = template.get("containers", [])
    if len(containers) != 1:
        errors.append(f"expected 1 container, found {len(containers)}")
        container = {}
    else:
        container = containers[0]
    res = container.get("resources", {})
    try:
        cpu = float(res.get("cpu"))
    except (TypeError, ValueError):
        cpu = None
    if cpu != 4.0:
        errors.append(f"container cpu is {res.get('cpu')!r}, expected 4")
    memory = str(res.get("memory", "")).replace(" ", "")
    if memory not in ("8Gi", "8192Mi", "8GiB"):
        errors.append(f"container memory is {res.get('memory')!r}, expected 8Gi")
    if container.get("image") != EXPECTED_IMAGE:
        errors.append(f"container image is {container.get('image')!r}, expected {EXPECTED_IMAGE!r}")

    cfg = app_props.get("configuration", {})
    scale = template.get("scale", {})
    if scale.get("minReplicas") != 0:
        errors.append(f"minReplicas is {scale.get('minReplicas')!r}, expected 0")
    if scale.get("maxReplicas") != 1:
        errors.append(f"maxReplicas is {scale.get('maxReplicas')!r}, expected 1")
    rules = scale.get("rules") or []
    http_rules = [r for r in rules if r.get("http")]
    if len(http_rules) != 1 or str(http_rules[0]["http"].get("metadata", {}).get("concurrentRequests")) != "1":
        errors.append(f"expected one HTTP scale rule with concurrentRequests=1, found {rules}")
    ingress = cfg.get("ingress", {})
    if ingress.get("external") is not True:
        errors.append(f"ingress external is {ingress.get('external')!r}, expected true")
    if ingress.get("targetPort") != int(EXPECTED["APP_PORT"]):
        errors.append(f"ingress targetPort is {ingress.get('targetPort')!r}, expected {EXPECTED['APP_PORT']}")
    fqdn = ingress.get("fqdn")
    if not fqdn:
        errors.append("ingress fqdn is missing")

    probes = {p.get("type"): p for p in container.get("probes", [])}
    for ptype in ("Startup", "Readiness", "Liveness"):
        p = probes.get(ptype)
        if not p:
            errors.append(f"missing {ptype} probe")
            continue
        hg = p.get("httpGet") or {}
        if hg.get("path") != "/health" or hg.get("port") != int(EXPECTED["APP_PORT"]):
            errors.append(f"{ptype} probe is not GET /health on port {EXPECTED['APP_PORT']}: {p}")
    startup = probes.get("Startup", {})
    if startup and int(startup.get("periodSeconds", 0)) * int(startup.get("failureThreshold", 0)) < 300:
        errors.append(f"startup probe tolerance is under 5 minutes: {startup}")

    env_map = {e.get("name"): e.get("value") for e in container.get("env", [])}
    for key, want in EXPECTED.items():
        if str(env_map.get(key)) != str(want):
            errors.append(f"env {key} is {env_map.get(key)!r}, expected {want!r}")

    summary = {
        "subscription": SUB,
        "resource_group": RG,
        "managed_environment": env_name,
        "environment_workload_profiles": profiles,
        "container_app": app_name,
        "workload_profile_name": app_props.get("workloadProfileName"),
        "image": container.get("image"),
        "cpu": res.get("cpu"),
        "memory": res.get("memory"),
        "min_replicas": scale.get("minReplicas"),
        "max_replicas": scale.get("maxReplicas"),
        "scale_rules": rules,
        "ingress_external": ingress.get("external"),
        "target_port": ingress.get("targetPort"),
        "fqdn": fqdn,
        "probes": probes,
        "env": {k: env_map.get(k) for k in EXPECTED},
    }
    if errors:
        print("READ-BACK FAILED:", json.dumps(summary, indent=2))
        for e in errors:
            print(" -", e, file=sys.stderr)
        sys.exit(1)
    print("READ-BACK OK:", json.dumps(summary, indent=2))

    url = f"https://{fqdn}"
    timeout_s = int(os.environ["HEALTH_TIMEOUT_SECONDS"])
    deadline = time.time() + timeout_s
    health = None
    last = "no attempt yet"
    last_print = 0.0
    print(f"polling {url}/health for up to {timeout_s}s (cold start downloads and loads the model)")
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/health", timeout=15) as resp:
                body = resp.read().decode(errors="replace")
                health = {"status_code": resp.status, "body": json.loads(body)}
                break
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        now = time.time()
        if now - last_print >= 15:
            remaining = int(deadline - now)
            print(f"  waiting: {last} ({remaining}s left)")
            last_print = now
        time.sleep(5)
    if health is None:
        sys.exit(f"/health did not return 200 within {timeout_s}s; last: {last}")

    payload = {
        "schema": (
            "CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, salary INTEGER);\n"
            "INSERT INTO employees VALUES (1, 'Alice', 100), (2, 'Bob', 80);"
        ),
        "question": "What are the names of employees earning more than 90?",
    }
    req = urllib.request.Request(
        url + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=200) as resp:
        generate = {"status_code": resp.status, "body": json.loads(resp.read().decode())}

    demo = urllib.request.Request(url + "/", method="GET")
    with urllib.request.urlopen(demo, timeout=30) as resp:
        demo_html = resp.read().decode(errors="replace")
        demo_ok = resp.status == 200 and "schema" in demo_html.lower()

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "url": url,
        "readback": summary,
        "health": health,
        "generate": generate,
        "demo_page_ok": demo_ok,
    }
    out_path = Path("results") / "azure_smoke.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"SMOKE OK: {url}  (saved {out_path})")
    print(json.dumps(generate["body"], indent=2))


if __name__ == "__main__":
    main()
PY
