#!/usr/bin/env bash
set -euo pipefail

# llama-fleet: Multi-GPU llama.cpp Server Launcher
# Auto-detects NVIDIA/AMD GPUs, picks optimal context size, runs llama-server
#
# Usage:
#   ./run_llama_server.sh [model_path] [port]
#
# Env vars: LLAMA_DIR, CTX, NGL, HOST, PARALLEL

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
MODEL="${1:-${MODEL:-$HOME/models/Qwen3-27B-Q4_K_M.gguf}}"
PORT="${2:-${PORT:-8080}}"
HOST="${HOST:-0.0.0.0}"
NGL="${NGL:-99}"

# ── Detect GPUs ──────────────────────────────────────────────────────

detect_gpus() {
  # Returns: gpu_count vram_mib_per_gpu...
  if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | \
      awk -F', ' '{count++; vram=$2+0; if(vram>min_vram||min_vram==""){gpu_name=$1; min_vram=vram}} END{print count, min_vram, gpu_name}'
  elif command -v rocm-smi &>/dev/null; then
    # ROCm: parse JSON for card count and VRAM
    python3 -c "
import json, subprocess
try:
    out = subprocess.run(['rocm-smi','--showmeminfo','vram','--json'],
                       capture_output=True, text=True, timeout=10)
    d = json.loads(out.stdout)
    cards = {k:v for k,v in d.items() if k.startswith('card')}
    vrams = []
    for c in cards:
        v = cards[c].get('VRAM Size (MB)', 0)
        if v: vrams.append(v)
    if vrams:
        print(f'{len(cards)} {min(vrams)} AMD')
    else:
        print('0 0 CPU')
except: print('0 0 CPU')
" 2>/dev/null || echo "0 0 CPU"
  else
    echo "0 0 CPU"
  fi
}

read -r GPU_COUNT MIN_VRAM GPU_BRAND < <(detect_gpus)
GPU_BRAND="${GPU_BRAND:-NVIDIA}"

# ── Check binary ─────────────────────────────────────────────────────

LLAMA_SERVER=""
for candidate in "$LLAMA_DIR/llama-server" "$LLAMA_DIR/build/bin/llama-server" "$(which llama-server 2>/dev/null || true)"; do
  if [[ -x "$candidate" ]]; then
    LLAMA_SERVER="$candidate"
    break
  fi
done

if [[ -z "$LLAMA_SERVER" ]]; then
  echo "ERROR: llama-server not found. Check LLAMA_DIR=$LLAMA_DIR or install from https://github.com/ggml-org/llama.cpp"
  echo "  Tried: $LLAMA_DIR/llama-server, \$PATH"
  exit 1
fi

# ── Auto-detect context size ─────────────────────────────────────────

auto_ctx() {
  local vram="$1" model="$2"
  if [[ -z "$vram" || "$vram" -eq 0 ]]; then
    echo "16384"
    return
  fi

  # Estimate model VRAM footprint from file size
  local model_bytes=0 model_gb=0
  if [[ -f "$model" ]]; then
    model_bytes=$(stat --printf="%s" "$model" 2>/dev/null || echo 0)
    model_gb=$(echo "scale=1; $model_bytes / 1073741824" | bc -l 2>/dev/null || echo 0)
  fi

  if (( $(echo "$model_gb == 0" | bc -l 2>/dev/null) )); then
    # No model file — base ctx purely on VRAM
    if   (( vram >= 32000 )); then echo 131072
    elif (( vram >= 24000 )); then echo 65536
    elif (( vram >= 16000 )); then echo 32768
    elif (( vram >= 8000  )); then echo 16384
    else                           echo 8192
    fi
    return
  fi

  # Model exists: VRAM buffer = total_vram - model_size * 0.85
  local buffer
  buffer=$(echo "scale=0; $vram - ($model_gb * 0.85 * 1024)" | bc -l 2>/dev/null | cut -d. -f1 || echo 0)
  if (( buffer <= 0 )); then
    echo "4096"  # Tight fit — minimal context
  elif (( buffer >= 24000 )); then echo 131072
  elif (( buffer >= 16000 )); then echo 65536
  elif (( buffer >= 8000  )); then echo 32768
  elif (( buffer >= 4000  )); then echo 16384
  elif (( buffer >= 2000  )); then echo 8192
  else                            echo 4096
  fi
}

if [[ -z "${CTX:-}" ]]; then
  CTX=$(auto_ctx "$MIN_VRAM" "$MODEL")
fi

# ── Build command ────────────────────────────────────────────────────

ARGS=(
  -m "$MODEL"
  -c "$CTX"
  -ngl "$NGL"
  --host "$HOST"
  --port "$PORT"
)

# Multi-GPU tensor split (row = interleave, recommended for dual GPU)
if (( GPU_COUNT > 1 )) && [[ "$GPU_BRAND" != "CPU" ]]; then
  ARGS+=(-sm row)
fi

# Flash attention (llama.cpp >= b2174)
ARGS+=(-fa on)

# Parallel decoding (default: 4)
PARALLEL="${PARALLEL:-4}"
ARGS+=(-np "$PARALLEL")

# ── Print config ─────────────────────────────────────────────────────

echo "╔══════════════════════════════════════╗"
echo "║           llama-fleet               ║"
echo "╠══════════════════════════════════════╣"
echo "║ Model:    $(basename "$MODEL")"
echo "║ GPU:      $GPU_COUNT× $GPU_BRAND (${MIN_VRAM}MB min)"
echo "║ Context:  $CTX"
echo "║ Parallel: $PARALLEL"
echo "║ Port:     $PORT"
echo "║ Binary:   $LLAMA_SERVER"
echo "╚══════════════════════════════════════╝"
echo ""

# ── Launch ───────────────────────────────────────────────────────────

cd "$(dirname "$LLAMA_SERVER")" || cd "$LLAMA_DIR" || exit 1

exec "$LLAMA_SERVER" "${ARGS[@]}"
