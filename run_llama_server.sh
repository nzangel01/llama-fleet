#!/bin/bash
# llama.cpp Multi-GPU Server — llama-fleet Setup
# Auto-detects NVIDIA/AMD GPUs, VRAM, and optimizes context/concurrency.
# Usage: ./run_llama_server.sh [model_path] [port] [options]

LLAMA_DIR="${LLAMA_DIR:-/home/$USER/llama.cpp}"
MODEL="${1:-/home/$USER/models/Qwen3-27B-Q4_K_M.gguf}"
PORT="${2:-8080}"
HOST="${HOST:-0.0.0.0}"
NGL="${NGL:-99}"
PARALLEL="${PARALLEL:-4}" # Default concurrent requests

# 1. Binary Check
if [[ ! -x "$LLAMA_DIR/llama-server" ]]; then
    echo "ERROR: llama-server binary not found or not executable at $LLAMA_DIR/llama-server"
    exit 1
fi

# 2. GPU Detection (NVIDIA/AMD)
GPU_VENDOR="None"
GPU_COUNT=0
TOTAL_VRAM_MB=0

if command -v nvidia-smi &> /dev/null; then
    GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)
    if [[ $GPU_COUNT -gt 0 ]]; then
        GPU_VENDOR="NVIDIA"
        TOTAL_VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | awk '{sum+=$1} END {print sum}')
    fi
fi

if [[ $GPU_COUNT -eq 0 ]] && command -v rocm-smi &> /dev/null; then
    GPU_COUNT=$(rocm-smi --showid 2>/dev/null | grep 'GPU\[' | wc -l)
    if [[ $GPU_COUNT -gt 0 ]]; then
        GPU_VENDOR="AMD"
        # Approximate VRAM for AMD (rocm-smi parsing varies by version, using a safer approach)
        TOTAL_VRAM_MB=$(rocm-smi --showmeminfo vram 2>/dev/null | grep 'VRAM Total Memory' | awk '{sum+=$5} END {print int(sum/1024/1024)}')
    fi
fi

# 3. Auto Context Size based on VRAM
# Rule of thumb: 1GB VRAM per 4k context for Q4_K_M (rough estimate)
if [[ -z "$CTX" ]]; then
    if [[ $TOTAL_VRAM_MB -gt 24000 ]]; then CTX=32768;
    elif [[ $TOTAL_VRAM_MB -gt 12000 ]]; then CTX=16384;
    elif [[ $TOTAL_VRAM_MB -gt 6000 ]]; then CTX=8192;
    else CTX=4096; fi
fi

echo "=== llama-fleet server ==="
echo "Model:      $MODEL"
echo "GPU Vendor: $GPU_VENDOR"
echo "GPU Count:  $GPU_COUNT"
echo "Total VRAM: ${TOTAL_VRAM_MB}MB"
echo "Context:    $CTX"
echo "Parallel:   $PARALLEL"
echo "Port:       $PORT"
echo "=========================="

cd "$LLAMA_DIR" || exit 1

./llama-server \
  -m "$MODEL" \
  -c "$CTX" \
  -ngl "$NGL" \
  -sm row \
  --parallel "$PARALLEL" \
  --host "$HOST" \
  --port "$PORT" \
  ${EXTRA_FLAGS}
