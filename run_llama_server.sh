#!/bin/bash
# llama.cpp Multi-GPU Server — LocalAI Setup
# Pattern: RTX 3060 12GB x3 → Qwen3-27B Q4_K_M @ 18 t/s
# Usage: ./run_llama_server.sh [model_path] [port]

LLAMA_DIR="${LLAMA_DIR:-/home/$USER/llama.cpp}"
MODEL="${1:-/home/$USER/models/Qwen3-27B-Q4_K_M.gguf}"
PORT="${2:-8080}"
CTX="${CTX:-32768}"
HOST="${HOST:-0.0.0.0}"

# Auto-detect GPU count
GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)
NGL="${NGL:-99}"

echo "=== llama-fleet server ==="
echo "Model:    $MODEL"
echo "GPUs:     $GPU_COUNT"
echo "Context:  $CTX"
echo "Port:     $PORT"
echo ""

cd "$LLAMA_DIR" || { echo "ERROR: llama.cpp not found at $LLAMA_DIR"; exit 1; }

./llama-server \
  -m "$MODEL" \
  -c "$CTX" \
  -ngl "$NGL" \
  -sm row \
  -fa on \
  --host "$HOST" \
  --port "$PORT"
