# llama-fleet

Multi-GPU llama.cpp server launcher with auto-detection for NVIDIA and AMD ROCm.

## Quick Start

```bash
./run_llama_server.sh ~/models/Qwen3-8B-Q4_K_M.gguf 8080
```

## Auto-Detection

- **GPUs**: Counts NVIDIA/AMD GPUs via `nvidia-smi` or `rocm-smi`
- **Context**: Picks optimal context size based on VRAM and model file size
- **Binary**: Searches `$LLAMA_DIR`, `build/bin/`, and `$PATH` for `llama-server`

## Env Overrides

| Env | Default | Description |
|-----|---------|-------------|
| `LLAMA_DIR` | `~/llama.cpp` | llama.cpp build directory |
| `CTX` | auto | Context window size |
| `NGL` | `99` | GPU layers (99 = all) |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8080` | Server port |
| `PARALLEL` | `4` | Concurrent requests |

## Examples

```bash
# Single GPU, 16K context
./run_llama_server.sh model.gguf

# Override context to 64K
CTX=65536 ./run_llama_server.sh model.gguf

# Multi-GPU, 8 parallel slots
PARALLEL=8 ./run_llama_server.sh model.gguf

# AMD ROCm
./run_llama_server.sh ~/models/phi4-14b-Q4_K_M.gguf
```

## Fleet Integration

Used together with [llm-fleet-benchmark](https://github.com/nzangel01/llm-fleet-benchmark) for distributed inference across homelab GPU nodes.
