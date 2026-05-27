# llama-fleet
Orchestration scripts for LLM inference across a heterogeneous GPU fleet (NVIDIA, AMD, Intel).

Supports both `llama.cpp` (`llama-server`) and **Ollama** backends.

## Features
- **Auto GPU Detection**: Detects NVIDIA (via `nvidia-smi`) and AMD (via `rocm-smi`) automatically.
- **Smart Context Sizing**: Automatically adjusts context window size based on detected VRAM capacity.
- **Parallel Execution**: Supports concurrent requests via the `--parallel` flag (configurable via `PARALLEL` env var).
- **Safety Checks**: Verifies binary existence before execution to prevent cryptic shell errors.

## Usage
Run the server with default model and port:
```bash
./run_llama_server.sh
```

Specify a custom model and port:
```bash
./run_llama_server.sh /path/to/model.gguf 9090
```

## Environment Variables
- `LLAMA_DIR`: Path to your `llama.cpp` build directory (default: `~/llama.cpp`).
- `PARALLEL`: Number of concurrent slots (default: `4`).
- `CTX`: Force a specific context size (default: auto-detected).
- `EXTRA_FLAGS`: Pass additional flags directly to `llama-server`.

## Fleet

Current nodes running llama.cpp or Ollama:

| Machine | IP | GPU | Backend | Notes |
|---|---|---|---|---|
| silvia | 192.168.1.24 | Intel Arc B580 11GB | Ollama | Primary workstation |
| Yuki | 192.168.1.6 | RTX 3060 x2 | Ollama | Ports 11434, 11435 |
| kokkoro | 192.168.1.5 | RTX 3060 x2 | Ollama | Ports 11434, 11435 |
| pecorine | 192.168.1.8 | Tesla P100 x4 | Ollama (Docker) | 4x16GB HBM2 |
| kumo | 192.168.1.10 | CPU only | Ollama | CT100 on PVE, lightweight models |

## Ollama Compatibility

While the core script targets `llama-server` (llama.cpp), nodes in this fleet also run **Ollama** for:
- Simpler model management (`ollama pull`, `ollama run`)
- OpenAI-compatible REST API on port 11434
- Multi-model hot-swap without restart

To use Ollama instead of llama-server, point clients at `http://<node-ip>:11434/v1`.
