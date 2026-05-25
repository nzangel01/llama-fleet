# llama-fleet
Orchestration scripts for `llama.cpp` inference across a heterogeneous fleet (NVIDIA, AMD, Intel).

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
