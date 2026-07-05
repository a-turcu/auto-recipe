# Model Runner V2 (MRV2)

> **Sources:**
> - Design doc: https://docs.vllm.ai/en/latest/design/model_runner_v2/
> - Migration tracking: https://github.com/vllm-project/vllm/issues/41286
> - DCP support: https://github.com/vllm-project/vllm/pull/34179
> - Plugin integration: https://github.com/vllm-project/dllm-plugin/blob/main/docs/OPERATOR_LLaDA2.md

## Enabling

`VLLM_USE_V2_MODEL_RUNNER=1` — environment variable, not a CLI flag. Available since vLLM 0.20.0.

## What It Is

Model Runner V2 is a ground-up redesign of vLLM's GPU model runner. The V1 runner accumulated significant technical debt as features were bolted on. MRV2 reimplements the runner from first principles.

Key architectural differences from V1:
- **Persistent state allocation:** Pre-allocates fixed-size tensors with `max_num_reqs` rows (1024 default). Each request gets a permanent row for its active lifetime.
- **Preemption = completion:** On preemption, request is completed. On resume, re-added as fresh state. Simplifies state management.
- **Async-native:** Assumes the core model execution loop is a CUDA stream with no CPU sync points. CPU entrypoints queue work onto the stream. V1 required retrofitted hacks for async support.
- **Eliminates CPU-GPU copy race:** Separates persistent CPU state from copied tensor. Avoids full CPU-to-GPU copies each step for large tensors (e.g., block tables).
- **Modular file structure:** Splits V1's large entangled `gpu_model_runner.py` into dedicated files (`mrope_utils.py`, `penalties.py`, etc.).
- **CUDAGraphManager:** Dedicated manager class for CUDA graph capture and launch.

## Migration Status (as of June 2026)

Under active migration. Not yet the default. Covered models (in order of migration):
1. Qwen3-0.6B, OPT-125m (dense, initial CI)
2. DeepSeek-V2-lite (MoE)
3. Llama, Mistral dense models
4. Quantized models by default
5. Popular models (DeepSeek-V4-Pro, etc.)

## Performance

The DCP support PR (Feb 2026) noted: *"Performance slightly slower than V1"* — but this was about DCP on top of MRV2, not a general MRV2 claim. The PR author added: *"we haven't really optimized the performance, both for V2 and DCP, we can optimize performance later in following up PRs."* Later migration PRs (March-June 2026) do not make general performance claims about MRV2.

## Relevance to auto-vllm

If MRV2 becomes the default in a future vLLM release, many tuning heuristics may need revalidation. The architectural changes (persistent state, async-native loop, new CUDA graph management) could shift which knobs matter most. Worth tracking as vLLM matures MRV2 through 2026.
