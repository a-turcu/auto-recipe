# Recipe Pipeline — Agent Workflow

> This workflow is automated via `auto-vllm recipe <model> [gpu]`.

When asked to create a recipe for a model, follow these steps in order.

## Pre-Flight — Memory Check

1. Fetch model `config.json` from HuggingFace to determine architecture (dense
   vs MoE, layers, hidden size, KV heads). Use an override table for known
   models where config-based parameter counting is imprecise (e.g., DeepSeek-R1
   is 671B MoE).
2. Estimate VRAM: `weights (params × bytes_per_param) + KV_cache (2 × layers ×
   kv_heads × head_dim × 2 × ctx × batch) + 2.5 GB overhead`, divided by
   `gpu-memory-utilization`.
3. Compare against GPU VRAM from lookup table (H100=80 GB, H200=141 GB, etc.).
4. Compute minimum GPUs needed for tensor parallelism.
5. If it doesn't fit: print required vs available VRAM, suggest more GPUs or
   lower precision, and abort.
6. If unknown model/GPU: log a warning and proceed (non-blocking).

## Phase 1 — Baseline (stock vLLM recipe)

1. Fetch the model's recipe from `recipes.vllm.ai/<provider>/<model>`. Extract
   the `vllm serve` command and all flags.
2. Start server with stock flags.
3. Run `vllm bench` → throughput/latency at all feasible context lengths.
4. Run `lm-eval` → quality at default/max context length.
5. Shut down server. Save as candidate 0 (baseline).

## Phase 2 — Variant Generation

1. Consult `vllm_flags_envs.md` and research docs for high-impact knobs
   relevant to this model architecture (MoE vs dense, attention backend,
   scheduling, etc.).
2. Generate 2–3 variants. Rules:
   - **One flag per variant** unless two flags have a documented dependency.
   - **Every variant must have explicit reasoning** citing a heuristic from
     research.
   - **Validate memory** before scheduling — reject variants that OOM.
   - **No weight quantization** variants (no model download).

## Phase 3 — Benchmark

1. For each variant (and baseline again, if needed for comparison):
   - Start server → `vllm bench` at all feasible context lengths → `lm-eval`
     → shut down.
2. Compute delta vs baseline for all metrics.

## Phase 4 — Refinement (conditional)

1. If best Phase 3 variant beats baseline on throughput:
   - Seed from the best variant. Generate 1–2 more (one flag at a time).
   - Benchmark against Phase 3 best.
   - Stop when improvement <5%.

## Output

Write ranked configs report:
```
recipes/<model-slug>/<gpu>/report-<timestamp>.md
```

Include: config, throughput per context length, lm-eval score, delta vs
baseline. Highlight the recommended config and why.

## Rules

- Baseline first: always measure the stock recipe before trying to beat it.
- One flag at a time: clear attribution of what changed the result.
- Informed only: no blind sweeps. Every variant has a hypothesis.
- Speed first, quality second: rank by throughput, flag quality regressions
  (>5% drop).
- Context length sweep: report at all feasible lengths; optimal config may
  differ per context.
