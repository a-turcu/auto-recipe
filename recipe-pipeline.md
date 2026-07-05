# Recipe Pipeline — Agent Workflow

> This workflow is automated via `auto-vllm recipe <model> [gpu]`.

When asked to create a recipe for a model, follow these steps in order.

## Phase 1 — Baseline (stock vLLM recipe)

1. Fetch the model's recipe from `recipes.vllm.ai/<provider>/<model>`. Extract
   the `vllm serve` command and all flags.
2. Validate the recipe fits GPU memory. If it OOMs, reduce `--max-model-len`
   or adjust `--gpu-memory-utilization`.
3. Start server with stock flags.
4. Run `vllm bench` → throughput/latency at all feasible context lengths.
5. Run `lm-eval` → quality at default/max context length.
6. Shut down server. Save as candidate 0 (baseline).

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
