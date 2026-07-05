# Recipe Pipeline — Design

## Overview

When the LLM agent receives a "create recipe" request for a model, it follows a
4-phase pipeline: scrape the stock recipe as baseline, generate informed
single-flag variants, benchmark them against the baseline (speed first, quality
second), and optionally refine the best performer. No blind sweeps — every
variant has documented reasoning.

## Input

```
--model <hf-repo/model-name>
[--gpu <gpu-type>]                        # auto-detected if omitted 
[--optimize throughput|latency]            # default: throughput
```

## Phase 1 — Scrape Baseline

1. Fetch existing recipe from `recipes.vllm.ai/<provider>/<model>` via its
   `/models.json` endpoint or individual recipe page. Extract the full
   `vllm serve` command and all flags.
2. Validate the recipe fits GPU memory using model cardinality (params, dtype)
   + context length + overhead estimation. If it clearly OOMs, flag before
   running and reduce context length or adjust `--max-model-len`.
3. Start the server with the stock recipe flags.
4. Run `vllm bench` on the endpoint → record throughput (req/s, TTFT, TPOT).
5. Run `lm-eval` (relevant tasks) → record quality metric.
6. Shut down server.
7. Save as **candidate 0 (baseline)**.

## Phase 2 — Variant Generation

The agent consults `vllm_flags_envs.md` and other research docs to identify
which single flag to vary, with explicit reasoning per variant. Rules:

- **One flag per variant** unless two flags have a documented dependency
  (e.g., `--kv-cache-dtype fp8` + raising `--max-num-seqs`).
- **No blind sweeps** — each variant must cite a specific heuristic from
  research explaining why it might improve the baseline.
- **Memory validation** before scheduling — estimate VRAM for each variant
  and reject any that would OOM.
- **Generate 2–3 variants** for Phase 2.
- **No weight quantization** variants yet (no model download — Phase 5+).

Example variant reasoning:
> "This is a MoE model. Setting `--moe-backend grouped` with
> `--moe-prefer-presharded-bias false` could reduce MoE dispatch overhead.
> VRAM impact: none. One-flag change: `--moe-backend grouped`."

## Phase 3 — Benchmark

For each Phase 2 variant (and the baseline from Phase 1):

1. Start server with variant flags.
2. Run `vllm bench` at **all feasible context lengths** (e.g., 2K, 8K, 32K,
   64K, 128K — whatever fits in VRAM for this model+GPU combo). Record
   throughput/latency at each context length.
3. Run `lm-eval` (identical tasks as baseline) at the default/max context
   length.
4. Shut down server.
5. Compute delta vs baseline for every metric.

Output so far: a table of candidates × context lengths × metrics.

## Phase 4 — Refinement (Conditional)

If the best Phase 3 variant beats baseline on throughput:

1. Seed from the best Phase 3 variant.
2. Generate 1–2 additional variants by varying a *different* high-impact knob
   (one flag at a time, same rules as Phase 2).
3. Benchmark against the Phase 3 best.
4. Repeat if improvement >5%. Stop at diminishing returns.

## Phase 5+ (Future)

- Weight quantization variants (requires user approval, model download).
- Longer tournament elimination across more candidates.
- Caching of baseline results per model+GPU to skip re-benchmark.

## Output Format

Ranked configs printed to stdout + saved to
`recipes/<model-slug>/<gpu>/report-<timestamp>.md`:

```
# Recipe Report: deepseek-ai/DeepSeek-R1 on NVIDIA H100

| Rank | Config | vllm bench (2K ctx) | vllm bench (32K ctx) | vllm bench (128K ctx) | lm-eval | Δ throughput (2K) | Δ quality |
|------|--------|---------------------|----------------------|-----------------------|---------|-------------------|-----------|
| 0    | stock  | 850 req/s           | 220 req/s            | 45 req/s              | 0.723   | —                 | —         |
| 1    | var-1  | 1020 req/s (+20%)   | 290 req/s (+32%)     | 62 req/s (+38%)       | 0.720   | +20%              | -0.4%     |
| 2    | var-2  | 910 req/s (+7%)     | 240 req/s (+9%)      | 50 req/s (+11%)       | 0.725   | +7%               | +0.3%     |

## Recommended
var-1: 20% throughput gain across all context lengths with negligible quality
loss. Use `--kv-cache-dtype fp8 --max-num-seqs 512` (scraped from 3 variants).

## Methodology
- Baseline: recipes.vllm.ai/... version X
- GPU: 1x NVIDIA H100 (80 GB)
- vllm version: 0.8.3
- vllm bench: default params
- lm-eval: [list of tasks]
```

## Key Principles

- **Baseline first** — always measure the stock recipe before trying to beat it.
- **One flag at a time** — clear attribution of what changed the result.
- **Informed only** — no blind sweeps; each variant has a hypothesis.
- **Speed first, quality second** — rank by throughput, flag quality regressions.
- **Context length sweep** — report at all feasible lengths; optimal config may
  differ per context.
