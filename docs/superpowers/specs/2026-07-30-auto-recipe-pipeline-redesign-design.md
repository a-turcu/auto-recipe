# Auto-Recipe Pipeline Redesign

**Date:** 2026-07-30  
**Status:** Approved  
**Approach:** A — Minimal Delta (Extend Current Pipeline)

---

## 1. Problem Statement

The current auto-recipe pipeline discovers a vendor recipe, generates multiple heuristic variants, benchmarks all of them, runs an optional refinement phase, and produces a ranked report. The new pipeline should:

1. Accept a model + GPU from the user
2. Check if the model fits on a **single GPU** (existing `memory.py::check_fit`)
3. Fetch the vendor recipe from `vendor/vllm-recipes/`
4. Generate **one** heuristic config by applying decision rules from `research/unified-vllm-guide.md`
5. Benchmark **both** configs (vendor baseline + heuristic) sequentially via Docker
6. Return a **markdown report** comparing the two, plus suggestions for next runs

Quality evaluation (lm-eval) is explicitly **out of scope** — speed metrics only (throughput, TTFT, TPOT).

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ORCHESTRATOR (orchestrator.py)              │
└─────────────────────────────────────────────────────────────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  SCRAPER        │ │  HEURISTICS     │ │  VARIANT GEN    │
│  (scraper.py)   │ │  (heuristics.py)│ │  (variant_gen)  │
│                 │ │                 │ │                 │
│ scrape_recipe() │ │ ALL_HEURISTICS  │ │ generate_       │
│                 │ │  (extended)     │ │ variants()      │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                   │                   │
         │  VLLMRecipe       │  List[Rule]       │  [Candidate,    ]
         │  (baseline)       │  (from guide.md)  │   Candidate]   
         └─────────┬─────────┴─────────┬─────────┘
                   ▼                   ▼
         ┌─────────────────────────────────────┐
         │         BENCHMARK (benchmark.py)    │
         │                                     │
         │ run_benchmarks() × 2 (sequential)   │
         │   → Candidate.benchmarks populated  │
         └─────────────────┬───────────────────┘
                           ▼
         ┌─────────────────────────────────────┐
         │         REPORTER (reporter.py)      │
         │                                     │
         │ generate_report() → markdown file   │
         │   - 2-row comparison table          │
         │   - winner + deltas                 │
         │   - "Next runs" from unused rules   │
         └─────────────────────────────────────┘
```

---

## 3. Component Specifications

### 3.1 `memory.py::check_fit()` — Unchanged
- Input: `model_id`, `gpu_name`, `ctx_len`, `dtype`, `gpu_mem_util`
- Output: `FitResult(fits: bool, message: str, ...)`
- **Constraint**: Single GPU only (`min_gpus = 1`)

### 3.2 `scraper.py::scrape_recipe()` — Unchanged
- Reads `vendor/vllm-recipes/models/<provider>/<model>.yaml`
- Falls back to `https://recipes.vllm.ai/<provider>/<model>.json`
- Returns `VLLMRecipe` with `flags` dict (baseline config)

### 3.3 `heuristics.py` — **Major Extension**

#### Current State (5 rules)
```python
ALL_HEURISTICS = [
    moe_backend,           # MoE → grouped backend on Hopper/Blackwell
    kv_cache_fp8,          # FP8 KV cache on FP8-capable GPUs
    max_num_seqs_boost,    # 2× max-num-seqs (capped at 2048)
    gpu_memory_utilization, # 0.90 → 0.95
    enable_prefix_caching, # Enable if ctx ≤ 32k
]
```

#### New Rules to Add (from `unified-vllm-guide.md`)

| Rule Name | Flag/Env | Condition (from guide) | Reasoning |
|-----------|----------|------------------------|-----------|
| `optimization_level_3` | `optimization-level` | Always try `-O3` (default is `-O2`) | Guide: `-O3` = aggressive, currently = `-O2` but future may differ |
| `enforce_eager_dev` | `enforce-eager` | Dev/debug workload (user hint) | Guide: fastest startup, lower steady-state |
| `flashinfer_autotune` | `enable-flashinfer-autotune` | GPU has FlashInfer support (Hopper+) | Guide: autotune kernels at warmup |
| `chunked_prefill_enable` | `enable-chunked-prefill` | Default on in V1; tune `max-num-batched-tokens` | Guide: improves ITL, tune for throughput |
| `max_num_batched_tokens_tune` | `max-num-batched-tokens` | > 8192 for throughput on large GPUs | Guide: small model + large GPU → raise |
| `tp_size_if_multi_gpu` | `tensor-parallel-size` | **N/A for single GPU** — skip | Guide: only if user specifies multi-GPU |
| `moe_backend_deep_gemm` | `moe-backend` | MoE + Blackwell (B200/B300/GB200) | Guide: DeepGEMM for FP8 MoE on Blackwell |
| `kv_cache_dtype_fp8_e4m3` | `kv-cache-dtype` | FP8 GPU + not already fp8 | Guide: `fp8_e4m3` preferred on Hopper |
| `numa_bind_enable` | `numa-bind` | Multi-socket server (detect via `lscpu`) | Guide: pin workers to NUMA node |
| `fastokens_enable` | `VLLM_USE_FASTOKENS=1` | BPE tokenizer (Llama, Qwen, DeepSeek) | Guide: faster encode/decode |
| `float32_matmul_high` | `VLLM_FLOAT32_MATMUL_PRECISION=high` | Hopper/Blackwell | Guide: TF32 tensor cores |
| `disable_custom_all_reduce` | `disable-custom-all-reduce` | Debug/compare only | Guide: fallback to NCCL |
| `async_scheduling_enable` | `async-scheduling` | Default on in V1 | Guide: better GPU utilization |
| `watermark_set` | `watermark` | 0.01–0.05 if preemption observed | Guide: headroom for KV cache |

#### Rule Function Signature
```python
def rule_name(recipe: VLLMRecipe, gpu: str, model_card: dict, workload: str = "throughput") -> Optional[tuple[str, str | bool, str]]:
    # Returns (flag_name, value, reasoning) or None if not applicable
```

#### Heuristic Application Logic (in `variant_generator.py`)
```python
def generate_variants(recipe: VLLMRecipe, gpu: str, model_card: dict) -> list[Candidate]:
    # 1. Build baseline from vendor recipe
    baseline_flags = _variant_to_flags(recipe, default_variant, gpu)
    baseline = Candidate(name="baseline", flags=baseline_flags, ...)
    
    # 2. Apply ALL applicable heuristics to baseline → single heuristic config
    heuristic_flags = dict(baseline_flags)
    applied_rules = []
    for heuristic in ALL_HEURISTICS:
        result = heuristic(recipe, gpu, model_card=model_card, workload="throughput")
        if result:
            flag, value, reasoning = result
            heuristic_flags[flag] = value
            applied_rules.append(reasoning)
    
    heuristic = Candidate(
        name="heuristic",
        flags=heuristic_flags,
        seed_config_name="baseline",
        reasoning="; ".join(applied_rules) or "No heuristic rules applied",
        guide_rules_applied=applied_rules,  # NEW field
    )
    
    return [baseline, heuristic]
```

### 3.4 `variant_generator.py` — **Simplified**
- Remove: precision variant iteration, `refine_from_best()` call
- Return exactly 2 candidates: `baseline`, `heuristic`
- Add `guide_rules_applied: list[str]` to `Candidate` (via `types.py`)

### 3.5 `orchestrator.py::run_recipe_pipeline()` — **Simplified**
```python
def run_recipe_pipeline(...):
    # 1. Fit check (unchanged)
    # 2. Scrape recipe (unchanged)
    # 3. Generate exactly 2 variants
    candidates = generate_variants(recipe, gpu, model_card)
    
    # 4. Benchmark each sequentially (unchanged loop, but only 2 iterations)
    for c in candidates:
        proc = start_server(c, port=port)
        if not proc: continue
        try:
            c.benchmarks = run_benchmarks(c, context_lengths, port=port)
            # NO evals (speed only)
        finally:
            stop_server(proc)
    
    # 5. Rank by optimize metric (throughput or latency)
    # 6. Generate report
```

### 3.6 `reporter.py::generate_report()` — **Adjusted Output**

```markdown
# auto-recipe Report: {provider}/{model} on {gpu}

## Comparison

| Config | Throughput (tok/s) | TTFT (ms) | TPOT (ms) | Guide Rules Applied |
|--------|-------------------|-----------|-----------|---------------------|
| baseline (vendor) | {tp} | {ttft} | {tpot} | — |
| heuristic | {tp} | {ttft} | {tpot} | {rules_joined} |

**Winner: `{winner_name}` ({delta}% throughput, {delta}% TTFT)**

## Next Runs to Try
{Unused high-impact rules from guide.md, e.g.:
1. `--tensor-parallel-size 2` (if multi-GPU available)
2. `--quantization fp8` (if model supports FP8)
3. `--max-model-len 32768 --kv-cache-dtype fp8` (longer context)
4. `--enable-chunked-prefill --max-num-batched-tokens 16384` (ITL/TTFT tune)
}
```

---

## 4. Data Model Changes

### `types.py` — Add to `Candidate`
```python
@dataclass
class Candidate:
    name: str
    flags: dict[str, str | bool]
    seed_config_name: str
    reasoning: str
    benchmarks: list[BenchmarkMetrics] = field(default_factory=list)
    evals: list[EvalResult] = field(default_factory=list)
    guide_rules_applied: list[str] = field(default_factory=list)  # NEW
```

---

## 5. Files to Modify

| File | Change Type | Est. Lines |
|------|-------------|------------|
| `src/auto_recipe/heuristics.py` | Major — add ~15 new rule functions, extend `ALL_HEURISTICS` | +150 |
| `src/auto_recipe/variant_generator.py` | Moderate — simplify to 2 candidates, track applied rules | ~50 |
| `src/auto_recipe/orchestrator.py` | Minor — remove refinement loop, no evals | -30 |
| `src/auto_recipe/reporter.py` | Minor — 2-row table + next-runs section | ~30 |
| `src/auto_recipe/types.py` | Minor — add `guide_rules_applied` field | +5 |

**Total: ~200 lines changed, ~150 net new**

---

## 6. Out of Scope

- ❌ Multi-GPU fit check (TP/PP/EP/DP)
- ❌ Quality evaluation (`lm-eval`)
- ❌ Iterative refinement phase (Phase 3)
- ❌ `vllm bench sweep` integration
- ❌ Cross-engine comparison (SGLang, TensorRT-LLM)
- ❌ JSON output format (markdown only)

---

## 7. Acceptance Criteria

1. **Input**: `auto-recipe recipe <provider/model> <gpu>` runs end-to-end
2. **Fit check**: Fails fast with clear message if model > GPU VRAM
3. **Baseline**: Vendor recipe fetched from `vendor/vllm-recipes/`
4. **Heuristic**: Exactly 1 config generated with all applicable guide rules applied
5. **Benchmark**: Both configs run sequentially in Docker, ~5-15 min each
6. **Report**: Markdown file written to `recipes/<model_slug>_<gpu>/report-<ts>.md`
7. **Report content**: Comparison table, winner declaration, next-run suggestions
8. **No regressions**: Existing `scrape_recipe`, `check_fit`, `benchmark_config` MCP tools still work

---

## 8. Rollout Plan

1. Implement heuristics extensions (highest leverage)
2. Simplify variant generator + orchestrator
3. Adjust reporter
4. Test end-to-end with `meta/Llama-3.1-8B` + `H100`
5. Verify report quality and next-run suggestions