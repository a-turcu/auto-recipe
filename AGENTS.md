# AGENTS.md — auto-recipe

## Project state

Source code exists at `src/auto_recipe/`. Tests in `tests/`.

This is an active development repo — source code and tests exist alongside research docs.

## Key documents

| File | Content |
|------|---------|
| `MISSION.md` | North star: given model + task, iteratively discover best vLLM recipe via benchmarking, return ranked configs with performance profiles |
| `research/research.md` | Landscape survey, gap analysis, proposed 2-phase approach (discovery + benchmarking) |
| `vllm-serve-flags.md` | Terse CLI flag reference for `vllm serve` (~300 flags) |
| `vllm_flags_envs.md` | Annotated deep reference (~1000 lines) with per-flag heuristics, rules, and "highest-impact knobs" summary |
| `research/llm-inference-performance.md` | Performance parameters (TTFT, TPOT, throughput) and what influences them (hardware, quantization, parallelism, scheduling, attention backend) |
| `research/dgx-spark-blog-learnings.md` | Hardware-specific lessons from DGX Spark — unified memory vs dedicated VRAM matters; GB10-specific constraints |
| `research/nvidia-megatron-bridge-recipe-skill.md` | Analysis of NVIDIA's recipe recommender skill and comparison with our approach |
| `todo.md` | 3 open questions — narrowing search space, vllm bench sweep, flag inference from model/GPU |
| `src/auto_recipe/types.py` | Data types: VLLMRecipe, Candidate, BenchmarkMetrics, etc. |
| `src/auto_recipe/heuristics.py` | Heuristic flag suggestions (MoE, KV cache, batch size, mem util) |
| `src/auto_recipe/variant_generator.py` | Config variant generation from baseline + heuristics |
| `src/auto_recipe/scraper.py` | Recipe reader — loads from local YAML (`vendor/vllm-recipes/models/`) with JSON API fallback |
| `src/auto_recipe/server.py` | vLLM server lifecycle management |
| `src/auto_recipe/benchmark.py` | Benchmark runner (`vllm bench`) |
| `src/auto_recipe/eval.py` | Quality evaluation (`lm-eval`) |
| `src/auto_recipe/reporter.py` | Ranked config report generation |
| `src/auto_recipe/orchestrator.py` | Orchestrator — runs the full pipeline |
| `src/auto_recipe/__main__.py` | CLI entrypoint |
| `src/auto_recipe/mcp_server.py` | MCP server — exposes recipe tools to AI agents (4 tools: scrape_recipe, generate_variants, benchmark_config, report_results) |
| `vendor/vllm-recipes/` | Git submodule — `vllm-project/recipes` repo. Source of structured YAML recipe files at `vendor/vllm-recipes/models/<hf_org>/<hf_repo>.yaml` |
| `Dockerfile` | Builds `auto-recipe` image on `vllm/vllm-openai:v0.25.1` + `lm_eval` + `openai` |

## Recipe source

Recipes come from the local checkout at `vendor/vllm-recipes/` (a git submodule of `https://github.com/vllm-project/recipes`). The scraper reads structured YAML files at `vendor/vllm-recipes/models/<hf_org>/<hf_repo>.yaml`, which carry rich metadata: architecture (dense/MoE), parameter count, context length, precision variants with VRAM requirements, compatible parallelism strategies, hardware-specific overrides, features (spec decoding, tool calling), and dependencies.

To update to the latest recipe catalog:
```
cd vendor/vllm-recipes && git pull origin main
```

## CLI

- `auto-recipe recipe <provider/model> [gpu]` — discover and benchmark configs for a model on optional GPU type

## Build system

- The `auto-recipe` Docker image auto-builds on first use via `start_server()` in `server.py`. No manual build needed.
- Pip-installable via `pip install -e .` (only the MCP server, not vLLM)

## Important context from research

- **Existing recipes (vllm.ai) cover ~15-20% of tunable knobs** — the rest are missed.
- **Hardware heterogeneity is central** — recommendations valid for dedicated VRAM GPUs can be wrong for unified-memory (e.g., DGX Spark).
- **Highest-impact knobs** (from research): `max-num-seqs`, `max-num-batched-tokens`, `gpu-memory-utilization`, `kv-cache-dtype fp8`, `moe-backend`, `enable-flashinfer-autotune`, `optimization-level`, `numa-bind`, relevant env vars (`VLLM_USE_FASTOKENS`, `VLLM_FLOAT32_MATMUL_PRECISION`, etc.).
- **Two approaches contemplated:** static analysis + rule-based config generation (Phase 1), iterative benchmarking + ranking (Phase 2).

## Research workflow rules

When asked to research a blog, website, or external source and save findings, **report only what the source says**. Do not add interpretations, comparisons to our research, recommendations, or editorial framing. Analysis and conclusions go in a separate section or file, labeled as such.

## vLLM runtime

vLLM runs in Docker using the `auto-recipe` image (built from `Dockerfile`, layered on `vllm/vllm-openai:v0.25.1`). Do not install vLLM as a pip package — the `build_serve_command` in `server.py` generates the `docker run` command. The image auto-builds on first use.

## Config discovery

When looking at other projects on this machine for reference (e.g., config patterns), look for their config files — not their implementation code. Do not adopt another project's implementation approach.

## When this file should be updated

After any meaningful code is added (entrypoint, package manifest, tests, CI).
