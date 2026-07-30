from typing import Optional
from .types import VLLMRecipe

_GPU_WITH_FP8 = ("H100", "H200", "B200", "B300", "GB200", "GB300")
_MOE_GPU = ("H100", "H200", "B200", "B300")
_BLACKWELL = ("B200", "B300", "GB200", "GB300")
_BPE_MODELS = ("llama", "qwen", "deepseek", "mistral", "mixtral")


def moe_backend(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    if recipe.architecture != "moe":
        return None
    if gpu not in _MOE_GPU:
        return None
    if gpu in _BLACKWELL:
        return None  # deep_gemm handles Blackwell MoE
    return ("moe-backend", "grouped",
            "MoE grouped dispatch reduces expert communication overhead on Hopper/Blackwell")


def kv_cache_fp8(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    if gpu not in _GPU_WITH_FP8:
        return None
    if recipe.flags.get("kv-cache-dtype") == "fp8":
        return None
    for v in (recipe.variants or []):
        if v.extra_args and "fp8" in str(v.extra_args).lower():
            return None  # fp8 variant already handles this
    return ("kv-cache-dtype", "fp8",
            "FP8 KV cache halves cache memory, enabling larger batch sizes")


def max_num_seqs_boost(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    try:
        current = int(recipe.flags.get("max-num-seqs", 256))
    except (ValueError, TypeError):
        return None
    if current >= 1024:
        return None
    boosted = min(current * 2, 2048)
    return ("max-num-seqs", str(boosted),
            f"Increase max concurrent sequences ({current} → {boosted}) for higher throughput")


def gpu_memory_utilization(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    try:
        current = float(recipe.flags.get("gpu-memory-utilization", 0.90))
    except (ValueError, TypeError):
        return None
    if current >= 0.95:
        return None
    return ("gpu-memory-utilization", "0.95",
            "+5% GPU memory allocation for larger KV cache and batch sizes")


def enable_prefix_caching(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    if recipe.context_length > 32768:
        return None
    if "--no-enable-prefix-caching" in (recipe.base_args or []):
        return None
    return ("enable-prefix-caching", True,
            "Enable prefix caching for shared prompt prefixes (recommended for chatbots)")


def optimization_level_3(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    current = recipe.flags.get("optimization-level", "2")
    if current == "3":
        return None
    return ("optimization-level", "3",
            "Use aggressive optimization level (-O3) for best performance")


def flashinfer_autotune(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    if gpu not in _GPU_WITH_FP8:
        return None
    if recipe.flags.get("enable-flashinfer-autotune"):
        return None
    return ("enable-flashinfer-autotune", True,
            "Run FlashInfer autotuning during kernel warmup on Hopper+ GPUs")


def chunked_prefill_tune(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    try:
        current = int(recipe.flags.get("max-num-batched-tokens", 0))
    except (ValueError, TypeError):
        current = 0
    if current >= 8192:
        return None
    return ("max-num-batched-tokens", "8192",
            "Raise batched tokens to 8192 for better throughput on large GPUs (V1 enables chunked prefill by default)")


def moe_backend_deep_gemm(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    if recipe.architecture != "moe":
        return None
    if gpu not in _BLACKWELL:
        return None
    return ("moe-backend", "deep_gemm",
            "Use DeepGEMM kernels for FP8 MoE on Blackwell GPUs")


def fastokens_enable(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    model_id_lower = f"{recipe.provider}/{recipe.model}".lower()
    if not any(bpe in model_id_lower for bpe in _BPE_MODELS):
        return None
    return ("VLLM_USE_FASTOKENS", "1",
            "Enable fastokens shim for faster BPE tokenizer (Llama, Qwen, DeepSeek, Mistral)")


def float32_matmul_high(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    if gpu not in _GPU_WITH_FP8:
        return None
    return ("VLLM_FLOAT32_MATMUL_PRECISION", "high",
            "Use TF32 tensor cores on Hopper/Blackwell for float32 matmul")


def watermark_kv(recipe: VLLMRecipe, gpu: str, **kwargs) -> Optional[tuple]:
    try:
        current = float(recipe.flags.get("watermark", 0.0))
    except (ValueError, TypeError):
        current = 0.0
    if current > 0:
        return None
    return ("watermark", "0.02",
            "Reserve 2% KV cache headroom to reduce preemption risk")


ALL_HEURISTICS = [
    moe_backend,
    kv_cache_fp8,
    max_num_seqs_boost,
    gpu_memory_utilization,
    enable_prefix_caching,
    optimization_level_3,
    flashinfer_autotune,
    chunked_prefill_tune,
    moe_backend_deep_gemm,
    fastokens_enable,
    float32_matmul_high,
    watermark_kv,
]
