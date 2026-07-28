import json
import os
import re
from pathlib import Path

import requests
from dataclasses import dataclass
from typing import Optional


GPU_SPECS: dict[str, int] = {
    "H100": 80,
    "H200": 141,
    "B200": 180,
    "B300": 288,
    "A100": 80,
    "A100_40": 40,
    "A6000": 48,
    "L40S": 48,
    "RTX_4090": 24,
    "RTX_5090": 32,
    "RTX_3090": 24,
    "RTX_4090D": 24,
    "MI300X": 192,
    "MI325X": 288,
    "MI355X": 288,
}

DTYPE_BYTES = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "fp8": 1,
    "int8": 1,
    "int4": 0.5,
}


def get_gpu_vram(gpu_name: str) -> Optional[int]:
    if gpu_name in GPU_SPECS:
        return GPU_SPECS[gpu_name]
    for pattern, vram in GPU_SPECS.items():
        if pattern in gpu_name.upper().replace(" ", "_"):
            return vram
    return None


@dataclass
class ModelCard:
    total_params_b: float
    active_params_b: float
    is_moe: bool
    num_layers: int
    hidden_size: int
    intermediate_size: int
    kv_heads: int
    head_dim: int
    vocab_size: int
    max_seq_len: int


def _parse_params_from_name(model_id: str) -> Optional[float]:
    match = re.search(r'(\d+\.?\d*)B', model_id.split("/")[-1])
    if match:
        return float(match.group(1))
    return None


MODEL_OVERRIDES: dict[str, tuple[float, bool]] = {
    "deepseek-ai/DeepSeek-R1": (671, True),
    "deepseek-ai/DeepSeek-V3": (671, True),
    "deepseek-ai/DeepSeek-V2": (236, True),
    "mistralai/Mixtral-8x7B": (46.7, True),
    "mistralai/Mixtral-8x22B": (141, True),
    "Qwen/Qwen3-235B-A14B": (235, True),
    "Qwen/Qwen2-57B-A14B": (57, True),
    "Qwen/Qwen3-30B-A3B": (30, True),
    "Qwen/Qwen3-35B-A3B": (35, True),
    "Qwen/Qwen3-Scout-235B-A22B": (235, True),
}


def _is_moe_config(config: dict) -> bool:
    return bool(
        config.get("num_local_experts", 0) > 1
        or config.get("n_routed_experts", 0) > 0
        or config.get("moe", {}).get("num_experts", 0) > 1
    )


def _estimate_from_config(config: dict) -> ModelCard:
    hs = config.get("hidden_size", config.get("d_model", 4096))
    n_layers = config.get("num_hidden_layers", config.get("num_layers", 32))
    inter_size = config.get("intermediate_size", hs * 4)
    kv_heads = config.get("num_key_value_heads", config.get("num_attention_heads", 32))
    n_heads = config.get("num_attention_heads", 32)
    head_dim = config.get("head_dim", hs // n_heads)
    vocab = config.get("vocab_size", 32000)
    max_len = config.get("max_position_embeddings", 8192)

    is_moe = _is_moe_config(config)

    n_routed = config.get("n_routed_experts", 0)
    n_shared = config.get("n_shared_experts", 0)
    num_local = config.get("num_local_experts", 0)
    moe_inter = config.get("moe_intermediate_size", inter_size)
    first_k_dense = config.get("first_k_dense_replace", 0)
    top_k = config.get("num_experts_per_tok", 8)
    n_dense_moe = max(num_local, n_routed)

    embedding = vocab * hs
    lm_head = vocab * hs if not config.get("tie_word_embeddings", True) else 0

    if is_moe and n_dense_moe > 0:
        dense_layers = min(first_k_dense, n_layers)
        moe_layers = n_layers - dense_layers
        dense_ffn = 3 * hs * inter_size
        moe_ffn = (n_dense_moe + n_shared) * 3 * hs * moe_inter
        per_dense = 4 * hs * hs + dense_ffn + 2 * hs
        per_moe = 4 * hs * hs + moe_ffn + 2 * hs
        total = (
            embedding
            + lm_head
            + dense_layers * per_dense
            + moe_layers * per_moe
            + hs * hs
        )
        active_dense_ffn = 3 * hs * inter_size
        active_moe_ffn = (top_k + n_shared) * 3 * hs * moe_inter
        active_per_dense = 4 * hs * hs + active_dense_ffn + 2 * hs
        active_per_moe = 4 * hs * hs + active_moe_ffn + 2 * hs
        active_params = (
            embedding
            + lm_head
            + dense_layers * active_per_dense
            + moe_layers * active_per_moe
            + hs * hs
        )
        params_b = total / 1e9
        active_b = active_params / 1e9
    else:
        total = embedding + lm_head + n_layers * (4 * hs * hs + 3 * hs * inter_size + 2 * hs) + hs * hs
        params_b = total / 1e9
        active_b = params_b

    return ModelCard(
        total_params_b=params_b,
        active_params_b=active_b,
        is_moe=is_moe,
        num_layers=n_layers,
        hidden_size=hs,
        intermediate_size=inter_size,
        kv_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=vocab,
        max_seq_len=max_len,
    )


def _hf_cache_path(model_id: str) -> Path | None:
    cache_dir = Path(os.environ.get("HF_HOME", os.environ.get("HUGGINGFACE_HUB_CACHE", "~/.cache/huggingface/hub"))).expanduser()
    dir_name = "models--" + model_id.replace("/", "--")
    refs_file = cache_dir / dir_name / "refs" / "main"
    if not refs_file.exists():
        return None
    rev = refs_file.read_text().strip()
    snapshot = cache_dir / dir_name / "snapshots" / rev / "config.json"
    return snapshot if snapshot.exists() else None


def fetch_model_config(model_id: str) -> dict:
    local = _hf_cache_path(model_id)
    if local is not None:
        return json.loads(local.read_text())
    path = Path(model_id) / "config.json"
    if path.exists():
        return json.loads(path.read_text())
    url = f"https://huggingface.co/{model_id}/raw/main/config.json"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return resp.json()


def get_model_card(model_id: str) -> ModelCard:
    normalized = model_id.lower().replace("/", "/")
    for key, (pb, moe) in MODEL_OVERRIDES.items():
        if key.lower() in normalized:
            try:
                config = fetch_model_config(model_id)
                card = _estimate_from_config(config)
                card.total_params_b = pb
                card.active_params_b = pb / 20 if moe and "deepseek" in normalized else pb / 10 if moe else pb
                card.is_moe = moe
                return card
            except Exception:
                return ModelCard(
                    total_params_b=pb,
                    active_params_b=pb / 20 if moe else pb,
                    is_moe=moe,
                    num_layers=61 if "deepseek" in normalized else 32,
                    hidden_size=7168 if "deepseek" in normalized else 4096,
                    intermediate_size=18432 if "deepseek" in normalized else 11008,
                    kv_heads=128 if "deepseek" in normalized else 32,
                    head_dim=56 if "deepseek" in normalized else 128,
                    vocab_size=129280 if "deepseek" in normalized else 32000,
                    max_seq_len=163840 if "deepseek" in normalized else 8192,
                )

    name_pb = _parse_params_from_name(model_id)
    try:
        config = fetch_model_config(model_id)
        card = _estimate_from_config(config)
    except Exception:
        pb = name_pb
        if pb is None:
            raise ValueError(f"Cannot determine model size for {model_id}")
        card = ModelCard(
            total_params_b=pb,
            active_params_b=pb,
            is_moe=False,
            num_layers=32,
            hidden_size=4096,
            intermediate_size=11008,
            kv_heads=32,
            head_dim=128,
            vocab_size=32000,
            max_seq_len=8192,
        )
    if name_pb and abs(card.total_params_b - name_pb) > name_pb * 0.5:
        card.total_params_b = name_pb
    return card


@dataclass
class VRAMBreakdown:
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_gb: float


KW_CACHE_BYTES = 2


def estimate_vram(
    model_card: ModelCard,
    dtype: str = "fp16",
    ctx_len: int = 8192,
    batch_size: int = 1,
    gpu_mem_util: float = 0.90,
) -> VRAMBreakdown:
    w_bytes = DTYPE_BYTES.get(dtype, 2)
    weights_gb = model_card.total_params_b * w_bytes

    kvc = 2 * model_card.num_layers * model_card.kv_heads * model_card.head_dim * KW_CACHE_BYTES * ctx_len * batch_size
    kv_cache_gb = kvc / 1e9

    overhead_gb = 2.5

    total_gb = weights_gb + kv_cache_gb + overhead_gb
    total_gb_adjusted = total_gb / gpu_mem_util

    return VRAMBreakdown(
        weights_gb=round(weights_gb, 1),
        kv_cache_gb=round(kv_cache_gb, 1),
        overhead_gb=round(overhead_gb, 1),
        total_gb=round(total_gb_adjusted, 1),
    )


@dataclass
class FitResult:
    fits: bool
    gpu_vram_gb: int
    required_gb: float
    gpu_mem_util: float
    breakdown: VRAMBreakdown
    min_gpus: int
    message: str


def check_fit(
    model_id: str,
    gpu_name: str,
    dtype: str = "fp16",
    ctx_len: Optional[int] = None,
    batch_size: int = 1,
    gpu_mem_util: float = 0.90,
) -> FitResult:
    card = get_model_card(model_id)
    if ctx_len is None:
        ctx_len = min(card.max_seq_len, 32768)

    gpu_vram = get_gpu_vram(gpu_name)
    if gpu_vram is None:
        return FitResult(
            fits=True,
            gpu_vram_gb=0,
            required_gb=0,
            gpu_mem_util=gpu_mem_util,
            breakdown=VRAMBreakdown(0, 0, 0, 0),
            min_gpus=1,
            message=f"Unknown GPU {gpu_name}, skipping memory check",
        )

    breakdown = estimate_vram(card, dtype, ctx_len, batch_size, gpu_mem_util)
    available = gpu_vram * gpu_mem_util

    min_gpus = max(1, -(-int(breakdown.total_gb) // gpu_vram))

    fits = breakdown.total_gb <= gpu_vram * min_gpus * 0.95

    if fits:
        msg = f"Fits on {min_gpus}x {gpu_name} ({gpu_vram} GB each) with {dtype} at {ctx_len} ctx"
    else:
        msg = (
            f"Does NOT fit on {min_gpus}x {gpu_name} "
            f"(needs ~{breakdown.total_gb:.0f} GB, have {gpu_vram * min_gpus} GB). "
            f"Try: more GPUs, lower precision, shorter context, or --gpu-memory-utilization 0.95"
        )

    return FitResult(
        fits=fits,
        gpu_vram_gb=gpu_vram,
        required_gb=breakdown.total_gb,
        gpu_mem_util=gpu_mem_util,
        breakdown=breakdown,
        min_gpus=min_gpus,
        message=msg,
    )
