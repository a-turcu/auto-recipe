import os
import re
from pathlib import Path
from typing import Optional

import yaml

from .types import VLLMRecipe, RecipeVariant

RECIPES_DIR = Path(__file__).resolve().parent.parent.parent / "vendor" / "vllm-recipes" / "models"


def _provider_from_meta(meta: dict) -> str:
    return meta.get("provider", "")


def _model_from_model_id(model_id: str) -> str:
    return model_id.split("/", 1)[-1] if "/" in model_id else model_id


def _parse_flags_from_args(args: list[str] | None) -> dict[str, str | bool]:
    if not args:
        return {}
    flags = {}
    i = 0
    while i < len(args):
        part = args[i]
        if part.startswith("--") and "=" in part:
            k, v = part[2:].split("=", 1)
            flags[k] = v
        elif part.startswith("--"):
            k = part[2:]
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                i += 1
                flags[k] = args[i]
            else:
                flags[k] = True
        i += 1
    return flags


def _build_flags(recipe: dict) -> dict[str, str | bool]:
    model_data = recipe.get("model", {})
    base_args = model_data.get("base_args") or []
    flags = _parse_flags_from_args(base_args)

    default_variant = recipe.get("variants", {}).get("default", {})
    default_extra = default_variant.get("extra_args") or []
    flags.update(_parse_flags_from_args(default_extra))
    return flags


def list_models() -> list[dict]:
    if not RECIPES_DIR.exists():
        return []

    models = []
    for org_dir in sorted(RECIPES_DIR.iterdir()):
        if not org_dir.is_dir():
            continue
        for yaml_file in sorted(org_dir.glob("*.yaml")):
            try:
                with open(yaml_file) as f:
                    data = yaml.safe_load(f)
                if data is None:
                    continue
                meta = data.get("meta", {})
                model_data = data.get("model", {})
                model_id = model_data.get("model_id", "")
                models.append({
                    "hf_id": model_id,
                    "title": meta.get("title", model_id),
                    "provider": meta.get("provider", org_dir.name),
                })
            except Exception:
                continue
    return models


def scrape_recipe(provider: str, model: str) -> Optional[VLLMRecipe]:
    path = RECIPES_DIR / provider / f"{model}.yaml"

    if path.exists():
        return _load_from_yaml(path, provider, model)

    # Fallback: try the repo's JSON API
    json_url = f"https://recipes.vllm.ai/{provider}/{model}.json"
    try:
        import requests
        resp = requests.get(json_url, timeout=10)
        resp.raise_for_status()
        return _load_from_json_api(resp.json(), provider, model)
    except Exception:
        return None


def _load_from_yaml(path: Path, provider: str, model: str) -> Optional[VLLMRecipe]:
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
    except Exception:
        return None

    if data is None:
        return None

    meta = data.get("meta", {})
    model_data = data.get("model", {})
    model_id = model_data.get("model_id", f"{provider}/{model}")
    variant_data = data.get("variants", {})
    hw_overrides = data.get("hardware_overrides", {})

    variants = []
    for vname, v in variant_data.items():
        variants.append(RecipeVariant(
            name=vname,
            precision=v.get("precision", "bf16"),
            vram_minimum_gb=v.get("vram_minimum_gb", 0),
            description=v.get("description", ""),
            model_id=v.get("model_id"),
            extra_args=v.get("extra_args"),
            extra_env=v.get("extra_env"),
        ))

    return VLLMRecipe(
        provider=_provider_from_meta(meta) or provider,
        model=_model_from_model_id(model_id),
        title=meta.get("title", ""),
        description=meta.get("description", ""),
        date_updated=meta.get("date_updated", ""),
        difficulty=meta.get("difficulty", "beginner"),
        tasks=meta.get("tasks"),
        hardware_status=meta.get("hardware"),
        min_vllm_version=model_data.get("min_vllm_version", "0.6.0"),
        architecture=model_data.get("architecture", "dense"),
        parameter_count=model_data.get("parameter_count", ""),
        active_parameters=model_data.get("active_parameters", ""),
        context_length=model_data.get("context_length", 4096),
        base_args=model_data.get("base_args"),
        base_env=model_data.get("base_env"),
        variants=variants if variants else None,
        compatible_strategies=data.get("compatible_strategies"),
        hardware_overrides=hw_overrides if hw_overrides else None,
        features=data.get("features"),
        opt_in_features=data.get("opt_in_features"),
        dependencies=data.get("dependencies"),
        flags=_build_flags(data),
        source_url=f"vendor/vllm-recipes/models/{provider}/{model}.yaml",
    )


def _load_from_json_api(data: dict, provider: str, model: str) -> Optional[VLLMRecipe]:
    model_data = data.get("model", {})
    meta = data.get("meta", {})
    model_id = model_data.get("model_id", f"{provider}/{model}")

    variant_data = data.get("variants", {})
    variants = []
    for vname, v in variant_data.items():
        variants.append(RecipeVariant(
            name=vname,
            precision=v.get("precision", "bf16"),
            vram_minimum_gb=v.get("vram_minimum_gb", 0),
            description=v.get("description", ""),
            model_id=v.get("model_id"),
            extra_args=v.get("extra_args"),
            extra_env=v.get("extra_env"),
        ))

    return VLLMRecipe(
        provider=_provider_from_meta(meta) or provider,
        model=_model_from_model_id(model_id),
        title=meta.get("title", ""),
        description=meta.get("description", ""),
        date_updated=meta.get("date_updated", ""),
        difficulty=meta.get("difficulty", "beginner"),
        tasks=meta.get("tasks"),
        hardware_status=meta.get("hardware"),
        min_vllm_version=model_data.get("min_vllm_version", "0.6.0"),
        architecture=model_data.get("architecture", "dense"),
        parameter_count=model_data.get("parameter_count", ""),
        active_parameters=model_data.get("active_parameters", ""),
        context_length=model_data.get("context_length", 4096),
        base_args=model_data.get("base_args"),
        base_env=model_data.get("base_env"),
        variants=variants if variants else None,
        compatible_strategies=data.get("compatible_strategies"),
        hardware_overrides=data.get("hardware_overrides"),
        features=data.get("features"),
        opt_in_features=data.get("opt_in_features"),
        dependencies=data.get("dependencies"),
        flags=_build_flags(data),
        source_url=f"https://recipes.vllm.ai/{provider}/{model}.json",
    )
