import requests
from typing import Optional
from .types import VLLMRecipe


def list_models() -> list:
    resp = requests.get("https://recipes.vllm.ai/models.json", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return data


def scrape_recipe(provider: str, model: str) -> Optional[VLLMRecipe]:
    url = f"https://recipes.vllm.ai/{provider}/{model}"
    try:
        resp = requests.get(url, timeout=15, headers={"Accept": "text/html"})
        resp.raise_for_status()
    except requests.RequestException:
        return None

    html = resp.text
    flags = _extract_flags(html)
    if flags is None:
        return None
    return VLLMRecipe(provider=provider, model=model, flags=flags, source_url=url)


def _extract_flags(html: str) -> Optional[dict[str, str]]:
    import re
    match = re.search(
        r'<code[^>]*class="[^"]*language-bash[^"]*"[^>]*>vllm serve.*?</code>',
        html,
        re.DOTALL,
    )
    if not match:
        return None

    serve_line = match.group(0)
    serve_line = serve_line.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    serve_line = re.sub(r"<[^>]+>", "", serve_line)

    flags = {}
    for part in serve_line.split():
        if part.startswith("--"):
            if "=" in part:
                k, v = part[2:].split("=", 1)
                flags[k] = v
            else:
                flags[part[2:]] = True
    return flags
