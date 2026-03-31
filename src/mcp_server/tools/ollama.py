"""
Ollama tools for the MCP homelab server.

Provides tools to list models, generate text/vision completions, and check
running model processes on Ollama instances.
"""

import httpx

from src.mcp_server.config import get_service_url


def ollama_list_models(host: str, config: dict) -> list[dict]:
    """List all models available on an Ollama instance.

    Args:
        host: Hostname (e.g. '2070.zero').
        config: Loaded configuration dictionary.

    Returns:
        List of dicts with name, size_gb, and modified for each model.
    """
    base_url = get_service_url(config, "2070", "ollama")
    resp = httpx.get(f"{base_url}/api/tags", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    models = []
    for m in data.get("models", []):
        size_bytes = m.get("size", 0)
        models.append({
            "name": m["name"],
            "size_gb": round(size_bytes / (1024 ** 3), 2),
            "modified": m.get("modified_at", ""),
        })
    return models


def ollama_generate(
    host: str,
    model: str,
    prompt: str,
    config: dict,
    images: list[str] | None = None,
) -> str:
    """Generate a completion using an Ollama model.

    Args:
        host: Hostname (e.g. '2070.zero').
        model: Model name to use for generation.
        prompt: The text prompt.
        config: Loaded configuration dictionary.
        images: Optional list of base64-encoded image strings for vision models.

    Returns:
        The generated response text.
    """
    base_url = get_service_url(config, "2070", "ollama")
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "images": images or [],
    }
    resp = httpx.post(f"{base_url}/api/generate", json=body, timeout=120)
    resp.raise_for_status()
    return resp.json()["response"]


def ollama_ps(host: str, config: dict) -> list[dict]:
    """List currently loaded models on an Ollama instance.

    Args:
        host: Hostname (e.g. '2070.zero').
        config: Loaded configuration dictionary.

    Returns:
        List of dicts with name and size_vram_mb for each loaded model.
    """
    base_url = get_service_url(config, "2070", "ollama")
    resp = httpx.get(f"{base_url}/api/ps", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    results = []
    for m in data.get("models", []):
        size_bytes = m.get("size_vram", 0)
        results.append({
            "name": m["name"],
            "size_vram_mb": round(size_bytes / (1024 ** 2)),
        })
    return results
