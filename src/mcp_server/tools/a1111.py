"""
Automatic1111 (A1111) Stable Diffusion WebUI tools for the MCP homelab server.

Provides tools to check generation status, generate images, and list
available models and LoRAs on the A1111 instance running on 3090.zero.
"""

import httpx

from src.mcp_server.config import get_service_url


def a1111_status(config: dict) -> dict:
    """Get the current A1111 generation progress and status.

    Args:
        config: Loaded configuration dictionary.

    Returns:
        Dict with running, progress, eta_seconds, and current_image.
    """
    base_url = get_service_url(config, "3090", "a1111")
    resp = httpx.get(f"{base_url}/sdapi/v1/progress", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return {
        "running": data.get("state", {}).get("job_count", 0) > 0,
        "progress": data.get("progress", 0.0),
        "eta_seconds": data.get("eta_relative", 0.0),
        "current_image": data.get("current_image"),
    }


def a1111_generate(params: dict, config: dict) -> dict:
    """Generate images using A1111 txt2img API.

    Args:
        params: Full request body for /sdapi/v1/txt2img.
        config: Loaded configuration dictionary.

    Returns:
        Dict with images (base64 strings) and info dict.
    """
    base_url = get_service_url(config, "3090", "a1111")
    resp = httpx.post(
        f"{base_url}/sdapi/v1/txt2img",
        json=params,
        timeout=300,
    )
    resp.raise_for_status()
    data = resp.json()
    return {
        "images": data.get("images", []),
        "info": data.get("info", {}),
    }


def a1111_list_models(config: dict) -> list[dict]:
    """List all available Stable Diffusion models in A1111.

    Args:
        config: Loaded configuration dictionary.

    Returns:
        List of dicts with title, model_name, and filename for each model.
    """
    base_url = get_service_url(config, "3090", "a1111")
    resp = httpx.get(f"{base_url}/sdapi/v1/sd-models", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return [
        {
            "title": m.get("title", ""),
            "model_name": m.get("model_name", ""),
            "filename": m.get("filename", ""),
        }
        for m in data
    ]


def a1111_list_loras(config: dict) -> list[dict]:
    """List all available LoRA models in A1111.

    Args:
        config: Loaded configuration dictionary.

    Returns:
        List of dicts with name, alias, and path for each LoRA.
    """
    base_url = get_service_url(config, "3090", "a1111")
    resp = httpx.get(f"{base_url}/sdapi/v1/loras", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return [
        {
            "name": l.get("name", ""),
            "alias": l.get("alias", ""),
            "path": l.get("path", ""),
        }
        for l in data
    ]
