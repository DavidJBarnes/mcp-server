"""
Ollama tools for the MCP homelab server.

Provides tools to list models, generate text/vision completions, and check
running model processes on Ollama instances.
"""

import httpx

from src.mcp_server.config import get_service_url
from src.mcp_server.ssh import SSHClientPool, SSHError

_VALID_ACTIONS = ("start", "stop", "restart", "status")


def _get_ssh(host: str, pool: SSHClientPool, config: dict):
    """Get an SSH client for the given hostname (mirrors gpu._get_ssh)."""
    for _alias, host_cfg in config["hosts"].items():
        if host_cfg["hostname"] == host:
            return pool.get(
                host,
                config["ssh"]["username"],
                config["ssh"]["key_path"],
                config["ssh"]["timeout"],
            )
    raise ValueError(f"Unknown host: {host}")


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


def ollama_unload(host: str, config: dict, model: str | None = None) -> dict:
    """Evict model(s) from VRAM without stopping the service (keep_alive=0).

    Frees GPU memory immediately so a co-resident app (Stable Diffusion on the
    same card) stops OOMing, while leaving the ollama service running and warm.

    Args:
        host: Hostname (e.g. '2070.zero').
        config: Loaded configuration dictionary.
        model: Model to unload. If None, unloads every currently-loaded model.

    Returns:
        Dict with host and the list of models that were unloaded.
    """
    base_url = get_service_url(config, "2070", "ollama")
    if model:
        targets = [model]
    else:
        ps = httpx.get(f"{base_url}/api/ps", timeout=15)
        ps.raise_for_status()
        targets = [m["name"] for m in ps.json().get("models", [])]

    for name in targets:
        resp = httpx.post(
            f"{base_url}/api/generate",
            json={"model": name, "keep_alive": 0},
            timeout=30,
        )
        resp.raise_for_status()

    return {"host": host, "unloaded": targets}


def ollama_service(host: str, action: str, pool: SSHClientPool, config: dict) -> dict:
    """Start, stop, restart, or check the Ollama systemd service over SSH.

    Args:
        host: Hostname (e.g. '2070.zero').
        action: One of 'start', 'stop', 'restart', 'status'.
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        Dict with host, action, active (bool), and state (systemctl is-active output).

    Raises:
        ValueError: If action is not recognized.
        SSHError: If the command fails (e.g. passwordless sudo not configured).
    """
    action = action.lower().strip()
    if action not in _VALID_ACTIONS:
        raise ValueError(
            f"Invalid action '{action}'. Must be one of: {', '.join(_VALID_ACTIONS)}."
        )
    client = _get_ssh(host, pool, config)

    if action != "status":
        # -n = non-interactive: fail cleanly instead of hanging on a password prompt.
        _, stderr, exit_code = client.run(f"sudo -n systemctl {action} ollama")
        if exit_code != 0:
            user = config["ssh"]["username"]
            if "password" in stderr.lower() or "a terminal" in stderr.lower():
                raise SSHError(
                    f"'{action} ollama' needs passwordless sudo on {host}. Add a sudoers "
                    f"drop-in (visudo -f /etc/sudoers.d/ollama):\n"
                    f"  {user} ALL=(root) NOPASSWD: /usr/bin/systemctl start ollama, "
                    f"/usr/bin/systemctl stop ollama, /usr/bin/systemctl restart ollama\n"
                    f"Error: {stderr}"
                )
            raise SSHError(f"Failed to {action} ollama on {host}: {stderr}")

    state, _, _ = client.run("systemctl is-active ollama")
    return {
        "host": host,
        "service": "ollama",
        "action": action,
        "active": state.strip() == "active",
        "state": state.strip(),
    }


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
