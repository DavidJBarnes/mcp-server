"""
ComfyUI tools for the MCP homelab server.

Provides tools to query queue status, submit workflows, cancel jobs,
list LoRA models, and retrieve output images from ComfyUI running on 3090.zero.
"""

import httpx

from src.mcp_server.config import get_service_url, get_path
from src.mcp_server.ssh import SSHClientPool


def comfyui_queue_status(config: dict) -> dict:
    """Get the current ComfyUI queue status including running and pending jobs.

    Args:
        config: Loaded configuration dictionary.

    Returns:
        Dict with running, pending lists and queue_depth count.
    """
    base_url = get_service_url(config, "3090", "comfyui")
    resp = httpx.get(f"{base_url}/queue", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    running = data.get("queue_running", [])
    pending = data.get("queue_pending", [])
    return {
        "running": running,
        "pending": pending,
        "queue_depth": len(running) + len(pending),
    }


def comfyui_submit_workflow(workflow_json: dict, params: dict, config: dict) -> dict:
    """Submit a ComfyUI workflow for execution.

    Args:
        workflow_json: The workflow JSON structure. params are merged by the caller.
        params: Parameters to merge into the workflow (caller owns structure).
        config: Loaded configuration dictionary.

    Returns:
        Dict with prompt_id of the submitted workflow.
    """
    base_url = get_service_url(config, "3090", "comfyui")
    workflow_json.update(params)
    resp = httpx.post(
        f"{base_url}/prompt",
        json={"prompt": workflow_json},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return {"prompt_id": data["prompt_id"]}


def comfyui_cancel_job(prompt_id: str, config: dict) -> dict:
    """Cancel a queued ComfyUI job by prompt ID.

    Args:
        prompt_id: The prompt ID to cancel.
        config: Loaded configuration dictionary.

    Returns:
        Dict confirming cancellation.
    """
    base_url = get_service_url(config, "3090", "comfyui")
    resp = httpx.post(
        f"{base_url}/queue",
        json={"delete": [prompt_id]},
        timeout=15,
    )
    resp.raise_for_status()
    return {"cancelled": True, "prompt_id": prompt_id}


def comfyui_list_loras(pool: SSHClientPool, config: dict) -> list[dict]:
    """List LoRA models available in ComfyUI.

    Args:
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        List of dicts with name and size for each .safetensors file.
    """
    lora_path = get_path(config, "comfyui_loras")
    client = pool.get(
        config["hosts"]["3090"]["hostname"],
        config["ssh"]["username"],
        config["ssh"]["key_path"],
        config["ssh"]["timeout"],
    )
    stdout, _, _ = client.run(f"ls -lh {lora_path}")
    results = []
    for line in stdout.strip().split("\n"):
        if not line.strip() or line.startswith("total"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        name = " ".join(parts[7:])
        if name.endswith(".safetensors"):
            results.append({"name": name, "size": parts[4]})
    return results


def comfyui_get_output_images(prompt_id: str, config: dict) -> list[dict]:
    """Get output images for a completed ComfyUI prompt.

    Args:
        prompt_id: The prompt ID to look up.
        config: Loaded configuration dictionary.

    Returns:
        List of dicts with filename, subfolder, and type for each output image.
    """
    base_url = get_service_url(config, "3090", "comfyui")
    resp = httpx.get(f"{base_url}/history/{prompt_id}", timeout=15)
    resp.raise_for_status()
    data = resp.json()
    images = []
    prompt_data = data.get(prompt_id, {})
    outputs = prompt_data.get("outputs", {})
    for node_id, node_output in outputs.items():
        for img in node_output.get("images", []):
            images.append({
                "filename": img["filename"],
                "subfolder": img.get("subfolder", ""),
                "type": img.get("type", "output"),
            })
    return images
