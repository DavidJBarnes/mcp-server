"""
MCP server entry point.

Initializes FastMCP and registers all homelab tools. Runs via stdio transport,
registered with Claude Code using `claude mcp add --scope user`.
"""

import atexit

from mcp.server.fastmcp import FastMCP

from src.mcp_server.config import load_config
from src.mcp_server.ssh import SSHClientPool
import src.mcp_server.tools.gpu as gpu_tools
import src.mcp_server.tools.comfyui as comfyui_tools
import src.mcp_server.tools.ollama as ollama_tools
import src.mcp_server.tools.pipeline as pipeline_tools
import src.mcp_server.tools.a1111 as a1111_tools
import src.mcp_server.tools.files as files_tools
import src.mcp_server.tools.network as network_tools

mcp = FastMCP("homelab")
config = load_config()
pool = SSHClientPool()


# --- GPU tools ---

@mcp.tool()
def gpu_status(host: str) -> dict:
    """Get GPU VRAM usage, temperature, utilization percentage, and running processes
    for the specified host. host must be '3090.zero' or '2070.zero'."""
    return gpu_tools.gpu_status(host, pool, config)


@mcp.tool()
def system_load(host: str) -> dict:
    """Get CPU usage, RAM usage, and disk usage for the specified host.
    host must be '3090.zero', '2070.zero', or 'dns.zero'."""
    return gpu_tools.system_load(host, pool, config)


@mcp.tool()
def kill_process(host: str, pid: int) -> dict:
    """Kill a process by PID on the specified host using kill -9.
    host must be '3090.zero' or '2070.zero'."""
    return gpu_tools.kill_process(host, pid, pool, config)


# --- ComfyUI tools ---

@mcp.tool()
def comfyui_queue_status() -> dict:
    """Get the current ComfyUI queue status on 3090.zero, including running
    and pending jobs and total queue depth."""
    return comfyui_tools.comfyui_queue_status(config)


@mcp.tool()
def comfyui_submit_workflow(workflow_json: dict, params: dict) -> dict:
    """Submit a ComfyUI workflow for execution on 3090.zero.
    workflow_json is the full workflow, params are merged into it."""
    return comfyui_tools.comfyui_submit_workflow(workflow_json, params, config)


@mcp.tool()
def comfyui_cancel_job(prompt_id: str) -> dict:
    """Cancel a queued ComfyUI job on 3090.zero by prompt ID."""
    return comfyui_tools.comfyui_cancel_job(prompt_id, config)


@mcp.tool()
def comfyui_list_loras() -> list[dict]:
    """List all LoRA models (.safetensors) available in ComfyUI on 3090.zero."""
    return comfyui_tools.comfyui_list_loras(pool, config)


@mcp.tool()
def comfyui_get_output_images(prompt_id: str) -> list[dict]:
    """Get output images for a completed ComfyUI prompt by prompt ID."""
    return comfyui_tools.comfyui_get_output_images(prompt_id, config)


# --- Ollama tools ---

@mcp.tool()
def ollama_list_models(host: str) -> list[dict]:
    """List all models available on the Ollama instance at the specified host.
    host is typically '2070.zero'."""
    return ollama_tools.ollama_list_models(host, config)


@mcp.tool()
def ollama_generate(host: str, model: str, prompt: str, images: list[str] | None = None) -> str:
    """Generate text using an Ollama model. Optionally pass base64 images for
    vision models. host is typically '2070.zero'."""
    return ollama_tools.ollama_generate(host, model, prompt, config, images)


@mcp.tool()
def ollama_ps(host: str) -> list[dict]:
    """List currently loaded models on the Ollama instance at the specified host.
    host is typically '2070.zero'."""
    return ollama_tools.ollama_ps(host, config)


@mcp.tool()
def ollama_service(host: str, action: str) -> dict:
    """Start, stop, restart, or check the Ollama systemd service on a host.
    action must be 'start', 'stop', 'restart', or 'status'. host is typically '2070.zero'.
    start/stop/restart require passwordless sudo for systemctl on the host."""
    return ollama_tools.ollama_service(host, action, pool, config)


@mcp.tool()
def ollama_unload(host: str, model: str | None = None) -> dict:
    """Evict model(s) from VRAM without stopping the ollama service (keep_alive=0),
    freeing GPU memory so a co-resident app (e.g. Stable Diffusion on 2070.zero) stops
    OOMing. Unloads the named model, or all loaded models if none given. No sudo needed."""
    return ollama_tools.ollama_unload(host, config, model)


# --- Pipeline tools ---

@mcp.tool()
def caption_image(image_path: str) -> str:
    """Generate a detailed image caption using the vision model on 2070.zero.
    image_path should be a base64-encoded image string."""
    return pipeline_tools.caption_image(image_path, config)


@mcp.tool()
def generate_video_prompt(caption: str) -> str:
    """Convert an image caption into a cinematic video generation prompt
    suitable for Wan2.2, using the prompt model on 2070.zero."""
    return pipeline_tools.generate_video_prompt(caption, config)


# --- A1111 tools ---

@mcp.tool()
def a1111_status() -> dict:
    """Get the current A1111 Stable Diffusion generation progress on 3090.zero."""
    return a1111_tools.a1111_status(config)


@mcp.tool()
def a1111_generate(params: dict) -> dict:
    """Generate images using A1111 txt2img on 3090.zero.
    params is the full request body for /sdapi/v1/txt2img."""
    return a1111_tools.a1111_generate(params, config)


@mcp.tool()
def a1111_list_models() -> list[dict]:
    """List all available Stable Diffusion checkpoint models in A1111 on 3090.zero."""
    return a1111_tools.a1111_list_models(config)


@mcp.tool()
def a1111_list_loras() -> list[dict]:
    """List all available LoRA models in A1111 on 3090.zero."""
    return a1111_tools.a1111_list_loras(config)


# --- File tools ---

@mcp.tool()
def list_outputs(host: str, directory: str) -> list[dict]:
    """List the 50 most recent files in a directory on the specified remote host."""
    return files_tools.list_outputs(host, directory, pool, config)


@mcp.tool()
def tail_log(host: str, service: str) -> str:
    """Tail the last 100 lines of a service log. service must be 'comfyui',
    'a1111', or 'ollama'."""
    return files_tools.tail_log(host, service, pool, config)


@mcp.tool()
def scp_pull(host: str, remote_path: str, local_path: str) -> dict:
    """Pull a file from a remote host to the local machine via SFTP."""
    return files_tools.scp_pull(host, remote_path, local_path, pool, config)


# --- Network tools ---

@mcp.tool()
def zt_status() -> list[dict]:
    """Get ZeroTier peer status from the homelab network.
    Tries 2070.zero first, falls back to 3090.zero."""
    return network_tools.zt_status(pool, config)


@mcp.tool()
def ping_hosts() -> dict:
    """Check SSH connectivity to all configured homelab hosts
    (3090.zero, 2070.zero, dns.zero). Returns a dict of hostname -> bool."""
    return network_tools.ping_hosts(pool, config)


atexit.register(pool.close_all)

if __name__ == "__main__":
    mcp.run(transport="stdio")
