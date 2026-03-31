# mcp-server

Local Python MCP server for managing homelab GPU nodes over SSH via ZeroTier.

## Hosts

| Host | GPU | Services |
|------|-----|----------|
| `3090.zero` | RTX 3090 (24GB) | ComfyUI (8188), A1111 (7860) |
| `2070.zero` | RTX 2070 (8GB) | Ollama (11434) |
| `dns.zero` | Raspberry Pi 5 | DNS |

## Prerequisites

- Python 3.11+
- `uv` installed
- SSH key access to `.zero` hosts via ZeroTier
- ZeroTier running locally with `.zero` hosts reachable

## Setup

```bash
cd ~/projects/mcp-server
uv sync
```

## Register with Claude Code

```bash
claude mcp add --scope user mcp-server \
  python3 ~/projects/mcp-server/server.py
```

## Verify

```bash
claude mcp list
```

## Run Tests

```bash
uv run pytest
```

## Tool Reference

| Tool | Target Host | Description |
|------|------------|-------------|
| `gpu_status` | 3090/2070 | GPU VRAM, temp, utilization, and processes |
| `system_load` | any | CPU, RAM, and disk usage |
| `kill_process` | 3090/2070 | Kill a process by PID |
| `comfyui_queue_status` | 3090 | ComfyUI queue running/pending jobs |
| `comfyui_submit_workflow` | 3090 | Submit a ComfyUI workflow |
| `comfyui_cancel_job` | 3090 | Cancel a queued ComfyUI job |
| `comfyui_list_loras` | 3090 | List ComfyUI LoRA models |
| `comfyui_get_output_images` | 3090 | Get output images for a prompt |
| `ollama_list_models` | 2070 | List Ollama models |
| `ollama_generate` | 2070 | Generate text/vision completion |
| `ollama_ps` | 2070 | List loaded Ollama models |
| `caption_image` | 2070 | Caption an image via vision model |
| `generate_video_prompt` | 2070 | Convert caption to video prompt |
| `a1111_status` | 3090 | A1111 generation progress |
| `a1111_generate` | 3090 | Generate images via txt2img |
| `a1111_list_models` | 3090 | List SD checkpoint models |
| `a1111_list_loras` | 3090 | List A1111 LoRA models |
| `list_outputs` | any | List recent files in a directory |
| `tail_log` | any | Tail service logs |
| `scp_pull` | any | Pull a file via SFTP |
| `zt_status` | 2070/3090 | ZeroTier peer status |
| `ping_hosts` | all | Check SSH connectivity |
