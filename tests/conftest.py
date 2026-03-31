"""Shared test fixtures for the MCP server test suite."""

from unittest.mock import MagicMock

import pytest

from src.mcp_server.ssh import SSHClient, SSHClientPool


@pytest.fixture
def sample_config():
    """Return a complete config dict matching the project config.yaml structure."""
    return {
        "ssh": {
            "key_path": "/home/david/.ssh/id_ed25519",
            "username": "david",
            "timeout": 15,
        },
        "hosts": {
            "3090": {
                "hostname": "3090.zero",
                "services": {
                    "comfyui": {
                        "port": 8188,
                        "base_url": "http://3090.zero:8188",
                        "systemd_unit": "comfyui",
                    },
                    "a1111": {
                        "port": 7860,
                        "base_url": "http://3090.zero:7860",
                        "systemd_unit": "sd",
                    },
                },
            },
            "2070": {
                "hostname": "2070.zero",
                "services": {
                    "ollama": {
                        "port": 11434,
                        "base_url": "http://2070.zero:11434",
                        "caption_model": "huihui_ai/qwen2.5-vl-abliterated:7b",
                        "prompt_model": "dolphin-mistral:7b",
                    },
                },
            },
            "pi": {
                "hostname": "dns.zero",
            },
        },
        "paths": {
            "comfyui_root": "/home/david/StabilityMatrix-linux-x64/Data/Packages/ComfyUI",
            "comfyui_output": "/home/david/StabilityMatrix-linux-x64/Data/Packages/ComfyUI/output",
            "comfyui_loras": "/home/david/StabilityMatrix-linux-x64/Data/Packages/ComfyUI/models/loras",
            "a1111_root": "/home/david/StabilityMatrix-linux-x64/Data/Packages/stable-diffusion-webui",
            "a1111_output": "/home/david/StabilityMatrix-linux-x64/Data/Packages/stable-diffusion-webui/outputs",
            "a1111_models": "/home/david/StabilityMatrix-linux-x64/Data/Packages/stable-diffusion-webui/models/Stable-diffusion",
            "a1111_loras": "/home/david/StabilityMatrix-linux-x64/Data/Packages/stable-diffusion-webui/models/Lora",
        },
    }


@pytest.fixture
def mock_ssh():
    """Return a mock SSHClient with configurable run() return values."""
    client = MagicMock(spec=SSHClient)
    client.hostname = "test.zero"
    client.connected = True
    client.run.return_value = ("", "", 0)
    client.get_file.return_value = b""
    return client


@pytest.fixture
def mock_pool(mock_ssh):
    """Return a mock SSHClientPool that always returns mock_ssh."""
    pool = MagicMock(spec=SSHClientPool)
    pool.get.return_value = mock_ssh
    return pool
