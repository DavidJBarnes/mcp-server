"""Tests for src.mcp_server.tools.ollama module."""

import pytest
import httpx

from src.mcp_server.ssh import SSHError
from src.mcp_server.tools.ollama import (
    ollama_generate,
    ollama_list_models,
    ollama_ps,
    ollama_service,
    ollama_unload,
)


class TestOllamaUnload:
    """Tests for ollama_unload (keep_alive=0 VRAM eviction)."""

    def test_named_model(self, sample_config, mocker):
        post = mocker.patch(
            "src.mcp_server.tools.ollama.httpx.post",
            return_value=mocker.Mock(raise_for_status=lambda: None),
        )
        result = ollama_unload("2070.zero", sample_config, model="dolphin-mistral:latest")
        assert result["unloaded"] == ["dolphin-mistral:latest"]
        # keep_alive=0 is the eviction signal
        assert post.call_args.kwargs["json"]["keep_alive"] == 0

    def test_unload_all_loaded(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.ollama.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {"models": [{"name": "a:7b"}, {"name": "b:7b"}]},
                raise_for_status=lambda: None,
            ),
        )
        post = mocker.patch(
            "src.mcp_server.tools.ollama.httpx.post",
            return_value=mocker.Mock(raise_for_status=lambda: None),
        )
        result = ollama_unload("2070.zero", sample_config)
        assert result["unloaded"] == ["a:7b", "b:7b"]
        assert post.call_count == 2

    def test_unload_all_when_none_loaded(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.ollama.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {"models": []},
                raise_for_status=lambda: None,
            ),
        )
        post = mocker.patch("src.mcp_server.tools.ollama.httpx.post")
        result = ollama_unload("2070.zero", sample_config)
        assert result["unloaded"] == []
        post.assert_not_called()


class TestOllamaService:
    """Tests for ollama_service (SSH -> systemctl)."""

    def test_start(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = [
            ("", "", 0),          # sudo -n systemctl start ollama
            ("active", "", 0),    # systemctl is-active ollama
        ]
        result = ollama_service("2070.zero", "start", mock_pool, sample_config)
        assert result["action"] == "start"
        assert result["active"] is True
        assert result["state"] == "active"

    def test_status_no_sudo(self, mock_pool, mock_ssh, sample_config):
        # status must not shell out to sudo — single is-active call.
        mock_ssh.run.side_effect = [("inactive", "", 0)]
        result = ollama_service("2070.zero", "status", mock_pool, sample_config)
        assert result["active"] is False
        assert result["state"] == "inactive"
        assert mock_ssh.run.call_count == 1

    def test_invalid_action(self, mock_pool, sample_config):
        with pytest.raises(ValueError):
            ollama_service("2070.zero", "bounce", mock_pool, sample_config)

    def test_passwordless_sudo_missing(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = [
            ("", "sudo: a password is required", 1),
        ]
        with pytest.raises(SSHError, match="passwordless sudo"):
            ollama_service("2070.zero", "restart", mock_pool, sample_config)

    def test_generic_failure(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = [
            ("", "Failed to start ollama.service: Unit not found.", 1),
        ]
        with pytest.raises(SSHError, match="Failed to start ollama"):
            ollama_service("2070.zero", "start", mock_pool, sample_config)

    def test_unknown_host(self, mock_pool, sample_config):
        with pytest.raises(ValueError, match="Unknown host"):
            ollama_service("nope.zero", "status", mock_pool, sample_config)


class TestOllamaListModels:
    """Tests for ollama_list_models."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.ollama.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {
                    "models": [
                        {"name": "llama3:8b", "size": 4_294_967_296, "modified_at": "2024-01-15"},
                        {"name": "mistral:7b", "size": 3_758_096_384, "modified_at": "2024-01-10"},
                    ]
                },
                raise_for_status=lambda: None,
            ),
        )
        result = ollama_list_models("2070.zero", sample_config)
        assert len(result) == 2
        assert result[0]["name"] == "llama3:8b"
        assert result[0]["size_gb"] == 4.0
        assert result[1]["modified"] == "2024-01-10"

    def test_empty_models(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.ollama.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {"models": []},
                raise_for_status=lambda: None,
            ),
        )
        result = ollama_list_models("2070.zero", sample_config)
        assert result == []

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Error", request=mocker.Mock(), response=mocker.Mock(status_code=500)
        )
        mocker.patch("src.mcp_server.tools.ollama.httpx.get", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            ollama_list_models("2070.zero", sample_config)

    def test_url_from_config(self, sample_config, mocker):
        mock_get = mocker.patch(
            "src.mcp_server.tools.ollama.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {"models": []},
                raise_for_status=lambda: None,
            ),
        )
        ollama_list_models("2070.zero", sample_config)
        assert "http://2070.zero:11434/api/tags" == mock_get.call_args[0][0]


class TestOllamaGenerate:
    """Tests for ollama_generate."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.ollama.httpx.post",
            return_value=mocker.Mock(
                json=lambda: {"response": "Generated text here"},
                raise_for_status=lambda: None,
            ),
        )
        result = ollama_generate("2070.zero", "mistral:7b", "Hello", sample_config)
        assert result == "Generated text here"

    def test_with_images(self, sample_config, mocker):
        mock_post = mocker.patch(
            "src.mcp_server.tools.ollama.httpx.post",
            return_value=mocker.Mock(
                json=lambda: {"response": "Image description"},
                raise_for_status=lambda: None,
            ),
        )
        result = ollama_generate(
            "2070.zero", "llava:7b", "Describe", sample_config, images=["base64data"]
        )
        assert result == "Image description"
        body = mock_post.call_args[1]["json"]
        assert body["images"] == ["base64data"]

    def test_no_images_sends_empty_list(self, sample_config, mocker):
        mock_post = mocker.patch(
            "src.mcp_server.tools.ollama.httpx.post",
            return_value=mocker.Mock(
                json=lambda: {"response": "text"},
                raise_for_status=lambda: None,
            ),
        )
        ollama_generate("2070.zero", "model", "prompt", sample_config)
        body = mock_post.call_args[1]["json"]
        assert body["images"] == []

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Error", request=mocker.Mock(), response=mocker.Mock(status_code=400)
        )
        mocker.patch("src.mcp_server.tools.ollama.httpx.post", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            ollama_generate("2070.zero", "model", "prompt", sample_config)


class TestOllamaPs:
    """Tests for ollama_ps."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.ollama.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {
                    "models": [
                        {"name": "llama3:8b", "size_vram": 4_294_967_296},
                    ]
                },
                raise_for_status=lambda: None,
            ),
        )
        result = ollama_ps("2070.zero", sample_config)
        assert len(result) == 1
        assert result[0]["name"] == "llama3:8b"
        assert result[0]["size_vram_mb"] == 4096

    def test_empty_ps(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.ollama.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {"models": []},
                raise_for_status=lambda: None,
            ),
        )
        result = ollama_ps("2070.zero", sample_config)
        assert result == []

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Error", request=mocker.Mock(), response=mocker.Mock(status_code=500)
        )
        mocker.patch("src.mcp_server.tools.ollama.httpx.get", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            ollama_ps("2070.zero", sample_config)
