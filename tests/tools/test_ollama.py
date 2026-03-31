"""Tests for src.mcp_server.tools.ollama module."""

import pytest
import httpx

from src.mcp_server.tools.ollama import ollama_generate, ollama_list_models, ollama_ps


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
