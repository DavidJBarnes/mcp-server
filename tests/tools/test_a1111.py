"""Tests for src.mcp_server.tools.a1111 module."""

import pytest
import httpx

from src.mcp_server.tools.a1111 import (
    a1111_generate,
    a1111_list_loras,
    a1111_list_models,
    a1111_status,
)


class TestA1111Status:
    """Tests for a1111_status."""

    def test_happy_path_running(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.a1111.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {
                    "state": {"job_count": 1},
                    "progress": 0.42,
                    "eta_relative": 14.2,
                    "current_image": None,
                },
                raise_for_status=lambda: None,
            ),
        )
        result = a1111_status(sample_config)
        assert result["running"] is True
        assert result["progress"] == 0.42
        assert result["eta_seconds"] == 14.2

    def test_happy_path_idle(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.a1111.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {
                    "state": {"job_count": 0},
                    "progress": 0.0,
                    "eta_relative": 0.0,
                    "current_image": None,
                },
                raise_for_status=lambda: None,
            ),
        )
        result = a1111_status(sample_config)
        assert result["running"] is False

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Error", request=mocker.Mock(), response=mocker.Mock(status_code=500)
        )
        mocker.patch("src.mcp_server.tools.a1111.httpx.get", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            a1111_status(sample_config)

    def test_url_from_config(self, sample_config, mocker):
        mock_get = mocker.patch(
            "src.mcp_server.tools.a1111.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {"state": {}, "progress": 0, "eta_relative": 0, "current_image": None},
                raise_for_status=lambda: None,
            ),
        )
        a1111_status(sample_config)
        assert "http://3090.zero:7860/sdapi/v1/progress" == mock_get.call_args[0][0]


class TestA1111Generate:
    """Tests for a1111_generate."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.a1111.httpx.post",
            return_value=mocker.Mock(
                json=lambda: {
                    "images": ["base64png1", "base64png2"],
                    "info": {"seed": 12345},
                },
                raise_for_status=lambda: None,
            ),
        )
        result = a1111_generate({"prompt": "cat"}, sample_config)
        assert len(result["images"]) == 2
        assert result["info"]["seed"] == 12345

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Error", request=mocker.Mock(), response=mocker.Mock(status_code=400)
        )
        mocker.patch("src.mcp_server.tools.a1111.httpx.post", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            a1111_generate({}, sample_config)


class TestA1111ListModels:
    """Tests for a1111_list_models."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.a1111.httpx.get",
            return_value=mocker.Mock(
                json=lambda: [
                    {"title": "sd_xl_base", "model_name": "sdxl", "filename": "sdxl.safetensors"},
                ],
                raise_for_status=lambda: None,
            ),
        )
        result = a1111_list_models(sample_config)
        assert len(result) == 1
        assert result[0]["title"] == "sd_xl_base"

    def test_empty_models(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.a1111.httpx.get",
            return_value=mocker.Mock(
                json=lambda: [],
                raise_for_status=lambda: None,
            ),
        )
        result = a1111_list_models(sample_config)
        assert result == []

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Error", request=mocker.Mock(), response=mocker.Mock(status_code=500)
        )
        mocker.patch("src.mcp_server.tools.a1111.httpx.get", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            a1111_list_models(sample_config)


class TestA1111ListLoras:
    """Tests for a1111_list_loras."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.a1111.httpx.get",
            return_value=mocker.Mock(
                json=lambda: [
                    {"name": "detail_tweaker", "alias": "dt", "path": "/models/Lora/dt.safetensors"},
                ],
                raise_for_status=lambda: None,
            ),
        )
        result = a1111_list_loras(sample_config)
        assert len(result) == 1
        assert result[0]["name"] == "detail_tweaker"

    def test_empty_loras(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.a1111.httpx.get",
            return_value=mocker.Mock(
                json=lambda: [],
                raise_for_status=lambda: None,
            ),
        )
        result = a1111_list_loras(sample_config)
        assert result == []

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Error", request=mocker.Mock(), response=mocker.Mock(status_code=500)
        )
        mocker.patch("src.mcp_server.tools.a1111.httpx.get", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            a1111_list_loras(sample_config)
