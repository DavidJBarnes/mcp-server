"""Tests for src.mcp_server.tools.comfyui module."""

import pytest
import httpx

from src.mcp_server.tools.comfyui import (
    comfyui_cancel_job,
    comfyui_get_output_images,
    comfyui_list_loras,
    comfyui_queue_status,
    comfyui_submit_workflow,
)


class TestComfyuiQueueStatus:
    """Tests for comfyui_queue_status."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.comfyui.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {"queue_running": [{"id": "a"}], "queue_pending": [{"id": "b"}, {"id": "c"}]},
                raise_for_status=lambda: None,
            ),
        )
        result = comfyui_queue_status(sample_config)
        assert result["queue_depth"] == 3
        assert len(result["running"]) == 1
        assert len(result["pending"]) == 2

    def test_empty_queue(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.comfyui.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {"queue_running": [], "queue_pending": []},
                raise_for_status=lambda: None,
            ),
        )
        result = comfyui_queue_status(sample_config)
        assert result["queue_depth"] == 0

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Server Error", request=mocker.Mock(), response=mocker.Mock(status_code=500)
        )
        mocker.patch("src.mcp_server.tools.comfyui.httpx.get", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            comfyui_queue_status(sample_config)


class TestComfyuiSubmitWorkflow:
    """Tests for comfyui_submit_workflow."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.comfyui.httpx.post",
            return_value=mocker.Mock(
                json=lambda: {"prompt_id": "abc123"},
                raise_for_status=lambda: None,
            ),
        )
        result = comfyui_submit_workflow({"node": {}}, {"key": "val"}, sample_config)
        assert result == {"prompt_id": "abc123"}

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Bad Request", request=mocker.Mock(), response=mocker.Mock(status_code=400)
        )
        mocker.patch("src.mcp_server.tools.comfyui.httpx.post", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            comfyui_submit_workflow({}, {}, sample_config)


class TestComfyuiCancelJob:
    """Tests for comfyui_cancel_job."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.comfyui.httpx.post",
            return_value=mocker.Mock(
                json=lambda: {},
                raise_for_status=lambda: None,
            ),
        )
        result = comfyui_cancel_job("abc123", sample_config)
        assert result == {"cancelled": True, "prompt_id": "abc123"}

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Not Found", request=mocker.Mock(), response=mocker.Mock(status_code=404)
        )
        mocker.patch("src.mcp_server.tools.comfyui.httpx.post", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            comfyui_cancel_job("bad_id", sample_config)


class TestComfyuiListLoras:
    """Tests for comfyui_list_loras."""

    def test_happy_path(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = (
            "total 2.5G\n"
            "-rw-r--r-- 1 david david 1.2G Jan 10 model_a.safetensors\n"
            "-rw-r--r-- 1 david david 800M Jan 10 model_b.safetensors\n"
            "-rw-r--r-- 1 david david  10K Jan 10 readme.txt\n",
            "",
            0,
        )
        result = comfyui_list_loras(mock_pool, sample_config)
        assert len(result) == 2
        assert result[0]["name"] == "model_a.safetensors"
        assert result[0]["size"] == "1.2G"
        assert result[1]["name"] == "model_b.safetensors"

    def test_empty_directory(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("total 0", "", 0)
        result = comfyui_list_loras(mock_pool, sample_config)
        assert result == []

    def test_short_line_skipped(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = (
            "total 1G\nshort line\n-rw-r--r-- 1 david david 1G Jan 10 a.safetensors",
            "", 0,
        )
        result = comfyui_list_loras(mock_pool, sample_config)
        assert len(result) == 1

    def test_config_path_propagation(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("total 0", "", 0)
        comfyui_list_loras(mock_pool, sample_config)
        call_args = mock_ssh.run.call_args[0][0]
        assert sample_config["paths"]["comfyui_loras"] in call_args


class TestComfyuiGetOutputImages:
    """Tests for comfyui_get_output_images."""

    def test_happy_path(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.comfyui.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {
                    "prompt123": {
                        "outputs": {
                            "9": {
                                "images": [
                                    {"filename": "img_001.png", "subfolder": "", "type": "output"},
                                    {"filename": "img_002.png", "subfolder": "sub", "type": "output"},
                                ]
                            }
                        }
                    }
                },
                raise_for_status=lambda: None,
            ),
        )
        result = comfyui_get_output_images("prompt123", sample_config)
        assert len(result) == 2
        assert result[0]["filename"] == "img_001.png"

    def test_empty_history(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.comfyui.httpx.get",
            return_value=mocker.Mock(
                json=lambda: {},
                raise_for_status=lambda: None,
            ),
        )
        result = comfyui_get_output_images("unknown", sample_config)
        assert result == []

    def test_http_error(self, sample_config, mocker):
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Server Error", request=mocker.Mock(), response=mocker.Mock(status_code=500)
        )
        mocker.patch("src.mcp_server.tools.comfyui.httpx.get", return_value=mock_resp)
        with pytest.raises(httpx.HTTPStatusError):
            comfyui_get_output_images("id", sample_config)
