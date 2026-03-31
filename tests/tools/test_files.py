"""Tests for src.mcp_server.tools.files module."""

import os

import pytest

from src.mcp_server.ssh import SSHError
from src.mcp_server.tools.files import list_outputs, scp_pull, tail_log


LS_OUTPUT = """-rw-r--r-- 1 david david 2.4M 2024-01-15 image_001.png
-rw-r--r-- 1 david david 1.8M 2024-01-15 image_002.png
-rw-r--r-- 1 david david 3.1M 2024-01-14 image_003.png"""


class TestListOutputs:
    """Tests for list_outputs."""

    def test_happy_path(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = (
            f"total 7.3M\n{LS_OUTPUT}", "", 0
        )
        result = list_outputs("3090.zero", "/output", mock_pool, sample_config)
        assert len(result) == 3
        assert result[0]["name"] == "image_001.png"
        assert result[0]["size"] == "2.4M"
        assert result[0]["modified"] == "2024-01-15"

    def test_empty_directory(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("total 0", "", 0)
        result = list_outputs("3090.zero", "/empty", mock_pool, sample_config)
        assert result == []

    def test_short_line_skipped(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = (
            "total 1G\nshort\n-rw-r--r-- 1 david david 2.4M 2024-01-15 file.png",
            "", 0,
        )
        result = list_outputs("3090.zero", "/dir", mock_pool, sample_config)
        assert len(result) == 1

    def test_ssh_config_propagation(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("total 0", "", 0)
        list_outputs("3090.zero", "/dir", mock_pool, sample_config)
        mock_pool.get.assert_called_once_with(
            "3090.zero", "david", "/home/david/.ssh/id_ed25519", 15
        )


class TestTailLog:
    """Tests for tail_log."""

    def test_comfyui_journalctl(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("log line 1\nlog line 2", "", 0)
        result = tail_log("3090.zero", "comfyui", mock_pool, sample_config)
        assert "log line 1" in result
        mock_ssh.run.assert_called_once_with(
            "journalctl -u comfyui -n 100 --no-pager"
        )

    def test_a1111_journalctl(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("a1111 logs", "", 0)
        result = tail_log("3090.zero", "a1111", mock_pool, sample_config)
        assert result == "a1111 logs"

    def test_ollama_journalctl_success(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("ollama journal logs", "", 0)
        result = tail_log("2070.zero", "ollama", mock_pool, sample_config)
        assert result == "ollama journal logs"

    def test_ollama_journalctl_fail_cat_success(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = [
            ("", "", 1),  # journalctl fails
            ("fallback log data", "", 0),  # cat succeeds
        ]
        result = tail_log("2070.zero", "ollama", mock_pool, sample_config)
        assert result == "fallback log data"

    def test_ollama_journalctl_empty_cat_success(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = [
            ("", "", 0),  # journalctl empty
            ("fallback log data", "", 0),  # cat succeeds
        ]
        result = tail_log("2070.zero", "ollama", mock_pool, sample_config)
        assert result == "fallback log data"

    def test_ollama_both_fail(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = [
            ("", "", 1),  # journalctl fails
            ("", "", 1),  # cat fails
        ]
        result = tail_log("2070.zero", "ollama", mock_pool, sample_config)
        assert "Could not locate Ollama logs" in result

    def test_unknown_service_raises(self, mock_pool, mock_ssh, sample_config):
        with pytest.raises(ValueError, match="Unknown service"):
            tail_log("3090.zero", "unknown", mock_pool, sample_config)


class TestScpPull:
    """Tests for scp_pull."""

    def test_happy_path(self, mock_pool, mock_ssh, sample_config, tmp_path):
        mock_ssh.get_file.return_value = b"file content here"
        local = str(tmp_path / "pulled_file.png")
        result = scp_pull("3090.zero", "/remote/file.png", local, mock_pool, sample_config)
        assert result["pulled"] is True
        assert result["bytes"] == 17
        assert result["host"] == "3090.zero"
        assert os.path.exists(local)
        with open(local, "rb") as f:
            assert f.read() == b"file content here"

    def test_creates_parent_dirs(self, mock_pool, mock_ssh, sample_config, tmp_path):
        mock_ssh.get_file.return_value = b"data"
        local = str(tmp_path / "sub" / "dir" / "file.txt")
        result = scp_pull("3090.zero", "/remote/f", local, mock_pool, sample_config)
        assert result["pulled"] is True
        assert os.path.exists(local)

    def test_sftp_failure(self, mock_pool, mock_ssh, sample_config, tmp_path):
        mock_ssh.get_file.side_effect = SSHError("SFTP failed")
        with pytest.raises(SSHError):
            scp_pull("3090.zero", "/bad", str(tmp_path / "f"), mock_pool, sample_config)
