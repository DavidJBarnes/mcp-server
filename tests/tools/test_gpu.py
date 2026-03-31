"""Tests for src.mcp_server.tools.gpu module."""

import pytest

from src.mcp_server.ssh import SSHError
from src.mcp_server.tools.gpu import gpu_status, kill_process, system_load


NVIDIA_SMI_GPU = "NVIDIA GeForce RTX 3090, 18432, 24576, 71, 94"
NVIDIA_SMI_PROCS = "12345, python, 18200"
NVIDIA_SMI_NO_PROCS = ""

TOP_OUTPUT = "%Cpu(s):  57.7 us,  2.3 sy,  0.0 ni, 40.0 id,  0.0 wa,  0.0 hi,  0.0 si,  0.0 st"
FREE_OUTPUT = """              total        used        free      shared  buff/cache   available
Mem:          32768       12288       10240         256       10240       20000
Swap:          8192           0        8192"""
DF_OUTPUT = """Filesystem      Size  Used Avail Use% Mounted on
/dev/sda1       3.6T  1.2T  2.4T  33% /home"""


class TestGpuStatus:
    """Tests for gpu_status."""

    def test_happy_path(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = [
            (NVIDIA_SMI_GPU, "", 0),
            (NVIDIA_SMI_PROCS, "", 0),
        ]
        result = gpu_status("3090.zero", mock_pool, sample_config)
        assert result["host"] == "3090.zero"
        assert result["gpu"] == "NVIDIA GeForce RTX 3090"
        assert result["vram_used_mb"] == 18432
        assert result["vram_total_mb"] == 24576
        assert result["temp_c"] == 71
        assert result["utilization_pct"] == 94
        assert len(result["processes"]) == 1
        assert result["processes"][0]["pid"] == 12345

    def test_no_processes(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = [
            (NVIDIA_SMI_GPU, "", 0),
            (NVIDIA_SMI_NO_PROCS, "", 0),
        ]
        result = gpu_status("3090.zero", mock_pool, sample_config)
        assert result["processes"] == []

    def test_unknown_host_raises(self, mock_pool, sample_config):
        with pytest.raises(ValueError, match="Unknown host"):
            gpu_status("unknown.zero", mock_pool, sample_config)

    def test_ssh_failure(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = SSHError("connection lost")
        with pytest.raises(SSHError):
            gpu_status("3090.zero", mock_pool, sample_config)


class TestSystemLoad:
    """Tests for system_load."""

    def test_happy_path(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = [
            (TOP_OUTPUT, "", 0),
            (FREE_OUTPUT, "", 0),
            (DF_OUTPUT, "", 0),
        ]
        result = system_load("3090.zero", mock_pool, sample_config)
        assert result["host"] == "3090.zero"
        assert result["cpu_pct"] == 60.0
        assert result["ram_used_mb"] == 12288
        assert result["ram_total_mb"] == 32768
        assert result["disk_used"] == "1.2T"
        assert result["disk_total"] == "3.6T"
        assert result["disk_pct"] == 33

    def test_ssh_failure(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.side_effect = SSHError("timeout")
        with pytest.raises(SSHError):
            system_load("3090.zero", mock_pool, sample_config)


class TestKillProcess:
    """Tests for kill_process."""

    def test_happy_path(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("", "", 0)
        result = kill_process("3090.zero", 12345, mock_pool, sample_config)
        assert result == {"killed": True, "host": "3090.zero", "pid": 12345}

    def test_kill_failure_raises(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("", "No such process", 1)
        with pytest.raises(SSHError, match="Failed to kill"):
            kill_process("3090.zero", 99999, mock_pool, sample_config)
