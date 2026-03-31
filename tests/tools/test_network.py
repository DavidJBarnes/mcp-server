"""Tests for src.mcp_server.tools.network module."""

import pytest

from src.mcp_server.ssh import SSHError
from src.mcp_server.tools.network import ping_hosts, zt_status


ZT_PEERS_OUTPUT = """<ztaddr>   <ver>  <role>  <lat> <link>   <lastTX> <lastRX> <path>
abc1234567 1.12.2 LEAF      42 DIRECT   1234     5678     1.2.3.4/9993
def7890123 -      PLANET    -1 DIRECT   1234     5678     5.6.7.8/9993
ghi4561234 1.12.2 LEAF       8 DIRECT   1234     5678     9.10.11.12/9993"""


class TestZtStatus:
    """Tests for zt_status."""

    def test_happy_path(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = (ZT_PEERS_OUTPUT, "", 0)
        result = zt_status(mock_pool, sample_config)
        assert len(result) == 3
        assert result[0]["address"] == "abc1234567"
        assert result[0]["latency_ms"] == 42.0
        assert result[0]["online"] is True
        # PLANET with -1 latency
        assert result[1]["latency_ms"] is None
        assert result[1]["online"] is False
        # LEAF with latency 8
        assert result[2]["online"] is True
        assert result[2]["latency_ms"] == 8.0

    def test_primary_host_fails_fallback(self, mock_pool, sample_config):
        call_count = 0

        def side_effect(hostname, username, key_path, timeout):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise SSHError("2070 unreachable")
            mock_client = pytest.importorskip("unittest.mock").MagicMock()
            mock_client.run.return_value = (ZT_PEERS_OUTPUT, "", 0)
            return mock_client

        mock_pool.get.side_effect = side_effect
        result = zt_status(mock_pool, sample_config)
        assert len(result) == 3

    def test_all_hosts_fail(self, mock_pool, sample_config):
        mock_pool.get.side_effect = SSHError("all down")
        result = zt_status(mock_pool, sample_config)
        assert result == []

    def test_command_fails_tries_next(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("", "error", 1)
        # Both hosts return non-zero, but second host also fails
        result = zt_status(mock_pool, sample_config)
        assert result == []

    def test_short_line_skipped(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = (
            "header line\nshort", "", 0
        )
        result = zt_status(mock_pool, sample_config)
        assert result == []

    def test_non_numeric_latency(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = (
            "header\nabc1234567 1.12.2 LEAF badval DIRECT 1 2 1.2.3.4/9993",
            "", 0
        )
        result = zt_status(mock_pool, sample_config)
        assert len(result) == 1
        assert result[0]["latency_ms"] is None
        assert result[0]["online"] is False


class TestPingHosts:
    """Tests for ping_hosts."""

    def test_all_reachable(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("ok", "", 0)
        result = ping_hosts(mock_pool, sample_config)
        assert result == {
            "3090.zero": True,
            "2070.zero": True,
            "dns.zero": True,
        }

    def test_one_unreachable(self, mock_pool, sample_config):
        call_count = 0

        def get_side_effect(hostname, username, key_path, timeout):
            nonlocal call_count
            call_count += 1
            if hostname == "dns.zero":
                raise SSHError("unreachable")
            mock_client = pytest.importorskip("unittest.mock").MagicMock()
            mock_client.run.return_value = ("ok", "", 0)
            return mock_client

        mock_pool.get.side_effect = get_side_effect
        result = ping_hosts(mock_pool, sample_config)
        assert result["3090.zero"] is True
        assert result["2070.zero"] is True
        assert result["dns.zero"] is False

    def test_bad_echo_response(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("not ok", "", 0)
        result = ping_hosts(mock_pool, sample_config)
        assert all(v is False for v in result.values())

    def test_nonzero_exit_code(self, mock_pool, mock_ssh, sample_config):
        mock_ssh.run.return_value = ("ok", "", 1)
        result = ping_hosts(mock_pool, sample_config)
        assert all(v is False for v in result.values())
