"""Tests for src.mcp_server.ssh module."""

from unittest.mock import MagicMock, patch, PropertyMock

import paramiko
import pytest

from src.mcp_server.ssh import SSHClient, SSHClientPool, SSHError


class TestSSHClient:
    """Tests for SSHClient."""

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_connect_ed25519(self, mock_ed25519, mock_client_cls):
        mock_key = MagicMock()
        mock_ed25519.return_value = mock_key
        client = SSHClient("host", "user", "/tmp/key", 10)
        mock_client_cls.return_value.connect.assert_called_once_with(
            hostname="host", username="user", pkey=mock_key, timeout=10,
        )

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.RSAKey.from_private_key_file")
    @patch(
        "src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file",
        side_effect=paramiko.SSHException("not ed25519"),
    )
    def test_connect_rsa_fallback(self, mock_ed25519, mock_rsa, mock_client_cls):
        mock_key = MagicMock()
        mock_rsa.return_value = mock_key
        client = SSHClient("host", "user", "/tmp/key")
        mock_client_cls.return_value.connect.assert_called_once()

    @patch(
        "src.mcp_server.ssh.paramiko.RSAKey.from_private_key_file",
        side_effect=Exception("bad key"),
    )
    @patch(
        "src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file",
        side_effect=paramiko.SSHException("not ed25519"),
    )
    def test_load_key_failure_raises(self, mock_ed25519, mock_rsa):
        with pytest.raises(SSHError, match="Cannot load SSH key"):
            SSHClient("host", "user", "/tmp/key")

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_connect_failure_raises(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        mock_client_cls.return_value.connect.side_effect = Exception("timeout")
        with pytest.raises(SSHError, match="Failed to connect"):
            SSHClient("host", "user", "/tmp/key")

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_run_success(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        mock_paramiko = mock_client_cls.return_value
        mock_stdout = MagicMock()
        mock_stdout.read.return_value = b"hello\n"
        mock_stdout.channel.recv_exit_status.return_value = 0
        mock_stderr = MagicMock()
        mock_stderr.read.return_value = b""
        mock_paramiko.exec_command.return_value = (MagicMock(), mock_stdout, mock_stderr)

        client = SSHClient("host", "user", "/tmp/key")
        stdout, stderr, code = client.run("echo hello")
        assert stdout == "hello"
        assert code == 0

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_run_failure_raises(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        mock_paramiko = mock_client_cls.return_value
        mock_paramiko.exec_command.side_effect = Exception("channel error")

        client = SSHClient("host", "user", "/tmp/key")
        with pytest.raises(SSHError, match="Command failed"):
            client.run("bad command")

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_get_file_success(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        mock_sftp = MagicMock()
        mock_file = MagicMock()
        mock_file.read.return_value = b"file data"
        mock_file.__enter__ = MagicMock(return_value=mock_file)
        mock_file.__exit__ = MagicMock(return_value=False)
        mock_sftp.open.return_value = mock_file
        mock_client_cls.return_value.open_sftp.return_value = mock_sftp

        client = SSHClient("host", "user", "/tmp/key")
        data = client.get_file("/remote/file")
        assert data == b"file data"
        mock_sftp.close.assert_called_once()

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_get_file_failure_raises(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        mock_client_cls.return_value.open_sftp.side_effect = Exception("sftp error")

        client = SSHClient("host", "user", "/tmp/key")
        with pytest.raises(SSHError, match="SFTP failed"):
            client.get_file("/remote/file")

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_connected_property(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        mock_transport = MagicMock()
        mock_transport.is_active.return_value = True
        mock_client_cls.return_value.get_transport.return_value = mock_transport

        client = SSHClient("host", "user", "/tmp/key")
        assert client.connected is True

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_connected_no_transport(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        mock_client_cls.return_value.get_transport.return_value = None

        client = SSHClient("host", "user", "/tmp/key")
        assert client.connected is False

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_close(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        client = SSHClient("host", "user", "/tmp/key")
        client.close()
        mock_client_cls.return_value.close.assert_called_once()

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_context_manager(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        with SSHClient("host", "user", "/tmp/key") as client:
            pass
        mock_client_cls.return_value.close.assert_called_once()

    @patch("src.mcp_server.ssh.paramiko.SSHClient")
    @patch("src.mcp_server.ssh.paramiko.Ed25519Key.from_private_key_file")
    def test_tilde_expansion(self, mock_ed25519, mock_client_cls):
        mock_ed25519.return_value = MagicMock()
        client = SSHClient("host", "user", "~/test_key")
        assert "~" not in client.key_path


class TestSSHClientPool:
    """Tests for SSHClientPool."""

    @patch("src.mcp_server.ssh.SSHClient")
    def test_get_creates_new(self, mock_cls):
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance
        pool = SSHClientPool()
        client = pool.get("host", "user", "/key", 10)
        assert client is mock_instance

    @patch("src.mcp_server.ssh.SSHClient")
    def test_get_reuses_connected(self, mock_cls):
        mock_instance = MagicMock()
        mock_instance.connected = True
        mock_cls.return_value = mock_instance
        pool = SSHClientPool()
        c1 = pool.get("host", "user", "/key", 10)
        c2 = pool.get("host", "user", "/key", 10)
        assert c1 is c2
        assert mock_cls.call_count == 1

    @patch("src.mcp_server.ssh.SSHClient")
    def test_get_reconnects_disconnected(self, mock_cls):
        disconnected = MagicMock()
        disconnected.connected = False
        reconnected = MagicMock()
        reconnected.connected = True
        mock_cls.side_effect = [disconnected, reconnected]
        pool = SSHClientPool()
        c1 = pool.get("host", "user", "/key", 10)
        c2 = pool.get("host", "user", "/key", 10)
        assert c2 is reconnected
        assert mock_cls.call_count == 2

    @patch("src.mcp_server.ssh.SSHClient")
    def test_close_all(self, mock_cls):
        m1 = MagicMock()
        m1.connected = True
        m2 = MagicMock()
        m2.connected = True
        mock_cls.side_effect = [m1, m2]
        pool = SSHClientPool()
        pool.get("host1", "user", "/key", 10)
        pool.get("host2", "user", "/key", 10)
        pool.close_all()
        m1.close.assert_called_once()
        m2.close.assert_called_once()
        assert pool._clients == {}
