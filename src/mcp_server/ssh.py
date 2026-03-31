"""
SSH client wrapper for the MCP homelab server.

Provides a Paramiko-based SSH client with automatic key type detection
(Ed25519 / RSA) and a connection pool for reusing SSH sessions across
multiple tool invocations.
"""

import os

import paramiko


class SSHError(Exception):
    """Raised when an SSH operation fails."""
    pass


class SSHClient:
    """Paramiko SSH client wrapper with auto key detection and SFTP support.

    Connects on initialization using Ed25519 key (preferred) with RSA fallback.
    Supports use as a context manager for automatic cleanup.
    """

    def __init__(self, hostname: str, username: str, key_path: str, timeout: int = 15):
        """Initialize and connect the SSH client.

        Args:
            hostname: Remote host to connect to.
            username: SSH username.
            key_path: Path to the private key file (~ expanded automatically).
            timeout: Connection timeout in seconds.

        Raises:
            SSHError: If the connection cannot be established.
        """
        self.hostname = hostname
        self.username = username
        self.key_path = os.path.expanduser(key_path)
        self.timeout = timeout
        self._client = paramiko.SSHClient()
        self._client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self._connect()

    def _load_key(self) -> paramiko.PKey:
        """Load the private key, trying Ed25519 first then RSA.

        Returns:
            The loaded paramiko key object.

        Raises:
            SSHError: If the key cannot be loaded with either format.
        """
        try:
            return paramiko.Ed25519Key.from_private_key_file(self.key_path)
        except (paramiko.SSHException, ValueError, FileNotFoundError):
            pass
        try:
            return paramiko.RSAKey.from_private_key_file(self.key_path)
        except Exception as exc:
            raise SSHError(f"Cannot load SSH key {self.key_path}: {exc}") from exc

    def _connect(self) -> None:
        """Establish the SSH connection.

        Raises:
            SSHError: If the connection fails.
        """
        try:
            key = self._load_key()
            self._client.connect(
                hostname=self.hostname,
                username=self.username,
                pkey=key,
                timeout=self.timeout,
            )
        except SSHError:
            raise
        except Exception as exc:
            raise SSHError(
                f"Failed to connect to {self.hostname}: {exc}"
            ) from exc

    @property
    def connected(self) -> bool:
        """Check if the SSH transport is active."""
        transport = self._client.get_transport()
        return transport is not None and transport.is_active()

    def run(self, command: str) -> tuple[str, str, int]:
        """Execute a command on the remote host.

        Args:
            command: The shell command to execute.

        Returns:
            A tuple of (stdout, stderr, exit_code).

        Raises:
            SSHError: If the channel fails to open.
        """
        try:
            stdin, stdout, stderr = self._client.exec_command(command)
            exit_code = stdout.channel.recv_exit_status()
            return (
                stdout.read().decode().strip(),
                stderr.read().decode().strip(),
                exit_code,
            )
        except Exception as exc:
            raise SSHError(f"Command failed on {self.hostname}: {exc}") from exc

    def get_file(self, remote_path: str) -> bytes:
        """Fetch file contents via SFTP.

        Args:
            remote_path: Path to the file on the remote host.

        Returns:
            The file contents as bytes.

        Raises:
            SSHError: If the file does not exist or SFTP fails.
        """
        try:
            sftp = self._client.open_sftp()
            try:
                with sftp.open(remote_path, "rb") as f:
                    return f.read()
            finally:
                sftp.close()
        except Exception as exc:
            raise SSHError(
                f"SFTP failed for {remote_path} on {self.hostname}: {exc}"
            ) from exc

    def close(self) -> None:
        """Close the underlying SSH connection."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class SSHClientPool:
    """Connection pool that caches SSHClient instances by hostname.

    Reuses existing connections when still active, creates new ones otherwise.
    """

    def __init__(self):
        """Initialize an empty connection pool."""
        self._clients: dict[str, SSHClient] = {}

    def get(self, hostname: str, username: str, key_path: str, timeout: int = 15) -> SSHClient:
        """Get or create an SSHClient for the given hostname.

        Args:
            hostname: Remote host to connect to.
            username: SSH username.
            key_path: Path to the private key file.
            timeout: Connection timeout in seconds.

        Returns:
            A connected SSHClient instance.
        """
        if hostname in self._clients and self._clients[hostname].connected:
            return self._clients[hostname]
        client = SSHClient(hostname, username, key_path, timeout)
        self._clients[hostname] = client
        return client

    def close_all(self) -> None:
        """Close all cached SSH connections."""
        for client in self._clients.values():
            client.close()
        self._clients.clear()
