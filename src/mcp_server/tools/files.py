"""
File management tools for the MCP homelab server.

Provides tools to list output files, tail service logs, and pull files
from remote hosts via SFTP.
"""

import os

from src.mcp_server.ssh import SSHClientPool


SERVICE_LOG_COMMANDS = {
    "comfyui": "journalctl -u comfyui -n 100 --no-pager",
    "a1111": "journalctl -u a1111 -n 100 --no-pager",
    "ollama": None,
}


def list_outputs(host: str, directory: str, pool: SSHClientPool, config: dict) -> list[dict]:
    """List the 50 most recent files in a remote directory.

    Args:
        host: Hostname to connect to.
        directory: Remote directory path to list.
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        List of dicts with name, size, and modified for each file.
    """
    client = pool.get(
        host,
        config["ssh"]["username"],
        config["ssh"]["key_path"],
        config["ssh"]["timeout"],
    )
    stdout, _, _ = client.run(f'ls -lt --time-style=iso "{directory}" | head -50')
    results = []
    for line in stdout.strip().split("\n"):
        if not line.strip() or line.startswith("total"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        name = " ".join(parts[6:])
        size = parts[4]
        modified = parts[5]
        results.append({"name": name, "size": size, "modified": modified})
    return results


def tail_log(host: str, service: str, pool: SSHClientPool, config: dict) -> str:
    """Tail the last 100 lines of a service log on a remote host.

    For systemd services, uses journalctl. For Ollama, tries journalctl first
    then falls back to ~/.ollama/logs/server.log.

    Args:
        host: Hostname to connect to.
        service: Service name ('comfyui', 'a1111', or 'ollama').
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        The raw log text.

    Raises:
        ValueError: If the service name is not recognized.
    """
    if service not in SERVICE_LOG_COMMANDS:
        raise ValueError(
            f"Unknown service '{service}'. Valid: {list(SERVICE_LOG_COMMANDS.keys())}"
        )

    client = pool.get(
        host,
        config["ssh"]["username"],
        config["ssh"]["key_path"],
        config["ssh"]["timeout"],
    )

    if service != "ollama":
        stdout, _, _ = client.run(SERVICE_LOG_COMMANDS[service])
        return stdout

    # Ollama: try journalctl first, then fallback
    stdout, _, exit_code = client.run("journalctl -u ollama -n 100 --no-pager")
    if exit_code == 0 and stdout.strip():
        return stdout

    stdout2, _, exit_code2 = client.run(
        "cat ~/.ollama/logs/server.log 2>/dev/null | tail -n 100"
    )
    if exit_code2 == 0 and stdout2.strip():
        return stdout2

    return (
        "Could not locate Ollama logs. "
        "Tried journalctl and ~/.ollama/logs/server.log"
    )


def scp_pull(
    host: str,
    remote_path: str,
    local_path: str,
    pool: SSHClientPool,
    config: dict,
) -> dict:
    """Pull a file from a remote host to the local filesystem.

    Args:
        host: Hostname to connect to.
        remote_path: Path to the file on the remote host.
        local_path: Local destination path.
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        Dict with pulled status, host, paths, and byte count.
    """
    client = pool.get(
        host,
        config["ssh"]["username"],
        config["ssh"]["key_path"],
        config["ssh"]["timeout"],
    )
    data = client.get_file(remote_path)
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    with open(local_path, "wb") as f:
        f.write(data)
    return {
        "pulled": True,
        "host": host,
        "remote_path": remote_path,
        "local_path": local_path,
        "bytes": len(data),
    }
