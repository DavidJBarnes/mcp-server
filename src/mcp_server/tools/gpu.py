"""
GPU and system monitoring tools.

Provides tools to query GPU status via nvidia-smi, system load (CPU, RAM, disk),
and process management on remote homelab hosts over SSH.
"""

from src.mcp_server.config import get_host
from src.mcp_server.ssh import SSHClientPool


def _get_ssh(host: str, pool: SSHClientPool, config: dict):
    """Get an SSH client for the given host alias or hostname."""
    # Resolve hostname from config hosts
    for alias, host_cfg in config["hosts"].items():
        if host_cfg["hostname"] == host:
            return pool.get(
                host,
                config["ssh"]["username"],
                config["ssh"]["key_path"],
                config["ssh"]["timeout"],
            )
    raise ValueError(f"Unknown host: {host}")


def gpu_status(host: str, pool: SSHClientPool, config: dict) -> dict:
    """Get GPU VRAM usage, temperature, utilization, and running processes.

    Args:
        host: Hostname (e.g. '3090.zero' or '2070.zero').
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        Dict with gpu name, VRAM used/total, temperature, utilization, and processes.
    """
    client = _get_ssh(host, pool, config)

    stdout, _, _ = client.run(
        "nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu "
        "--format=csv,noheader,nounits"
    )
    parts = [p.strip() for p in stdout.split(",")]
    gpu_name = parts[0]
    vram_used = int(parts[1])
    vram_total = int(parts[2])
    temp = int(parts[3])
    util = int(parts[4])

    stdout2, _, _ = client.run(
        "nvidia-smi --query-compute-apps=pid,name,used_memory "
        "--format=csv,noheader,nounits"
    )
    processes = []
    if stdout2.strip():
        for line in stdout2.strip().split("\n"):
            pparts = [p.strip() for p in line.split(",")]
            processes.append({
                "pid": int(pparts[0]),
                "name": pparts[1],
                "vram_mb": int(pparts[2]),
            })

    return {
        "host": host,
        "gpu": gpu_name,
        "vram_used_mb": vram_used,
        "vram_total_mb": vram_total,
        "temp_c": temp,
        "utilization_pct": util,
        "processes": processes,
    }


def system_load(host: str, pool: SSHClientPool, config: dict) -> dict:
    """Get CPU, RAM, and disk usage for a remote host.

    Args:
        host: Hostname (e.g. '3090.zero').
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        Dict with cpu_pct, ram_used/total, disk_used/total/pct.
    """
    client = _get_ssh(host, pool, config)

    cpu_out, _, _ = client.run('top -bn1 | grep "Cpu(s)"')
    # Example: %Cpu(s):  57.7 us,  2.3 sy,  0.0 ni, 40.0 id, ...
    for part in cpu_out.split(","):
        if "id" in part:
            idle = float(part.strip().split()[0])
            break
    cpu_pct = round(100.0 - idle, 1)

    ram_out, _, _ = client.run("free -m")
    # Mem:   32768   12288   ...
    for line in ram_out.split("\n"):
        if line.startswith("Mem:"):
            ram_parts = line.split()
            ram_total = int(ram_parts[1])
            ram_used = int(ram_parts[2])
            break

    disk_out, _, _ = client.run("df -h /home")
    # /dev/sda1  3.6T  1.2T  2.4T  33% /home
    disk_line = disk_out.strip().split("\n")[-1]
    disk_parts = disk_line.split()
    disk_total = disk_parts[1]
    disk_used = disk_parts[2]
    disk_pct = int(disk_parts[4].rstrip("%"))

    return {
        "host": host,
        "cpu_pct": cpu_pct,
        "ram_used_mb": ram_used,
        "ram_total_mb": ram_total,
        "disk_used": disk_used,
        "disk_total": disk_total,
        "disk_pct": disk_pct,
    }


def kill_process(host: str, pid: int, pool: SSHClientPool, config: dict) -> dict:
    """Kill a process by PID on a remote host.

    Args:
        host: Hostname (e.g. '3090.zero').
        pid: Process ID to kill.
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        Dict confirming the kill with host and pid.

    Raises:
        SSHError: If the kill command fails.
    """
    client = _get_ssh(host, pool, config)
    _, stderr, exit_code = client.run(f"kill -9 {pid}")
    if exit_code != 0:
        from src.mcp_server.ssh import SSHError
        raise SSHError(f"Failed to kill PID {pid} on {host}: {stderr}")
    return {"killed": True, "host": host, "pid": pid}
