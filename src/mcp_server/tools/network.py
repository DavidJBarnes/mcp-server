"""
Network tools for the MCP homelab server.

Provides tools to check ZeroTier peer status and ping all configured
homelab hosts for connectivity monitoring.
"""

from concurrent.futures import ThreadPoolExecutor

from src.mcp_server.ssh import SSHClientPool, SSHError


def zt_status(pool: SSHClientPool, config: dict) -> list[dict]:
    """Get ZeroTier peer status from a homelab node.

    Tries 2070.zero first, falls back to 3090.zero if unreachable.

    Args:
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        List of dicts with address, ip, latency_ms, and online status for each peer.
    """
    ssh_cfg = config["ssh"]
    hosts_to_try = [
        config["hosts"]["2070"]["hostname"],
        config["hosts"]["3090"]["hostname"],
    ]

    stdout = None
    for host in hosts_to_try:
        try:
            client = pool.get(host, ssh_cfg["username"], ssh_cfg["key_path"], ssh_cfg["timeout"])
            stdout, _, exit_code = client.run("zerotier-cli peers")
            if exit_code == 0:
                break
            stdout = None
        except SSHError:
            continue

    if not stdout:
        return []

    lines = stdout.strip().split("\n")
    results = []
    for line in lines[1:]:  # skip header
        parts = line.split()
        if len(parts) < 5:
            continue
        address = parts[0]
        role = parts[2]
        latency_str = parts[3]
        ip = parts[-1] if len(parts) > 5 else ""

        try:
            latency = float(latency_str)
            if latency == -1:
                latency = None
                online = False
            else:
                online = role in ("LEAF", "PLANET")
        except (ValueError, IndexError):
            latency = None
            online = False

        results.append({
            "address": address,
            "ip": ip,
            "latency_ms": latency,
            "online": online,
        })
    return results


def ping_hosts(pool: SSHClientPool, config: dict) -> dict:
    """Check connectivity to all configured homelab hosts.

    Runs SSH echo commands in parallel using a thread pool.

    Args:
        pool: SSH connection pool.
        config: Loaded configuration dictionary.

    Returns:
        Dict mapping each hostname to a boolean reachability status.
    """
    ssh_cfg = config["ssh"]
    hostnames = [h["hostname"] for h in config["hosts"].values()]

    def _check(hostname: str) -> tuple[str, bool]:
        try:
            client = pool.get(
                hostname,
                ssh_cfg["username"],
                ssh_cfg["key_path"],
                ssh_cfg["timeout"],
            )
            stdout, _, exit_code = client.run("echo ok")
            return hostname, exit_code == 0 and stdout.strip() == "ok"
        except SSHError:
            return hostname, False

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(_check, h) for h in hostnames]
        results = {}
        for f in futures:
            hostname, reachable = f.result()
            results[hostname] = reachable
    return results
