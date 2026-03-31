"""
Configuration loader for the MCP homelab server.

Loads host topology, SSH settings, service URLs, and remote paths from
config.yaml. All tilde (~) references in paths are expanded at load time.
"""

import os

import yaml


class ConfigError(Exception):
    """Raised when a configuration key is missing or invalid."""
    pass


def _expand_tildes(obj: object) -> object:
    """Recursively expand ~ in all string values within a nested dict/list."""
    if isinstance(obj, str):
        return os.path.expanduser(obj)
    if isinstance(obj, dict):
        return {k: _expand_tildes(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_tildes(item) for item in obj]
    return obj


def load_config(path: str = "config.yaml") -> dict:
    """Load and return the parsed YAML configuration.

    Expands ~ in all path values after loading.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        The parsed configuration dictionary with tildes expanded.

    Raises:
        ConfigError: If the file cannot be read or parsed.
    """
    try:
        with open(path) as f:
            raw = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to load config from {path}: {exc}") from exc
    return _expand_tildes(raw)


def get_host(config: dict, alias: str) -> dict:
    """Return the host entry for the given alias.

    Args:
        config: The loaded configuration dictionary.
        alias: Host alias (e.g. '3090', '2070', 'pi').

    Returns:
        The host configuration dictionary.

    Raises:
        ConfigError: If the alias is not found in config.
    """
    try:
        return config["hosts"][alias]
    except KeyError:
        raise ConfigError(f"Host alias '{alias}' not found in config")


def get_service_url(config: dict, host_alias: str, service: str) -> str:
    """Return the base_url for a named service on the given host.

    Args:
        config: The loaded configuration dictionary.
        host_alias: Host alias (e.g. '3090', '2070').
        service: Service name (e.g. 'comfyui', 'ollama').

    Returns:
        The base URL string for the service.

    Raises:
        ConfigError: If the host or service is not found.
    """
    host = get_host(config, host_alias)
    try:
        return host["services"][service]["base_url"]
    except KeyError:
        raise ConfigError(
            f"Service '{service}' not found on host '{host_alias}'"
        )


def get_path(config: dict, key: str) -> str:
    """Return a path value from the config paths section.

    Args:
        config: The loaded configuration dictionary.
        key: The path key (e.g. 'comfyui_output').

    Returns:
        The expanded path string.

    Raises:
        ConfigError: If the key is not found.
    """
    try:
        return config["paths"][key]
    except KeyError:
        raise ConfigError(f"Path key '{key}' not found in config")
