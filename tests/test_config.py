"""Tests for src.mcp_server.config module."""

import os
from unittest.mock import mock_open, patch

import pytest
import yaml

from src.mcp_server.config import (
    ConfigError,
    _expand_tildes,
    get_host,
    get_path,
    get_service_url,
    load_config,
)


class TestExpandTildes:
    """Tests for _expand_tildes helper."""

    def test_expands_string_with_tilde(self):
        result = _expand_tildes("~/test")
        assert result == os.path.expanduser("~/test")

    def test_string_without_tilde_unchanged(self):
        assert _expand_tildes("/absolute/path") == "/absolute/path"

    def test_expands_in_dict(self):
        result = _expand_tildes({"key": "~/val"})
        assert result == {"key": os.path.expanduser("~/val")}

    def test_expands_in_list(self):
        result = _expand_tildes(["~/a", "~/b"])
        assert [os.path.expanduser("~/a"), os.path.expanduser("~/b")] == result

    def test_non_string_passthrough(self):
        assert _expand_tildes(42) == 42
        assert _expand_tildes(None) is None
        assert _expand_tildes(True) is True

    def test_nested_dict_and_list(self):
        data = {"a": [{"b": "~/c"}]}
        result = _expand_tildes(data)
        assert result["a"][0]["b"] == os.path.expanduser("~/c")


class TestLoadConfig:
    """Tests for load_config."""

    def test_load_valid_yaml(self, tmp_path):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("ssh:\n  key_path: '~/.ssh/id_ed25519'\n")
        result = load_config(str(cfg_file))
        assert result["ssh"]["key_path"] == os.path.expanduser("~/.ssh/id_ed25519")

    def test_load_missing_file_raises(self):
        with pytest.raises(ConfigError, match="Failed to load config"):
            load_config("/nonexistent/path.yaml")

    def test_load_invalid_yaml_raises(self, tmp_path):
        cfg_file = tmp_path / "bad.yaml"
        cfg_file.write_text("{{invalid yaml")
        with pytest.raises(ConfigError, match="Failed to load config"):
            load_config(str(cfg_file))


class TestGetHost:
    """Tests for get_host."""

    def test_valid_alias(self, sample_config):
        host = get_host(sample_config, "3090")
        assert host["hostname"] == "3090.zero"

    def test_invalid_alias_raises(self, sample_config):
        with pytest.raises(ConfigError, match="not found"):
            get_host(sample_config, "nonexistent")


class TestGetServiceUrl:
    """Tests for get_service_url."""

    def test_valid_service(self, sample_config):
        url = get_service_url(sample_config, "3090", "comfyui")
        assert url == "http://3090.zero:8188"

    def test_invalid_host_raises(self, sample_config):
        with pytest.raises(ConfigError, match="not found"):
            get_service_url(sample_config, "nonexistent", "comfyui")

    def test_invalid_service_raises(self, sample_config):
        with pytest.raises(ConfigError, match="not found"):
            get_service_url(sample_config, "3090", "nonexistent")


class TestGetPath:
    """Tests for get_path."""

    def test_valid_key(self, sample_config):
        path = get_path(sample_config, "comfyui_output")
        assert "ComfyUI/output" in path

    def test_invalid_key_raises(self, sample_config):
        with pytest.raises(ConfigError, match="not found"):
            get_path(sample_config, "nonexistent")
