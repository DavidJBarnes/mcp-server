"""Tests for src.mcp_server.tools.pipeline module."""

import pytest

from src.mcp_server.tools.pipeline import caption_image, generate_video_prompt


class TestCaptionImage:
    """Tests for caption_image."""

    def test_happy_path(self, sample_config, mocker):
        mock_generate = mocker.patch(
            "src.mcp_server.tools.pipeline.ollama_generate",
            return_value="A woman standing in a sunlit garden",
        )
        result = caption_image("base64imagedata", sample_config)
        assert result == "A woman standing in a sunlit garden"
        mock_generate.assert_called_once()
        call_args = mock_generate.call_args
        assert call_args[0][0] == "2070.zero"
        assert call_args[0][1] == "huihui_ai/qwen2.5-vl-abliterated:7b"
        assert "Describe this image" in call_args[0][2]
        assert call_args[1]["images"] == ["base64imagedata"]

    def test_config_model_propagation(self, sample_config, mocker):
        mock_generate = mocker.patch(
            "src.mcp_server.tools.pipeline.ollama_generate",
            return_value="caption",
        )
        caption_image("img", sample_config)
        model = mock_generate.call_args[0][1]
        assert model == sample_config["hosts"]["2070"]["services"]["ollama"]["caption_model"]

    def test_ollama_error_propagates(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.pipeline.ollama_generate",
            side_effect=Exception("Ollama error"),
        )
        with pytest.raises(Exception, match="Ollama error"):
            caption_image("img", sample_config)


class TestGenerateVideoPrompt:
    """Tests for generate_video_prompt."""

    def test_happy_path(self, sample_config, mocker):
        mock_generate = mocker.patch(
            "src.mcp_server.tools.pipeline.ollama_generate",
            return_value="Camera slowly pans across the garden",
        )
        result = generate_video_prompt("A garden scene", sample_config)
        assert result == "Camera slowly pans across the garden"
        call_args = mock_generate.call_args
        assert call_args[0][0] == "2070.zero"
        assert call_args[0][1] == "dolphin-mistral:7b"
        assert "A garden scene" in call_args[0][2]
        assert "Wan2.2" in call_args[0][2]

    def test_config_model_propagation(self, sample_config, mocker):
        mock_generate = mocker.patch(
            "src.mcp_server.tools.pipeline.ollama_generate",
            return_value="prompt",
        )
        generate_video_prompt("caption", sample_config)
        model = mock_generate.call_args[0][1]
        assert model == sample_config["hosts"]["2070"]["services"]["ollama"]["prompt_model"]

    def test_ollama_error_propagates(self, sample_config, mocker):
        mocker.patch(
            "src.mcp_server.tools.pipeline.ollama_generate",
            side_effect=Exception("timeout"),
        )
        with pytest.raises(Exception, match="timeout"):
            generate_video_prompt("caption", sample_config)
