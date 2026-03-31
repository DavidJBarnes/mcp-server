"""
Video pipeline tools for the MCP homelab server.

Provides image captioning and video prompt generation using Ollama models
on 2070.zero. These tools form the pre-processing pipeline for video generation.
"""

from src.mcp_server.tools.ollama import ollama_generate


def caption_image(image_path: str, config: dict) -> str:
    """Generate a detailed caption for an image using the vision model.

    Calls Ollama on 2070.zero with the configured caption model to describe
    the image for downstream video prompt generation.

    Args:
        image_path: Base64-encoded image string to caption.
        config: Loaded configuration dictionary.

    Returns:
        The generated caption string.
    """
    caption_model = config["hosts"]["2070"]["services"]["ollama"]["caption_model"]
    prompt = (
        "Describe this image in detail for use as a video generation prompt. "
        "Focus on subject, pose, expression, lighting, setting, and visual style. "
        "Be specific and concrete."
    )
    return ollama_generate(
        "2070.zero",
        caption_model,
        prompt,
        config,
        images=[image_path],
    )


def generate_video_prompt(caption: str, config: dict) -> str:
    """Convert an image caption into a cinematic video generation prompt.

    Calls Ollama on 2070.zero with the configured prompt model to transform
    a caption into a motion-focused video generation prompt for Wan2.2.

    Args:
        caption: The image caption to convert.
        config: Loaded configuration dictionary.

    Returns:
        The generated video prompt string.
    """
    prompt_model = config["hosts"]["2070"]["services"]["ollama"]["prompt_model"]
    prompt = (
        "Convert the following image description into a cinematic video generation "
        "prompt for Wan2.2. The prompt should describe motion, camera movement, "
        "lighting changes, and scene atmosphere. Keep it under 200 words. "
        f"Description: {caption}"
    )
    return ollama_generate(
        "2070.zero",
        prompt_model,
        prompt,
        config,
    )
