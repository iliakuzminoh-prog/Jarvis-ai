from __future__ import annotations

import base64
import json
import struct
import urllib.error
import zlib
from unittest.mock import patch

import pytest

from brain.agent import AgentConfig, ToolRegistry
from brain.image_generation import (
    ImageGenerationError,
    ImageGenerationTools,
    OpenAIImageGenerator,
    build_image_tool,
    inspect_png,
)
from brain.workspace import WorkspaceTools, WorkspaceViolation


def png_chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def valid_png(width=1, height=1) -> bytes:
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    # RGBA, one scanline with filter type 0 and four zero-valued channels.
    pixels = b"\x00" + (b"\x00\x00\x00\xff" * width)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(pixels))
        + png_chunk(b"IEND", b"")
    )


class FakeResponse:
    def __init__(self, value):
        self.body = json.dumps(value).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        return self.body[:size] if size >= 0 else self.body


class FakeOpener:
    def __init__(self, result, callback=None):
        self.result = result
        self.callback = callback
        self.calls = 0

    def open(self, request, timeout):
        self.calls += 1
        if self.callback:
            self.callback(request, timeout)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def make_generator(**kwargs):
    return OpenAIImageGenerator(
        api_key="private-image-api-key",
        model="image-test-model",
        **kwargs,
    )


def test_generates_actual_png_bytes_from_openai_images_response():
    image = valid_png(320, 240)
    captured = {}

    def inspect_request(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = {
            key.lower(): value for key, value in request.header_items()
        }
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout

    response = {
        "data": [
            {
                "b64_json": base64.b64encode(image).decode("ascii"),
                "revised_prompt": "A polished landscape illustration.",
            }
        ]
    }
    opener = FakeOpener(FakeResponse(response), callback=inspect_request)
    generator = make_generator()
    with patch("urllib.request.build_opener", return_value=opener):
        result = generator.generate(
            {
                "prompt": "A detailed, calm landscape in cinematic painterly style.",
                "size": "1536x1024",
                "quality": "high",
                "background": "opaque",
            }
        )

    assert captured["url"] == "https://api.openai.com/v1/images/generations"
    assert captured["headers"]["authorization"] == "Bearer private-image-api-key"
    assert "private-image-api-key" not in captured["url"]
    assert captured["timeout"] == 180
    assert captured["body"] == {
        "model": "image-test-model",
        "prompt": "A detailed, calm landscape in cinematic painterly style.",
        "n": 1,
        "size": "1536x1024",
        "quality": "high",
        "background": "opaque",
        "output_format": "png",
    }
    assert result["image_bytes"] == image
    assert result["width"] == 320
    assert result["height"] == 240
    assert result["revised_prompt"] == "A polished landscape illustration."


def test_saves_png_as_real_workspace_file_and_registers_tool(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace")
    png = valid_png(16, 16)

    class StubGenerator:
        model = "stub-image-model"

        def generate(self, _arguments):
            dimensions = inspect_png(png)
            return {
                "image_bytes": png,
                **dimensions,
                "model": self.model,
                "revised_prompt": None,
            }

    tools = ImageGenerationTools(workspace, StubGenerator())
    registry = ToolRegistry()
    tools.register(registry)
    assert registry.names() == ("generate_image",)

    result = registry.execute(
        "generate_image",
        {
            "prompt": "A beautiful original geometric illustration.",
            "path": "images/geometry.png",
        },
    )
    output = workspace.root / "images" / "geometry.png"
    assert result.ok is True
    assert output.read_bytes() == png
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert result.data["format"] == "png"
    assert result.data["width"] == 16
    assert result.data["height"] == 16
    assert result.data["bytes_written"] == len(png)


def test_image_tool_refuses_overwrite_without_explicit_permission(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace")
    existing = workspace.root / "already.png"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(valid_png())

    class NeverCallGenerator:
        def generate(self, _arguments):
            raise AssertionError("Should not spend an image-generation request")

    tools = ImageGenerationTools(workspace, NeverCallGenerator())
    with pytest.raises(WorkspaceViolation, match="overwrite=true"):
        tools.create_image(
            {
                "prompt": "A detailed original illustration.",
                "path": "already.png",
            }
        )


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"prompt": "", "path": "x.png"},
        {"prompt": "A valid prompt", "path": "x.jpg"},
        {"prompt": "A valid prompt", "path": "x.png", "size": ["1024x1024"]},
        {"prompt": "A valid prompt", "path": "x.png", "quality": {}},
        {"prompt": "A valid prompt", "path": "x.png", "background": ["transparent"]},
    ],
)
def test_image_tool_rejects_invalid_arguments_before_provider_call(arguments):
    generator = make_generator()

    class NeverCallGenerator:
        def generate(self, _arguments):
            raise AssertionError("Invalid request reached the provider")

    tools = ImageGenerationTools(WorkspaceTools(__import__("pathlib").Path(".")), NeverCallGenerator())
    # The path is never resolved for invalid output extensions or arguments. Use
    # a temporary workspace for valid-looking paths in a separate parameter case.
    with pytest.raises((ValueError, WorkspaceViolation)):
        if arguments.get("path") == "x.png" and arguments.get("prompt"):
            generator._validate_arguments(arguments, generator.max_prompt_chars)
        else:
            tools.create_image(arguments)


def test_image_generation_refuses_provider_url_without_base64():
    generator = make_generator()
    opener = FakeOpener(FakeResponse({"data": [{"url": "https://untrusted.example.test/image.png"}]}))
    with patch("urllib.request.build_opener", return_value=opener):
        with pytest.raises(ImageGenerationError, match="URLs are not fetched"):
            generator.generate({"prompt": "A detailed original drawing."})
    assert opener.calls == 1


def test_image_generation_rejects_bad_base64_and_corrupt_png():
    generator = make_generator()
    for data in [
        {"b64_json": "!!!not-base64!!!"},
        {"b64_json": base64.b64encode(b"not an image").decode("ascii")},
    ]:
        opener = FakeOpener(FakeResponse({"data": [data]}))
        with patch("urllib.request.build_opener", return_value=opener):
            with pytest.raises(ImageGenerationError):
                generator.generate({"prompt": "A valid, detailed image prompt."})


def test_png_inspection_checks_crc_and_trailing_bytes():
    payload = valid_png()
    assert inspect_png(payload) == {"width": 1, "height": 1}

    corrupted = bytearray(payload)
    corrupted[-5] ^= 0xFF
    with pytest.raises(ImageGenerationError, match="integrity check"):
        inspect_png(bytes(corrupted))

    with pytest.raises(ImageGenerationError, match="trailing data"):
        inspect_png(payload + b"extra")


def test_png_inspection_rejects_extreme_dimensions():
    payload = valid_png(9_000, 1)
    with pytest.raises(ImageGenerationError, match="dimensions"):
        inspect_png(payload)


def test_image_provider_api_errors_are_sanitized_and_not_retried():
    error = urllib.error.HTTPError(
        "https://api.openai.com/v1/images/generations",
        429,
        "Too Many Requests",
        {},
        None,
    )
    opener = FakeOpener(error)
    secret = "private-image-api-key"
    generator = OpenAIImageGenerator(
        api_key=secret,
        model="image-test-model",
    )
    with patch("urllib.request.build_opener", return_value=opener):
        with pytest.raises(ImageGenerationError, match="HTTP 429") as caught:
            generator.generate({"prompt": "A beautiful original illustration."})
    assert opener.calls == 1
    assert secret not in str(caught.value)
    assert "api.openai.com" not in str(caught.value)


def test_image_provider_blocks_http_and_redirect_endpoints():
    with pytest.raises(ValueError, match="HTTPS"):
        OpenAIImageGenerator(
            api_key="k",
            model="m",
            base_url="http://remote.example.test/v1",
        )

    error = urllib.error.HTTPError(
        "https://trusted.example.test/v1/images/generations",
        302,
        "Found",
        {"Location": "https://other.example.test/steal"},
        None,
    )
    opener = FakeOpener(error)
    generator = OpenAIImageGenerator(
        api_key="private",
        model="m",
        base_url="https://trusted.example.test/v1",
    )
    with patch("urllib.request.build_opener", return_value=opener):
        with pytest.raises(ImageGenerationError, match="HTTP 302"):
            generator.generate({"prompt": "A beautiful original illustration."})
    assert opener.calls == 1


def test_image_generator_requires_server_side_configuration(tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_IMAGE_API_KEY", raising=False)
    monkeypatch.delenv("JARVIS_IMAGE_MODEL", raising=False)
    workspace = WorkspaceTools(tmp_path / "workspace")
    assert build_image_tool(workspace) is None

    monkeypatch.setenv("JARVIS_IMAGE_API_KEY", "server-secret")
    monkeypatch.setenv("JARVIS_IMAGE_MODEL", "image-model")
    tool = build_image_tool(workspace)
    assert isinstance(tool, ImageGenerationTools)


def test_image_generation_has_one_default_call_per_task():
    config = AgentConfig()
    assert config.max_calls_per_tool["generate_image"] == 1
