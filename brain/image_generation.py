"""Server-side image generation using the OpenAI Images API format.

Only base64 image payloads are accepted. Returned URLs are never fetched, avoiding
an SSRF path through model-controlled URLs. The API key never reaches the agent model.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import struct
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any
from urllib.parse import urlsplit

from .agent import ToolRegistry
from .workspace import WorkspaceTools, WorkspaceViolation

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_MAX_DIMENSION = 8_192
_PNG_MAX_CHUNKS = 10_000


class ImageGenerationError(RuntimeError):
    """A safe, non-secret image-generation provider failure."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, new_url):
        return None


def inspect_png(payload: bytes) -> dict[str, int]:
    """Validate PNG chunk structure/CRC and return dimensions."""
    if not isinstance(payload, bytes) or len(payload) < 57:
        raise ImageGenerationError("Image provider returned an invalid or truncated PNG")
    if len(payload) > 20_000_000 or not payload.startswith(_PNG_SIGNATURE):
        raise ImageGenerationError("Image provider did not return a bounded PNG file")

    offset = len(_PNG_SIGNATURE)
    seen_ihdr = False
    seen_idat = False
    seen_iend = False
    width = height = 0
    bit_depth = color_type = -1
    chunks = 0

    while offset < len(payload):
        chunks += 1
        if chunks > _PNG_MAX_CHUNKS or offset + 12 > len(payload):
            raise ImageGenerationError("PNG contains an invalid chunk sequence")

        length = struct.unpack(">I", payload[offset:offset + 4])[0]
        chunk_type = payload[offset + 4:offset + 8]
        end = offset + 12 + length
        if length > 25_000_000 or end > len(payload):
            raise ImageGenerationError("PNG chunk length is outside the returned file")

        chunk_data = payload[offset + 8:offset + 8 + length]
        expected_crc = struct.unpack(">I", payload[offset + 8 + length:end])[0]
        actual_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ImageGenerationError("PNG integrity check failed")

        if not seen_ihdr:
            if chunk_type != b"IHDR" or length != 13:
                raise ImageGenerationError("PNG is missing a valid IHDR header")
            width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if (
                width < 1 or height < 1
                or width > _PNG_MAX_DIMENSION or height > _PNG_MAX_DIMENSION
                or bit_depth not in {1, 2, 4, 8, 16}
                or color_type not in {0, 2, 3, 4, 6}
                or compression != 0 or filtering != 0 or interlace not in {0, 1}
            ):
                raise ImageGenerationError("PNG header contains unsupported dimensions or encoding")
            seen_ihdr = True
        elif chunk_type == b"IHDR":
            raise ImageGenerationError("PNG contains more than one IHDR header")

        if chunk_type == b"IDAT":
            seen_idat = True
        if chunk_type == b"IEND":
            if length != 0 or not seen_idat:
                raise ImageGenerationError("PNG contains an invalid end marker")
            seen_iend = True
            offset = end
            break
        offset = end

    if not (seen_ihdr and seen_idat and seen_iend) or offset != len(payload):
        raise ImageGenerationError("PNG is incomplete or contains trailing data")
    return {"width": width, "height": height}


class OpenAIImageGenerator:
    """Generate one PNG with an OpenAI Images API-compatible endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: int = 180,
        max_response_bytes: int = 35_000_000,
        max_prompt_chars: int = 4_000,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Image API key is required")
        if not model or not model.strip() or len(model) > 200:
            raise ValueError("Image model name must contain 1-200 characters")
        parsed = urlsplit(base_url.strip())
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            raise ValueError("Image API base URL must be a valid HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Image API base URL cannot contain credentials, query or fragment")
        if parsed.scheme != "https" and parsed.hostname.lower() not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Remote image API endpoints must use HTTPS")
        if not 30 <= timeout_seconds <= 300:
            raise ValueError("Image API timeout must be between 30 and 300 seconds")
        if not 1_024_000 <= max_response_bytes <= 50_000_000:
            raise ValueError("Image API response limit must be between 1 MB and 50 MB")
        if not 100 <= max_prompt_chars <= 20_000:
            raise ValueError("max_prompt_chars must be between 100 and 20000")

        path = parsed.path.rstrip("/")
        if path.endswith("/images/generations"):
            endpoint = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
        else:
            endpoint = urllib.parse.urlunsplit(
                (parsed.scheme, parsed.netloc, path + "/images/generations", "", "")
            )

        self._api_key = api_key.strip()
        self.model = model.strip()
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self.max_prompt_chars = max_prompt_chars

    @staticmethod
    def _validate_arguments(arguments: dict[str, Any], max_prompt_chars: int) -> dict[str, str]:
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty text")
        prompt = prompt.strip()
        if len(prompt) > max_prompt_chars:
            raise ValueError(f"prompt cannot exceed {max_prompt_chars} characters")

        size = arguments.get("size", "1024x1024")
        if not isinstance(size, str) or size not in {"1024x1024", "1536x1024", "1024x1536", "auto"}:
            raise ValueError("size must be 1024x1024, 1536x1024, 1024x1536 or auto")
        quality = arguments.get("quality", "high")
        if not isinstance(quality, str) or quality not in {"low", "medium", "high", "xhigh", "max", "auto"}:
            raise ValueError("quality is not supported")
        background = arguments.get("background", "auto")
        if not isinstance(background, str) or background not in {"auto", "opaque", "transparent"}:
            raise ValueError("background must be auto, opaque or transparent")
        return {
            "prompt": prompt,
            "size": size,
            "quality": quality,
            "background": background,
        }

    def generate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        options = self._validate_arguments(arguments, self.max_prompt_chars)
        body = {
            "model": self.model,
            "prompt": options["prompt"],
            "n": 1,
            "size": options["size"],
            "quality": options["quality"],
            "background": options["background"],
            "output_format": "png",
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + self._api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "Jarvis-Agent/0.1",
            },
            method="POST",
        )

        opener = urllib.request.build_opener(_NoRedirect())
        try:
            with opener.open(request, timeout=self.timeout_seconds) as response:
                response_body = response.read(self.max_response_bytes + 1)
        except urllib.error.HTTPError as error:
            # Do not retry image-generation POSTs automatically: retries can create
            # duplicate billable generations. Never expose provider response bodies.
            raise ImageGenerationError(
                f"Image provider returned HTTP {error.code}; no automatic retry was made"
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise ImageGenerationError(
                "Could not reach the configured image-generation provider; no automatic retry was made"
            ) from None

        if len(response_body) > self.max_response_bytes:
            raise ImageGenerationError("Image provider response exceeded the configured size limit")
        try:
            payload = json.loads(response_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ImageGenerationError("Image provider returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise ImageGenerationError("Image provider returned an invalid response object")

        data = payload.get("data")
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            raise ImageGenerationError("Image provider returned no image")
        encoded = data[0].get("b64_json")
        if not isinstance(encoded, str) or not encoded:
            raise ImageGenerationError(
                "Image provider returned no base64 image data; returned URLs are not fetched"
            )
        if len(encoded) > self.max_response_bytes * 4 // 3 + 16:
            raise ImageGenerationError("Encoded image exceeds the configured response limit")
        try:
            image_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise ImageGenerationError("Image provider returned invalid base64 data") from None

        dimensions = inspect_png(image_bytes)
        return {
            "image_bytes": image_bytes,
            "model": self.model,
            "width": dimensions["width"],
            "height": dimensions["height"],
            "revised_prompt": (
                data[0].get("revised_prompt")[:2_000]
                if isinstance(data[0].get("revised_prompt"), str)
                else None
            ),
        }


class ImageGenerationTools:
    """Register a single-image generation tool with workspace-only output."""

    def __init__(
        self,
        workspace: WorkspaceTools,
        generator: OpenAIImageGenerator,
    ) -> None:
        self.workspace = workspace
        self.generator = generator

    def create_image(self, arguments: dict[str, Any]) -> dict[str, Any]:
        path = arguments.get("path")
        if not isinstance(path, str) or not path.lower().endswith(".png"):
            raise ValueError("Image path must end with .png")
        overwrite = arguments.get("overwrite", False)
        if not isinstance(overwrite, bool):
            raise ValueError("overwrite must be a boolean")

        target = self.workspace._resolve(path)
        if target.exists() and not overwrite:
            raise WorkspaceViolation("Image already exists; set overwrite=true to replace it")
        if target.exists() and (target.is_dir() or target.is_symlink()):
            raise WorkspaceViolation("Only regular PNG files may be replaced")

        result = self.generator.generate(arguments)
        write_result = self.workspace.atomic_write_bytes(
            path,
            result["image_bytes"],
            overwrite=overwrite,
        )
        return {
            **write_result,
            "format": "png",
            "model": result["model"],
            "width": result["width"],
            "height": result["height"],
            "revised_prompt": result["revised_prompt"],
        }

    def register(self, registry: ToolRegistry) -> None:
        registry.register(
            name="generate_image",
            description=(
                "Generate exactly one PNG image from a detailed text prompt using the configured "
                "image-generation model. Saves the actual PNG inside the Jarvis workspace and "
                "returns its path, dimensions and model. This may incur provider charges. "
                "Never claim success unless this tool returns ok=true."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "minLength": 1, "maxLength": 4_000},
                    "path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                    "size": {
                        "type": "string",
                        "enum": ["1024x1024", "1536x1024", "1024x1536", "auto"],
                    },
                    "quality": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "xhigh", "max", "auto"],
                    },
                    "background": {
                        "type": "string",
                        "enum": ["auto", "opaque", "transparent"],
                    },
                    "overwrite": {"type": "boolean"},
                },
                "required": ["prompt", "path"],
                "additionalProperties": False,
            },
            handler=self.create_image,
            max_output_chars=3_000,
        )


def build_image_tool(
    workspace: WorkspaceTools,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> ImageGenerationTools | None:
    key = api_key or os.environ.get("JARVIS_IMAGE_API_KEY", "")
    model_name = model or os.environ.get("JARVIS_IMAGE_MODEL", "")
    endpoint = base_url or os.environ.get(
        "JARVIS_IMAGE_BASE_URL", "https://api.openai.com/v1"
    )
    if not key.strip() or not model_name.strip():
        return None
    generator = OpenAIImageGenerator(
        api_key=key,
        model=model_name,
        base_url=endpoint,
    )
    return ImageGenerationTools(workspace, generator)
