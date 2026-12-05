"""Visible, opt-in offline wake-word listener for the local Jarvis agent.

Audio is processed in memory by a local Vosk model. No microphone capture starts
until this module is explicitly run. Audio blocks and transcripts are not saved.
The only network request is the loopback HTTP call to Jarvis's local agent API.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class VoiceListenerError(RuntimeError):
    """Raised when the offline voice listener cannot safely continue."""


class WakeWordGate:
    """Require a configured wake word before returning a voice command."""

    def __init__(
        self,
        wake_words: tuple[str, ...] = ("джарвис", "jarvis"),
        *,
        command_timeout_seconds: float = 8.0,
    ) -> None:
        if not wake_words or any(
            not isinstance(word, str) or not word.strip() or len(word) > 40
            for word in wake_words
        ):
            raise ValueError("wake_words must contain non-empty words of at most 40 characters")
        if (
            isinstance(command_timeout_seconds, bool)
            or not isinstance(command_timeout_seconds, (int, float))
            or not 1 <= command_timeout_seconds <= 60
        ):
            raise ValueError("command_timeout_seconds must be between 1 and 60")

        self.wake_words = {
            word.strip().casefold()
            for word in wake_words
        }
        self.command_timeout_seconds = float(command_timeout_seconds)
        self._awaiting_command_until: float | None = None

    @staticmethod
    def _tokens(transcript: str) -> list[str]:
        return re.findall(r"[^\W_]+", transcript.casefold(), flags=re.UNICODE)

    def expire(self, *, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        if (
            self._awaiting_command_until is not None
            and current > self._awaiting_command_until
        ):
            self._awaiting_command_until = None
            return True
        return False

    def accept(
        self,
        transcript: str,
        *,
        now: float | None = None,
    ) -> str | None:
        if not isinstance(transcript, str) or not transcript.strip():
            return None

        current = time.monotonic() if now is None else now
        self.expire(now=current)
        words = self._tokens(transcript)
        if not words:
            return None

        token_matches = list(re.finditer(r"[^\W_]+", transcript.casefold(), flags=re.UNICODE))
        allowed_leads = {"эй", "hey", "окей", "okay", "привет", "слушай"}
        wake_match = None
        for index, match in enumerate(token_matches):
            if match.group(0) not in self.wake_words:
                continue
            if index == 0:
                wake_match = match
                break
            if index == 1 and token_matches[0].group(0) in allowed_leads:
                wake_match = match
                break

        if wake_match is not None:
            remainder = transcript[wake_match.end() :].strip(" \\t,.:;!?-")
            if remainder:
                self._awaiting_command_until = None
                return remainder
            self._awaiting_command_until = current + self.command_timeout_seconds
            return None

        if self._awaiting_command_until is not None:
            self._awaiting_command_until = None
            return transcript.strip()
        return None


class LocalAgentClient:
    """POST chat messages only to a loopback Jarvis agent endpoint."""

    def __init__(
        self,
        *,
        endpoint: str = "http://127.0.0.1:8766/v1/chat/completions",
        api_key: str = "",
        timeout: float = 120.0,
        max_request_bytes: int = 1_000_000,
        max_response_bytes: int = 2_000_000,
    ) -> None:
        if not isinstance(endpoint, str) or len(endpoint) > 2_048:
            raise ValueError("endpoint must be a valid loopback URL")
        try:
            parsed = urlsplit(endpoint.strip())
            hostname = (parsed.hostname or "").lower()
            port = parsed.port
        except ValueError:
            raise ValueError("endpoint must be a valid loopback URL") from None

        if (
            parsed.scheme != "http"
            or hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path.rstrip("/") != "/v1/chat/completions"
            or (port is not None and not 1 <= port <= 65_535)
        ):
            raise ValueError(
                "The Jarvis voice client accepts only the local /v1/chat/completions endpoint"
            )
        if not isinstance(api_key, str) or len(api_key) > 512:
            raise ValueError("api_key must be text of at most 512 characters")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 1 <= timeout <= 600
        ):
            raise ValueError("timeout must be between 1 and 600 seconds")

        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout = float(timeout)
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes
        self._opener = build_opener(_NoRedirect())

    def complete(self, messages: list[dict[str, str]]) -> str:
        if not isinstance(messages, list) or not messages:
            raise VoiceListenerError("Voice conversation history cannot be empty")
        payload = {"messages": messages}
        try:
            body = json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError):
            raise VoiceListenerError("Voice conversation history is not valid JSON") from None

        if len(body) > self.max_request_bytes:
            raise VoiceListenerError("Voice conversation exceeds the request size limit")

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(self.endpoint, data=body, headers=headers, method="POST")

        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                response_body = response.read(self.max_response_bytes + 1)
        except HTTPError as error:
            raise VoiceListenerError(
                f"Local Jarvis agent returned HTTP {error.code}"
            ) from None
        except (URLError, TimeoutError, OSError):
            raise VoiceListenerError(
                "Cannot reach the local Jarvis agent. Start brain.agent_server first."
            ) from None

        if len(response_body) > self.max_response_bytes:
            raise VoiceListenerError("Local Jarvis response exceeds the configured size limit")
        try:
            data = json.loads(response_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise VoiceListenerError("Local Jarvis agent returned invalid JSON") from None

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise VoiceListenerError("Local Jarvis response has no completion choice")
        message = choices[0].get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise VoiceListenerError("Local Jarvis response has no assistant message")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise VoiceListenerError("Local Jarvis returned an empty answer")
        return content.strip()


class VoskWakeWordRecognizer:
    """Load a user-supplied Vosk directory and emit finalized transcripts."""

    def __init__(self, model_path: str | Path, *, sample_rate: int = 16_000) -> None:
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Vosk model directory not found: {path}")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 8_000 <= sample_rate <= 48_000:
            raise ValueError("sample_rate must be between 8000 and 48000")

        try:
            import vosk
        except ImportError:
            raise VoiceListenerError(
                "Vosk is not installed. Install the optional voice dependencies with pip install -e .[voice]."
            ) from None

        vosk.SetLogLevel(-1)
        try:
            self._model = vosk.Model(str(path))
            self._recognizer = vosk.KaldiRecognizer(self._model, float(sample_rate))
            self._recognizer.SetWords(False)
        except Exception as error:
            raise VoiceListenerError(
                f"Could not load the local Vosk model ({error.__class__.__name__})"
            ) from None

    def accept_audio(self, audio_bytes: bytes) -> str | None:
        if not isinstance(audio_bytes, bytes) or not audio_bytes:
            return None
        try:
            completed = self._recognizer.AcceptWaveform(audio_bytes)
            if not completed:
                return None
            result = json.loads(self._recognizer.Result())
        except Exception as error:
            raise VoiceListenerError(
                f"Offline speech recognition failed ({error.__class__.__name__})"
            ) from None
        text = result.get("text") if isinstance(result, dict) else None
        return text.strip() if isinstance(text, str) and text.strip() else None


class OfflineSpeaker:
    """Best-effort local Windows SAPI output; no audio is uploaded."""

    def __init__(self, *, enabled: bool = True, rate: int = 180) -> None:
        self.engine = None
        if not enabled:
            return
        if not 100 <= rate <= 250:
            raise ValueError("Speech rate must be between 100 and 250")
        try:
            import pyttsx3

            self.engine = pyttsx3.init("sapi5" if os.name == "nt" else None)
            self.engine.setProperty("rate", rate)
        except Exception:
            self.engine = None

    def speak(self, text: str) -> bool:
        if self.engine is None or not isinstance(text, str) or not text.strip():
            return False
        try:
            self.engine.say(text)
            self.engine.runAndWait()
            return True
        except Exception:
            return False


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start a visible local wake-word listener for Jarvis"
    )
    parser.add_argument("--model-path", default=None, help="Local Vosk model directory (no auto-download)")
    parser.add_argument("--agent-url", default="http://127.0.0.1:8766/v1/chat/completions")
    parser.add_argument("--api-key", default=os.environ.get("JARVIS_API_KEY", ""))
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--device", type=int, default=None, help="Optional input device index")
    parser.add_argument("--wake-word", action="append", default=None, help="Repeat to add wake-word variants")
    parser.add_argument("--command-timeout", type=float, default=8.0)
    parser.add_argument("--tts-rate", type=int, default=180)
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--list-devices", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        import sounddevice as sd
    except ImportError:
        raise SystemExit(
            "sounddevice is not installed. Install optional voice dependencies with pip install -e .[voice]."
        ) from None

    if args.list_devices:
        print(sd.query_devices())
        return
    if not args.model_path:
        raise SystemExit("--model-path is required; Jarvis never downloads a speech model automatically")

    try:
        recognizer = VoskWakeWordRecognizer(
            args.model_path,
            sample_rate=args.sample_rate,
        )
        gate = WakeWordGate(
            tuple(args.wake_word or ("джарвис", "jarvis")),
            command_timeout_seconds=args.command_timeout,
        )
        client = LocalAgentClient(
            endpoint=args.agent_url,
            api_key=args.api_key,
        )
        speaker = OfflineSpeaker(
            enabled=not args.no_tts,
            rate=args.tts_rate,
        )
    except (ValueError, FileNotFoundError, VoiceListenerError) as error:
        raise SystemExit(str(error)) from None

    audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=64)

    def audio_callback(indata, frames, time_info, status) -> None:
        # Audio blocks remain in memory; the listener never writes WAV files.
        try:
            audio_queue.put_nowait(bytes(indata))
        except queue.Full:
            # Drop the oldest pending chunk rather than growing memory without bound.
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                audio_queue.put_nowait(bytes(indata))
            except queue.Full:
                pass

    print("[MIC ACTIVE] Local wake-word listener is running.")
    print('Say "Джарвис" followed by a command. Audio stays on this computer; Ctrl+C stops listening.')
    if speaker.engine is None and not args.no_tts:
        print("[TTS] No local speech voice is available; answers will be printed as text.")

    history: list[dict[str, str]] = []
    try:
        with sd.RawInputStream(
            samplerate=args.sample_rate,
            blocksize=4_000,
            device=args.device,
            dtype="int16",
            channels=1,
            callback=audio_callback,
        ):
            while True:
                try:
                    audio = audio_queue.get(timeout=0.25)
                except queue.Empty:
                    gate.expire()
                    continue

                transcript = recognizer.accept_audio(audio)
                if transcript is None:
                    continue

                command = gate.accept(transcript)
                if command is None:
                    continue

                print(f"[YOU] {command}")
                history.append({"role": "user", "content": command})
                try:
                    answer = client.complete(history)
                except VoiceListenerError as error:
                    history.pop()
                    print(f"[JARVIS ERROR] {error}")
                    continue

                history.append({"role": "assistant", "content": answer})
                if len(history) > 20:
                    history = history[-20:]
                print(f"[JARVIS] {answer}")
                if not speaker.speak(answer):
                    if speaker.engine is not None:
                        print("[TTS] Local speech output failed; answer is visible above.")
    except KeyboardInterrupt:
        print("\n[MIC OFF] Wake-word listener stopped.")
    except Exception as error:
        raise SystemExit(
            f"Microphone listener stopped ({error.__class__.__name__}). "
            "Use --list-devices to inspect the available input devices."
        ) from None


if __name__ == "__main__":
    main()
