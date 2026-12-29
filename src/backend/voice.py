"""Transient, memory-only speech-to-text service (Stage 3).

Privacy design:
- Audio bytes are read into RAM only (never written to disk, never saved to DB).
- Byte buffers are cleared in a `finally` block immediately after transcription.
- Prefers self-hosted `faster-whisper` (`base.en`, `int8` CPU) when installed so audio
  never leaves the host machine. When unavailable, the endpoint returns 503 with a
  clear message so clients can offer disclosed browser speech recognition or text.
"""

from __future__ import annotations

import io
from typing import Any, Protocol

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB cap (~5-10 min compressed audio)
ALLOWED_AUDIO_TYPES = frozenset(
    {
        "audio/webm",
        "audio/wav",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp4",
        "audio/ogg",
        "application/octet-stream",
    }
)


class STTUnavailableError(RuntimeError):
    """Raised when local transient Whisper STT is not installed/configured."""


class STTProvider(Protocol):
    name: str

    def transcribe_bytes(self, audio_bytes: bytes, language: str = "en") -> str: ...


class FasterWhisperProvider:
    """Lazy-loading local CPU int8 Whisper provider (RAM-friendly for 8 GB laptops)."""

    name = "faster-whisper-base.en"

    def __init__(self, model_size: str = "base.en") -> None:
        self.model_size = model_size
        self._model: Any | None = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise STTUnavailableError(
                "Local faster-whisper is not installed. Install optional voice deps "
                "(`pip install faster-whisper`) or use browser dictation / text input."
            ) from exc
        self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe_bytes(self, audio_bytes: bytes, language: str = "en") -> str:
        model = self._ensure_loaded()
        buf = io.BytesIO(audio_bytes)
        try:
            segments, _info = model.transcribe(buf, language=language, beam_size=1)
            return " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        finally:
            buf.close()
