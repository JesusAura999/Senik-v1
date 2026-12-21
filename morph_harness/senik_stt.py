"""Local Speech-to-Text (faster-whisper CPU int8, base model, vad_filter=True) for :18080."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, Optional

MAX_AUDIO_BYTES = 15 * 1024 * 1024
ALLOWED_AUDIO_EXTS = {".wav", ".webm", ".mp3", ".ogg", ".m4a", ".flac"}

_MODEL_LOCK = threading.Lock()
_FW_MODEL: Optional[Any] = None


class STTUnavailableError(RuntimeError):
    """Raised when no local STT runtime/model is available."""


def _get_fw_model() -> Any:
    global _FW_MODEL
    if _FW_MODEL is not None:
        return _FW_MODEL
    with _MODEL_LOCK:
        if _FW_MODEL is not None:
            return _FW_MODEL
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise STTUnavailableError(f"faster-whisper not installed: {exc}. Run: pip install faster-whisper") from exc
        model_name = os.environ.get("SENIK_STT_MODEL", "base")
        _FW_MODEL = WhisperModel(model_name, device="cpu", compute_type="int8")
        return _FW_MODEL


def prewarm_stt_model() -> bool:
    """Eagerly load faster-whisper in a background thread at gateway startup."""
    try:
        _get_fw_model()
        return True
    except Exception:
        return False


def transcribe_audio_bytes(
    data: bytes,
    *,
    filename: str = "audio.wav",
    language: Optional[str] = None,
    max_bytes: int = MAX_AUDIO_BYTES,
) -> Dict[str, Any]:
    """Transcribe audio bytes locally using faster-whisper base int8 with VAD."""
    if not data:
        raise ValueError("Empty audio payload")
    if len(data) > max_bytes:
        raise ValueError(f"Audio payload exceeds {max_bytes // (1024 * 1024)} MB limit")
    ext = Path(filename or "audio.wav").suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        ext = ".wav"

    model = _get_fw_model()
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
            tf.write(data)
            tmp_path = tf.name
        segments, info = model.transcribe(
            tmp_path,
            language=(language.strip() or None) if language else None,
            vad_filter=True,
            beam_size=1,
        )
        text = " ".join(s.text.strip() for s in segments if (s.text or "").strip()).strip()
        return {
            "ok": True,
            "text": text,
            "language": str(getattr(info, "language", "") or "en"),
            "duration_s": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
            "backend": f"faster_whisper:{os.environ.get('SENIK_STT_MODEL', 'base')}-int8",
        }
    finally:
        if tmp_path:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass
