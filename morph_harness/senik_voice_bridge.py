"""SenikVoiceBridge — Local-First Discord Voice Memo STT (Senik-Wake-STT-Small) & TTS (Senik-Voice-82M).

Runs 100% locally with 0 MB GPU VRAM (keeps KNOX Quadro P2000 free for Senik-Architect-3B):
  - STT: Lysandra999/Senik-Wake-STT-Small (Whisper-Small fine-tuned for "Senik" wake-word & voice memos)
         Decodes Discord voice memos (.ogg / .mp3 / .m4a / .wav) to 16 kHz mono float32 in RAM.
  - TTS: Lysandra999/Senik-Voice-82M (Kokoro-82M am_fenrir on :8788 with sɛnˈiːk pronunciation patch).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Any, Optional, Tuple

STT_MODEL_ID = os.environ.get("SENIK_STT_MODEL_ID", "Lysandra999/Senik-Wake-STT-Small")
KOKORO_URL = os.environ.get("SENIK_KOKORO_URL", "http://127.0.0.1:8788").rstrip("/")


def _decode_audio_to_16k_mono(raw_bytes: bytes, filename: str = "voice.ogg") -> Tuple[Optional[Any], int]:
    """Decode arbitrary Discord audio bytes (.ogg/.opus/.mp3/.wav/.m4a) to 16 kHz mono float32 numpy array."""
    import numpy as np

    # Path 1: PyAV (handles Discord OGG/Opus voice memos natively in RAM with zero external binary!)
    try:
        import av
        container = av.open(io.BytesIO(raw_bytes))
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        chunks = []
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray()
                chunks.append(arr.reshape(-1))
        container.close()
        if chunks:
            return np.concatenate(chunks).astype(np.float32), 16000
    except Exception:
        pass

    # Path 2: soundfile (handles WAV / OGG / FLAC directly)
    try:
        import soundfile as sf
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 16000 and len(data) > 0:
            x_old = np.linspace(0, 1, len(data), endpoint=False)
            n_new = int(round(len(data) * 16000.0 / sr))
            x_new = np.linspace(0, 1, n_new, endpoint=False)
            data = np.interp(x_new, x_old, data).astype(np.float32)
        return data.astype(np.float32), 16000
    except Exception:
        pass

    # Path 3: ffmpeg CLI fallback (window-free)
    try:
        suffix = Path(filename).suffix or ".ogg"
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / f"in{suffix}"
            out_p = Path(td) / "out.wav"
            in_p.write_bytes(raw_bytes)
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(in_p), "-ar", "16000", "-ac", "1", "-f", "wav", str(out_p)],
                check=True, capture_output=True, timeout=20, creationflags=creation,
            )
            import soundfile as sf
            data, sr = sf.read(str(out_p), dtype="float32")
            return data.astype(np.float32), int(sr)
    except Exception:
        return None, 0


class SenikVoiceBridge:
    """Thread-safe local STT (Senik-Wake-STT-Small) + TTS (Senik-Voice-82M) bridge."""

    def __init__(self, stt_model_id: str = STT_MODEL_ID, kokoro_url: str = KOKORO_URL) -> None:
        self.stt_model_id = stt_model_id
        self.kokoro_url = kokoro_url.rstrip("/")
        self._stt_lock = threading.Lock()
        self._stt_pipe = None
        self._stt_backend = ""

    def _ensure_stt(self) -> bool:
        if self._stt_pipe is not None:
            return True
        with self._stt_lock:
            if self._stt_pipe is not None:
                return True
            # Primary: Lysandra999/Senik-Wake-STT-Small on CPU (0 MB GPU VRAM)
            try:
                from transformers import pipeline
                self._stt_pipe = pipeline(
                    "automatic-speech-recognition",
                    model=self.stt_model_id,
                    device=-1,
                )
                self._stt_backend = self.stt_model_id
                return True
            except Exception:
                pass
            # Fallback: local faster-whisper if HF download unavailable offline
            try:
                from faster_whisper import WhisperModel
                self._stt_pipe = WhisperModel("small.en", device="cpu", compute_type="int8")
                self._stt_backend = "faster_whisper_small_en"
                return True
            except Exception:
                return False

    def transcribe_audio_bytes(self, raw_bytes: bytes, filename: str = "voice-message.ogg") -> Tuple[str, str]:
        """Transcribe Discord voice memo bytes -> (transcript_text, stt_backend_used)."""
        if not raw_bytes:
            return "", "empty"
        audio, sr = _decode_audio_to_16k_mono(raw_bytes, filename=filename)
        if audio is None or len(audio) < 400:
            return "", "decode_failed"
        if not self._ensure_stt():
            return "", "stt_unavailable"
        try:
            with self._stt_lock:
                if self._stt_backend == "faster_whisper_small_en":
                    segs, _ = self._stt_pipe.transcribe(audio, language="en")
                    txt = " ".join(s.text.strip() for s in segs).strip()
                    return txt, self._stt_backend
                out = self._stt_pipe({"array": audio, "sampling_rate": sr})
                txt = str((out.get("text") if isinstance(out, dict) else out) or "").strip()
                return txt, self._stt_backend
        except Exception as exc:
            return "", f"stt_err:{exc}"

    def synthesize_voice_wav(self, text: str, voice: str = "am_fenrir") -> Optional[Path]:
        """Synthesize spoken Senik reply via Lysandra999/Senik-Voice-82M (:8788 Kokoro)."""
        clean = (text or "").strip()
        if not clean:
            return None
        # Keep voice replies crisp (<= 600 chars) so playback feels snappy in Discord
        spoken = clean[:600]
        # Primary: local Senik-Voice-82M Kokoro server (:8788 POST /synthesize)
        for path, body in (
            ("/synthesize", {"text": spoken, "speed": 1.0}),
            ("/v1/audio/speech", {"model": "kokoro", "input": spoken, "voice": voice, "response_format": "wav"}),
        ):
            try:
                req = urllib.request.Request(
                    f"{self.kokoro_url}{path}",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    wav_bytes = resp.read()
                if len(wav_bytes) > 100:
                    fd, tmp_name = tempfile.mkstemp(prefix="senik_reply_", suffix=".wav")
                    os.close(fd)
                    out = Path(tmp_name)
                    out.write_bytes(wav_bytes)
                    return out
            except Exception:
                continue
        return None
