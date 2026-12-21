#!/usr/bin/env python3
"""Unified low-latency, barge-in-capable Voice-to-Voice (V2V) pipeline for MultiAgenticSenik.

Unifies:
  - Audio normalization (WebM/WAV/PCM-16kHz -> mono 16kHz float32) & Energy/ZCR VAD (450ms EOU)
  - faster-whisper STT
  - Direct streaming LLM (Jetson :8082 stream=True, KNOX :18091 fallback)
  - Spoken-voice markdown sanitizer + natural ClauseChunker (>=6 words on . ! ? ; —)
  - Ordered async Kokoro :8788 synthesis queue (Clause 1 plays while Clause 2 decodes)
  - Instant asyncio.Event barge-in cancellation (<150ms abort + audio_clear + curious expression)
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL: Any = None

VOICE_SYSTEM_PROMPT = (
    "You are Senik speaking out loud in a live voice conversation with Nikolas. "
    "Keep replies natural, warm, direct, and concise (2 to 4 spoken sentences). "
    "Never output markdown tables, code fences, bullet lists, or raw URLs when speaking."
)

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;—])\s+")


def sanitize_for_speech(text: str) -> str:
    """Strip markdown tables, code fences, URLs, and formatting noise for clean TTS playback."""
    if not text:
        return ""
    s = str(text)
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"<think>[\s\S]*?</think>", " ", s, flags=re.I)
    s = re.sub(r"https?://\S+", " ", s)
    # Strip markdown table divider rows and pipe-heavy table lines
    lines = []
    for ln in s.splitlines():
        st = ln.strip()
        if not st:
            continue
        if re.match(r"^\|?[\s:\-|]+\|?$", st):
            continue
        if st.count("|") >= 2:
            continue
        lines.append(st)
    s = " ".join(lines)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*|\*([^*]+)\*", r"\1\2", s)
    s = re.sub(r"^\s*#{1,6}\s+", "", s)
    s = re.sub(r"\[(?:MODE|Tool|Doc)[^\]]*\]", " ", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class ClauseChunker:
    """Accumulates streamed tokens and flushes natural spoken clauses.

    Clause 1 flushes early on `,` or `:` once >= 5 words (or at a 12-word soft cap)
    to minimize Time-to-First-Audio (TTFA); subsequent clauses use `. ! ? ; —` with >= min_words.
    """

    def __init__(self, *, min_words: int = 6, first_clause_min_words: int = 5, first_clause_soft_cap: int = 12) -> None:
        self.min_words = max(3, int(min_words))
        self.first_clause_min_words = max(3, int(first_clause_min_words))
        self.first_clause_soft_cap = max(8, int(first_clause_soft_cap))
        self._buf = ""
        self._clauses_emitted = 0

    def feed(self, token: str) -> List[str]:
        if not token:
            return []
        self._buf += token
        flushed: List[str] = []
        while True:
            if self._clauses_emitted == 0:
                m_early = re.search(r"[.!?;—,:](?:\s+|$)", self._buf)
                if m_early:
                    end_idx = m_early.end()
                    cand = self._buf[:end_idx].strip()
                    if len(cand.split()) >= self.first_clause_min_words:
                        clean = sanitize_for_speech(cand)
                        if clean:
                            flushed.append(clean)
                            self._clauses_emitted += 1
                        self._buf = self._buf[end_idx:]
                        continue
                # 12-word soft cap for Clause 1 if no punctuation arrived yet
                words = self._buf.split()
                if len(words) >= self.first_clause_soft_cap and self._buf[-1:].isspace():
                    cand = " ".join(words[: self.first_clause_soft_cap])
                    clean = sanitize_for_speech(cand)
                    if clean:
                        flushed.append(clean)
                        self._clauses_emitted += 1
                    rest = " ".join(words[self.first_clause_soft_cap :])
                    self._buf = (rest + " ") if rest else ""
                    continue
                if not m_early:
                    break
                # Punctuation existed but < first_clause_min_words; wait for next boundary
                m2 = re.search(r"[.!?;—,:](?:\s+|$)", self._buf[m_early.end():])
                if not m2:
                    break
                end_idx2 = m_early.end() + m2.end()
                cand2 = self._buf[:end_idx2].strip()
                if len(cand2.split()) >= self.first_clause_min_words:
                    clean = sanitize_for_speech(cand2)
                    if clean:
                        flushed.append(clean)
                        self._clauses_emitted += 1
                    self._buf = self._buf[end_idx2:]
                    continue
                break

            m = re.search(r"[.!?;—](?:\s+|$)", self._buf)
            if not m:
                break
            end_idx = m.end()
            cand = self._buf[:end_idx].strip()
            if len(cand.split()) >= self.min_words:
                clean = sanitize_for_speech(cand)
                if clean:
                    flushed.append(clean)
                    self._clauses_emitted += 1
                self._buf = self._buf[end_idx:]
            else:
                m2 = re.search(r"[.!?;—](?:\s+|$)", self._buf[end_idx:])
                if not m2:
                    break
                end_idx2 = end_idx + m2.end()
                cand2 = self._buf[:end_idx2].strip()
                if len(cand2.split()) >= self.min_words:
                    clean = sanitize_for_speech(cand2)
                    if clean:
                        flushed.append(clean)
                        self._clauses_emitted += 1
                    self._buf = self._buf[end_idx2:]
                else:
                    break
        return flushed

    def flush(self) -> Optional[str]:
        rem = sanitize_for_speech(self._buf)
        self._buf = ""
        if rem:
            self._clauses_emitted += 1
        return rem or None


class EnergyVAD:
    """Lightweight RMS + zero-crossing VAD with configurable end-of-utterance silence threshold."""

    def __init__(self, *, sample_rate: int = 16000, rms_threshold: float = 0.015, silence_ms: int = 450) -> None:
        self.sample_rate = sample_rate
        self.rms_threshold = float(rms_threshold)
        self.silence_ms = int(silence_ms)
        self._speech_started = False
        self._silent_ms = 0.0

    def reset(self) -> None:
        self._speech_started = False
        self._silent_ms = 0.0

    def is_speech(self, pcm_f32: np.ndarray) -> bool:
        if pcm_f32.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(pcm_f32))))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(pcm_f32))))) if pcm_f32.size > 1 else 0.0
        return rms >= self.rms_threshold and zcr < 0.45

    def process_frame(self, pcm_f32: np.ndarray) -> Dict[str, bool]:
        dur_ms = (pcm_f32.size / float(self.sample_rate)) * 1000.0
        speech = self.is_speech(pcm_f32)
        eou = False
        if speech:
            self._speech_started = True
            self._silent_ms = 0.0
        elif self._speech_started:
            self._silent_ms += dur_ms
            if self._silent_ms >= self.silence_ms:
                eou = True
        return {"speech": speech, "speech_started": self._speech_started, "end_of_utterance": eou}


def normalize_audio_to_pcm16k(audio_bytes: bytes, *, mime_hint: str = "audio/wav") -> Tuple[np.ndarray, int]:
    """Normalize WAV/WebM/PCM-16kHz bytes into mono 16kHz float32 numpy array."""
    if not audio_bytes:
        return np.zeros(0, dtype=np.float32), 16000
    # 1. Try soundfile (WAV/FLAC/OGG)
    try:
        import soundfile as sf
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1).astype(np.float32)
        if sr != 16000 and data.size > 0:
            new_len = int(round(data.size * 16000.0 / float(sr)))
            x_old = np.linspace(0.0, 1.0, data.size)
            x_new = np.linspace(0.0, 1.0, max(1, new_len))
            data = np.interp(x_new, x_old, data).astype(np.float32)
        return data.astype(np.float32), 16000
    except Exception:
        pass

    # 2. Try ffmpeg for WebM/Opus/MP4
    ff = shutil.which("ffmpeg")
    if ff and ("webm" in mime_hint.lower() or audio_bytes[:4] == b"\x1a\x45\xdf\xa3"):
        try:
            proc = subprocess.run(
                [ff, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                input=audio_bytes,
                capture_output=True,
                timeout=10,
            )
            if proc.returncode == 0 and proc.stdout:
                pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
                return pcm, 16000
        except Exception:
            pass

    # 3. Raw int16 16kHz PCM fallback
    even_len = len(audio_bytes) - (len(audio_bytes) % 2)
    pcm = np.frombuffer(audio_bytes[:even_len], dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, 16000


def prewarm_voice_stt() -> bool:
    """Eagerly load the faster-whisper V2V model at gateway startup so Turn 1 pays zero cold-load penalty."""
    global _WHISPER_MODEL
    try:
        with _WHISPER_LOCK:
            if _WHISPER_MODEL is None:
                from faster_whisper import WhisperModel
                _WHISPER_MODEL = WhisperModel(os.environ.get("SENIK_WHISPER_MODEL", "base.en"), device="cpu", compute_type="int8")
        return True
    except Exception:
        return False


def transcribe_pcm_bytes(audio_bytes: bytes, *, mime_hint: str = "audio/wav", language: str = "en") -> Tuple[str, float]:
    """Transcribe normalized audio via faster-whisper (base.en CPU int8) and return (text, stt_ms)."""
    t0 = time.perf_counter()
    pcm, sr = normalize_audio_to_pcm16k(audio_bytes, mime_hint=mime_hint)
    if pcm.size < 160:
        return "", round((time.perf_counter() - t0) * 1000.0, 1)

    global _WHISPER_MODEL
    with _WHISPER_LOCK:
        if _WHISPER_MODEL is None:
            from faster_whisper import WhisperModel
            _WHISPER_MODEL = WhisperModel(os.environ.get("SENIK_WHISPER_MODEL", "base.en"), device="cpu", compute_type="int8")

    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        sf.write(str(tmp_path), pcm, sr, subtype="PCM_16")
        segs, _ = _WHISPER_MODEL.transcribe(str(tmp_path), language=language or "en", beam_size=1, vad_filter=False)
        text = " ".join(s.text.strip() for s in segs if s.text and s.text.strip()).strip()
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass
    return text, round((time.perf_counter() - t0) * 1000.0, 1)


def _tcp_open(url: str, timeout: float = 0.25) -> bool:
    u = urlparse(url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    try:
        s = socket.create_connection((host, int(port)), timeout=timeout)
        s.close()
        return True
    except OSError:
        return False


def check_voice_stack_health(
    *,
    jetson_url: str = "",
    kokoro_url: str = "",
) -> Dict[str, Any]:
    """Fast compatibility health check across STT, Jetson :8082 streaming, and Kokoro :8788."""
    j_url = (jetson_url or f"http://{os.environ.get('JETSON_HOST', '192.168.55.1')}:8082").rstrip("/")
    k_url = (kokoro_url or os.environ.get("SENIK_KOKORO_URL", "http://127.0.0.1:8788")).rstrip("/")
    stt_ok = False
    try:
        import importlib.util
        stt_ok = bool(importlib.util.find_spec("faster_whisper"))
    except Exception:
        stt_ok = False
    jetson_ok = _tcp_open(j_url, timeout=0.25)
    kokoro_ok = _tcp_open(k_url, timeout=0.25)
    return {
        "ready": bool(stt_ok and kokoro_ok and jetson_ok),
        "stt_ready": stt_ok,
        "jetson_stream_ready": jetson_ok,
        "kokoro_tts_ready": kokoro_ok,
        "vad_engine": "energy_zcr",
    }


def _synthesize_clause_b64(clause: str, kokoro_url: str) -> Optional[str]:
    clean = sanitize_for_speech(clause)
    if not clean:
        return None
    try:
        req = urllib.request.Request(
            f"{kokoro_url.rstrip('/')}/synthesize",
            data=json.dumps({"text": clean, "voice": "am_fenrir"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as r:
            wav = r.read()
        if wav:
            return base64.b64encode(wav).decode("ascii")
    except Exception:
        pass
    return None


async def stream_gateway_voice_tokens(
    prompt: str,
    *,
    cancel_event: asyncio.Event,
    gateway_url: str,
    voice_fast: bool,
) -> AsyncIterator[str]:
    """Stream tokens from the Unified Gateway SSE endpoint (Turbo Voice Lane or full harness)."""
    import httpx
    body: Dict[str, Any] = {
        "model": "senik",
        "source": "voice",
        "speaker_name": "Nikolas",
        "message": prompt,
        "speak": False,
    }
    if voice_fast:
        body.update({"mode": "voice_fast", "voice_turn": True})
    else:
        body.update({"mode": "standard", "channel_id": "knox_ws_voice"})
    url = f"{gateway_url.rstrip('/')}/v1/chat/stream"
    async with httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=2.0)) as client:
        async with client.stream("POST", url, json=body) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"gateway_stream_http_{resp.status_code}")
            cur_evt = ""
            async for line in resp.aiter_lines():
                if cancel_event.is_set():
                    return
                if not line:
                    continue
                if line.startswith("event:"):
                    cur_evt = line[6:].strip()
                    continue
                if cur_evt != "token" or not line.startswith("data:"):
                    continue
                try:
                    tok = json.loads(line[5:].strip()).get("token") or ""
                except Exception:
                    continue
                if tok:
                    yield str(tok)


async def stream_llm_voice_tokens(
    prompt: str,
    *,
    cancel_event: asyncio.Event,
    jetson_url: str,
    knox_url: str,
    history: Optional[List[Dict[str, str]]] = None,
    voice_fast: Optional[bool] = None,
) -> AsyncIterator[str]:
    """Direct streaming fallback: Jetson :8082 (stream=True) -> KNOX :18091 with instant cancel."""
    import httpx
    from MultiAgenticSenik.morph_harness.senik_voice_fast import (
        VOICE_FAST_JETSON_MODEL,
        VOICE_FAST_KNOX_MODEL,
        build_voice_fast_payload,
        is_fast_voice_eligible,
    )

    if voice_fast is None:
        voice_fast = is_fast_voice_eligible(prompt)
    msgs = [{"role": "system", "content": VOICE_SYSTEM_PROMPT}]
    if not voice_fast:
        for m in (history or [])[-6:]:
            msgs.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))[:400]})
        msgs.append({"role": "user", "content": prompt})

    targets = [
        (f"{jetson_url.rstrip('/')}/v1/chat/completions", VOICE_FAST_JETSON_MODEL if voice_fast else "senik-core-4b", True),
        (f"{knox_url.rstrip('/')}/v1/chat/completions", VOICE_FAST_KNOX_MODEL if voice_fast else "senik-architect-3b-v2", False),
    ]
    for endpoint, model, is_jetson in targets:
        if cancel_event.is_set():
            return
        if not _tcp_open(endpoint, timeout=0.8):
            continue
        if voice_fast:
            payload = build_voice_fast_payload(prompt, "Nikolas", model=model)
        else:
            payload = {
                "model": model,
                "messages": msgs,
                "max_tokens": 220,
                "temperature": 0.65 if is_jetson else 0.3,
                "stream": True,
            }
            if is_jetson:
                payload["cache_prompt"] = True
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(40.0, connect=2.0)) as client:
                async with client.stream("POST", endpoint, json=payload) as resp:
                    if resp.status_code != 200:
                        continue
                    async for line in resp.aiter_lines():
                        if cancel_event.is_set():
                            return
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            return
                        try:
                            chunk = json.loads(raw)
                            delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                            if delta:
                                yield str(delta)
                        except Exception:
                            continue
            return
        except Exception:
            continue


async def run_v2v_turn(
    *,
    emit: Callable[[Dict[str, Any]], Awaitable[None]],
    cancel_event: asyncio.Event,
    text_prompt: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    mime_hint: str = "audio/wav",
    history: Optional[List[Dict[str, str]]] = None,
    jetson_url: Optional[str] = None,
    knox_url: Optional[str] = None,
    kokoro_url: Optional[str] = None,
    gateway_url: Optional[str] = None,
    viseme_fn: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    token_stream_override: Optional[AsyncIterator[str]] = None,
    tts_fn_override: Optional[Callable[[str], Optional[str]]] = None,
) -> Dict[str, Any]:
    """Execute one full streaming Voice-to-Voice turn with ordered async Kokoro queue & instant barge-in."""
    t_start = time.perf_counter()
    j_url = (jetson_url or f"http://{os.environ.get('JETSON_HOST', '192.168.55.1')}:8082").rstrip("/")
    k_url = (knox_url or os.environ.get("edge_router_LLM_URL", "http://127.0.0.1:18091")).rstrip("/")
    tts_url = (kokoro_url or os.environ.get("SENIK_KOKORO_URL", "http://127.0.0.1:8788")).rstrip("/")
    g_url = (gateway_url or os.environ.get("SENIK_GATEWAY_URL", "http://127.0.0.1:18080")).rstrip("/")

    stt_ms = 0.0
    transcript = (text_prompt or "").strip()
    if audio_bytes and not transcript:
        transcript, stt_ms = await asyncio.to_thread(transcribe_pcm_bytes, audio_bytes, mime_hint=mime_hint)
    await emit({"type": "transcript", "text": transcript, "stt_ms": stt_ms})
    if not transcript or cancel_event.is_set():
        return {"cancelled": cancel_event.is_set(), "transcript": transcript, "stt_ms": stt_ms}

    await emit({"type": "expression", "value": "thinking"})
    clause_q: asyncio.Queue[Optional[str]] = asyncio.Queue()
    ttft_ms: Optional[float] = None
    ttfa_ms: Optional[float] = None
    t_llm = time.perf_counter()
    full_tokens: List[str] = []
    audio_chunks_sent = 0

    async def _tts_worker() -> None:
        nonlocal ttfa_ms, audio_chunks_sent
        while True:
            clause = await clause_q.get()
            if clause is None:
                break
            if cancel_event.is_set():
                continue
            b64 = (
                await asyncio.to_thread(tts_fn_override, clause)
                if tts_fn_override is not None
                else await asyncio.to_thread(_synthesize_clause_b64, clause, tts_url)
            )
            if cancel_event.is_set():
                continue
            if b64:
                if ttfa_ms is None:
                    ttfa_ms = round((time.perf_counter() - t_llm) * 1000.0, 1)
                    await emit({"type": "expression", "value": "speaking"})
                if viseme_fn is not None:
                    await emit({"type": "viseme_hints", "sentence": clause, "visemes": viseme_fn(clause)})
                await emit({"type": "audio_chunk", "sentence": clause, "wav_base64": b64})
                audio_chunks_sent += 1

    worker = asyncio.create_task(_tts_worker())
    chunker = ClauseChunker(min_words=6)
    from MultiAgenticSenik.morph_harness.senik_voice_fast import is_fast_voice_eligible
    fast_voice_turn = is_fast_voice_eligible(transcript)

    async def _gateway_then_direct() -> AsyncIterator[str]:
        saw = False
        try:
            async for tok in stream_gateway_voice_tokens(
                transcript,
                cancel_event=cancel_event,
                gateway_url=g_url,
                voice_fast=fast_voice_turn,
            ):
                saw = True
                yield tok
            if saw:
                return
        except Exception:
            pass
        if cancel_event.is_set():
            return
        async for tok in stream_llm_voice_tokens(
            transcript,
            cancel_event=cancel_event,
            jetson_url=j_url,
            knox_url=k_url,
            history=history,
            voice_fast=fast_voice_turn,
        ):
            yield tok

    stream_it = token_stream_override if token_stream_override is not None else _gateway_then_direct()

    try:
        async for tok in stream_it:
            if cancel_event.is_set():
                break
            if ttft_ms is None:
                ttft_ms = round((time.perf_counter() - t_llm) * 1000.0, 1)
            full_tokens.append(tok)
            await emit({"type": "token", "token": tok})
            for clause in chunker.feed(tok):
                if not cancel_event.is_set():
                    await clause_q.put(clause)
        if not cancel_event.is_set():
            rem = chunker.flush()
            if rem:
                await clause_q.put(rem)
    finally:
        if cancel_event.is_set():
            # Drain any queued clauses immediately on barge-in
            while not clause_q.empty():
                try:
                    clause_q.get_nowait()
                except asyncio.QueueEmpty:
                    break
        await clause_q.put(None)
        await worker

    if cancel_event.is_set():
        await emit({"type": "audio_clear"})
        await emit({"type": "expression", "value": "curious"})
        return {
            "cancelled": True,
            "transcript": transcript,
            "reply": "".join(full_tokens).strip(),
            "stt_ms": stt_ms,
            "ttft_ms": ttft_ms,
            "ttfa_ms": ttfa_ms,
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
        }

    metrics = {
        "stt_ms": stt_ms,
        "ttft_ms": ttft_ms or 0.0,
        "ttfa_ms": ttfa_ms or 0.0,
        "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
        "audio_chunks": audio_chunks_sent,
    }
    await emit({"type": "voice_metrics", **metrics})
    await emit({"type": "expression", "value": "warm"})
    await emit({"type": "done", "reply": "".join(full_tokens).strip(), **metrics})
    return {"cancelled": False, "transcript": transcript, "reply": "".join(full_tokens).strip(), **metrics}
