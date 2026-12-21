#!/usr/bin/env python3
"""Senik's Wake Ears — Always-On Wake-STT-Small, 2-Person Local Voiceprint ID & Conversational Follow-Up."""
from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

MULTI_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = MULTI_DIR.parent
STATE_DIR = MULTI_DIR / "morph_harness" / "state"
DEFAULT_KNOWN_VOICES_DIR = STATE_DIR / "known_voices"
BRIDGE_CMD_FILE = ROOT_DIR / "SeniksPygameFace" / "bridge_command.txt"

WAKE_MODEL_REPO = "Lysandra999/Senik-Wake-STT-Small"
ALLOWED_SPEAKERS = ("Nikolas", "Nacariah")
_WAKE_RE = re.compile(r"\b(?:hey\s+senik|wake\s+up\s+senik|wake\s+senik|senik)\b", re.IGNORECASE)
_SLEEP_RE = re.compile(r"\b(?:go\s+back\s+to\s+sleep|go\s+to\s+sleep|goodnight\s+senik|that'?s\s+all|never\s*mind)\b", re.IGNORECASE)


def contains_senik_wake(transcript: str) -> bool:
    """Return True if utterance contains 'Senik' or a wake-up phrase (case-insensitive)."""
    return bool(_WAKE_RE.search(str(transcript or "")))


def strip_wake_prefix(transcript: str) -> str:
    cleaned = re.sub(
        r"^\s*(?:hey\s+senik|wake\s+up\s+senik|wake\s+senik|senik)[,:\s!?-]*",
        "",
        str(transcript or ""),
        flags=re.IGNORECASE,
    ).strip()
    return cleaned or "I'm awake! How can I help?"


def _cosine_vec(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 0 and nb > 0) else 0.0


def extract_local_voice_embedding(audio_pcm: Any, sample_rate: int = 16000) -> Optional[List[float]]:
    """Compute a 100% local speaker voiceprint vector (24-band log-mel mean/std + pitch/centroid stats, zero cloud)."""
    try:
        import numpy as np

        x = np.asarray(audio_pcm, dtype=np.float32).reshape(-1)
        if len(x) < max(512, sample_rate // 10):
            return None
        # Pre-emphasis + normalize
        x = x - float(np.mean(x))
        peak = float(np.max(np.abs(x))) or 1.0
        x = x / peak
        x = np.append(x[0], x[1:] - 0.97 * x[:-1])

        # Frame into 25ms windows with 10ms hop
        win_len = max(256, int(sample_rate * 0.025))
        hop = max(128, int(sample_rate * 0.010))
        n_fft = 512
        if len(x) < win_len:
            x = np.pad(x, (0, win_len - len(x)))
        n_frames = max(1, 1 + (len(x) - win_len) // hop)
        window = np.hanning(win_len).astype(np.float32)

        # Build 20 triangular mel-spaced filterbank bins (80 Hz .. 7600 Hz)
        n_mels = 20
        freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
        def _hz_to_mel(f: float) -> float:
            return 2595.0 * math.log10(1.0 + f / 700.0)
        def _mel_to_hz(m: float) -> float:
            return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        mel_pts = np.linspace(_hz_to_mel(80.0), _hz_to_mel(min(7600.0, sample_rate / 2.0 - 50.0)), n_mels + 2)
        hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts])
        fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
        for m in range(1, n_mels + 1):
            f_l, f_c, f_r = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
            up = (freqs - f_l) / max(1e-6, f_c - f_l)
            dn = (f_r - freqs) / max(1e-6, f_r - f_c)
            fb[m - 1] = np.maximum(0.0, np.minimum(up, dn))

        mel_frames = []
        centroids = []
        zcr_list = []
        for i in range(min(n_frames, 400)):
            st = i * hop
            seg = x[st:st + win_len]
            if len(seg) < win_len:
                break
            if float(np.sqrt(np.mean(seg * seg))) < 0.01:
                continue  # skip silent frames
            spec = np.abs(np.fft.rfft(seg * window, n=n_fft)) ** 2
            mel_e = np.log(np.maximum(1e-8, fb @ spec))
            mel_frames.append(mel_e)
            s_sum = float(np.sum(spec)) + 1e-8
            centroids.append(float(np.sum(freqs * spec)) / s_sum / (sample_rate / 2.0))
            zcr_list.append(float(np.mean(seg[:-1] * seg[1:] < 0)))

        if not mel_frames:
            return None
        M = np.stack(mel_frames, axis=0)
        feat = np.concatenate([
            np.mean(M, axis=0),
            np.std(M, axis=0),
            np.array([float(np.mean(centroids)), float(np.std(centroids)), float(np.mean(zcr_list))], dtype=np.float32),
        ])
        norm = float(np.linalg.norm(feat)) or 1.0
        return [float(v) / norm for v in feat]
    except Exception:
        return None


class LocalTwoPersonVoiceGate:
    """Strictly recognizes ONLY Nikolas or Nacariah by local voiceprint; anyone else maps to 'unknown'."""

    def __init__(
        self,
        known_voices_dir: Optional[Path] = None,
        *,
        match_threshold: float = 0.86,
    ) -> None:
        self.known_voices_dir = Path(known_voices_dir) if known_voices_dir else DEFAULT_KNOWN_VOICES_DIR
        self.known_voices_dir.mkdir(parents=True, exist_ok=True)
        self.match_threshold = float(match_threshold)
        self._refs: Dict[str, List[List[float]]] = {"Nikolas": [], "Nacariah": []}
        self.reload_voiceprints()

    def _voiceprint_file(self, person_name: str) -> Path:
        return self.known_voices_dir / f"{person_name.lower()}_voiceprints.json"

    def reload_voiceprints(self) -> None:
        self._refs = {"Nikolas": [], "Nacariah": []}
        for person in ALLOWED_SPEAKERS:
            fp = self._voiceprint_file(person)
            if fp.is_file():
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        self._refs[person].extend([list(v) for v in data if isinstance(v, list) and v])
                except Exception:
                    pass
            # Also load any .wav clips placed in known_voices/{nikolas,nacariah}/
            sub = self.known_voices_dir / person.lower()
            if sub.is_dir():
                for wav_p in sorted(sub.glob("*.wav")):
                    vec = self._embed_wav_file(wav_p)
                    if vec:
                        self._refs[person].append(vec)

    def _embed_wav_file(self, wav_path: Path) -> Optional[List[float]]:
        try:
            import wave
            import numpy as np
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            return extract_local_voice_embedding(pcm, sample_rate=sr)
        except Exception:
            return None

    def enroll_voice_vector(self, person_name: str, vector: List[float], *, save: bool = True) -> None:
        if person_name not in ALLOWED_SPEAKERS:
            raise ValueError(f"Only {ALLOWED_SPEAKERS} may be enrolled locally (got {person_name!r})")
        self._refs[person_name].append(list(vector))
        if save:
            self._voiceprint_file(person_name).write_text(json.dumps(self._refs[person_name]), encoding="utf-8")

    def enroll_audio_clip(self, person_name: str, audio_pcm: Any, sample_rate: int = 16000) -> Dict[str, Any]:
        if person_name not in ALLOWED_SPEAKERS:
            return {"ok": False, "error": f"Only {ALLOWED_SPEAKERS} allowed"}
        vec = extract_local_voice_embedding(audio_pcm, sample_rate=sample_rate)
        if not vec:
            return {"ok": False, "error": "Audio clip too short or silent to extract voiceprint"}
        self.enroll_voice_vector(person_name, vec, save=True)
        return {"ok": True, "person": person_name, "samples_total": len(self._refs[person_name]), "dim": len(vec)}

    def identify_speaker(
        self,
        audio_pcm: Any = None,
        *,
        sample_rate: int = 16000,
        probe_vector: Optional[List[float]] = None,
    ) -> Tuple[str, float]:
        """Return ('Nikolas' | 'Nacariah' | 'unknown' | 'unenrolled', similarity_score)."""
        if not self._refs.get("Nikolas") and not self._refs.get("Nacariah"):
            return "unenrolled", 0.0
        vec = probe_vector if probe_vector is not None else (
            extract_local_voice_embedding(audio_pcm, sample_rate=sample_rate) if audio_pcm is not None else None
        )
        if not vec:
            return "unknown", 0.0
        best_person = "unknown"
        best_score = 0.0
        for person in ALLOWED_SPEAKERS:
            for ref in self._refs.get(person, []):
                sc = _cosine_vec(vec, ref)
                if sc > best_score:
                    best_score = sc
                    best_person = person
        if best_score >= self.match_threshold and best_person in ALLOWED_SPEAKERS:
            return best_person, round(best_score, 4)
        return "unknown", round(best_score, 4)

    def get_enrolled_counts(self) -> Dict[str, int]:
        return {p: len(self._refs.get(p, [])) for p in ALLOWED_SPEAKERS}


def split_spoken_brief(text: str, *, max_sentences: int = 3, max_chars: int = 420) -> List[str]:
    """Extract a crisp 2-3 sentence spoken brief and split into [first_sentence, rest] for fast TTFA."""
    clean = re.sub(r"```[\s\S]*?```", "", str(text or ""))
    clean = re.sub(r"[`*_#]+", "", clean).strip()
    if not clean:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    kept = sents[:max(1, int(max_sentences))]
    joined = " ".join(kept)[:max_chars].strip()
    if not joined:
        return []
    first = kept[0][:220].strip()
    rest = joined[len(first):].strip()
    return [first, rest] if rest else [first]


_WARM_TTS_SESSION: Any = None


def _get_warm_tts_session() -> Any:
    global _WARM_TTS_SESSION
    if _WARM_TTS_SESSION is None:
        try:
            import requests
            _WARM_TTS_SESSION = requests.Session()
        except Exception:
            _WARM_TTS_SESSION = False
    return _WARM_TTS_SESSION or None


def speak_via_kokoro(
    text: str,
    *,
    kokoro_url: str = "http://127.0.0.1:8788",
    play_audio: bool = True,
    barge_in_event: Optional[threading.Event] = None,
    chunked: bool = True,
) -> Dict[str, Any]:
    """Synthesize text via local Kokoro TTS (:8788) with first-sentence chunking & keep-alive pooling."""
    chunks = split_spoken_brief(text) if chunked else [re.sub(r"[`*_#]+", "", str(text or "")).strip()[:600]]
    chunks = [c for c in chunks if c]
    if not chunks:
        return {"ok": False, "error": "empty_text"}
    if barge_in_event is not None and barge_in_event.is_set():
        return {"ok": False, "cancelled": True}

    sess = _get_warm_tts_session()
    total_bytes = 0
    first_chunk_ms = 0.0
    t0 = time.perf_counter()
    try:
        for idx, chunk in enumerate(chunks):
            if barge_in_event is not None and barge_in_event.is_set():
                return {"ok": False, "cancelled": True, "bytes": total_bytes}
            payload = {"text": chunk, "voice": "am_fenrir", "speed": 1.0}
            url = f"{kokoro_url.rstrip('/')}/synthesize"
            if sess is not None:
                resp = sess.post(url, json=payload, timeout=15.0)
                resp.raise_for_status()
                wav_bytes = resp.content
            else:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15.0) as r:
                    wav_bytes = r.read()
            if idx == 0:
                first_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            total_bytes += len(wav_bytes)
            if play_audio and wav_bytes and (barge_in_event is None or not barge_in_event.is_set()):
                import io
                import wave
                import numpy as np
                import sounddevice as sd
                with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                    sr = wf.getframerate()
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                sd.play(pcm, sr)
                sd.wait()
        return {"ok": True, "bytes": total_bytes, "chunks": len(chunks), "first_chunk_ms": first_chunk_ms, "text": " ".join(chunks)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


class SenikWakeEars:
    """Always-on Wake-STT-Small listener + 2-person local voice ID + spoken follow-up conversation window."""

    def __init__(
        self,
        *,
        model_id: str = WAKE_MODEL_REPO,
        gateway_url: str = "http://127.0.0.1:18080",
        kokoro_url: str = "http://127.0.0.1:8788",
        rms_threshold: float = 0.015,
        announce_cooldown_s: float = 15.0,
        followup_window_s: float = 12.0,
        voice_gate: Optional[LocalTwoPersonVoiceGate] = None,
        visual_presence_fn: Optional[Callable[[], Optional[str]]] = None,
        transcribe_fn: Optional[Callable[[Any, int], str]] = None,
        wake_face_fn: Optional[Callable[[str], None]] = None,
        harness_chat_fn: Optional[Callable[..., str]] = None,
        tts_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        is_locked_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.model_id = model_id
        self.gateway_url = gateway_url.rstrip("/")
        self.kokoro_url = kokoro_url.rstrip("/")
        self.rms_threshold = float(rms_threshold)
        self.announce_cooldown_s = float(announce_cooldown_s)
        self.followup_window_s = float(followup_window_s)
        self.voice_gate = voice_gate or LocalTwoPersonVoiceGate()
        self._visual_presence_fn = visual_presence_fn
        self._transcribe_fn = transcribe_fn
        self._wake_face_fn = wake_face_fn
        self._harness_chat_fn = harness_chat_fn
        self._tts_fn = tts_fn
        self._is_locked_fn = is_locked_fn
        self._asr_pipe = None
        self._barge_in = threading.Event()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_announce_ts: float = 0.0
        self._last_wake_ts: float = 0.0
        self._followup_until_ts: float = 0.0
        self._last_speaker: str = "unknown"
        self._last_transcript: str = ""

    def load_wake_model(self) -> bool:
        """Load Lysandra999/Senik-Wake-STT-Small locally on CPU (preserves KNOX P2000 4GB VRAM)."""
        if self._asr_pipe is not None:
            return True
        try:
            from transformers import pipeline
            self._asr_pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model_id,
                device="cpu",
            )
            return True
        except Exception:
            return False

    def signal_barge_in(self) -> None:
        self._barge_in.set()

    def clear_barge_in(self) -> None:
        self._barge_in.clear()

    def is_in_followup_window(self, now: Optional[float] = None) -> bool:
        ts = float(now if now is not None else time.time())
        return ts < self._followup_until_ts

    def _wake_face(self, mood: str = "happy") -> None:
        if self._wake_face_fn is not None:
            self._wake_face_fn(mood)
            return
        try:
            BRIDGE_CMD_FILE.write_text("IDLE_WAKE", encoding="utf-8")
        except Exception:
            pass
        try:
            req = urllib.request.Request(
                f"{self.gateway_url}/api/face/idle",
                data=json.dumps({"action": "wake"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.5) as r:
                r.read()
        except Exception:
            pass

    def stream_voice_fast_reply(self, prompt: str, *, speaker_name: str = "Nikolas") -> Dict[str, Any]:
        """Consume :18080 /v1/chat/stream (mode=voice_fast) and dispatch sentence #1 to Kokoro before stream ends."""
        from MultiAgenticSenik.morph_harness.senik_voice_fast import is_fast_voice_eligible

        if not is_fast_voice_eligible(prompt):
            return {"fast": False}
        sess = _get_warm_tts_session()
        body = {"mode": "voice_fast", "voice_turn": True, "message": prompt, "speaker_name": speaker_name}
        t0 = time.perf_counter()
        buf, spoken, dispatched = "", [], False
        first_sentence_dispatch_ms = 0.0
        first_audio_ms = 0.0
        try:
            if sess is None:
                return {"fast": False}
            resp = sess.post(f"{self.gateway_url}/v1/chat/stream", json=body, stream=True, timeout=25.0)
            if resp.status_code == 423:
                return {"fast": True, "locked": True}
            resp.raise_for_status()
            try:
                cur_evt = ""
                for ln in resp.iter_lines(decode_unicode=True):
                    if self._barge_in.is_set():
                        break
                    if not ln:
                        continue
                    if ln.startswith("event:"):
                        cur_evt = ln[6:].strip()
                        continue
                    if not ln.startswith("data:") or cur_evt != "token":
                        continue
                    try:
                        buf += str(json.loads(ln[5:].strip()).get("token") or "")
                    except Exception:
                        continue
                    m = re.search(r"[.!?](?:\s|$)", buf)
                    if not m and len(buf.split()) >= 18:
                        m = re.search(r"[,;:](?:\s|$)", buf)
                    if m and not dispatched:
                        sent, buf = buf[: m.end()].strip(), buf[m.end():]
                        t_dispatch = time.perf_counter()
                        first_sentence_dispatch_ms = round((t_dispatch - t0) * 1000.0, 2)
                        tts_res = self._speak(sent)
                        elapsed_speak_ms = (time.perf_counter() - t_dispatch) * 1000.0
                        if isinstance(tts_res, dict) and tts_res.get("first_chunk_ms"):
                            elapsed_speak_ms = float(tts_res["first_chunk_ms"])
                        first_audio_ms = round(first_sentence_dispatch_ms + elapsed_speak_ms, 2)
                        spoken.append(sent)
                        dispatched = True
            finally:
                close_fn = getattr(resp, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            rest = buf.strip()
            if rest and not self._barge_in.is_set():
                self._speak(rest)
                spoken.append(rest)
            return {
                "fast": True,
                "reply": " ".join(spoken),
                "first_sentence_dispatch_ms": first_sentence_dispatch_ms,
                "first_audio_ms": first_audio_ms or first_sentence_dispatch_ms,
                "first_sentence_ms": first_audio_ms or first_sentence_dispatch_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return {"fast": False, "error": str(exc)}

    def _call_harness(self, prompt: str, *, speaker_name: str = "Nikolas") -> str:
        if self._harness_chat_fn is not None:
            try:
                return self._harness_chat_fn(prompt, speaker_name=speaker_name)
            except TypeError:
                return self._harness_chat_fn(prompt)
        sid = "u_nik" if speaker_name == "Nikolas" else ("u_cari" if speaker_name == "Nacariah" else "voice_guest")
        body = json.dumps({
            "model": "senik",
            "mode": "standard",
            "source": "voice",
            "channel_id": "knox_wake_ears",
            "user_id": sid,
            "user_name": speaker_name,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.gateway_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=35.0) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        return str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()

    def _speak(self, text: str) -> Dict[str, Any]:
        if self._tts_fn is not None:
            return self._tts_fn(text)
        return speak_via_kokoro(text, kokoro_url=self.kokoro_url, play_audio=True, barge_in_event=self._barge_in)

    def handle_utterance(
        self,
        transcript: str,
        *,
        audio_pcm: Any = None,
        sample_rate: int = 16000,
        probe_voice_vector: Optional[List[float]] = None,
        visual_person: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Wake on 'Senik' OR continue speaking freely inside the follow-up window, identifying Nikolas vs Nacariah."""
        if self._is_locked_fn is not None and self._is_locked_fn():
            return {"woke": False, "locked": True, "reason": "TRAINING_LOCKED"}
        ts = float(now if now is not None else time.time())
        text = str(transcript or "").strip()
        self._last_transcript = text
        if not text:
            return {"woke": False, "transcript": ""}

        in_followup = self.is_in_followup_window(ts)
        has_wake = contains_senik_wake(text)
        if not has_wake and not in_followup:
            return {"woke": False, "transcript": text, "in_followup": False}

        # Identify speaker locally via voiceprint (with graceful unenrolled -> visual presence fallback)
        speaker_label, voice_score = self.voice_gate.identify_speaker(
            audio_pcm, sample_rate=sample_rate, probe_vector=probe_voice_vector
        )
        speaker_source = "voiceprint"
        if speaker_label == "unenrolled":
            vis = visual_person or (self._visual_presence_fn() if self._visual_presence_fn else None)
            if vis in ALLOWED_SPEAKERS:
                speaker_label = vis
                speaker_source = "visual_presence"
            else:
                speaker_source = "unenrolled"
        self._last_speaker = speaker_label
        effective_name = speaker_label if speaker_label in ALLOWED_SPEAKERS else "Guest"

        # Allow natural wind-down out of follow-up conversation
        if in_followup and _SLEEP_RE.search(text):
            self._followup_until_ts = 0.0
            bye = f"Alright {effective_name}, I'll stay quiet until you call me." if effective_name != "Guest" else "Alright, I'll stay quiet until you call me."
            tts_res = self._speak(bye)
            return {"woke": True, "ended_followup": True, "speaker": speaker_label, "voice_score": voice_score, "reply": bye, "tts": tts_res}

        self._last_wake_ts = ts
        self.clear_barge_in()
        if has_wake:
            self._wake_face("curious")
        user_query = strip_wake_prefix(text) if has_wake else text
        fast = self.stream_voice_fast_reply(user_query, speaker_name=effective_name) if self._harness_chat_fn is None else {"fast": False}
        if fast.get("locked"):
            return {"woke": False, "locked": True, "reason": "TRAINING_LOCKED"}
        if fast.get("fast") and fast.get("reply"):
            reply = fast["reply"]
            tts_res = {"ok": True, "streamed": True, "first_sentence_ms": fast.get("first_sentence_ms")}
        else:
            try:
                reply = self._call_harness(user_query, speaker_name=effective_name)
            except Exception as exc:
                reply = f"I heard you, though my gateway hit an error: {exc}"
            tts_res = self._speak(reply)
        # Keep conversation window open so user can reply directly without repeating "Senik"
        self._followup_until_ts = ts + self.followup_window_s
        return {
            "woke": True,
            "in_followup": in_followup,
            "followup_active_s": self.followup_window_s,
            "speaker": speaker_label,
            "speaker_source": speaker_source,
            "voice_score": voice_score,
            "transcript": text,
            "query": user_query,
            "reply": reply,
            "spoken_brief": " ".join(split_spoken_brief(reply)),
            "tts": tts_res,
        }

    def announce_completion(
        self,
        *,
        kind: str,
        title: str,
        summary: str,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Wake/react on Pygame Face and speak a concise readout when search/research/task finishes."""
        if self._is_locked_fn is not None and self._is_locked_fn():
            return {"ok": False, "skipped": True, "locked": True, "reason": "TRAINING_LOCKED"}
        ts = float(now if now is not None else time.time())
        if self._barge_in.is_set():
            return {"ok": False, "skipped": True, "reason": "barge_in_active"}
        if (ts - self._last_announce_ts) < self.announce_cooldown_s:
            return {"ok": False, "skipped": True, "reason": "cooldown_active"}
        self._last_announce_ts = ts
        mood = "focus_forge" if kind == "deep_research" else "happy"
        self._wake_face(mood)
        spoken = f"{title}. {str(summary or '').strip()[:260]}"
        tts_res = self._speak(spoken)
        return {"ok": True, "kind": kind, "spoken": spoken, "tts": tts_res}

    def start(self, *, sample_rate: int = 16000, chunk_s: float = 2.5) -> bool:
        """Start background mic listener with RMS energy VAD (non-crashing if no mic)."""
        if self._thread and self._thread.is_alive():
            return True
        self._stop_ev.clear()
        self.load_wake_model()

        def _loop() -> None:
            try:
                import numpy as np
                import sounddevice as sd
            except Exception:
                return
            frames = int(sample_rate * chunk_s)
            while not self._stop_ev.is_set():
                try:
                    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32")
                    sd.wait()
                    mono = audio.reshape(-1)
                    rms = float(math.sqrt(float(np.mean(mono * mono)))) if len(mono) else 0.0
                    if rms < self.rms_threshold:
                        continue
                    if self._transcribe_fn is not None:
                        txt = self._transcribe_fn(mono, sample_rate)
                    elif self._asr_pipe is not None:
                        out = self._asr_pipe({"array": mono, "sampling_rate": sample_rate})
                        txt = str(out.get("text") or "") if isinstance(out, dict) else ""
                    else:
                        txt = ""
                    if txt:
                        self.handle_utterance(txt, audio_pcm=mono, sample_rate=sample_rate)
                except Exception:
                    self._stop_ev.wait(1.0)

        self._thread = threading.Thread(target=_loop, daemon=True, name="SenikWakeEars")
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def get_status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "model_id": self.model_id,
            "model_loaded": self._asr_pipe is not None,
            "running": bool(self._thread and self._thread.is_alive()),
            "in_followup_window": self.is_in_followup_window(),
            "last_speaker": self._last_speaker,
            "enrolled_voices": self.voice_gate.get_enrolled_counts(),
            "last_wake_ts": self._last_wake_ts,
            "last_transcript": self._last_transcript,
        }
