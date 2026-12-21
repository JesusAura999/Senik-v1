"""
sensory_controller.py — Lazy Perception / Temporal / Retrieval / Dual-Voice Controller
======================================================================================
Zero-RAM/VRAM-at-boot controller uniting Senik's 4 sensory & auxiliary lobes inside
`SenikMorphHarness`, instantiating each organ ONLY on first use:

  1. Perception    : google/embeddinggemma-2 (:18091, MRL 768d/256d/128d)
  2. Temporal      : mistralai/Timestral-209M (interaction momentum & quantile latency forecast)
  3. Retrieval     : Octen/Octen-WebGR-0.6B (:18092, zero-cloud generative URL retrieval)
  4. Dual-Voice    : Kokoro-82M (`am_fenrir`, 24 kHz / :8788 / Jetson :8083)
                     + MicroSenik Track A zero-VRAM CPU voice fallback
"""

from __future__ import annotations

import socket
import time
from typing import Any, Dict, List, Optional

import numpy as np


def _tcp_up(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class LazySensoryController:
    """Lazy-loading facade over Perception, Temporal, Retrieval, and Dual-Voice."""

    def __init__(
        self,
        jetson_host: str = "192.168.55.1",
        kokoro_port: int = 8788,
        jetson_voice_port: int = 8083,
    ) -> None:
        self.jetson_host = jetson_host
        self.kokoro_port = kokoro_port
        self.jetson_voice_port = jetson_voice_port

        # Strictly None at boot -> 0 MB RAM/VRAM overhead until first call
        self._perception = None
        self._temporal = None
        self._octen = None
        self._voice_router = None
        self._micro_voice = None

        self._regime_history: List[str] = []
        self._latency_history_ms: List[float] = []
        self._last_voice_engine: str = "unloaded"

    # ── 1. Perception (google/embeddinggemma-2) ─────────────────────────────
    def _ensure_perception(self):
        if self._perception is None:
            from MultiAgenticSenik.core.orchestrator import MultimodalEmbeddingGemma
            self._perception = MultimodalEmbeddingGemma()
        return self._perception

    def embed_text(self, text: str, dim: int = 256) -> List[float]:
        emb = self._ensure_perception()
        vec = emb.encode_text(text)
        mrl = emb.extract_mrl_levels(vec)
        key = f"{dim}d"
        out = mrl.get(key, vec)
        return [round(float(x), 6) for x in out]

    def semantic_similarity(self, text_a: str, text_b: str, dim: int = 256) -> float:
        emb = self._ensure_perception()
        va = np.asarray(self.embed_text(text_a, dim=dim), dtype=np.float32)
        vb = np.asarray(self.embed_text(text_b, dim=dim), dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom < 1e-12:
            return 0.0
        return round(float(np.dot(va, vb) / denom), 4)

    # ── 2. Temporal Prescience (Timestral-209M) ─────────────────────────────
    def _ensure_temporal(self):
        if self._temporal is None:
            from MultiAgenticSenik.core.temporal_forecaster import TimestralTemporalForecaster
            self._temporal = TimestralTemporalForecaster()
        return self._temporal

    def record_turn(self, regime: str, latency_ms: float) -> None:
        """Lightweight O(1) turn telemetry capture (does NOT trigger model load)."""
        lobe = "CODE" if regime in ("CODE_SURGEON", "PLAN_ARCHITECT", "SYSTEM_OPS") else "CHAT"
        self._regime_history.append(lobe)
        if len(self._regime_history) > 64:
            self._regime_history = self._regime_history[-64:]
        self._latency_history_ms.append(float(latency_ms))
        if len(self._latency_history_ms) > 64:
            self._latency_history_ms = self._latency_history_ms[-64:]

    def forecast_temporal(self, horizon: int = 1) -> Dict[str, Any]:
        tf = self._ensure_temporal()
        series = self._latency_history_ms or [250.0, 220.0, 240.0]
        q = tf.forecast_trajectory(series, horizon=horizon)
        momentum = tf.predict_next_lobe_momentum(self._regime_history)
        return {
            "latency_forecast_ms": q.to_dict(),
            "next_lobe_momentum": momentum,
            "turns_observed": len(self._latency_history_ms),
        }

    # ── 3. Generative Retrieval (Octen-WebGR-0.6B) ──────────────────────────
    def _ensure_octen(self):
        if self._octen is None:
            from MultiAgenticSenik.core.octen_webgr_engine import OctenWebGRRetriever
            self._octen = OctenWebGRRetriever()
        return self._octen

    def retrieve_urls(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        return self._ensure_octen().retrieve_target_urls(query, top_k=top_k)

    # ── 4. Dual-Voice (Kokoro am_fenrir + MicroSenik Track A Voice) ─────────
    def _ensure_voice_router(self):
        if self._voice_router is None:
            from MultiAgenticSenik.core.voice_lobe_router import VoiceLobeRouter
            self._voice_router = VoiceLobeRouter(
                jetson_host=self.jetson_host,
                voice_port=self.jetson_voice_port,
                local_kokoro_port=self.kokoro_port,
            )
        return self._voice_router

    def _ensure_micro_voice(self):
        if self._micro_voice is None:
            try:
                from MicroSenik.instances.edge_voice_instance import MicroSenikEdgeVoiceInstance
                self._micro_voice = MicroSenikEdgeVoiceInstance()
            except Exception:
                self._micro_voice = False
        return self._micro_voice

    def select_voice_engine(self, mode: str = "auto") -> str:
        m = (mode or "auto").strip().lower()
        if m in ("kokoro", "am_fenrir", "expressive"):
            return "kokoro_am_fenrir"
        if m in ("micro", "track_a", "micro_track_a"):
            return "local_edge_track_a"
        # Auto: prefer Kokoro (:8788 or Jetson :8083), else zero-VRAM MicroSenik Track A
        if _tcp_up("127.0.0.1", self.kokoro_port) or _tcp_up(self.jetson_host, self.jetson_voice_port):
            return "kokoro_am_fenrir"
        return "local_edge_track_a"

    def speak(
        self,
        text: str,
        mode: str = "auto",
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Dual-voice speech dispatch: Kokoro am_fenrir (primary) + MicroSenik Track A (zero-VRAM fallback)."""
        t0 = time.perf_counter()
        from MultiAgenticSenik.core.voice_lobe_router import _clean_for_tts
        clean = _clean_for_tts(text or "", keep_expressive_tags=(mode == "expressive"))
        engine = self.select_voice_engine(mode=mode)
        self._last_voice_engine = engine

        if dry_run or not clean:
            return {
                "ok": True,
                "dry_run": True,
                "engine": engine,
                "voice_mode": mode,
                "clean_text": clean,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if engine == "kokoro_am_fenrir":
            try:
                vr = self._ensure_voice_router()
                ok = bool(vr.speak(clean, mode="expressive" if mode == "expressive" else "auto"))
                if ok:
                    return {
                        "ok": True,
                        "dry_run": False,
                        "engine": vr.last_tts_engine or engine,
                        "voice_mode": mode,
                        "clean_text": clean,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
            except Exception:
                pass
            # Fallback to MicroSenik Track A if Kokoro fails
            engine = "local_edge_track_a"
            self._last_voice_engine = engine

        mv = self._ensure_micro_voice()
        spoke = False
        if mv and hasattr(mv, "speak"):
            try:
                mv.speak(clean)
                spoke = True
            except Exception:
                spoke = False
        return {
            "ok": spoke,
            "dry_run": False,
            "engine": engine,
            "voice_mode": mode,
            "clean_text": clean,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # ── Status Snapshot (Zero-Load Inspection) ──────────────────────────────
    def status(self) -> Dict[str, Any]:
        loaded = {
            "perception_embeddinggemma2": self._perception is not None,
            "temporal_timestral_209m": self._temporal is not None,
            "retrieval_octen_webgr": self._octen is not None,
            "voice_kokoro_router": self._voice_router is not None,
            "voice_micro_track_a": bool(self._micro_voice),
        }
        return {
            "lazy_mode": True,
            "loaded_organs": loaded,
            "loaded_count": sum(1 for v in loaded.values() if v),
            "turns_recorded": len(self._latency_history_ms),
            "last_voice_engine": self._last_voice_engine,
            "preferred_voice_now": self.select_voice_engine("auto"),
        }
