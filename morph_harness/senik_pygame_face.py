#!/usr/bin/env python3
"""SenikPygameFace: 60Hz Cyber-Cyan animated face with 10 randomized startup animations.

Connects live to Unified Gateway (:18080/api/face/state) and reacts to expression,
speaking amplitude/visemes, and hardware telemetry. Supports headless rendering
under SDL_VIDEODRIVER=dummy for automated testing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STARTUP_ANIMATIONS: Tuple[str, ...] = (
    "neural_scanline",
    "orbital_lock",
    "crt_phosphor_bloom",
    "quantum_coalesce",
    "sonar_pulse",
    "aperture_unfold",
    "glitch_signal_lock",
    "waveform_genesis",
    "grid_wireframe_boot",
    "organic_awakening",
)

# Cyber-blue / electric cyan / cobalt-violet / emerald palette
BG_COLOR = (5, 9, 20)           # #050914
CYAN = (0, 245, 255)            # #00F5FF
CYAN_DIM = (0, 120, 145)
VIOLET = (139, 92, 246)         # #8B5CF6
EMERALD = (16, 185, 129)        # #10B981
AMBER = (245, 158, 11)          # #F59E0B
ALERT_RED = (239, 68, 68)       # #EF4444
SLATE = (30, 41, 59)

EXPRESSION_PALETTES: Dict[str, Tuple[int, int, int]] = {
    "neutral": CYAN,
    "curious": (56, 189, 248),
    "focused": VIOLET,
    "warm": EMERALD,
    "thinking": VIOLET,
    "speaking": CYAN,
    "alert": ALERT_RED,
}

SHUTDOWN_FLAG_PATH = Path(__file__).resolve().parent / "state" / "senik_shutdown.flag"


def select_startup_animation(anim_index: Optional[int] = None) -> str:
    """Return 1-indexed animation name or random choice from STARTUP_ANIMATIONS."""
    if anim_index is not None:
        idx = (int(anim_index) - 1) % len(STARTUP_ANIMATIONS)
        return STARTUP_ANIMATIONS[idx]
    return random.choice(STARTUP_ANIMATIONS)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = _clamp(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


class SenikPygameFace:
    """60Hz Cyber-Cyan face renderer + live :18080/api/face/state poller."""

    def __init__(
        self,
        *,
        width: int = 640,
        height: int = 440,
        gateway_url: str = "http://127.0.0.1:18080",
        anim_name: Optional[str] = None,
        face_style: Optional[str] = None,
        signal_shutdown: bool = False,
        shutdown_flag_path: Optional[Path] = None,
    ) -> None:
        self.width = width
        self.height = height
        self.gateway_url = gateway_url.rstrip("/")
        self.anim_name = anim_name if anim_name in STARTUP_ANIMATIONS else select_startup_animation()
        _fs = (face_style or os.environ.get("SENIK_FACE_STYLE", "enhanced") or "enhanced").strip().lower()
        self.face_style = "classic" if _fs == "classic" else "enhanced"
        self.signal_shutdown = signal_shutdown
        self.shutdown_flag_path = shutdown_flag_path or SHUTDOWN_FLAG_PATH
        self.startup_duration = 2.2

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._state: Dict[str, Any] = {
            "expression": "neutral",
            "speaking": False,
            "amplitude": 0.0,
            "mode": "standard",
            "jetson_online": False,
            "shutdown_requested": False,
        }
        # Deterministic particles for quantum_coalesce
        rng = random.Random(999)
        self._particles: List[Tuple[float, float, float, float]] = [
            (rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95), rng.uniform(0.28, 0.72), rng.uniform(0.32, 0.65))
            for _ in range(48)
        ]
        # Lazy-loaded canonical OG SeniksPygameFace (Face + StateMachine from ../SeniksPygameFace)
        self._og_loaded = False
        self._og_face: Any = None
        self._og_brain: Any = None
        self._og_constants: Any = None
        self._og_last_expr: str = ""
        self._og_last_t: float = 0.0
        self._config_store: Any = None
        self._bridge_cfg_checked_at: float = 0.0
        self._bridge_cfg_mtime: Optional[float] = None
        self._face_bridge_enabled: bool = True

    def _is_face_bridge_enabled(self) -> bool:
        """Throttled (~2s), non-blocking, fail-open check for voice_face.face_bridge_enabled."""
        now = time.monotonic()
        if self._bridge_cfg_checked_at > 0.0 and (now - self._bridge_cfg_checked_at) < 2.0:
            return self._face_bridge_enabled
        self._bridge_cfg_checked_at = now
        try:
            try:
                from MultiAgenticSenik.morph_harness.system_config import SystemConfigStore
            except ImportError:
                from morph_harness.system_config import SystemConfigStore  # type: ignore
            if self._config_store is None:
                self._config_store = SystemConfigStore()
            cfg_path = getattr(self._config_store, "config_path", None)
            if cfg_path is not None:
                p = Path(cfg_path)
                mtime = p.stat().st_mtime if p.is_file() else None
                if self._bridge_cfg_mtime is not None and mtime != self._bridge_cfg_mtime:
                    self._config_store = SystemConfigStore(p)
                self._bridge_cfg_mtime = mtime
            self._face_bridge_enabled = bool(
                self._config_store.get_value("voice_face.face_bridge_enabled", True)
            )
        except Exception:
            self._face_bridge_enabled = True
        return self._face_bridge_enabled

    def _ensure_og_face(self) -> bool:
        """Lazily load the real SeniksPygameFace engine (Face + StateMachine) from ../SeniksPygameFace."""
        if self._og_loaded:
            return self._og_face is not None and self._og_brain is not None
        self._og_loaded = True
        try:
            import sys as _sys
            og_dir = Path(__file__).resolve().parents[2] / "SeniksPygameFace"
            if not (og_dir / "components.py").is_file() or not (og_dir / "statemachine.py").is_file():
                return False
            if str(og_dir) not in _sys.path:
                _sys.path.insert(0, str(og_dir))
            import constants as og_const  # type: ignore
            from components import Face as OgFace  # type: ignore
            from statemachine import StateMachine as OgStateMachine  # type: ignore

            self._og_constants = og_const
            self._og_face = OgFace(face_style=self.face_style)
            self._og_brain = OgStateMachine(self._og_face)
            self._og_brain.set_state("content")
            self._og_last_expr = "content"
            return True
        except Exception:
            self._og_face = None
            self._og_brain = None
            return False

    def update_state(self, patch: Dict[str, Any]) -> None:
        with self._lock:
            if patch.get("audio_clear"):
                self._state["speaking"] = False
                self._state["amplitude"] = 0.0
                self._state["expression"] = "curious"
                self._state["viseme_hints"] = []
            self._state.update(patch)
            if patch.get("viseme_hints") and not patch.get("audio_clear"):
                self._state["speaking"] = True
                self._state["amplitude"] = max(float(self._state.get("amplitude") or 0.0), 0.7)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            out = dict(self._state)
        if self._face_bridge_enabled:
            inner_poller = getattr(self, "_inner_state_poller", None)
            if inner_poller is not None:
                try:
                    out["inner_kinematics"] = inner_poller.get_kinematics()
                except Exception:
                    pass
        return out

    def _poll_gateway_loop(self) -> None:
        url = f"{self.gateway_url}/api/face/state"
        while not self._stop_event.is_set():
            if not self._is_face_bridge_enabled():
                self._stop_event.wait(0.5)
                continue
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=0.6) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        if isinstance(data, dict):
                            self.update_state(data)
            except Exception:
                pass
            self._stop_event.wait(0.25)

    def start_poller(self) -> threading.Thread:
        t = threading.Thread(target=self._poll_gateway_loop, name="senik-face-poller", daemon=True)
        t.start()
        try:
            from MultiAgenticSenik.morph_harness.face_inner_state_bridge import InnerStateFacePoller
            poller = InnerStateFacePoller(gateway_url=self.gateway_url)
            poller.start()
            self._inner_state_poller = poller
        except Exception:
            self._inner_state_poller = None
        return t

    def stop_poller(self) -> None:
        self._stop_event.set()
        poller = getattr(self, "_inner_state_poller", None)
        if poller is not None:
            try:
                poller.stop()
            except Exception:
                pass

    def write_shutdown_flag(self) -> None:
        if not self.signal_shutdown:
            return
        try:
            self.shutdown_flag_path.parent.mkdir(parents=True, exist_ok=True)
            self.shutdown_flag_path.write_text(
                json.dumps({"source": "senik_pygame_face", "ts": time.time()}),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _draw_startup_overlay(
        self,
        pg: Any,
        surface: Any,
        t: float,
        anim_name: str,
        accent: Tuple[int, int, int],
    ) -> float:
        """Render one of the 10 startup animations and return face reveal alpha [0..1]."""
        w, h = surface.get_size()
        cx, cy = w // 2, h // 2
        p = _clamp(t / self.startup_duration)

        if anim_name == "neural_scanline":
            scan_y = int(h * p)
            for y in range(0, h, 8):
                col = _lerp_color(BG_COLOR, CYAN_DIM, 0.35 if y <= scan_y else 0.08)
                pg.draw.line(surface, col, (0, y), (w, y), 1)
            pg.draw.line(surface, accent, (0, scan_y), (w, scan_y), 3)
            pg.draw.line(surface, VIOLET, (0, max(0, scan_y - 4)), (w, max(0, scan_y - 4)), 1)
            return _clamp((p - 0.2) / 0.8)

        if anim_name == "orbital_lock":
            for i, radius in enumerate((int(min(w, h) * 0.42), int(min(w, h) * 0.31), int(min(w, h) * 0.21))):
                r_now = int(radius * (1.35 - 0.35 * p))
                col = accent if i % 2 == 0 else VIOLET
                pg.draw.circle(surface, col, (cx, cy), max(8, r_now), 2)
                ang = t * (2.6 if i % 2 == 0 else -2.1) + i * 2.1
                px = int(cx + math.cos(ang) * r_now)
                py = int(cy + math.sin(ang) * r_now)
                pg.draw.circle(surface, EMERALD if i == 2 else accent, (px, py), 5)
            return _clamp((p - 0.25) / 0.75)

        if anim_name == "crt_phosphor_bloom":
            bar_w = int(w * _clamp(p * 1.6))
            bar_h = max(3, int(h * _clamp((p - 0.35) / 0.65)))
            rect = pg.Rect(cx - bar_w // 2, cy - bar_h // 2, max(4, bar_w), max(3, bar_h))
            pg.draw.rect(surface, _lerp_color(accent, BG_COLOR, p * 0.7), rect, 2)
            if p < 0.5:
                pg.draw.circle(surface, (220, 255, 255), (cx, cy), max(4, int(22 * (1.0 - p))))
            return _clamp((p - 0.35) / 0.65)

        if anim_name == "quantum_coalesce":
            for sx, sy, tx, ty in self._particles:
                ease = 1.0 - (1.0 - p) ** 3
                x = int((sx + (tx - sx) * ease) * w)
                y = int((sy + (ty - sy) * ease) * h)
                col = accent if (x + y) % 2 == 0 else VIOLET
                pg.draw.circle(surface, col, (x, y), 3 if p < 0.8 else 2)
            return _clamp((p - 0.3) / 0.7)

        if anim_name == "sonar_pulse":
            for k in range(3):
                rp = (p + k * 0.33) % 1.0
                rad = max(6, int(min(w, h) * 0.48 * rp))
                col = _lerp_color(accent, BG_COLOR, rp)
                pg.draw.circle(surface, col, (cx, cy), rad, 2)
            sweep = t * 4.2
            pg.draw.line(
                surface,
                EMERALD,
                (cx, cy),
                (int(cx + math.cos(sweep) * min(w, h) * 0.42), int(cy + math.sin(sweep) * min(w, h) * 0.42)),
                2,
            )
            return _clamp((p - 0.2) / 0.8)

        if anim_name == "aperture_unfold":
            blades = 6
            rad = int(min(w, h) * (0.08 + 0.38 * p))
            pts = [
                (int(cx + math.cos(i * math.tau / blades + p * 1.4) * rad), int(cy + math.sin(i * math.tau / blades + p * 1.4) * rad))
                for i in range(blades)
            ]
            pg.draw.polygon(surface, accent, pts, 2)
            pg.draw.polygon(surface, VIOLET, [(int((x + cx) * 0.5), int((y + cy) * 0.5)) for x, y in pts], 1)
            return _clamp((p - 0.22) / 0.78)

        if anim_name == "glitch_signal_lock":
            jitter = int((1.0 - p) * 28)
            for idx in range(7):
                by = int(h * (0.15 + idx * 0.11))
                off = int(math.sin(t * 25.0 + idx * 1.7) * jitter)
                bw = int(w * (0.45 + 0.06 * (idx % 3)))
                col = accent if idx % 2 == 0 else VIOLET
                pg.draw.rect(surface, col, pg.Rect(cx - bw // 2 + off, by, bw, 4))
            return _clamp((p - 0.3) / 0.7)

        if anim_name == "waveform_genesis":
            pts = []
            amp = (1.0 - 0.65 * p) * (h * 0.18)
            for x in range(24, w - 24, 8):
                nx = (x - 24) / max(1, w - 48)
                env = math.sin(nx * math.pi)
                y = int(cy + math.sin(nx * 14.0 + t * 8.0) * amp * env)
                pts.append((x, y))
            if len(pts) >= 2:
                pg.draw.lines(surface, accent, False, pts, 3)
                pg.draw.lines(surface, VIOLET, False, [(x, y + 6) for x, y in pts], 1)
            return _clamp((p - 0.25) / 0.75)

        if anim_name == "grid_wireframe_boot":
            step = 36
            max_x = int(w * p)
            for x in range(0, max_x + 1, step):
                pg.draw.line(surface, SLATE, (x, 0), (x, h), 1)
            for y in range(0, h, step):
                pg.draw.line(surface, SLATE, (0, y), (max_x, y), 1)
            pg.draw.rect(surface, accent, pg.Rect(cx - int(150 * p), cy - int(110 * p), max(6, int(300 * p)), max(6, int(220 * p))), 2)
            return _clamp((p - 0.25) / 0.75)

        # organic_awakening
        pulse = 0.5 + 0.5 * math.sin(t * 5.0)
        r_outer = max(10, int(min(w, h) * (0.14 + 0.28 * p + 0.02 * pulse)))
        pg.draw.circle(surface, _lerp_color(BG_COLOR, EMERALD, 0.45 * p), (cx, cy), r_outer, 2)
        pg.draw.circle(surface, accent, (cx, cy), max(6, int(r_outer * 0.68)), 2)
        return _clamp(p)

    def render_frame(
        self,
        surface: Any,
        t: float,
        *,
        anim_name: Optional[str] = None,
        expression: Optional[str] = None,
        speaking: Optional[bool] = None,
        amplitude: Optional[float] = None,
    ) -> None:
        """Render a single frame onto a Pygame surface (works headless under dummy driver)."""
        import pygame as pg

        state = self.get_state()
        anim = anim_name or self.anim_name
        expr = str(expression if expression is not None else state.get("expression", "neutral")).lower()
        is_speaking = bool(speaking if speaking is not None else state.get("speaking", False))
        amp = float(amplitude if amplitude is not None else state.get("amplitude", 0.0))
        accent = EXPRESSION_PALETTES.get(expr, CYAN)

        w, h = surface.get_size()
        cx, cy = w // 2, h // 2
        surface.fill((0, 0, 0))

        reveal = 1.0
        if t < self.startup_duration:
            reveal = self._draw_startup_overlay(pg, surface, t, anim, accent)

        if reveal <= 0.04:
            return

        # Canonical rendering via the REAL SeniksPygameFace (Face + StateMachine)
        if self._ensure_og_face():
            og_map = {
                "neutral": "content",
                "warm": "content",
                "focused": "coding",
                "speaking": "talking_tts",
                "alert": "error_encountered",
                "sleepy": "drowsy",
                "dreaming": "daydream",
                "forge": "focus_forge",
                "maximum": "maximum",
            }
            if hasattr(self._og_face, "audio_amplitude"):
                self._og_face.audio_amplitude = amp if (is_speaking or amp > 0.05) else 0.0
            target_state = "talking_tts" if (is_speaking or amp > 0.08) else og_map.get(expr, expr)
            if target_state != self._og_last_expr:
                self._og_brain.set_state(target_state)
                self._og_last_expr = target_state
                # Settle springs quickly when rendering direct keyframe snapshots
                for _ in range(28):
                    self._og_brain.update(1.0 / 60.0, mouse_pos=(400, 300))
            dt = max(1.0 / 120.0, min(0.05, (t - self._og_last_t) if t > self._og_last_t else (1.0 / 60.0)))
            self._og_last_t = t
            self._og_brain.update(dt, mouse_pos=(400 + int(math.sin(t * 0.9) * 30), 300 + int(math.cos(t * 0.65) * 18)))

            vw = int(getattr(self._og_constants, "SCREEN_WIDTH", 800))
            vh = int(getattr(self._og_constants, "SCREEN_HEIGHT", 600))
            bg = getattr(self._og_constants, "COLOR_BG", (0, 0, 0))
            og_surf = pg.Surface((vw, vh), pg.SRCALPHA)
            og_surf.fill(bg)
            self._og_face.draw(og_surf)
            scaled = pg.transform.smoothscale(og_surf, (w, h))
            if reveal < 0.99:
                scaled.set_alpha(int(255 * _clamp(reveal)))
            surface.blit(scaled, (0, 0))

            # Iconic top-right status LED dot (green when online/ready)
            dot_col = EMERALD if state.get("jetson_online", True) else VIOLET
            pg.draw.circle(surface, dot_col, (w - 16, 16), 4)
            return

        # Fallback vector renderer if ../SeniksPygameFace is absent
        halo_r = int(min(w, h) * 0.36 * (0.85 + 0.15 * reveal))
        halo_col = _lerp_color(BG_COLOR, accent, 0.35 * reveal)
        pg.draw.circle(surface, halo_col, (cx, cy), max(12, halo_r), 2)

        # Eyes: subtle gaze drift + periodic blink
        gaze_x = int(math.sin(t * 0.9) * 8)
        gaze_y = int(math.cos(t * 0.65) * 4)
        blink_cycle = t % 4.3
        blink = 0.14 if 4.12 < blink_cycle < 4.24 else 1.0

        eye_dx = int(w * 0.13)
        eye_y = int(cy - h * 0.06)
        eye_w = max(14, int(w * 0.095 * reveal))
        eye_h_base = int(h * 0.125 * reveal * blink)
        if expr == "focused":
            eye_h_base = int(eye_h_base * 0.72)
        elif expr == "curious":
            eye_h_base = int(eye_h_base * 1.12)
        eye_h = max(4, eye_h_base)

        eye_col = _lerp_color(BG_COLOR, accent, reveal)
        for sign in (-1, 1):
            ex = cx + sign * eye_dx + gaze_x
            ey = eye_y + gaze_y
            rect = pg.Rect(ex - eye_w // 2, ey - eye_h // 2, eye_w, eye_h)
            pg.draw.rect(surface, eye_col, rect, border_radius=max(4, eye_w // 3))
            # Inner iris highlight
            if eye_h > 10:
                pg.draw.circle(surface, (230, 255, 255), (ex + gaze_x // 2, ey - eye_h // 5), max(3, eye_w // 7))

        # Mouth / voice waveform
        mouth_y = int(cy + h * 0.14)
        mouth_w = int(w * 0.24 * reveal)
        if is_speaking or amp > 0.05:
            eff_amp = max(amp, 0.35 + 0.35 * abs(math.sin(t * 14.0)))
            bars = 13
            bar_gap = max(4, mouth_w // bars)
            start_x = cx - (bars * bar_gap) // 2
            for i in range(bars):
                env = math.sin(((i + 0.5) / bars) * math.pi)
                bh = max(4, int(36 * eff_amp * env * (0.6 + 0.4 * abs(math.sin(t * 16.0 + i * 0.9)))))
                bx = start_x + i * bar_gap
                col = EMERALD if i % 3 == 0 else accent
                pg.draw.rect(surface, col, pg.Rect(bx, mouth_y - bh // 2, max(3, bar_gap - 3), bh), border_radius=2)
        else:
            curve = 10 if expr in ("warm", "curious") else (-8 if expr == "alert" else 4)
            pts = []
            for i in range(15):
                frac = i / 14.0
                px = int(cx - mouth_w // 2 + frac * mouth_w)
                py = int(mouth_y + math.sin(frac * math.pi) * curve)
                pts.append((px, py))
            pg.draw.lines(surface, eye_col, False, pts, 3)

        # Telemetry status dot (top-left)
        dot_col = EMERALD if state.get("jetson_online") else VIOLET
        pg.draw.circle(surface, dot_col, (30, 30), 5)

    def run(self, *, fps: int = 60, headless_frames: int = 0) -> None:
        import pygame as pg

        pg.init()
        try:
            screen = pg.display.set_mode((self.width, self.height))
            pg.display.set_caption(f"SENIK FACE // {self.anim_name}")
            clock = pg.time.Clock()
            self.start_poller()
            t0 = time.perf_counter()
            frames = 0
            running = True
            while running:
                for ev in pg.event.get():
                    if ev.type == pg.QUIT:
                        running = False
                        self.write_shutdown_flag()
                    elif ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE:
                        running = False
                        self.write_shutdown_flag()
                if self.get_state().get("shutdown_requested"):
                    running = False
                self.render_frame(screen, time.perf_counter() - t0)
                pg.display.flip()
                frames += 1
                if headless_frames > 0 and frames >= headless_frames:
                    running = False
                clock.tick(fps)
        finally:
            self.stop_poller()
            pg.quit()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SenikPygameFace 60Hz live companion display")
    parser.add_argument("--anim", type=int, default=None, help="Startup animation 1..10 (default: random)")
    parser.add_argument("--gateway", default=os.environ.get("SENIK_GATEWAY_URL", "http://127.0.0.1:18080"))
    parser.add_argument("--signal-shutdown", action="store_true", help="Write shutdown flag on window close")
    parser.add_argument("--headless-frames", type=int, default=0, help="Render N frames and exit (for smoke tests)")
    args = parser.parse_args(argv)

    face = SenikPygameFace(
        gateway_url=args.gateway,
        anim_name=select_startup_animation(args.anim),
        signal_shutdown=args.signal_shutdown,
    )
    face.run(headless_frames=args.headless_frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
