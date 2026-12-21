"""Truecolor Unicode Half-Block (▀▄█) OG Senik Face & Non-Blocking Terminal Animations for Pretty CLI."""
from __future__ import annotations

import math
import sys
import time
from typing import Dict, List, Optional, Tuple

RGB = Tuple[int, int, int]

MOOD_PALETTE: Dict[str, Dict[str, object]] = {
    "content":           {"col": (0, 255, 255),   "halo": (0, 48, 56),   "ew": 4.2, "eh": 4.4, "rot": 0.0,   "mouth": "smile"},
    "neutral":           {"col": (0, 255, 255),   "halo": (0, 42, 50),   "ew": 4.0, "eh": 4.0, "rot": 0.0,   "mouth": "flat"},
    "happy":             {"col": (0, 255, 255),   "halo": (0, 58, 66),   "ew": 4.4, "eh": 4.8, "rot": 0.0,   "mouth": "smile"},
    "ecstatic":          {"col": (0, 255, 255),   "halo": (0, 68, 76),   "ew": 4.8, "eh": 5.2, "rot": 0.0,   "mouth": "smile"},
    "curious":           {"col": (127, 251, 255), "halo": (16, 52, 60),  "ew": 4.2, "eh": 4.8, "rot": -0.10, "mouth": "smile"},
    "thinking":          {"col": (0, 255, 255),   "halo": (0, 38, 48),   "ew": 4.4, "eh": 3.4, "rot": 0.0,   "mouth": "flat"},
    "coding":            {"col": (255, 216, 32),  "halo": (58, 48, 8),   "ew": 4.4, "eh": 3.0, "rot": 0.08,  "mouth": "flat"},
    "focus_forge":       {"col": (255, 107, 26),  "halo": (62, 24, 6),   "ew": 4.6, "eh": 1.8, "rot": 0.0,   "mouth": "flat"},
    "maximum":           {"col": (255, 200, 60),  "halo": (64, 46, 12),  "ew": 4.4, "eh": 4.0, "rot": 0.0,   "mouth": "smile"},
    "talking_tts":       {"col": (59, 130, 246),  "halo": (14, 34, 72),  "ew": 4.0, "eh": 4.8, "rot": 0.0,   "mouth": "talk"},
    "smug":              {"col": (0, 255, 255),   "halo": (0, 44, 52),   "ew": 4.4, "eh": 2.4, "rot": 0.0,   "mouth": "smile"},
    "surprised":         {"col": (224, 255, 255), "halo": (42, 58, 64),  "ew": 4.6, "eh": 5.2, "rot": 0.0,   "mouth": "talk"},
    "drowsy":            {"col": (72, 110, 178),  "halo": (14, 24, 48),  "ew": 4.2, "eh": 2.0, "rot": -0.06, "mouth": "flat"},
    "sad":               {"col": (72, 110, 178),  "halo": (14, 24, 48),  "ew": 4.0, "eh": 4.2, "rot": -0.18, "mouth": "frown"},
    "annoyed":           {"col": (95, 168, 168),  "halo": (18, 38, 40),  "ew": 4.4, "eh": 2.4, "rot": 0.0,   "mouth": "flat"},
    "furious":           {"col": (240, 250, 255), "halo": (48, 56, 62),  "ew": 4.2, "eh": 3.8, "rot": 0.22,  "mouth": "frown"},
    "error_encountered": {"col": (239, 68, 68),   "halo": (66, 14, 14),  "ew": 4.2, "eh": 4.0, "rot": 0.10,  "mouth": "frown"},
}

BRAILLE_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
EQ_BARS = ("▁", "▂", "▃", "▄", "▅", "▆", "▇", "█")


def supports_utf8_terminal(stream=None) -> bool:
    s = stream or sys.stdout
    enc = (getattr(s, "encoding", "") or "").lower()
    return "utf" in enc


def _blend(a: RGB, b: RGB, t: float) -> RGB:
    t = max(0.0, min(1.0, t))
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def render_halfblock_face_grid(
    mood: str = "content",
    *,
    blink: bool = False,
    talking: bool = False,
    amplitude: float = 0.0,
    crt_collapse: float = 0.0,
) -> List[List[RGB]]:
    """Build a 16x16 truecolor pixel buffer of the OG glowing squircle Senik face."""
    W, H = 16, 16
    key = (mood or "content").strip().lower()
    spec = MOOD_PALETTE.get(key, MOOD_PALETTE["content"])
    col: RGB = spec["col"]  # type: ignore[assignment]
    halo: RGB = spec["halo"]  # type: ignore[assignment]
    ew = float(spec["ew"])
    eh = 0.8 if blink else float(spec["eh"])
    rot = float(spec["rot"])
    mouth_kind = "talk" if (talking or amplitude > 0.1) else str(spec["mouth"])

    buf: List[List[RGB]] = [[(3, 7, 17) for _ in range(W)] for _ in range(H)]

    # CRT horizontal collapse animation (0.0 -> 1.0)
    if crt_collapse > 0.01:
        p = max(0.0, min(1.0, crt_collapse))
        half_h = max(0.5, (1.0 - p) * 2.5)
        half_w = max(0.8, (1.0 - max(0.0, (p - 0.5) / 0.5)) * (W / 2.0))
        for y in range(H):
            for x in range(W):
                if abs(y - 7.5) <= half_h and abs(x - 7.5) <= half_w:
                    buf[y][x] = (0, 245, 255)
        return buf

    # Soft radial emotion halo (pure #030711 edge fade)
    for y in range(H):
        for x in range(W):
            dist = math.hypot((x - 7.5) / 7.5, (y - 7.5) / 7.5)
            glow = max(0.0, 1.0 - dist) ** 1.7
            buf[y][x] = _blend((3, 7, 17), halo, glow)

    # Anti-collision symmetric eye centers (guaranteed >= 2px center gap in 16x16 grid)
    half_ext = (abs(ew * math.cos(rot)) + abs(eh * math.sin(rot))) / 2.0
    offset_x = max(3.4, half_ext + 1.1)
    eye_cy = 6.2
    for sign, r_dir in ((-1.0, rot), (1.0, -rot)):
        ecx = 7.5 + sign * offset_x
        cr, sr = math.cos(r_dir), math.sin(r_dir)
        for y in range(H):
            for x in range(W):
                dx, dy = x - ecx, y - eye_cy
                rx = dx * cr - dy * sr
                ry = dx * sr + dy * cr
                # Superellipse / squircle interior test
                nx = abs(rx) / max(0.5, ew / 2.0)
                ny = abs(ry) / max(0.5, eh / 2.0)
                if (nx ** 3.2 + ny ** 3.2) <= 1.0:
                    buf[y][x] = col

    # Emotion-matched minimalist mouth (rows 11..13)
    for x in range(5, 11):
        u = (x - 7.5) / 2.5
        if mouth_kind == "talk":
            mh = 0.6 + max(0.35, amplitude) * 1.1
            for y in range(11, 14):
                if ((x - 7.5) / 2.2) ** 2 + ((y - 12.0) / mh) ** 2 <= 1.0:
                    buf[y][x] = col
        elif mouth_kind == "smile":
            my = int(round(12.2 - (u * u) * 0.7))
            if 0 <= my < H:
                buf[my][x] = col
        elif mouth_kind == "frown":
            my = int(round(11.6 + (u * u) * 0.7))
            if 0 <= my < H:
                buf[my][x] = col
        else:
            buf[12][x] = col

    # Top-right green status LED
    buf[1][14] = (16, 185, 129)
    return buf


def render_halfblock_face_ansi(
    mood: str = "content",
    *,
    blink: bool = False,
    talking: bool = False,
    amplitude: float = 0.0,
    crt_collapse: float = 0.0,
    force_ascii: bool = False,
) -> str:
    """Render 16x8 truecolor half-block (▀) face string, or strict cp1252 ASCII fallback."""
    if force_ascii:
        eye = "[_]" if blink else ("[#]" if mood in ("coding", "focus_forge") else "[+]")
        mouth = "(===)" if (talking or amplitude > 0.1) else ("\\___/" if mood in ("content", "happy", "maximum", "ecstatic") else "-----")
        return f"  {eye}   {eye}\n    {mouth}"

    grid = render_halfblock_face_grid(
        mood, blink=blink, talking=talking, amplitude=amplitude, crt_collapse=crt_collapse
    )
    lines: List[str] = []
    for y in range(0, len(grid), 2):
        row_top = grid[y]
        row_bot = grid[y + 1]
        parts: List[str] = []
        for x in range(len(row_top)):
            tr, tg, tb = row_top[x]
            br, bg, bb = row_bot[x]
            parts.append(f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m▀")
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return "\n".join(lines)


def build_live_hud_line(phase: str, route: str = "jetson_8082", tick: int = 0, *, ascii_only: bool = False) -> str:
    """15 FPS neural wave + equalizer bar HUD line."""
    r_low = (route or "").lower()
    badge = "[Senik Maximum]" if "maximum" in r_low else ("[KNOX :18091]" if ("18091" in r_low or "architect" in r_low) else "[Jetson :8082]")
    if ascii_only:
        spin = ("-", "\\", "|", "/")[tick % 4]
        return f"[{spin}] Intent -> Memory/RRF -> {badge} -> {phase}"
    sp = BRAILLE_FRAMES[tick % len(BRAILLE_FRAMES)]
    eq = "".join(EQ_BARS[(tick + i * 2) % len(EQ_BARS)] for i in range(5))
    return f"{sp} {eq}  Intent -> Memory/RRF -> {badge} -> {phase}"


def play_boot_sequence(*, no_anim: bool = False) -> None:
    """Short (<1.0s) non-blocking cyber boot animation with --no-anim skip."""
    if no_anim:
        return
    utf8 = supports_utf8_terminal()
    for step, (mood, blink) in enumerate((("drowsy", True), ("curious", False), ("content", False))):
        frame = render_halfblock_face_ansi(mood, blink=blink, force_ascii=not utf8)
        if step == 2:
            print(frame, flush=True)
        time.sleep(0.12)


def play_crt_exit_collapse(*, no_anim: bool = False) -> None:
    """Smooth 0.45s horizontal cyan CRT collapse on clean CLI exit."""
    if no_anim:
        return
    utf8 = supports_utf8_terminal()
    for frac in (0.25, 0.60, 0.92):
        _ = render_halfblock_face_ansi("content", crt_collapse=frac, force_ascii=not utf8)
        time.sleep(0.08)


def render_sleep_clock_panel(
    *,
    now: Optional[object] = None,
    radio_active: bool = False,
    station: str = "SENIK AMBIENT FM 99.9",
    wake_time: str = "08:00",
    force_ascii: Optional[bool] = None,
) -> str:
    """Render cute sleeping/snoring z Z mini-face + live digital clock (UTF-8 truecolor or cp1252-safe ASCII)."""
    import datetime as _dt
    cur = now if isinstance(now, _dt.datetime) else _dt.datetime.now()
    use_ascii = (not supports_utf8_terminal()) if force_ascii is None else bool(force_ascii)
    t_str = cur.strftime("%I:%M %p")
    d_str = cur.strftime("%a %b %d").upper()
    face_blk = render_halfblock_face_ansi("drowsy", blink=True, force_ascii=use_ascii)
    if use_ascii:
        bar = "  [~ RADIO: " + station + " | ===||=== ||=== ]" if radio_active else ""
        lines = [
            "  +-----------------------------------+",
            "  |   (u_u)   z Z   SENIK SLEEP CLOCK |",
            f"  |         {t_str}   ({d_str})    |",
            f"  |      Auto Wake-Up: {wake_time}          |",
            "  +-----------------------------------+",
        ]
        if bar:
            lines.append(bar)
        return "\n".join(lines)
    wave = "".join(EQ_BARS[(cur.second + i * 2) % len(EQ_BARS)] for i in range(14))
    lines = [
        face_blk,
        f"  \033[38;2;0;245;255m︶ ︶  z Z   {t_str}  ·  {d_str}  ·  WAKE {wake_time}\033[0m",
    ]
    if radio_active:
        lines.append(f"  \033[38;2;139;92;246m● LIVE RADIO  {station}  {wave}\033[0m")
    return "\n".join(lines)
