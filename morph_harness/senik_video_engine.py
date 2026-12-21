"""SenikVideoEngine — Multi-Frame Video Analysis for Discord Videos (SenikVSS-500M + Senik-Core-4B Vision).

Extracts uniform keyframes from Discord video attachments (.mp4/.mov/.webm/.mkv) in RAM,
runs Lysandra999/SenikVSS-500M temporal understanding when available, and hands the
multi-frame visual strip + motion context to Senik-Core-4B (:8082) through the full Harness.
"""

from __future__ import annotations

import base64
import io
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple


def extract_video_keyframes(raw_bytes: bytes, filename: str = "clip.mp4", max_frames: int = 4, max_side: int = 768) -> List[str]:
    """Extract up to `max_frames` evenly spaced JPEG data URIs from video bytes (0 B left on disk)."""
    if not raw_bytes:
        return []
    uris: List[str] = []

    # Path 1: PyAV (streaming downscale during decode — never buffer 120 full-res 4K frames in RAM)
    try:
        import av
        from PIL import Image
        container = av.open(io.BytesIO(raw_bytes))
        try:
            stream = container.streams.video[0]
            total_est = int(getattr(stream, "frames", 0) or 0)
            stride = max(1, total_est // max(1, max_frames * 2)) if total_est > max_frames * 2 else 1
            sampled_thumbs: List[Any] = []
            for idx_f, frame in enumerate(container.decode(stream)):
                if idx_f >= 120:
                    break
                if stride > 1 and (idx_f % stride != 0) and idx_f != 0:
                    continue
                im = frame.to_image().convert("RGB")
                im.thumbnail((max_side, max_side))
                sampled_thumbs.append(im)
                if len(sampled_thumbs) >= max(max_frames * 3, 12):
                    break
        finally:
            container.close()
        if sampled_thumbs:
            n = len(sampled_thumbs)
            idxs = [0] if n == 1 else sorted(set(int(round(i * (n - 1) / max(1, max_frames - 1))) for i in range(min(max_frames, n))))
            for idx in idxs[:max_frames]:
                buf = io.BytesIO()
                sampled_thumbs[idx].save(buf, format="JPEG", quality=82)
                uris.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
            return uris
    except Exception:
        pass

    # Path 2: OpenCV (cv2) via ephemeral tempdir with guaranteed cap.release() in finally
    try:
        import cv2
        from PIL import Image
        suffix = Path(filename).suffix or ".mp4"
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / f"clip{suffix}"
            vp.write_bytes(raw_bytes)
            cap = cv2.VideoCapture(str(vp))
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total <= 0:
                    total = 30
                idxs = sorted(set(int(round(i * max(1, total - 1) / max(1, max_frames - 1))) for i in range(max_frames)))
                for idx in idxs[:max_frames]:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    im = Image.fromarray(rgb)
                    im.thumbnail((max_side, max_side))
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=82)
                    uris.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
            finally:
                cap.release()
        if uris:
            return uris
    except Exception:
        pass

    # Path 3: ffmpeg CLI fallback
    try:
        from PIL import Image
        suffix = Path(filename).suffix or ".mp4"
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / f"clip{suffix}"
            vp.write_bytes(raw_bytes)
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(vp), "-vf", f"fps=1,scale={max_side}:-1", "-frames:v", str(max_frames), str(Path(td) / "f_%02d.jpg")],
                check=True, capture_output=True, timeout=25, creationflags=creation,
            )
            for jp in sorted(Path(td).glob("f_*.jpg"))[:max_frames]:
                uris.append("data:image/jpeg;base64," + base64.b64encode(jp.read_bytes()).decode("ascii"))
    except Exception:
        pass
    return uris
