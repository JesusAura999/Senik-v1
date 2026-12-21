"""Semantic Orthogonal LoRA Router for per-turn (soul, coder, tools) adapter blending."""
from __future__ import annotations

import json
import math
import time
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

DEFAULT_EMBED_URL = "http://127.0.0.1:18094/v1/embeddings"
REDUNDANT_DELTA_THRESHOLD = 0.05

HARNESS_OVERRIDES: Dict[str, Dict[str, float]] = {
    "agent_tools": {"soul": 0.0, "coder": 0.3, "tools": 0.8},
    "senik_patch": {"soul": 0.1, "coder": 0.75, "tools": 0.35},
    "discord_chat": {"soul": 0.85, "coder": 0.0, "tools": 0.1},
}

LANE_ANCHORS: Dict[str, Tuple[str, ...]] = {
    "soul": (
        "warm grounded companion conversation feelings tired rest memory continuity family",
        "casual chat friendly check-in how are you doing today",
    ),
    "coder": (
        "refactor python function fix bug syntax error pytest unit test multi-file patch diff",
        "implement algorithm optimize code module architecture",
    ),
    "tools": (
        "strict json tool call schema arguments list_dir read_file edit_file run_pytest_targeted",
        "execute command check cluster telemetry inspect health status",
    ),
}

_LANE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "soul": ("tired", "feel", "hey", "morning", "night", "rest", "remember", "family", "cari", "luna", "friend", "chat"),
    "coder": ("python", "bug", "patch", "refactor", "pytest", "class", "function", "syntax", "diff", "implement", "fix", "code"),
    "tools": ("json", "schema", "tool", "edit_file", "read_file", "list_dir", "run_pytest", "telemetry", "health", "call"),
}


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _clamp01(v: float) -> float:
    return round(max(0.0, min(1.0, float(v))), 4)


def build_lora_adapters_payload(
    scales: Dict[str, float],
    adapter_id_map: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Build the exact llama-server POST /lora-adapters JSON body."""
    payload: List[Dict[str, Any]] = []
    for lane, adapter_id in adapter_id_map.items():
        if lane in scales:
            payload.append({"id": int(adapter_id), "scale": _clamp01(scales[lane])})
    payload.sort(key=lambda item: item["id"])
    return payload


class OrthogonalLoRARouter:
    """Routes each turn to a normalized (soul, coder, tools) LoRA scale vector."""

    def __init__(
        self,
        *,
        embed_url: str = DEFAULT_EMBED_URL,
        embed_timeout_s: float = 0.25,
        embed_fn: Optional[Callable[[str], Optional[List[float]]]] = None,
        max_total_scale: float = 0.65,
    ) -> None:
        self.embed_url = embed_url
        self.embed_timeout_s = float(embed_timeout_s)
        self._embed_fn = embed_fn
        self.max_total_scale = max(0.05, float(max_total_scale))
        self._anchor_vecs: Dict[str, List[List[float]]] = {}
        self._last_payload: Dict[int, float] = {}
        self.last_blend: Dict[str, Any] = {
            "lane": "default",
            "scales": {"soul": 0.25, "coder": 0.2, "tools": 0.2},
            "source": "init",
            "updated_at": time.time(),
        }

    def _embed(self, text: str) -> Optional[List[float]]:
        if self._embed_fn is not None:
            return self._embed_fn(text)
        body = json.dumps({"input": text}).encode("utf-8")
        req = urllib.request.Request(
            self.embed_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.embed_timeout_s) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace") or "{}")
                rows = data.get("data") or []
                if rows and isinstance(rows[0].get("embedding"), list):
                    return [float(x) for x in rows[0]["embedding"]]
        except Exception:
            return None
        return None

    def _ensure_anchors(self) -> bool:
        if self._anchor_vecs:
            return True
        built: Dict[str, List[List[float]]] = {}
        for lane, phrases in LANE_ANCHORS.items():
            vecs: List[List[float]] = []
            for p in phrases:
                v = self._embed(p)
                if v is None:
                    return False
                vecs.append(v)
            built[lane] = vecs
        self._anchor_vecs = built
        return True

    def apply_norm_cap(self, scales: Dict[str, float]) -> Dict[str, float]:
        """Proportionally scale blend down when sum(scales) exceeds max_total_scale."""
        norm = {k: _clamp01(scales.get(k, 0.0)) for k in ("soul", "coder", "tools")}
        total = sum(norm.values())
        if total > self.max_total_scale and total > 1e-9:
            factor = self.max_total_scale / total
            norm = {k: round(v * factor, 4) for k, v in norm.items()}
        return norm

    def _record(self, lane: str, scales: Dict[str, float], source: str) -> Dict[str, float]:
        norm = self.apply_norm_cap(scales)
        self.last_blend = {"lane": lane, "scales": norm, "source": source, "updated_at": time.time()}
        return norm

    def route(
        self,
        text: str,
        *,
        surface: str = "",
        harness_mode: str = "",
    ) -> Dict[str, float]:
        """Return normalized {'soul': float, 'coder': float, 'tools': float} scales."""
        hm = str(harness_mode or "").strip().lower()
        surf = str(surface or "").strip().lower()
        if hm in HARNESS_OVERRIDES:
            return self._record(hm, HARNESS_OVERRIDES[hm], "override")
        if surf == "discord" and not hm:
            return self._record("discord_chat", HARNESS_OVERRIDES["discord_chat"], "override")

        raw = str(text or "").strip()
        if raw and self._ensure_anchors():
            q_vec = self._embed(raw)
            if q_vec is not None:
                sims = {
                    lane: max(_cosine(q_vec, a_vec) for a_vec in vecs)
                    for lane, vecs in self._anchor_vecs.items()
                }
                top_lane = max(sims, key=lambda k: sims[k])
                # Softmax-like bounded normalization anchored so the top lane feels crisp (~0.75-0.9)
                floor = min(sims.values())
                shifted = {k: max(0.0, v - floor) for k, v in sims.items()}
                mx = max(shifted.values())
                if mx > 1e-6:
                    scaled = {k: _clamp01(0.85 * (v / mx)) for k, v in shifted.items()}
                else:
                    scaled = {"soul": 0.4, "coder": 0.4, "tools": 0.4}
                return self._record(top_lane, scaled, "embedding")

        # Fail-open lexical heuristic fallback when :18094 is offline
        low = raw.lower()
        hits = {lane: sum(1 for kw in kws if kw in low) for lane, kws in _LANE_KEYWORDS.items()}
        total = sum(hits.values())
        if total == 0:
            return self._record("balanced", {"soul": 0.5, "coder": 0.25, "tools": 0.25}, "heuristic_default")
        top_lane = max(hits, key=lambda k: hits[k])
        mx = max(hits.values())
        scaled = {k: _clamp01(0.85 * (v / mx)) for k, v in hits.items()}
        return self._record(top_lane, scaled, "heuristic")

    def apply_lora_blend(
        self,
        base_url: str,
        payload: List[Dict[str, Any]],
        *,
        timeout: float = 1.5,
        post_fn: Optional[Callable[[str, List[Dict[str, Any]], float], Any]] = None,
    ) -> Dict[str, Any]:
        """POST /lora-adapters only when max scale delta >= 0.05."""
        cur_map = {int(item["id"]): _clamp01(item["scale"]) for item in payload}
        if self._last_payload and set(cur_map.keys()) == set(self._last_payload.keys()):
            max_delta = max(abs(cur_map[k] - self._last_payload[k]) for k in cur_map)
            if max_delta < REDUNDANT_DELTA_THRESHOLD:
                return {"ok": True, "skipped": True, "reason": "delta_below_threshold", "max_delta": round(max_delta, 4)}

        url = f"{str(base_url).rstrip('/')}/lora-adapters"
        if post_fn is not None:
            post_fn(url, payload, timeout)
        else:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout):
                pass
        self._last_payload = cur_map
        return {"ok": True, "skipped": False, "payload": payload}
