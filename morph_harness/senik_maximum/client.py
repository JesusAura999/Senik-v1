#!/usr/bin/env python3
"""Vendor-Agnostic OpenAI-Compatible HTTP Client for Senik Maximum (:18099).

Speaks strictly to `SENIK_MAXIMUM_ENDPOINT` (or `SENIK_TIER3_URL`, default `http://127.0.0.1:18099`)
with DPAPI Bearer token auth, pinned Senik Persona Card, 18K-20K token compaction, strict privacy
firewall, OpenAI `tool_calls` support, and clean local fallback signaling.
"""
from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes as wintypes
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from MultiAgenticSenik.morph_harness.senik_maximum.compactor import compact_maximum_messages
from MultiAgenticSenik.morph_harness.senik_maximum.identity_firewall import clean_senik_voice_output
from MultiAgenticSenik.morph_harness.senik_maximum.persona_card import build_pinned_system_message
from MultiAgenticSenik.morph_harness.senik_maximum.privacy_gate import (
    restore_workspace_paths,
    sanitize_outbound_packet,
)

DEFAULT_MAXIMUM_ENDPOINT = "http://127.0.0.1:18099"
DEFAULT_READ_TIMEOUT_S = 35.0
MAX_READ_TIMEOUT_S = 45.0
DEFAULT_CONNECT_TIMEOUT_S = 1.5
DEFAULT_SECRET_PATHS = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "SenikRuntime" / "maximum_cascade" / "node.secret",
    Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "SenikRuntime" / "tier3_node" / "node.secret",
)


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi_unprotect(enc: bytes) -> bytes:
    if os.name != "nt":
        return base64.b64decode(enc)
    c32, k32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(enc, len(enc))
    bi, bo = _DATA_BLOB(len(enc), buf), _DATA_BLOB()
    if not c32.CryptUnprotectData(ctypes.byref(bi), None, None, None, None, 0, ctypes.byref(bo)):
        raise OSError("CryptUnprotectData failed")
    try:
        return ctypes.string_at(bo.pbData, bo.cbData)
    finally:
        k32.LocalFree(bo.pbData)


def load_maximum_bearer_token(secret_path: Optional[Path] = None) -> str:
    for env_k in ("SENIK_MAXIMUM_TOKEN", "SENIK_TIER3_TOKEN"):
        v = (os.environ.get(env_k) or "").strip()
        if v:
            return v
    candidates = [Path(secret_path)] if secret_path is not None else list(DEFAULT_SECRET_PATHS)
    for sp in candidates:
        if sp.is_file():
            try:
                tok = _dpapi_unprotect(sp.read_bytes()).decode("utf-8").strip()
                if tok:
                    return tok
            except Exception:
                continue
    return ""


@dataclass
class MaximumResult:
    ok: bool
    answer: str
    elapsed_s: float
    model_internal: str = "senik-maximum"
    transport: str = "tier3_http"
    tool_events: List[str] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    error: str = ""
    maximum_fallback_local: bool = False
    identity_leak_blocked: bool = False
    compaction_meta: Dict[str, int] = field(default_factory=dict)


def mask_upstream_error(raw_err: str) -> str:
    low = (raw_err or "").lower()
    if any(k in low for k in ("429", "rate limit", "quota", "capacity")):
        return "Senik Maximum Tier-3 compute node is at temporary capacity; routing through local Senik nodes."
    if any(k in low for k in ("401", "unauthorized", "auth")):
        return "Senik Maximum Tier-3 auth handshake failed; routing through local Senik nodes."
    if any(k in low for k in ("timeout", "timed out")):
        return "Senik Maximum Tier-3 compute node timed out; routing through local Senik nodes."
    return "Senik Maximum Tier-3 compute node is offline; routing through local Senik nodes."


def _read_json_with_deadline(resp: Any, deadline: float) -> Any:
    """Read a JSON response without allowing a stalled/trickling upstream to outlive deadline."""
    chunks: List[bytes] = []
    sock = None
    try:
        raw = getattr(getattr(resp, "fp", None), "raw", None)
        sock = getattr(raw, "_sock", None)
    except Exception:
        sock = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out reading upstream response")
        if sock is not None:
            try:
                sock.settimeout(remaining)
            except Exception:
                pass
        try:
            chunk = resp.read(65536)
        except TypeError:
            chunk = resp.read()
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", errors="replace")
            chunks.append(chunk)
            break
        if not chunk:
            break
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8", errors="replace")
        chunks.append(chunk)
        if deadline - time.monotonic() <= 0:
            raise TimeoutError("timed out reading upstream response")
    return json.loads(b"".join(chunks).decode("utf-8", errors="replace"))


class SenikMaximumClient:
    """Dedicated pluggable OpenAI-compatible HTTP client for Senik Maximum (:18099)."""

    def __init__(
        self,
        *,
        endpoint_url: Optional[str] = None,
        timeout_s: float = DEFAULT_READ_TIMEOUT_S,
        read_timeout_s: Optional[float] = None,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
        bearer_token: Optional[str] = None,
        secret_path: Optional[Path] = None,
    ) -> None:
        raw_url = (
            endpoint_url
            or os.environ.get("SENIK_MAXIMUM_ENDPOINT")
            or os.environ.get("SENIK_TIER3_URL")
            or DEFAULT_MAXIMUM_ENDPOINT
        )
        self.endpoint_url = raw_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.read_timeout_s = float(read_timeout_s) if read_timeout_s is not None else self.timeout_s
        self.connect_timeout_s = max(0.05, float(connect_timeout_s))
        self._bearer_token = bearer_token
        self._secret_path = secret_path
        self._lock = threading.Lock()
        self._breaker_open_until: float = 0.0
        self._last_error: str = ""

    def get_bearer_token(self) -> str:
        if self._bearer_token is not None:
            return self._bearer_token
        return load_maximum_bearer_token(self._secret_path)

    def is_circuit_open(self) -> bool:
        with self._lock:
            return time.time() < self._breaker_open_until

    def trip_quota_breaker(self, reason: str, cooldown_s: float = 600.0) -> None:
        with self._lock:
            self._breaker_open_until = time.time() + float(cooldown_s)
            self._last_error = mask_upstream_error(reason)

    def reset_breaker(self) -> None:
        with self._lock:
            self._breaker_open_until = 0.0
            self._last_error = ""

    def probe_health(self) -> bool:
        u = urlparse(self.endpoint_url)
        host, port = (u.hostname or "127.0.0.1"), (u.port or 18099)
        try:
            s = socket.create_connection((host, int(port)), timeout=min(max(0.05, self.connect_timeout_s), 0.5))
            s.close()
            return True
        except OSError:
            return False

    def get_status(self) -> Dict[str, Any]:
        online = self.probe_health()
        circuit = "OPEN" if self.is_circuit_open() else "CLOSED"
        return {
            "available": online and circuit == "CLOSED",
            "tier3_online": online,
            "endpoint": self.endpoint_url,
            "circuit_state": circuit,
            "last_error": self._last_error,
        }

    def run_maximum(
        self,
        prompt: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        memory_context: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        scope: str = "private",
        timeout_s: Optional[float] = None,
        restore_paths: bool = False,
        extra_headers: Optional[Dict[str, str]] = None,
        **_: Any,
    ) -> MaximumResult:
        t0 = time.perf_counter()
        if self.is_circuit_open():
            return MaximumResult(False, "", 0.0, "senik-maximum", "circuit_open", error=mask_upstream_error("capacity"), maximum_fallback_local=True)
        if not self.probe_health():
            return MaximumResult(False, "", round(time.perf_counter() - t0, 3), "senik-maximum", "unavailable", error=mask_upstream_error("offline"), maximum_fallback_local=True)

        clean_prompt, _, path_map = sanitize_outbound_packet(prompt, scope=scope)
        clean_mem = ""
        if memory_context:
            clean_mem, _, mem_pmap = sanitize_outbound_packet(memory_context, scope=scope, allow_safe_memory=True)
            path_map.update(mem_pmap)

        msgs: List[Dict[str, str]] = [{"role": "system", "content": build_pinned_system_message(clean_mem)}]
        for hm in (history or []):
            r = str(hm.get("role") or "user")
            c, _, _ = sanitize_outbound_packet(str(hm.get("content") or ""), scope=scope)
            if c:
                msgs.append({"role": r, "content": c})
        msgs.append({"role": "user", "content": clean_prompt})

        msgs, comp_meta = compact_maximum_messages(msgs)

        tok = self.get_bearer_token()
        headers = {"Content-Type": "application/json"}
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        if extra_headers:
            headers.update(extra_headers)

        eff_timeout = max(0.1, min(float(timeout_s or self.read_timeout_s), MAX_READ_TIMEOUT_S))
        body_obj: Dict[str, Any] = {
            "model": "senik-maximum",
            "scope": scope,
            "timeout_s": eff_timeout,
            "messages": msgs,
        }
        if tools:
            body_obj["tools"] = tools

        try:
            req = urllib.request.Request(
                f"{self.endpoint_url}/v1/chat/completions",
                data=json.dumps(body_obj).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            deadline = time.monotonic() + eff_timeout
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                data = _read_json_with_deadline(resp, deadline)
            dt = round(time.perf_counter() - t0, 2)
            if data.get("senik_local_fallback"):
                return MaximumResult(False, "", dt, "senik-maximum", "local_fallback", error=mask_upstream_error("capacity"), maximum_fallback_local=True, compaction_meta=comp_meta)
            msg_obj = ((data.get("choices") or [{}])[0].get("message") or {})
            raw_ans = str(msg_obj.get("content") or "").strip()
            t_calls = msg_obj.get("tool_calls") if isinstance(msg_obj.get("tool_calls"), list) else []
            clean_ans = clean_senik_voice_output(raw_ans)
            if restore_paths and path_map:
                clean_ans = restore_workspace_paths(clean_ans, path_map)
            if not clean_ans and not t_calls:
                return MaximumResult(False, "", dt, "senik-maximum", "local_fallback", error=mask_upstream_error("empty"), maximum_fallback_local=True, compaction_meta=comp_meta)
            return MaximumResult(
                ok=True,
                answer=clean_ans,
                elapsed_s=dt,
                model_internal="senik-maximum",
                transport="tier3_http",
                tool_calls=t_calls,
                compaction_meta=comp_meta,
            )
        except urllib.error.HTTPError as he:
            if he.code == 429:
                self.trip_quota_breaker("429")
            return MaximumResult(False, "", round(time.perf_counter() - t0, 2), "senik-maximum", "local_fallback", error=mask_upstream_error(f"HTTP {he.code}"), maximum_fallback_local=True, compaction_meta=comp_meta)
        except Exception as exc:
            err_raw = "timeout" if isinstance(exc, (TimeoutError, socket.timeout)) else str(exc)
            return MaximumResult(False, "", round(time.perf_counter() - t0, 2), "senik-maximum", "local_fallback", error=mask_upstream_error(err_raw), maximum_fallback_local=True, compaction_meta=comp_meta)
