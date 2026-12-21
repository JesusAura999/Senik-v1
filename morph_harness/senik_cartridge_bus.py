#!/usr/bin/env python3
"""Project Local Superiority — Dynamic LoRA & Control-Vector Cartridge Bus."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

MULTI_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = MULTI_DIR / "morph_harness" / "state" / "cartridges_manifest.json"

NODE_ENDPOINTS: Dict[str, str] = {
    "knox_18091": os.environ.get("edge_router_LLM_URL", "http://127.0.0.1:18091").rstrip("/"),
    "jetson_8082": f"http://{os.environ.get('JETSON_HOST', '192.168.55.1')}:8082",
}


def compute_gguf_sha256_prefix(path: Path, *, sample_bytes: int = 16 * 1024 * 1024) -> str:
    """Fast deterministic SHA-256 prefix over file size + leading 16 MiB of a GGUF file."""
    p = Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    h.update(str(p.stat().st_size).encode("ascii"))
    with p.open("rb") as f:
        h.update(f.read(sample_bytes))
    return h.hexdigest()[:16]


@dataclass
class CartridgeSpec:
    id: str
    name: str
    domain: str
    target_node: str  # "knox_18091" | "jetson_8082"
    base_model_id: str
    base_model_sha256_prefix: str
    adapter_type: str = "standard_lora"  # "standard_lora" | "alora" | "control_vector"
    gguf_path: str = ""
    size_bytes: int = 0
    rank: int = 16
    default_scale: float = 1.0
    crucible_score: float = 0.0
    graduated_local: bool = False
    rfid_uid: str = ""
    adapter_index: int = 0
    keywords: List[str] = field(default_factory=list)


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 0 and nb > 0) else 0.0


class SenikCartridgeBus:
    """Vendor-free local-first LoRA & Control-Vector Cartridge Bus across KNOX and Jetson."""

    def __init__(
        self,
        manifest_path: Optional[Path] = None,
        *,
        node_endpoints: Optional[Dict[str, str]] = None,
        embed_url: Optional[str] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST_PATH
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.node_endpoints = dict(node_endpoints or NODE_ENDPOINTS)
        self.embed_url = (embed_url or os.environ.get("SENIK_EMBEDDING_URL", "http://127.0.0.1:18094")).rstrip("/")
        self._cartridges: Dict[str, CartridgeSpec] = {}
        self._active_scales: Dict[str, Dict[str, float]] = {"knox_18091": {}, "jetson_8082": {}}
        self._node_base_hashes: Dict[str, str] = {}
        self._embed_cache: Dict[str, List[float]] = {}
        self._local_turns: int = 0
        self._tier3_turns: int = 0
        self._last_swap_ms: float = 0.0
        self.load_manifest()

    def load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            self.save_manifest()
            return
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self._cartridges.clear()
        for item in data.get("cartridges", []):
            if isinstance(item, dict) and item.get("id"):
                spec = CartridgeSpec(
                    id=str(item["id"]),
                    name=str(item.get("name") or item["id"]),
                    domain=str(item.get("domain") or "general"),
                    target_node=str(item.get("target_node") or "knox_18091"),
                    base_model_id=str(item.get("base_model_id") or ""),
                    base_model_sha256_prefix=str(item.get("base_model_sha256_prefix") or ""),
                    adapter_type=str(item.get("adapter_type") or "standard_lora"),
                    gguf_path=str(item.get("gguf_path") or ""),
                    size_bytes=int(item.get("size_bytes") or 0),
                    rank=int(item.get("rank") or 16),
                    default_scale=float(item.get("default_scale", 1.0)),
                    crucible_score=float(item.get("crucible_score", 0.0)),
                    graduated_local=bool(item.get("graduated_local", False)),
                    rfid_uid=str(item.get("rfid_uid") or ""),
                    adapter_index=int(item.get("adapter_index") or 0),
                    keywords=list(item.get("keywords") or []),
                )
                self._cartridges[spec.id] = spec
        self._node_base_hashes = dict(data.get("node_base_hashes") or {})
        tel = data.get("telemetry") or {}
        self._local_turns = int(tel.get("local_turns", 0))
        self._tier3_turns = int(tel.get("tier3_turns", 0))

    def save_manifest(self) -> None:
        independence = self.compute_local_independence()
        payload = {
            "version": 1,
            "node_base_hashes": self._node_base_hashes,
            "telemetry": {
                "local_turns": self._local_turns,
                "tier3_turns": self._tier3_turns,
                "local_independence_pct": independence["local_independence_pct"],
                "graduated_count": independence["graduated_count"],
                "graduated_domains": independence["graduated_domains"],
            },
            "cartridges": [asdict(c) for c in self._cartridges.values()],
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def register_cartridge(self, spec: CartridgeSpec, *, save: bool = True) -> CartridgeSpec:
        self._cartridges[spec.id] = spec
        self._embed_cache.pop(spec.id, None)
        if save:
            self.save_manifest()
        return spec

    def set_node_base_hash(self, target_node: str, sha256_prefix: str, *, save: bool = True) -> None:
        self._node_base_hashes[target_node] = str(sha256_prefix or "").strip()
        if save:
            self.save_manifest()

    def get_cartridge(self, cartridge_id: str) -> Optional[CartridgeSpec]:
        return self._cartridges.get(cartridge_id)

    def find_by_rfid(self, rfid_uid: str) -> Optional[CartridgeSpec]:
        uid = (rfid_uid or "").strip().upper()
        if not uid:
            return None
        for c in self._cartridges.values():
            if c.rfid_uid and c.rfid_uid.strip().upper() == uid:
                return c
        return None

    def list_cartridges(self) -> List[Dict[str, Any]]:
        return [asdict(c) for c in self._cartridges.values()]

    def list_active(self, target_node: Optional[str] = None) -> Dict[str, Any]:
        if target_node:
            return dict(self._active_scales.get(target_node, {}))
        return {k: dict(v) for k, v in self._active_scales.items()}

    def _is_stackable_steering(self, spec: CartridgeSpec) -> bool:
        return spec.adapter_type == "control_vector" or spec.id == "steering_tool_json"

    def _post_lora_adapters(
        self,
        target_node: str,
        adapters_payload: List[Dict[str, Any]],
        *,
        http_post_fn: Optional[Callable[[str, List[Dict[str, Any]]], Any]] = None,
        timeout_s: float = 5.0,
    ) -> Tuple[bool, str, float]:
        url = f"{self.node_endpoints.get(target_node, '').rstrip('/')}/lora-adapters"
        t0 = time.perf_counter()
        try:
            if http_post_fn is not None:
                http_post_fn(url, adapters_payload)
            else:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(adapters_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as r:
                    r.read()
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._last_swap_ms = ms
            return True, "ok", ms
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return False, str(exc), ms

    def activate_cartridge(
        self,
        cartridge_id: str,
        *,
        scale: Optional[float] = None,
        active_base_sha: Optional[str] = None,
        http_post_fn: Optional[Callable[[str, List[Dict[str, Any]]], Any]] = None,
    ) -> Dict[str, Any]:
        spec = self._cartridges.get(cartridge_id)
        if spec is None:
            return {"ok": False, "error": f"Unknown cartridge: {cartridge_id}"}

        node = spec.target_node
        expected_sha = (active_base_sha if active_base_sha is not None else self._node_base_hashes.get(node, "")).strip()
        if spec.base_model_sha256_prefix and expected_sha and spec.base_model_sha256_prefix != expected_sha:
            return {
                "ok": False,
                "error": f"Base model SHA-256 mismatch for {cartridge_id}: expected {expected_sha}, cartridge built for {spec.base_model_sha256_prefix}",
            }

        target_scale = float(spec.default_scale if scale is None else scale)
        node_state = self._active_scales.setdefault(node, {})

        # Single-specialist exclusivity: zero other non-stackable adapters on this node
        if not self._is_stackable_steering(spec):
            for cid in list(node_state.keys()):
                other = self._cartridges.get(cid)
                if cid != spec.id and (other is None or not self._is_stackable_steering(other)):
                    node_state[cid] = 0.0
        node_state[spec.id] = target_scale

        # Build POST /lora-adapters payload for all registered adapters on this node
        payload: List[Dict[str, Any]] = []
        for cid, cspec in self._cartridges.items():
            if cspec.target_node != node:
                continue
            sc = float(node_state.get(cid, 0.0))
            payload.append({"id": int(cspec.adapter_index), "scale": sc})

        ok, note, swap_ms = self._post_lora_adapters(node, payload, http_post_fn=http_post_fn)
        return {
            "ok": ok,
            "cartridge_id": spec.id,
            "target_node": node,
            "scale": target_scale,
            "swap_ms": swap_ms,
            "payload": payload,
            "active_scales": dict(node_state),
            "note": note,
        }

    def deactivate_all(
        self,
        target_node: str,
        *,
        http_post_fn: Optional[Callable[[str, List[Dict[str, Any]]], Any]] = None,
    ) -> Dict[str, Any]:
        node_state = self._active_scales.setdefault(target_node, {})
        for cid in list(node_state.keys()):
            node_state[cid] = 0.0
        payload = [
            {"id": int(c.adapter_index), "scale": 0.0}
            for c in self._cartridges.values()
            if c.target_node == target_node
        ]
        ok, note, swap_ms = self._post_lora_adapters(target_node, payload, http_post_fn=http_post_fn)
        return {"ok": ok, "target_node": target_node, "swap_ms": swap_ms, "payload": payload, "note": note}

    def _embed_text(self, text: str, *, timeout_s: float = 0.4) -> Optional[List[float]]:
        if not self.embed_url:
            return None
        try:
            body = json.dumps({"input": text[:1000], "model": "embeddinggemma"}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.embed_url}/v1/embeddings",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            emb = ((data.get("data") or [{}])[0]).get("embedding")
            return [float(x) for x in emb] if isinstance(emb, list) and emb else None
        except Exception:
            return None

    def select_cartridge_for_prompt(
        self,
        prompt: str,
        *,
        target_node: Optional[str] = None,
        min_score: float = 0.35,
        use_embeddings: bool = True,
    ) -> Dict[str, Any]:
        """Sub-10ms semantic cartridge dispatcher (EmbeddingGemma 2 :18094 + fast keyword fallback)."""
        t0 = time.perf_counter()
        candidates = [
            c for c in self._cartridges.values()
            if c.graduated_local and (target_node is None or c.target_node == target_node) and not self._is_stackable_steering(c)
        ]
        if not candidates:
            return {"matched": False, "cartridge": None, "score": 0.0, "route_ms": round((time.perf_counter() - t0) * 1000.0, 2), "method": "none"}

        best: Optional[CartridgeSpec] = None
        best_score = 0.0
        method = "keyword"

        q_emb = self._embed_text(prompt) if use_embeddings else None
        if q_emb is not None:
            method = "embedding"
            for c in candidates:
                c_emb = self._embed_cache.get(c.id)
                if c_emb is None:
                    proto = f"{c.name} {c.domain} {' '.join(c.keywords)}"
                    c_emb = self._embed_text(proto)
                    if c_emb is not None:
                        self._embed_cache[c.id] = c_emb
                if c_emb is not None:
                    sc = _cosine(q_emb, c_emb)
                    if sc > best_score:
                        best_score = sc
                        best = c

        if best is None or best_score < min_score:
            # Fast lexical keyword fallback
            toks = set(re.findall(r"[a-z0-9_]+", (prompt or "").lower()))
            kw_best: Optional[CartridgeSpec] = None
            kw_score = 0.0
            for c in candidates:
                c_toks = set(re.findall(r"[a-z0-9_]+", f"{c.domain} {c.name} {' '.join(c.keywords)}".lower()))
                if not c_toks:
                    continue
                overlap = len(toks & c_toks)
                sc = min(1.0, overlap / max(1, min(3, len(c_toks))))
                if sc > kw_score:
                    kw_score = sc
                    kw_best = c
            if kw_score >= min_score and kw_score > best_score:
                best = kw_best
                best_score = kw_score
                method = "keyword"

        route_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if best is not None and best_score >= min_score:
            return {"matched": True, "cartridge": asdict(best), "score": round(best_score, 4), "route_ms": route_ms, "method": method}
        return {"matched": False, "cartridge": None, "score": round(best_score, 4), "route_ms": route_ms, "method": method}

    def record_turn_route(self, *, is_local: bool, save: bool = False) -> None:
        if is_local:
            self._local_turns += 1
        else:
            self._tier3_turns += 1
        if save:
            self.save_manifest()

    def compute_local_independence(self) -> Dict[str, Any]:
        total = self._local_turns + self._tier3_turns
        pct = round((self._local_turns / total) * 100.0, 2) if total > 0 else 100.0
        grad_domains = sorted({c.domain for c in self._cartridges.values() if c.graduated_local})
        return {
            "local_turns": self._local_turns,
            "tier3_turns": self._tier3_turns,
            "total_turns": total,
            "local_independence_pct": pct,
            "graduated_domains": grad_domains,
            "graduated_count": len(grad_domains),
            "last_swap_ms": self._last_swap_ms,
        }

    def promote_graduated_cartridge(
        self,
        cartridge_id: str,
        *,
        expected_base_sha256_prefix: Optional[str] = None,
        crucible_score: Optional[float] = None,
        min_crucible_score: float = 0.85,
        save: bool = True,
    ) -> Dict[str, Any]:
        spec = self._cartridges.get(cartridge_id)
        if spec is None:
            return {"ok": False, "error": f"Unknown cartridge: {cartridge_id}", "graduated_local": False}
        expected = (
            str(expected_base_sha256_prefix).strip()
            if expected_base_sha256_prefix is not None
            else str(self._node_base_hashes.get(spec.target_node, "")).strip()
        )
        if not spec.base_model_sha256_prefix or not expected or spec.base_model_sha256_prefix != expected:
            return {
                "ok": False,
                "error": "base_model_sha256_mismatch",
                "cartridge_id": cartridge_id,
                "expected_base_sha256_prefix": expected,
                "cartridge_base_sha256_prefix": spec.base_model_sha256_prefix,
                "graduated_local": spec.graduated_local,
            }
        score = float(spec.crucible_score if crucible_score is None else crucible_score)
        if score < float(min_crucible_score):
            return {
                "ok": False,
                "error": "crucible_score_below_threshold",
                "cartridge_id": cartridge_id,
                "crucible_score": score,
                "min_crucible_score": float(min_crucible_score),
                "graduated_local": spec.graduated_local,
            }
        spec.crucible_score = round(min(1.0, max(0.0, score)), 4)
        spec.graduated_local = True
        if save:
            self.save_manifest()
        ind = self.compute_local_independence()
        return {
            "ok": True,
            "cartridge_id": cartridge_id,
            "graduated_local": True,
            "crucible_score": spec.crucible_score,
            "base_model_sha256_prefix": spec.base_model_sha256_prefix,
            "local_independence_pct": ind["local_independence_pct"],
            "graduated_count": ind["graduated_count"],
            "graduated_domains": ind["graduated_domains"],
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "manifest_path": str(self.manifest_path),
            "node_base_hashes": dict(self._node_base_hashes),
            "active_adapters": self.list_active(),
            "cartridges": self.list_cartridges(),
            **self.compute_local_independence(),
        }


def promote_graduated_cartridge(
    cartridge_id: str,
    *,
    expected_base_sha256_prefix: Optional[str] = None,
    crucible_score: Optional[float] = None,
    manifest_path: Optional[Path] = None,
    min_crucible_score: float = 0.85,
    save: bool = True,
) -> Dict[str, Any]:
    """Verify base-model hash + crucible score and graduate a cartridge into local independence."""
    bus = SenikCartridgeBus(manifest_path=manifest_path)
    return bus.promote_graduated_cartridge(
        cartridge_id,
        expected_base_sha256_prefix=expected_base_sha256_prefix,
        crucible_score=crucible_score,
        min_crucible_score=min_crucible_score,
        save=save,
    )


DEFAULT_CARTRIDGE_HARVEST = MULTI_DIR / "morph_harness" / "state" / "cartridge_harvest.jsonl"


def log_cloud_rescue_harvest(
    *,
    domain: str,
    prompt: str,
    verified_solution: str,
    pytest_passed: bool = True,
    harvest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Append a privacy-scrubbed cloud-rescue example to cartridge_harvest.jsonl for local minting."""
    from MultiAgenticSenik.morph_harness.senik_maximum.privacy_gate import sanitize_outbound_packet

    target = Path(harvest_path) if harvest_path else DEFAULT_CARTRIDGE_HARVEST
    target.parent.mkdir(parents=True, exist_ok=True)
    clean_p, red_p, _ = sanitize_outbound_packet(str(prompt or ""))
    clean_s, red_s, _ = sanitize_outbound_packet(str(verified_solution or ""))
    row = {
        "ts": round(time.time(), 2),
        "domain": str(domain or "python_coding").strip().lower(),
        "prompt": clean_p[:4000],
        "verified_solution": clean_s[:6000],
        "pytest_passed": bool(pytest_passed),
        "redactions": int(red_p + red_s),
    }
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True, "path": str(target), "redactions": row["redactions"]}


def build_knox_lora_cli_flags(manifest_path: Optional[Path] = None, *, max_hot_loras: int = 20) -> List[str]:
    """Build llama-server --lora-scaled / --control-vector-scaled flags for verified KNOX cartridges."""
    bus = SenikCartridgeBus(manifest_path=manifest_path)
    knox_sha = bus._node_base_hashes.get("knox_18091", "")
    flags: List[str] = []
    lora_count = 0
    for c in bus._cartridges.values():
        if c.target_node != "knox_18091" or not c.gguf_path:
            continue
        p = Path(c.gguf_path)
        if not p.is_file():
            continue
        if c.base_model_sha256_prefix and knox_sha and c.base_model_sha256_prefix != knox_sha:
            continue
        if c.adapter_type == "control_vector":
            flags.extend(["--control-vector-scaled", f"{p}:{c.default_scale}"])
        elif lora_count < max_hot_loras:
            flags.extend(["--lora-scaled", f"{p}:0.0"])
            lora_count += 1
    if lora_count > 0:
        flags.append("--lora-init-without-apply")
    return flags
