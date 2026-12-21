"""Production swapped-lease controller for Senik Maximum Local on Jetson Orin Nano."""
from __future__ import annotations

import json
import shlex
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_HOST = "192.168.55.1"
DEFAULT_PORT = 18082
PROMOTED_BASE_MODEL = "/mnt/data_vault/models/senik_maximum_local/granite-4.2-8b-IQ4_XS.gguf"
PROMOTED_BASE_SHA256 = "729d7338f221e3f080a43a0c29ba0ea4b862e2c4b08c52d85426022c0cf5e71b"
PROMOTED_LORA_PATH = "/mnt/data_vault/models/senik_maximum_local/granite-4.2-8b-senik-max-v1-lora-f16.gguf"
PAUSED_SERVICES: Tuple[str, ...] = ("senik-general-chat.service",)
MEM_AVAILABLE_FLOOR_MIB = 256


@dataclass(frozen=True)
class MaxLocalConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    base_model: str = PROMOTED_BASE_MODEL
    lora_path: str = PROMOTED_LORA_PATH
    ctx: int = 12288
    kv_k: str = "q8_0"
    kv_v: str = "q4_0"
    cache_reuse: int = 256
    lora_scale: float = 0.5
    temperature: float = 0.2
    repeat_penalty: float = 1.1
    mem_floor_mib: int = MEM_AVAILABLE_FLOOR_MIB
    paused_services: Tuple[str, ...] = PAUSED_SERVICES
    extra_loras: Tuple[str, ...] = ()
    adapter_id_map: Optional[Dict[str, int]] = None


MAX_LOCAL_CONFIG = MaxLocalConfig()


def build_launch_command(cfg: MaxLocalConfig = MAX_LOCAL_CONFIG) -> List[str]:
    """Return the exact promoted llama-server argv list for Senik Maximum Local."""
    cmd = [
        "llama-server",
        "-m", cfg.base_model,
        "-c", str(int(cfg.ctx)),
        "-np", "1",
        "-ngl", "99",
        "-fa", "auto",
        "-ctk", cfg.kv_k,
        "-ctv", cfg.kv_v,
        "--cache-reuse", str(int(cfg.cache_reuse)),
        "--host", "0.0.0.0",
        "--port", str(int(cfg.port)),
        "--jinja",
        "--lora", cfg.lora_path,
    ]
    for extra in (cfg.extra_loras or ()):
        if extra:
            cmd.extend(["--lora", str(extra)])
    cmd.append("--lora-init-without-apply")
    return cmd


def build_default_sampling(cfg: MaxLocalConfig = MAX_LOCAL_CONFIG) -> Dict[str, Any]:
    """Return promoted sampling defaults verified on the Jetson scale sweep."""
    return {
        "temperature": cfg.temperature,
        "repeat_penalty": cfg.repeat_penalty,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _http_json(url: str, payload: Any = None, timeout: float = 15.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace") or "{}")


class JetsonMaxLocalLease:
    """Context-managed swapped lease pausing Core-4B (plus optional extra services) and restoring unconditionally."""

    def __init__(
        self,
        cfg: MaxLocalConfig = MAX_LOCAL_CONFIG,
        *,
        ssh_user: str = "senik",
        ssh_password: str = "",
        extra_pause_services: Tuple[str, ...] = (),
        config_store: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg
        self.ssh_user = ssh_user
        self.ssh_password = ssh_password
        self.extra_pause_services: Tuple[str, ...] = tuple(str(s).strip() for s in extra_pause_services if str(s).strip())
        self.config_store = config_store
        self._client: Optional[Any] = None
        self._pid: Optional[int] = None
        self.active: bool = False
        self.endpoint = f"http://{cfg.host}:{cfg.port}"

    def _effective_paused_services(self) -> Tuple[str, ...]:
        extra_cfg: List[str] = []
        if self.config_store is not None:
            try:
                hw = (self.config_store.get() or {}).get("hardware") or {}
                raw = hw.get("extra_pause_services") or []
                extra_cfg = [str(s).strip() for s in raw if str(s).strip()]
            except Exception:
                extra_cfg = []
        merged: List[str] = []
        for s in (*self.cfg.paused_services, *self.extra_pause_services, *extra_cfg):
            name = str(s).strip()
            if name and name not in merged:
                merged.append(name)
        return tuple(merged)

    def _ssh(self, cmd: str, timeout: float = 30.0) -> Tuple[int, str, str]:
        assert self._client is not None
        _, out, err = self._client.exec_command(cmd, timeout=timeout)
        return out.channel.recv_exit_status(), out.read().decode("utf-8", errors="replace"), err.read().decode("utf-8", errors="replace")

    def _mem_available_mib(self) -> float:
        rc, out, _ = self._ssh("grep '^MemAvailable:' /proc/meminfo", timeout=8.0)
        if rc == 0 and out.strip():
            kb = int(out.split()[1])
            return round(kb / 1024.0, 1)
        return 0.0

    def acquire(self, *, launch_timeout_s: float = 120.0) -> Dict[str, Any]:
        """Pause Core-4B (plus configured extra services), drop page caches, launch Granite-4.2-8B + apply scale=0.5."""
        import paramiko

        self._client = paramiko.SSHClient()
        self._client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self._client.connect(self.cfg.host, username=self.ssh_user, password=self.ssh_password, timeout=10)
        try:
            svcs = " ".join(shlex.quote(s) for s in self._effective_paused_services())
            pw = shlex.quote(self.ssh_password)
            self._ssh(
                f"echo {pw} | sudo -S systemctl stop {svcs} && "
                f"echo {pw} | sudo -S sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'",
                timeout=30.0,
            )
            time.sleep(2.0)
            mem_before = self._mem_available_mib()
            cmd_str = shlex.join(build_launch_command(self.cfg))
            log_path = f"/tmp/senik_max_local_{self.cfg.port}.log"
            rc, out, _ = self._ssh(
                f"nohup {cmd_str} > {shlex.quote(log_path)} 2>&1 < /dev/null & echo $!",
                timeout=15.0,
            )
            if rc != 0 or not out.strip():
                raise RuntimeError("Failed to launch Senik Maximum Local llama-server")
            self._pid = int(out.strip().splitlines()[-1])

            deadline = time.monotonic() + max(10.0, float(launch_timeout_s))
            healthy = False
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"{self.endpoint}/health", timeout=2.0) as r:
                        if r.status == 200:
                            healthy = True
                            break
                except Exception:
                    time.sleep(0.5)
            if not healthy:
                raise TimeoutError(f"Senik Maximum Local did not become healthy on {self.endpoint}")

            adapters = _http_json(f"{self.endpoint}/lora-adapters", timeout=10.0)
            target_id = adapters[0]["id"] if isinstance(adapters, list) and adapters else 0
            _http_json(
                f"{self.endpoint}/lora-adapters",
                payload=[{"id": target_id, "scale": float(self.cfg.lora_scale)}],
                timeout=15.0,
            )
            applied = _http_json(f"{self.endpoint}/lora-adapters", timeout=10.0)
            mem_after = self._mem_available_mib()
            if mem_after < self.cfg.mem_floor_mib:
                raise RuntimeError(f"MemAvailable {mem_after} MiB below floor {self.cfg.mem_floor_mib} MiB")

            self.active = True
            return {
                "ok": True,
                "endpoint": self.endpoint,
                "pid": self._pid,
                "ctx": self.cfg.ctx,
                "lora_scale": self.cfg.lora_scale,
                "adapters": applied,
                "mem_before_mib": mem_before,
                "mem_available_mib": mem_after,
                "clears_floor": mem_after >= self.cfg.mem_floor_mib,
            }
        except Exception:
            self.release()
            raise

    def release(self) -> Dict[str, Any]:
        """Unconditionally stop Maximum Local PID and restore paused Jetson services."""
        jetson_8082_ok = False
        try:
            if self._client is not None:
                if self._pid:
                    self._ssh(f"kill {self._pid} 2>/dev/null || true; sleep 1; kill -9 {self._pid} 2>/dev/null || true", timeout=15.0)
                    self._pid = None
                svcs = " ".join(shlex.quote(s) for s in self._effective_paused_services())
                pw = shlex.quote(self.ssh_password)
                self._ssh(f"echo {pw} | sudo -S systemctl start {svcs}", timeout=30.0)
                for _ in range(30):
                    if not jetson_8082_ok:
                        try:
                            with urllib.request.urlopen(f"http://{self.cfg.host}:8082/health", timeout=2.0) as r:
                                jetson_8082_ok = r.status == 200
                        except Exception:
                            pass
                    if jetson_8082_ok:
                        break
                    time.sleep(1.0)
        finally:
            self.active = False
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
        return {"released": True, "jetson_8082_ok": jetson_8082_ok}

    def apply_blend(
        self,
        scales: Dict[str, float],
        adapter_id_map: Optional[Dict[str, int]] = None,
        *,
        router: Optional[Any] = None,
        timeout: float = 1.5,
    ) -> Dict[str, Any]:
        """Apply a per-turn orthogonal LoRA blend via POST /lora-adapters."""
        from MultiAgenticSenik.morph_harness.lora_router import (
            OrthogonalLoRARouter,
            build_lora_adapters_payload,
        )
        id_map = adapter_id_map or self.cfg.adapter_id_map or {"soul": 0, "coder": 1, "tools": 2}
        payload = build_lora_adapters_payload(scales, id_map)
        r_obj = router if router is not None else getattr(self, "_lora_router", None)
        if r_obj is None:
            r_obj = OrthogonalLoRARouter()
            self._lora_router = r_obj
        return r_obj.apply_lora_blend(self.endpoint, payload, timeout=timeout)

    def __enter__(self) -> "JetsonMaxLocalLease":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.release()
        return False
