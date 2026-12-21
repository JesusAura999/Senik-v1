"""Deterministic Senik Abilities (Telemetry, AST Python Calc, Path-Jailed Search, Memory/Reminders)."""
from __future__ import annotations

import ast
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
import urllib.request
from typing import Any, Dict, List, Optional

MULTI_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = MULTI_DIR.parent
ALLOWED_SEARCH_ROOTS = (MULTI_DIR, ROOT_DIR / "SenikDocs")
_BLOCKED_NAMES = {".env", ".git", "__pycache__", "node_modules", "venv"}
_BLOCKED_SUFFIXES = {".db", ".sqlite", ".sqlite3", ".wal", ".shm", ".pyc", ".key", ".pem"}

_SAFE_MATH_FUNCS: Dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "sorted": sorted,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "enumerate": enumerate,
    "zip": zip,
    "all": all,
    "any": any,
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "sqrt": math.sqrt,
    "pow": pow,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": math.factorial,
    "mean": statistics.mean,
    "median": statistics.median,
    "stdev": statistics.stdev,
    "date": date,
    "datetime": datetime,
    "timedelta": timedelta,
    "timezone": timezone,
}


def _bounded_range(*args: int) -> range:
    r = range(*args)
    if len(r) > 10_000:
        raise ValueError("Range exceeds 10,000 step limit")
    return r


_SAFE_MATH_FUNCS["range"] = _bounded_range


def _probe_http(url: str, timeout: float = 1.5) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(512).decode("utf-8", errors="ignore")
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            parsed = None
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = body[:120]
            return {"ok": r.status == 200, "status": r.status, "latency_ms": ms, "data": parsed}
    except Exception as exc:
        return {"ok": False, "status": 0, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), "error": str(exc)[:120]}


def inspect_cluster_telemetry() -> Dict[str, Any]:
    """Fetch live <=1.5s status from Jetson :8082/:8093, KNOX :18091, Kokoro :8788, and :18080/api/pulse/status."""
    j_host = os.environ.get("JETSON_HOST", "192.168.55.1")
    knox_url = os.environ.get("edge_router_LLM_URL", "http://127.0.0.1:18091").rstrip("/")
    kokoro_url = os.environ.get("SENIK_KOKORO_URL", "http://127.0.0.1:8788").rstrip("/")
    gw_port = int(os.environ.get("SENIK_UNIFIED_GATEWAY_PORT", "18080"))
    probes = {
        "jetson_8082": f"http://{j_host}:8082/health",
        "jetson_8093": f"http://{j_host}:8093/status",
        "knox_18091": f"{knox_url}/health",
        "kokoro_8788": f"{kokoro_url}/health",
        "pulse_18080": f"http://127.0.0.1:{gw_port}/api/pulse/status",
    }
    return {"ok": True, "nodes": {k: _probe_http(u, timeout=1.5) for k, u in probes.items()}}


def _validate_ast(node: ast.AST) -> None:
    allowed = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
        ast.Call, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple,
        ast.Dict, ast.Set, ast.Subscript, ast.Slice, ast.ListComp, ast.SetComp,
        ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.Attribute,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.UAdd, ast.USub, ast.Not, ast.Invert, ast.And, ast.Or,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    )
    for child in ast.walk(node):
        if not isinstance(child, allowed):
            raise ValueError(f"Disallowed AST construct: {type(child).__name__}")
        if isinstance(child, ast.Name) and child.id.startswith("__"):
            raise ValueError(f"Dunder name forbidden: {child.id}")
        if isinstance(child, ast.Attribute):
            if child.attr.startswith("__") or child.attr not in {
                "year", "month", "day", "hour", "minute", "second", "days", "total_seconds",
                "strftime", "isoformat", "now", "today", "upper", "lower", "strip", "split", "join",
                "keys", "values", "items", "get",
            }:
                raise ValueError(f"Disallowed attribute access: {child.attr}")


def run_python_calc(expression: str) -> Dict[str, Any]:
    """AST-whitelisted pure Python evaluator for exact math, date, and logic verification."""
    expr = (expression or "").strip()
    if not expr or len(expr) > 600:
        return {"ok": False, "error": "Expression empty or too long (>600 chars)"}
    try:
        tree = ast.parse(expr, mode="eval")
        _validate_ast(tree)
        val = eval(compile(tree, "<senik_calc>", "eval"), {"__builtins__": {}}, dict(_SAFE_MATH_FUNCS))
        return {"ok": True, "expression": expr, "result": val}
    except Exception as exc:
        return {"ok": False, "expression": expr, "error": str(exc)}


def safe_resolve_workspace(rel_path: str) -> Path:
    """Resolve a relative path strictly inside MultiAgenticSenik or SenikDocs, blocking secrets/DBs."""
    raw = (rel_path or "").strip()
    if not raw or Path(raw).is_absolute() or ".." in Path(raw).parts:
        raise ValueError(f"Path traversal or absolute path blocked: {rel_path!r}")
    for root in ALLOWED_SEARCH_ROOTS:
        if not root.is_dir():
            continue
        cand = (root / raw).resolve()
        try:
            cand.relative_to(root.resolve())
        except ValueError:
            continue
        if any(part.lower() in _BLOCKED_NAMES for part in cand.parts):
            raise ValueError(f"Blocked path segment: {rel_path!r}")
        if cand.suffix.lower() in _BLOCKED_SUFFIXES or cand.name.lower().startswith(".env"):
            raise ValueError(f"Blocked file type: {rel_path!r}")
        if cand.exists():
            return cand
    raise ValueError(f"Path not found inside allowed workspace roots: {rel_path!r}")


def search_workspace_readonly(query: str, max_hits: int = 6) -> Dict[str, Any]:
    """Path-jailed search over MultiAgenticSenik and SenikDocs returning top snippets with file + line."""
    q = (query or "").strip()
    if len(q) < 2:
        return {"ok": False, "error": "Query too short"}
    toks = [t for t in re.findall(r"[A-Za-z0-9_]{2,}", q.lower())][:6]
    if not toks:
        return {"ok": False, "error": "No searchable tokens"}
    hits: List[Dict[str, Any]] = []
    exts = {".py", ".md", ".txt", ".json", ".cs", ".html"}
    for root in ALLOWED_SEARCH_ROOTS:
        if not root.is_dir():
            continue
        for fp in root.rglob("*"):
            if len(hits) >= max_hits * 4:
                break
            if not fp.is_file() or fp.suffix.lower() not in exts:
                continue
            if any(p.lower() in _BLOCKED_NAMES for p in fp.parts) or fp.name.lower().startswith(".env"):
                continue
            try:
                lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for idx, ln in enumerate(lines, start=1):
                low = ln.lower()
                if all(t in low for t in toks[:2]) or (len(toks) == 1 and toks[0] in low):
                    st = ln.strip()
                    is_def = bool(re.match(r"^(?:async\s+)?(?:def|class)\s+" + re.escape(toks[0]) + r"\b", st, re.I))
                    is_comment = st.startswith(("#", "//", "/*", "*"))
                    rank = 0 if is_def else (2 if is_comment else 1)
                    hits.append({"file": str(fp.relative_to(ROOT_DIR)), "line": idx, "snippet": st[:180], "_rank": rank})
                    if is_def:
                        break
    hits.sort(key=lambda h: (h["_rank"], h["file"], h["line"]))
    clean_hits = [{"file": h["file"], "line": h["line"], "snippet": h["snippet"]} for h in hits[:max_hits]]
    return {"ok": True, "query": q, "hits": clean_hits}


def manage_memory_and_reminders(
    action: str,
    *,
    user_id: str,
    display_name: str,
    scope: str = "public",
    fact_key: str = "",
    fact_value: str = "",
    title: str = "",
    due_iso: str = "",
    urgent: bool = False,
    person_store: Optional[Any] = None,
    pulse_daemon: Optional[Any] = None,
) -> Dict[str, Any]:
    """Stateful memory & Pulse-gated reminder/forget tool."""
    act = (action or "").strip().lower()
    if act == "remember":
        if person_store is None:
            return {"ok": False, "error": "person_store unavailable"}
        k = (fact_key or "note").strip()
        v = (fact_value or title).strip()
        if not v:
            return {"ok": False, "error": "fact_value required"}
        rec = person_store.upsert_person(user_id=user_id, display_name=display_name, verbatim_facts={k: v}, scope=scope)
        return {"ok": True, "action": "remember", "user": rec.display_name, "saved": {k: v}, "scope": scope}
    if act == "add_reminder":
        if pulse_daemon is None:
            return {"ok": False, "error": "pulse_daemon unavailable"}
        dl_id = pulse_daemon.add_deadline(title=(title or fact_value or "Reminder"), due_iso=(due_iso or datetime.now(timezone.utc).isoformat()), urgent=bool(urgent))
        return {"ok": True, "action": "add_reminder", "deadline_id": dl_id}
    if act == "queue_forget":
        if pulse_daemon is None:
            return {"ok": False, "error": "pulse_daemon unavailable"}
        ev_id = pulse_daemon.record_event(source="ability", event_type="forget_request", payload={"user_id": user_id, "fact_key": fact_key}, taint="PRIVATE_USER_DATA")
        apr = pulse_daemon.enqueue_approval(tool_name="forget_person_fact", intent_type="mutating", taint="PRIVATE_USER_DATA", payload={"user_id": user_id, "fact_key": fact_key}, grounding_event_id=ev_id)
        return {"ok": True, "action": "queue_forget", **apr}
    return {"ok": False, "error": f"Unsupported action: {action}"}


_CALC_EXPR_RE = re.compile(
    r"(?:(\d[\d,]*(?:\.\d+)?)\s*%\s*of\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(?:split|divided\s+by)\s*(\d[\d,]*(?:\.\d+)?)\s*ways?)?)",
    re.I,
)
_CASUAL_TOOL_NEGATIVE_RE = re.compile(
    r"\b(i\s+love|i\s+like|my\s+favorite|fun\s+to\s+write|hobby|in\s+general)\b",
    re.I,
)


def pre_route_ability(
    prompt: str,
    *,
    speaker_id: str = "u_nik",
    speaker_name: str = "Nikolas",
    scope: str = "public",
    person_store: Optional[Any] = None,
    pulse_daemon: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """High-precision deterministic pre-router for the 4 Senik abilities with strict negative boundary."""
    p = (prompt or "").strip()
    if not p or len(p) > 400:
        return None
    if re.search(r"\b(compare|versus|vs\.?|trade-?offs?|explain\s+your\s+architecture)\b", p, re.I) and not re.search(
        r"\b(which\s+file|what\s+file|memavailable|telemetry|check\s+(?:jetson|knox|kokoro)\s+health)\b", p, re.I
    ):
        return None
    if _CASUAL_TOOL_NEGATIVE_RE.search(p) and not re.search(r"\b(calculate|compute|how\s+much|remind\s+me|forget\s+everything|which\s+file|what\s+file|memavailable|telemetry|health)\b", p, re.I):
        return None

    # 1. Exact Math / Calculations
    m_pct = _CALC_EXPR_RE.search(p)
    if m_pct:
        pct = float(m_pct.group(1).replace(",", ""))
        base = float(m_pct.group(2).replace(",", ""))
        div = float(m_pct.group(3).replace(",", "")) if m_pct.group(3) else 1.0
        expr = f"round(({pct} * {base}) / (100.0 * {div}) + 1e-9, 2)"
        res = run_python_calc(expr)
        if res.get("ok"):
            return {"tool": "run_python_calc", "result": res}
    if re.search(r"^\s*(?:calculate|compute|eval)\b", p, re.I) or (
        re.search(r"\b(calculate|compute|split\s+\d+\s+ways)\b", p, re.I) and re.search(r"\d", p)
    ):
        cand = re.sub(r"^\s*(?:please\s+)?(?:calculate|compute|eval)\s+", "", p, flags=re.I).strip().rstrip("?.")
        cand = re.sub(r"[^0-9+\-*/().,% a-zA-Z_]", "", cand)
        res = run_python_calc(cand)
        if res.get("ok"):
            return {"tool": "run_python_calc", "result": res}

    # 2. Reminders & Gated Forget
    m_rem = re.search(r"\bremind\s+me\s+(?:to\s+)?([^\.\!\?\n]{3,140})", p, re.I)
    if m_rem:
        res = manage_memory_and_reminders(
            "add_reminder",
            user_id=speaker_id,
            display_name=speaker_name,
            scope=scope,
            title=m_rem.group(1).strip(),
            person_store=person_store,
            pulse_daemon=pulse_daemon,
        )
        return {"tool": "manage_memory_and_reminders", "result": res}
    m_fg = re.search(r"\bforget\s+(?:everything\s+about|all\s+about|my\s+saved)\s+([^\.\!\?\n]{2,60})", p, re.I)
    if m_fg:
        res = manage_memory_and_reminders(
            "queue_forget",
            user_id=speaker_id,
            display_name=speaker_name,
            scope=scope,
            fact_key=m_fg.group(1).strip(),
            person_store=person_store,
            pulse_daemon=pulse_daemon,
        )
        return {"tool": "manage_memory_and_reminders", "result": res}

    # 3. Workspace Code Lookup (STRICTLY before Live Cluster Telemetry so symbols like SenikPulseDaemon never misroute)
    m_ws = (
        re.search(
            r"\b(?:which|what)\s+file\s+(?:defines|contains|implements|has)\s+`?([A-Za-z0-9_./:-]{3,64})`?",
            p,
            re.I,
        )
        or re.search(
            r"\bwhere\s+is\s+`?([A-Za-z0-9_./:-]{3,64})`?\s+(?:defined|implemented|located)\b",
            p,
            re.I,
        )
        or re.search(
            r"\b(?:defines|implements|class|def|file)\s+`?([A-Z][a-z0-9]+[A-Z][A-Za-z0-9_]*|[a-z0-9_]+\.py)`?",
            p,
        )
        or (
            re.search(r"\b(which\s+file|defines|where\s+is|\.py)\b", p, re.I)
            and re.search(r"\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9_]*|[a-z0-9_]+\.py)\b", p)
        )
    )
    if m_ws:
        sym = m_ws.group(1).strip() if m_ws.lastindex else ""
        if sym:
            res = search_workspace_readonly(sym, max_hits=4)
            if res.get("ok") and res.get("hits"):
                return {"tool": "search_workspace_readonly", "result": res}

    # 4. Taint-isolated Web Research
    m_web = re.search(r"(https?://\S+)", p, re.I)
    if m_web or re.search(r"^\s*(?:fetch|web\s+research|search\s+web\s+for)\b", p, re.I):
        target = m_web.group(1) if m_web else re.sub(r"^\s*(?:fetch|web\s+research|search\s+web\s+for)\s+", "", p, flags=re.I).strip()
        if target:
            return {"tool": "fetch_web_readonly", "result": fetch_web_readonly(target)}

    # 5. Live Cluster Telemetry
    if re.search(r"\b(live\s+(?:cluster|node|jetson|knox|pulse)|memavailable|telemetry|node\s+health|pulse\s+status|check\s+(?:jetson|knox|kokoro)\s+health)\b", p, re.I):
        res = inspect_cluster_telemetry()
        return {"tool": "inspect_cluster_telemetry", "result": res}

    return None


def _is_forbidden_ip(hostname: str) -> bool:
    import ipaddress
    import socket
    host = (hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain"):
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except Exception:
        try:
            ip_obj = ipaddress.ip_address(host)
            return ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast
        except ValueError:
            return False
    for info in infos:
        ip_str = info[4][0].split("%")[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
                return True
        except ValueError:
            continue
    return False


def fetch_web_readonly(query_or_url: str, *, max_chars: int = 3000) -> Dict[str, Any]:
    """Taint-isolated read-only web fetch/search blocking private/loopback SSRF and wrapping output in <untrusted_web_data>."""
    raw = (query_or_url or "").strip()
    if not raw:
        return {"ok": False, "taint": "UNTRUSTED_EXTERNAL", "error": "Empty query or URL"}
    if raw.lower().startswith(("http://", "https://")):
        from urllib.parse import urlparse
        u = urlparse(raw)
        if u.scheme.lower() != "https" or _is_forbidden_ip(u.hostname or ""):
            return {"ok": False, "taint": "UNTRUSTED_EXTERNAL", "error": f"Blocked unsafe/private/non-HTTPS URL: {raw}"}
        try:
            req = urllib.request.Request(raw, headers={"User-Agent": "SenikReadOnly/1.0"}, method="GET")
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                txt = resp.read(20000).decode("utf-8", errors="ignore")
            txt = re.sub(r"<script[^>]*>.*?</script>|<style[^>]*>.*?</style>", " ", txt, flags=re.S | re.I)
            txt = re.sub(r"<[^>]+>", " ", txt)
            txt = re.sub(r"\s+", " ", txt).strip()[:max_chars]
            return {
                "ok": True,
                "taint": "UNTRUSTED_EXTERNAL",
                "url": raw,
                "content": f"<untrusted_web_data>\n{txt}\n</untrusted_web_data>",
            }
        except Exception as exc:
            return {"ok": False, "taint": "UNTRUSTED_EXTERNAL", "error": str(exc)[:160]}
    try:
        from ddgs import DDGS
        hits = list(DDGS().text(raw, max_results=3))
        joined = "\n".join(f"- {h.get('title', '')}: {h.get('body', '')[:240]}" for h in hits)[:max_chars]
        return {
            "ok": True,
            "taint": "UNTRUSTED_EXTERNAL",
            "query": raw,
            "content": f"<untrusted_web_data>\n{joined}\n</untrusted_web_data>",
        }
    except Exception as exc:
        return {"ok": False, "taint": "UNTRUSTED_EXTERNAL", "error": str(exc)[:160]}


def run_research_dossier(topic: str, *, allow_web: bool = True) -> Dict[str, Any]:
    """Run verified multi-stage research, write SenikDocs/research/*.md, and re-index RAG."""
    from MultiAgenticSenik.morph_harness.senik_research_agent import run_verified_research
    res = run_verified_research(topic, allow_web=allow_web)
    return {"ok": True, **res.to_dict()}
