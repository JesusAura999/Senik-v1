#!/usr/bin/env python3
"""Isolated CPU document ingestion worker and indexed knowledge-card vault."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MULTI_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = MULTI_DIR.parent
DEFAULT_VAULT_DIR = MULTI_DIR / "morph_harness" / "state" / "knowledge_vault"
DOCLANG_VENV_DIR = ROOT_DIR / ".venv_doclang"

CARTRIDGE_DOMAINS: Tuple[str, ...] = (
    "steering_tool_json",
    "coder_multi_patch",
    "ops_logistics_audit",
    "cybersec_audit",
    "esp32_embedded_cpp",
)

_DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "steering_tool_json": (
        "tool call", "tool_call", "json tool", "tool json", "function call", "schema", "hitl", "steering", "patcher", "read_file", "edit_file",
    ),
    "coder_multi_patch": (
        "python", "pytest", "def ", "class ", "import ", "refactor", "bug", "unit test", "algorithm", "function", "patch", "ast", "compile", "module",
    ),
    "ops_logistics_audit": (
        "logistics", "spreadsheet", "invoice", "warehouse", "payroll", "ledger", "manifest", "route", "driver", "totals", "reconcile", "column", "shipping", "dispatch", "tab", "stops",
    ),
    "cybersec_audit": (
        "security", "vulnerability", "hardening", "authentication", "authorization", "firewall", "phishing", "zero trust", "cve", "malware", "exploit", "permission", "tls", "csrf", "audit check",
    ),
    "esp32_embedded_cpp": (
        "esp32", "arduino", "freertos", "firmware", "microcontroller", "gpio", "i2c", "spi", "uart", "c++", "cpp", "#include", "interrupt", "pwm", "adc", "watchdog",
    ),
}

_CODE_SUFFIXES = {".py", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".js", ".ts", ".json", ".yaml", ".yml", ".txt", ".rst", ".html", ".htm"}
_MARKDOWN_SUFFIXES = {".md", ".markdown"}


def _venv_python_candidates(venv_dir: Path) -> List[Path]:
    return [venv_dir / "Scripts" / "python.exe", venv_dir / "bin" / "python"]


def resolve_doclang_python(explicit: Optional[Path] = None) -> Optional[Path]:
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_file() else None
    env_p = os.environ.get("SENIK_DOCLANG_PYTHON", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    for cand in _venv_python_candidates(DOCLANG_VENV_DIR):
        if cand.is_file():
            return cand
    return None


def doclang_environment_status(worker_python: Optional[Path] = None) -> Dict[str, Any]:
    py = resolve_doclang_python(worker_python)
    status: Dict[str, Any] = {
        "venv_dir": str(DOCLANG_VENV_DIR),
        "venv_exists": DOCLANG_VENV_DIR.is_dir(),
        "worker_python": str(py) if py else "",
        "worker_available": bool(py),
        "isolated_from_main_venv": bool(py) and ".venv_doclang" in str(py).lower(),
        "pypdf_available": False,
    }
    if py:
        try:
            proc = subprocess.run(
                [str(py), "-c", "import importlib.util; print(bool(importlib.util.find_spec('pypdf')))"],
                capture_output=True, text=True, timeout=15,
            )
            status["pypdf_available"] = (proc.stdout or "").strip().lower() == "true"
        except Exception:
            pass
    return status


def classify_cartridge_domain(
    *,
    text: str = "",
    source_name: str = "",
    explicit_domain: Optional[str] = None,
) -> str:
    if explicit_domain and explicit_domain in CARTRIDGE_DOMAINS:
        return explicit_domain
    low = f"{source_name}\n{text[:16000]}".lower()
    scores = {d: 0 for d in CARTRIDGE_DOMAINS}
    for domain, kws in _DOMAIN_KEYWORDS.items():
        scores[domain] += sum(2 if kw in low else 0 for kw in kws)
    suffix = Path(source_name).suffix.lower()
    if suffix in {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp"}:
        scores["esp32_embedded_cpp"] += 4
    if suffix == ".py":
        scores["coder_multi_patch"] += 3
    if suffix in _MARKDOWN_SUFFIXES:
        scores["ops_logistics_audit"] += 1
    best = max(CARTRIDGE_DOMAINS, key=lambda d: (scores[d], -CARTRIDGE_DOMAINS.index(d)))
    return best if scores[best] > 0 else "ops_logistics_audit"


def _python_source_to_markdown(text: str, source_name: str) -> str:
    out: List[str] = [f"# {source_name}"]
    try:
        tree = ast.parse(text)
    except SyntaxError:
        lang = "cpp" if Path(source_name).suffix.lower() in {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp"} else "text"
        return f"# {source_name}\n\n## Source\n\n```{lang}\n{text}\n```\n"
    doc = ast.get_docstring(tree)
    if doc:
        out.extend(["", "## Module Summary", "", doc.strip()])
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            title = f"{'class' if isinstance(node, ast.ClassDef) else 'def'} {node.name}"
            seg = "\n".join(text.splitlines()[max(0, node.lineno - 1): node.end_lineno or node.lineno])
            out.extend(["", f"## {title}", "", "```python", seg, "```"])
    if len(out) <= 1:
        out.extend(["", "## Source", "", "```python", text, "```"])
    return "\n".join(out) + "\n"


def _extract_markdown_local(path: Path, text: str) -> str:
    suffix = path.suffix.lower()
    if suffix in _MARKDOWN_SUFFIXES:
        if re.match(r"^\s*#", text):
            return text
        return f"# {path.name}\n\n{text}"
    if suffix in {".html", ".htm"}:
        text = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", "", text, flags=re.I)
        text = re.sub(r"<[^>]+>", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if suffix == ".py":
        return _python_source_to_markdown(text, path.name)
    if suffix in {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp"}:
        return f"# {path.name}\n\n## Embedded C++ Source\n\n```cpp\n{text}\n```\n"
    if suffix in {".md", ".markdown"}:
        return f"# {path.name}\n\n{text}"
    return f"# {path.name}\n\n## Source Snapshot\n\n```text\n{text}\n```\n"


def _extract_pdf_local(path: Path) -> Dict[str, Any]:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception as exc:
        return {"ok": False, "error": f"pypdf_unavailable: {exc}", "engine": "local_fallback"}
    try:
        reader = PdfReader(str(path))
        pages: List[str] = []
        for i, page in enumerate(reader.pages, 1):
            txt = str(page.extract_text() or "").strip()
            if txt:
                pages.append(f"## Page {i}\n\n{txt}")
        md = f"# {path.name}\n\n" + "\n\n".join(pages)
        return {"ok": True, "markdown": md, "engine": "local_fallback", "parser": "pypdf"}
    except Exception as exc:
        return {"ok": False, "error": f"pdf_parse_failed: {exc}", "engine": "local_fallback"}


def _extract_local_markdown(path: Path) -> Dict[str, Any]:
    try:
        if path.suffix.lower() == ".pdf":
            return _extract_pdf_local(path)
        raw = path.read_text(encoding="utf-8", errors="replace")
        return {"ok": True, "markdown": _extract_markdown_local(path, raw), "engine": "local_fallback", "parser": "local"}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "engine": "local_fallback"}


def _doclang_worker_main(argv: List[str]) -> int:
    if len(argv) < 1:
        print(json.dumps({"ok": False, "error": "missing_path"}))
        return 2
    path = Path(argv[0])
    try:
        if path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore
            except Exception as exc:
                print(json.dumps({"ok": False, "error": f"pypdf_unavailable: {exc}", "engine": "venv_doclang"}))
                return 0
            reader = PdfReader(str(path))
            pages: List[str] = []
            for i, page in enumerate(reader.pages, 1):
                txt = str(page.extract_text() or "").strip()
                if txt:
                    pages.append(f"## Page {i}\n\n{txt}")
            md = f"# {path.name}\n\n" + "\n\n".join(pages)
            print(json.dumps({"ok": True, "markdown": md, "engine": "venv_doclang", "parser": "pypdf"}))
            return 0
        raw = path.read_text(encoding="utf-8", errors="replace")
        md = _extract_markdown_local(path, raw)
        print(json.dumps({"ok": True, "markdown": md, "engine": "venv_doclang", "parser": "local"}))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "engine": "venv_doclang"}))
        return 0


def _scrub_text(text: str, *, scope: str = "private") -> Tuple[str, int]:
    from MultiAgenticSenik.morph_harness.senik_maximum.privacy_gate import sanitize_outbound_packet
    clean, n, _ = sanitize_outbound_packet(str(text or ""), scope=scope)
    return clean, int(n)


def _split_sections(markdown: str) -> List[Tuple[str, str]]:
    lines = str(markdown or "").splitlines()
    sections: List[Tuple[str, str]] = []
    title = "Document"
    buf: List[str] = []
    for ln in lines:
        m = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", ln)
        if m:
            if any(x.strip() for x in buf):
                sections.append((title, "\n".join(buf).strip()))
            title = m.group(1).strip() or "Section"
            buf = []
        else:
            buf.append(ln)
    if any(x.strip() for x in buf):
        sections.append((title, "\n".join(buf).strip()))
    return sections or [("Document", str(markdown or "").strip())]


def _chunk_text(text: str, max_chars: int = 2200) -> List[str]:
    text = str(text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    cur = ""
    for para in re.split(r"\n{2,}", text):
        if len(para) > max_chars:
            if cur.strip():
                chunks.append(cur.strip())
                cur = ""
            for i in range(0, len(para), max_chars):
                chunks.append(para[i:i + max_chars].strip())
            continue
        if len(cur) + len(para) + 2 > max_chars and cur.strip():
            chunks.append(cur.strip())
            cur = para
        else:
            cur = f"{cur}\n\n{para}".strip() if cur else para
    if cur.strip():
        chunks.append(cur.strip())
    return [c for c in chunks if c]


def split_markdown_chunks(markdown: str, *, max_chars: int = 2200) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for sec_title, sec_body in _split_sections(markdown):
        for piece in _chunk_text(sec_body, max_chars=max_chars):
            content = f"## {sec_title}\n\n{piece}" if sec_title and sec_title != "Document" else piece
            out.append({"section": sec_title, "content": content})
    return out


class SenikKnowledgeFetcher:
    """Ingest local documents through the isolated CPU worker into indexed knowledge cards."""

    def __init__(
        self,
        vault_dir: Optional[Path] = None,
        *,
        worker_python: Optional[Path] = None,
        timeout_s: float = 90.0,
        prefer_worker: bool = True,
    ) -> None:
        self.vault_dir = Path(vault_dir) if vault_dir else DEFAULT_VAULT_DIR
        self.worker_python = resolve_doclang_python(worker_python)
        self.timeout_s = float(timeout_s)
        self.prefer_worker = bool(prefer_worker)
        self.cards_dir = self.vault_dir / "cards"

    def _run_worker(self, path: Path) -> Dict[str, Any]:
        if not self.prefer_worker or not self.worker_python or not self.worker_python.is_file():
            return {"ok": False, "error": "worker_unavailable", "engine": "local_fallback"}
        try:
            proc = subprocess.run(
                [str(self.worker_python), str(Path(__file__).resolve()), "--doclang-worker", str(path)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=self.timeout_s,
            )
            raw = (proc.stdout or "").strip().splitlines()
            for line in reversed(raw):
                try:
                    data = json.loads(line)
                    if isinstance(data, dict):
                        return data
                except Exception:
                    continue
            return {"ok": False, "error": f"worker_no_json: {proc.stderr[:200]}", "engine": "local_fallback"}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "engine": "local_fallback"}

    def extract_file(self, path: Path, *, title: Optional[str] = None, domain: Optional[str] = None) -> Dict[str, Any]:
        p = Path(path)
        if not p.is_file():
            return {"ok": False, "error": f"source_not_found: {p.name}", "cards": 0}
        res = self._run_worker(p)
        if not res.get("ok"):
            worker_err = str(res.get("error") or "worker_unavailable")
            fb = _extract_local_markdown(p)
            if fb.get("ok"):
                res = fb
                res["worker_fallback"] = True
                res["worker_note"] = worker_err
            else:
                return {"ok": False, "error": str(fb.get("error") or "extract_failed"), "cards": 0}
        md_raw = str(res.get("markdown") or "")
        clean_md, red0 = _scrub_text(md_raw, scope="private")
        clean_title, red1 = _scrub_text(title or p.stem, scope="private")
        doc_domain = classify_cartridge_domain(text=clean_md, source_name=p.name, explicit_domain=domain)
        if doc_domain not in CARTRIDGE_DOMAINS:
            doc_domain = "ops_logistics_audit"
        chunks = split_markdown_chunks(clean_md)
        if not chunks:
            return {"ok": False, "error": "no_text_extracted", "cards": 0}
        source_sha = hashlib.sha256(clean_md.encode("utf-8")).hexdigest()
        doc_id = f"doc_{source_sha[:12]}"
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.cards_dir.mkdir(parents=True, exist_ok=True)
        for old in self.cards_dir.glob(f"{doc_id}_s*.json"):
            try:
                old.unlink()
            except Exception:
                pass
        card_files: List[str] = []
        for idx, ch in enumerate(chunks):
            content = ch["content"]
            card = {
                "card_id": f"{doc_id}:{idx:02d}",
                "doc_id": doc_id,
                "title": clean_title,
                "domain": doc_domain,
                "source_name": p.name,
                "source_sha256": source_sha,
                "section": _scrub_text(ch["section"])[0],
                "chunk_index": idx,
                "content": content,
                "word_count": len(content.split()),
                "tokens_estimate": max(1, len(content) // 4),
                "engine": str(res.get("engine") or "local_fallback"),
                "parser": str(res.get("parser") or "local"),
                "worker_fallback": bool(res.get("worker_fallback", False)),
                "redactions": int(red0 + red1),
                "ingested_ts": now,
            }
            card_path = self.cards_dir / f"{doc_id}_s{idx:02d}.json"
            card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
            card_files.append(card_path.name)
        index_path = self.vault_dir / "index.json"
        try:
            index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {"version": 1, "documents": []}
            if not isinstance(index, dict):
                index = {"version": 1, "documents": []}
        except Exception:
            index = {"version": 1, "documents": []}
        cards: List[Dict[str, Any]] = []
        docs = [d for d in (index.get("documents") or []) if isinstance(d, dict) and d.get("doc_id") != doc_id]
        doc_engine = str(res.get("engine") or "local_fallback")
        docs.append({
            "doc_id": doc_id,
            "title": clean_title,
            "domain": doc_domain,
            "source_name": p.name,
            "source_sha256": source_sha,
            "engine": doc_engine,
            "chunks": len(chunks),
            "sections": sorted({c["section"] for c in chunks}),
            "redactions": int(red0 + red1),
            "ingested_ts": now,
        })
        index = {"version": 1, "updated_ts": now, "cards_count": sum(int(d.get("chunks", 0)) for d in docs), "documents": docs}
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        cards_all: List[Dict[str, Any]] = []
        for cf in sorted(self.cards_dir.glob("*.json")):
            try:
                obj = json.loads(cf.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    cards_all.append(obj)
            except Exception:
                continue
        (self.vault_dir / "cards.jsonl").write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cards_all) + ("\n" if cards_all else ""),
            encoding="utf-8",
        )
        return {
            "ok": True,
            "doc_id": doc_id,
            "title": clean_title,
            "domain": doc_domain,
            "cards": len(chunks),
            "sections": sorted({c["section"] for c in chunks}),
            "engine": doc_engine,
            "worker_fallback": bool(res.get("worker_fallback", False)),
            "worker_note": res.get("worker_note"),
            "redactions": int(red0 + red1),
            "index_path": str(index_path),
        }

    def ingest_file(self, path: Path, *, title: Optional[str] = None, domain: Optional[str] = None) -> Dict[str, Any]:
        return self.extract_file(Path(path), title=title, domain=domain)

    def ingest_paths(self, paths: List[Path], *, title: Optional[str] = None, domain: Optional[str] = None) -> Dict[str, Any]:
        results = [self.ingest_file(p, title=title, domain=domain) for p in paths]
        return {
            "ok": bool(results) and all(r.get("ok") for r in results),
            "documents": results,
            "cards": sum(int(r.get("cards") or 0) for r in results if r.get("ok")),
        }

    def load_cards(self) -> List[Dict[str, Any]]:
        cards: List[Dict[str, Any]] = []
        if self.cards_dir.is_dir():
            for cf in sorted(self.cards_dir.glob("*.json")):
                try:
                    obj = json.loads(cf.read_text(encoding="utf-8"))
                    if isinstance(obj, dict):
                        cards.append(obj)
                except Exception:
                    continue
        return cards

    def status(self) -> Dict[str, Any]:
        cards = self.load_cards()
        index_path = self.vault_dir / "index.json"
        return {
            "vault_dir": str(self.vault_dir),
            "cards": len(cards),
            "domains": sorted({str(c.get("domain")) for c in cards}),
            "index_exists": index_path.is_file(),
            "doclang": doclang_environment_status(self.worker_python),
        }


def ingest_document(path: Path, *, vault_dir: Optional[Path] = None, domain: Optional[str] = None) -> Dict[str, Any]:
    return SenikKnowledgeFetcher(vault_dir=vault_dir).ingest_file(Path(path), domain=domain)


def ingest_paths(paths: List[Path], *, vault_dir: Optional[Path] = None, domain: Optional[str] = None) -> Dict[str, Any]:
    return SenikKnowledgeFetcher(vault_dir=vault_dir).ingest_paths([Path(p) for p in paths], domain=domain)


SeniksKnowledgeFetcher = SenikKnowledgeFetcher
KnowledgeFetcher = SenikKnowledgeFetcher


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--doclang-worker":
        raise SystemExit(_doclang_worker_main(sys.argv[2:]))
    print(json.dumps({"worker_mode": "use --doclang-worker <path>"}, indent=2))
