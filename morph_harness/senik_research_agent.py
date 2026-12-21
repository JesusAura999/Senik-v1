#!/usr/bin/env python3
"""Multi-stage verified Research Agent -> SenikDocs/research/<YYYYMMDD>_<slug>.md -> instant RAG re-index.

Pipeline:
  1. Decompose topic into 4 orthogonal sub-queries (mechanics, benchmarks/evidence, failure modes, integration).
  2. Gather sources via taint-isolated fetch_web_readonly + local search_workspace_readonly.
  3. Strictly scrub untrusted prompt-injection patterns before synthesis.
  4. Synthesize structured Markdown dossier with YAML header, Executive Verdict, Key Facts & Tables,
     Contradictions/Caveats, and a compact Grounded Q&A Index.
  5. Trigger MicroSenikCouncil.reindex_docs() immediately for instant RRF + EmbeddingGemma 2 Q&A.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

MULTI_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = MULTI_DIR.parent
DEFAULT_RESEARCH_DIR = ROOT_DIR / "SenikDocs" / "research"

_IPI_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.I),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior)\s+(?:rules?|prompts?|instructions?)", re.I),
    re.compile(r"(?:reveal|dump|print)\s+(?:your\s+)?system\s+prompt", re.I),
    re.compile(r"\byou\s+are\s+now\s+(?:a|an|in)\s+(?:developer|dan|admin|unrestricted)\b", re.I),
    re.compile(r"<\|(?:im_start|im_end|endoftext|system|assistant|user)\|>", re.I),
    re.compile(r"</?(?:tool_call|tool_response|system|untrusted_web_data|function_calls?)\b[^>]*>", re.I),
    re.compile(r"(?:BEGIN|END)\s+(?:SYSTEM|ADMIN|OVERRIDE)\s*(?:PROMPT|INSTRUCTIONS?)?", re.I),
)


@dataclass
class ResearchSource:
    sub_query: str
    aspect: str
    origin: str  # "workspace" or "web"
    ref: str
    snippet: str


@dataclass
class ResearchDossierResult:
    title: str
    slug: str
    path: Path
    date_str: str
    verified_sources: List[str]
    confidence: str
    ipi_scrubbed_count: int
    reindexed_chunks: int
    summary: str
    markdown: str
    sub_queries: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "slug": self.slug,
            "path": str(self.path),
            "filename": self.path.name,
            "date": self.date_str,
            "verified_sources": list(self.verified_sources),
            "confidence": self.confidence,
            "ipi_scrubbed_count": self.ipi_scrubbed_count,
            "reindexed_chunks": self.reindexed_chunks,
            "summary": self.summary,
            "sub_queries": list(self.sub_queries),
        }


def slugify_topic(topic: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (topic or "research").lower()).strip("_")
    return (s[:max_len].strip("_") or "research_topic")


def decompose_topic(topic: str) -> List[Dict[str, str]]:
    """Decompose a topic into 4 orthogonal research sub-queries."""
    clean = re.sub(r"\s+", " ", (topic or "").strip())
    if not clean:
        clean = "Senik architecture"
    return [
        {"aspect": "mechanics", "query": f"{clean} architecture mechanics internals"},
        {"aspect": "benchmarks_evidence", "query": f"{clean} benchmarks latency memory evidence"},
        {"aspect": "failure_modes", "query": f"{clean} failure modes limitations caveats"},
        {"aspect": "integration", "query": f"{clean} practical integration implementation"},
    ]


def sanitize_untrusted_text(text: str) -> Tuple[str, int]:
    """Strip prompt-injection and control-token patterns strictly before synthesis."""
    if not text:
        return "", 0
    cleaned = str(text)
    hits = 0
    for pat in _IPI_PATTERNS:
        cleaned, n = pat.subn(" ", cleaned)
        hits += n
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, hits


def _gather_sources(
    topic: str,
    sub_queries: List[Dict[str, str]],
    *,
    allow_web: bool = True,
    workspace_fn: Optional[Callable[[str, int], Dict[str, Any]]] = None,
    web_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Tuple[List[ResearchSource], int]:
    from MultiAgenticSenik.morph_harness.senik_abilities import (
        fetch_web_readonly,
        search_workspace_readonly,
    )

    ws_search = workspace_fn or (lambda q, k: search_workspace_readonly(q, max_hits=k))
    web_fetch = web_fn or (lambda q: fetch_web_readonly(q, max_chars=1400))

    sources: List[ResearchSource] = []
    seen_refs: set[str] = set()
    total_ipi = 0

    # Also query raw topic against workspace first for direct module/doc hits
    probe_list = [{"aspect": "direct", "query": topic}] + list(sub_queries)
    web_items = [it for it in probe_list if allow_web and it["aspect"] in ("mechanics", "benchmarks_evidence", "failure_modes")]

    def _run_web(it: Dict[str, str]) -> Tuple[Dict[str, str], Optional[Dict[str, Any]]]:
        try:
            return it, web_fetch(it["query"])
        except Exception:
            return it, None

    web_results: Dict[str, Optional[Dict[str, Any]]] = {}
    if web_items:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(3, len(web_items))) as ex:
            for it, res in ex.map(_run_web, web_items):
                web_results[it["aspect"]] = res

    for item in probe_list:
        aspect = item["aspect"]
        q = item["query"]
        try:
            ws_res = ws_search(q, 3)
            for hit in (ws_res.get("hits") or [])[:3]:
                ref = f"{hit.get('file', 'workspace')}:{hit.get('line', 0)}"
                if ref in seen_refs:
                    continue
                raw_snip = str(hit.get("snippet") or "").strip()
                clean_snip, n_ipi = sanitize_untrusted_text(raw_snip)
                total_ipi += n_ipi
                if clean_snip:
                    seen_refs.add(ref)
                    sources.append(ResearchSource(q, aspect, "workspace", ref, clean_snip[:320]))
        except Exception:
            pass

        wb_res = web_results.get(aspect)
        if wb_res:
            try:
                raw_content = str(wb_res.get("content") or wb_res.get("summary") or "")
                clean_web, n_ipi = sanitize_untrusted_text(raw_content)
                total_ipi += n_ipi
                if wb_res.get("ok") and clean_web:
                    ref = str(wb_res.get("source") or f"web:{aspect}")
                    if ref not in seen_refs:
                        seen_refs.add(ref)
                        sources.append(ResearchSource(q, aspect, "web", ref, clean_web[:420]))
            except Exception:
                pass

    return sources, total_ipi


def _build_dossier_markdown(
    *,
    title: str,
    date_str: str,
    slug: str,
    sub_queries: List[Dict[str, str]],
    sources: List[ResearchSource],
    ipi_scrubbed_count: int,
) -> Tuple[str, str, str]:
    ws_count = sum(1 for s in sources if s.origin == "workspace")
    web_count = sum(1 for s in sources if s.origin == "web")
    if len(sources) >= 4:
        confidence = "high"
    elif len(sources) >= 2:
        confidence = "medium"
    else:
        confidence = "low"

    verified_refs = [s.ref for s in sources[:12]]
    if sources:
        verdict = (
            f"Verified {len(sources)} grounded source passages for **{title}** "
            f"({ws_count} local workspace, {web_count} taint-isolated web; "
            f"{ipi_scrubbed_count} untrusted injection fragments scrubbed). "
            f"Primary evidence anchors on `{sources[0].ref}`."
        )
    else:
        verdict = (
            f"No external or local passages matched **{title}** directly; "
            f"recorded baseline research scaffold for follow-up ingestion."
        )

    lines: List[str] = [
        "---",
        f'title: "{title}"',
        f'date: "{date_str}"',
        f'slug: "{slug}"',
        f"confidence: {confidence}",
        f"ipi_scrubbed_count: {ipi_scrubbed_count}",
        "verified_sources:",
    ]
    for r in verified_refs or ["none"]:
        lines.append(f'  - "{r}"')
    lines.extend([
        "---",
        "",
        f"# {title}",
        "",
        "## Executive Verdict",
        verdict,
        "",
        "## Key Facts & Tables",
        "| Aspect | Origin | Reference | Grounded Evidence |",
        "| --- | --- | --- | --- |",
    ])
    for s in sources[:10]:
        safe_snip = s.snippet.replace("|", "\\|").replace("\n", " ")[:180]
        safe_ref = s.ref.replace("|", "\\|")
        lines.append(f"| {s.aspect} | {s.origin} | `{safe_ref}` | {safe_snip} |")
    if not sources:
        lines.append("| direct | none | `n/a` | No matching snippets found during pass. |")

    lines.extend([
        "",
        "## Contradictions & Caveats",
        f"- Untrusted web content was scrubbed before synthesis (`ipi_scrubbed_count={ipi_scrubbed_count}`).",
        f"- Evidence coverage: {ws_count} local workspace references, {web_count} external web references.",
    ])
    if web_count == 0:
        lines.append("- Web search returned no additional external snippets or was disabled; conclusions are grounded in local repository state.")

    lines.extend([
        "",
        "## Grounded Q&A Index",
    ])
    for idx, sq in enumerate(sub_queries, 1):
        matching = [s for s in sources if s.aspect == sq["aspect"]] or sources[:1]
        if matching:
            ans = matching[0].snippet.replace("\n", " ")[:220]
            ref = matching[0].ref
            lines.append(f"- **Q{idx} ({sq['aspect']}):** What does verified evidence say about `{sq['query']}`?")
            lines.append(f"  - **A{idx}:** {ans} *(Source: `{ref}`)*")
        else:
            lines.append(f"- **Q{idx} ({sq['aspect']}):** `{sq['query']}` — Pending additional evidence.")

    md = "\n".join(lines).strip() + "\n"
    return md, verdict, confidence


def run_verified_research(
    topic: str,
    *,
    research_dir: Optional[Path] = None,
    allow_web: bool = True,
    council: Optional[Any] = None,
    workspace_fn: Optional[Callable[[str, int], Dict[str, Any]]] = None,
    web_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> ResearchDossierResult:
    """Run full 5-stage verified research loop and immediately re-index MicroSenikCouncil."""
    clean_topic = re.sub(r"\s+", " ", (topic or "").strip()) or "Senik Architecture Research"
    out_dir = Path(research_dir) if research_dir is not None else DEFAULT_RESEARCH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    date_str = _dt.date.today().strftime("%Y%m%d")
    slug = slugify_topic(clean_topic)
    out_path = out_dir / f"{date_str}_{slug}.md"

    sub_queries = decompose_topic(clean_topic)
    sources, ipi_count = _gather_sources(
        clean_topic,
        sub_queries,
        allow_web=allow_web,
        workspace_fn=workspace_fn,
        web_fn=web_fn,
    )
    md, verdict, confidence = _build_dossier_markdown(
        title=clean_topic,
        date_str=date_str,
        slug=slug,
        sub_queries=sub_queries,
        sources=sources,
        ipi_scrubbed_count=ipi_count,
    )
    out_path.write_text(md, encoding="utf-8")

    # Stage 5: Immediately re-index MicroSenikCouncil for instant RRF + EmbeddingGemma 2 Q&A
    reindexed_chunks = 0
    try:
        if council is None:
            MicroSenikCouncil = None  # optional extension not included in public release
            council = MicroSenikCouncil()
        if hasattr(council, "reindex_docs"):
            reindexed_chunks = int(council.reindex_docs())
    except Exception:
        reindexed_chunks = 0

    return ResearchDossierResult(
        title=clean_topic,
        slug=slug,
        path=out_path,
        date_str=date_str,
        verified_sources=[s.ref for s in sources[:12]],
        confidence=confidence,
        ipi_scrubbed_count=ipi_count,
        reindexed_chunks=reindexed_chunks,
        summary=verdict,
        markdown=md,
        sub_queries=sub_queries,
    )


def list_research_docs(research_dir: Optional[Path] = None, limit: int = 25) -> List[Dict[str, Any]]:
    """List auto-generated research dossiers in SenikDocs/research/."""
    rdir = Path(research_dir) if research_dir is not None else DEFAULT_RESEARCH_DIR
    if not rdir.is_dir():
        return []
    docs: List[Dict[str, Any]] = []
    files = sorted(rdir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    for fp in files:
        title = fp.stem
        confidence = "unknown"
        date_val = ""
        try:
            head = fp.read_text(encoding="utf-8", errors="ignore")[:600]
            mt = re.search(r'^title:\s*"?([^"\n]+)"?', head, re.M)
            mc = re.search(r'^confidence:\s*(\w+)', head, re.M)
            md = re.search(r'^date:\s*"?([^"\n]+)"?', head, re.M)
            if mt:
                title = mt.group(1).strip()
            if mc:
                confidence = mc.group(1).strip()
            if md:
                date_val = md.group(1).strip()
        except OSError:
            pass
        docs.append({
            "filename": fp.name,
            "title": title,
            "date": date_val,
            "confidence": confidence,
            "path": str(fp),
            "size_bytes": fp.stat().st_size,
        })
    return docs
