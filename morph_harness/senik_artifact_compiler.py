"""Sandboxed Disk HTML & Real PDF Artifact Compiler for MultiAgenticSenik (:18080)."""
from __future__ import annotations

import datetime
import html as _html
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

MULTI_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = MULTI_DIR.parent
EXPORTS_DIR = ROOT_DIR / "SenikDocs" / "exports"
RESEARCH_DIR = ROOT_DIR / "SenikDocs" / "research"
SANDBOX_AUDIT_DIR = MULTI_DIR / "morph_harness" / "state" / "ide_replacement_audit"

ALLOWED_WRITE_ROOTS = (EXPORTS_DIR, SANDBOX_AUDIT_DIR)
_BLOCKED_NAMES = {".env", ".git", "creator_device_vault.json"}
_BLOCKED_EXTS = {".db", ".sqlite", ".sqlite3", ".key", ".pem", ".exe", ".bat", ".ps1"}


def safe_resolve_export_path(output_path: str, *, default_ext: str = ".html") -> Path:
    """Strictly jail artifact writes to SenikDocs/exports/ or morph_harness/state/ide_replacement_audit/."""
    raw = (output_path or "").strip().strip('"').strip("'")
    if not raw:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        return (EXPORTS_DIR / f"senik_report_{ts}{default_ext}").resolve()
    if ".." in Path(raw).parts:
        raise ValueError(f"Path traversal blocked: {output_path!r}")
    p = Path(raw)
    if not p.is_absolute():
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        p = (EXPORTS_DIR / p.name).resolve()
    else:
        p = p.resolve()

    if p.name.lower() in _BLOCKED_NAMES or p.name.lower().startswith(".env") or p.suffix.lower() in _BLOCKED_EXTS:
        raise ValueError(f"Blocked sensitive file target: {output_path!r}")

    allowed = False
    for root in ALLOWED_WRITE_ROOTS:
        root.mkdir(parents=True, exist_ok=True)
        try:
            p.relative_to(root.resolve())
            allowed = True
            break
        except ValueError:
            continue
    if not allowed:
        raise ValueError(f"Export path outside allowed jails ({[str(r) for r in ALLOWED_WRITE_ROOTS]}): {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def find_latest_research_markdown(topic_hint: str = "") -> Optional[Path]:
    """Return the latest matching SenikDocs/research/*.md dossier for 'that research' prompts."""
    if not RESEARCH_DIR.is_dir():
        return None
    files = sorted(RESEARCH_DIR.glob("*.md"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not files:
        return None
    toks = [t for t in re.findall(r"[a-z0-9]{3,}", (topic_hint or "").lower()) if t not in {"the", "and", "report", "html", "pdf", "compile", "research", "export", "save", "file", "into", "that", "your"}]
    if toks:
        for f in files:
            low = f.name.lower()
            if any(t in low for t in toks):
                return f
    return files[0]


def _markdown_to_html_body(md_text: str) -> str:
    """Clean zero-dependency Markdown -> HTML converter (headings, tables, code blocks, lists, inline)."""
    lines = (md_text or "").splitlines()
    out: List[str] = []
    in_code = False
    code_buf: List[str] = []
    code_lang = ""
    in_list = False
    in_table = False

    def _inline(s: str) -> str:
        esc = _html.escape(s)
        esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
        esc = re.sub(r"(https?://[^\s<]+)", r'<a href="\1" target="_blank" rel="noopener">\1</a>', esc)
        return esc

    for ln in lines:
        st = ln.strip()
        if st.startswith("```"):
            if in_code:
                out.append(f'<pre class="code-block" data-lang="{_html.escape(code_lang)}"><code>{_html.escape(chr(10).join(code_buf))}</code></pre>')
                code_buf, in_code, code_lang = [], False, ""
            else:
                if in_list:
                    out.append("</ul>"); in_list = False
                if in_table:
                    out.append("</tbody></table>"); in_table = False
                in_code = True
                code_lang = st[3:].strip() or "text"
            continue
        if in_code:
            code_buf.append(ln)
            continue
        if not st:
            if in_list:
                out.append("</ul>"); in_list = False
            if in_table:
                out.append("</tbody></table>"); in_table = False
            continue
        if st.startswith("|") and st.endswith("|"):
            cells = [c.strip() for c in st.strip("|").split("|")]
            if all(re.match(r"^[-:\s]+$", c) for c in cells):
                continue
            if not in_table:
                in_table = True
                out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr></thead><tbody>")
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</tbody></table>"); in_table = False
        if st.startswith("### "):
            out.append(f"<h3>{_inline(st[4:])}</h3>")
        elif st.startswith("## "):
            out.append(f"<h2>{_inline(st[3:])}</h2>")
        elif st.startswith("# "):
            out.append(f"<h1>{_inline(st[2:])}</h1>")
        elif st.startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{_inline(st[2:])}</li>")
        else:
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f"<p>{_inline(st)}</p>")

    if in_code:
        out.append(f'<pre class="code-block"><code>{_html.escape(chr(10).join(code_buf))}</code></pre>')
    if in_list:
        out.append("</ul>")
    if in_table:
        out.append("</tbody></table>")
    return "\n".join(out)


def write_html_report(
    title: str,
    markdown_or_source: str,
    output_path: str = "",
    *,
    source_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Compile Markdown or a SenikDocs research dossier into a standalone print-ready HTML file on disk."""
    target = safe_resolve_export_path(output_path, default_ext=".html")
    md_text = (markdown_or_source or "").strip()
    used_source = source_file or ""
    if not md_text:
        latest = find_latest_research_markdown(title)
        if latest is not None:
            md_text = latest.read_text(encoding="utf-8", errors="ignore")
            used_source = str(latest.name)
    if not md_text:
        md_text = f"# {title}\n\nNo source content was provided."

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    body_html = _markdown_to_html_body(md_text)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{_html.escape(title)}</title>
<style>
  @page {{ size: Letter; margin: 0.65in; }}
  body {{ font-family: "Segoe UI", system-ui, -apple-system, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 32px; line-height: 1.58; }}
  .sheet {{ max-width: 860px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 34px 40px; box-shadow: 0 10px 28px rgba(15,23,42,0.06); }}
  .meta-bar {{ display: flex; justify-content: space-between; font-size: 12px; color: #475569; border-bottom: 2px solid #0ea5e9; padding-bottom: 10px; margin-bottom: 22px; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 700; }}
  h1 {{ font-size: 24px; color: #0f172a; margin: 0 0 12px; }}
  h2 {{ font-size: 17px; color: #0369a1; margin: 22px 0 8px; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; }}
  h3 {{ font-size: 14px; color: #1e293b; margin: 16px 0 6px; }}
  p, li {{ font-size: 13.5px; color: #1e293b; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-family: Consolas, monospace; font-size: 12.5px; color: #0f172a; }}
  pre.code-block {{ background: #0f172a; color: #e2e8f0; padding: 14px 16px; border-radius: 8px; overflow-x: auto; font-size: 12px; line-height: 1.45; }}
  pre.code-block code {{ background: transparent; color: inherit; padding: 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 12.5px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 7px 10px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; }}
  a {{ color: #0284c7; text-decoration: none; }}
  @media print {{ body {{ background: #fff; padding: 0; }} .sheet {{ border: none; box-shadow: none; padding: 0; }} }}
</style>
</head>
<body>
  <article class="sheet">
    <div class="meta-bar">
      <span>SENIK RESEARCH &amp; ARTIFACT COMPILER</span>
      <span>{_html.escape(ts)}{(" · " + _html.escape(used_source)) if used_source else ""}</span>
    </div>
    <h1>{_html.escape(title)}</h1>
    {body_html}
  </article>
</body>
</html>
"""
    target.write_text(doc, encoding="utf-8")
    return {
        "ok": True,
        "tool": "write_html_report",
        "path": str(target),
        "filename": target.name,
        "download_url": f"/api/exports/{target.name}",
        "bytes": target.stat().st_size,
        "source_dossier": used_source,
    }


def export_pdf_report(
    html_or_markdown_source: str,
    output_path: str = "",
    *,
    title: str = "Senik Compiled Report",
) -> Dict[str, Any]:
    """Render HTML or Markdown to a real verified %PDF- file on disk via Playwright Chromium."""
    target_pdf = safe_resolve_export_path(output_path, default_ext=".pdf")
    raw = (html_or_markdown_source or "").strip()

    # If a path to an existing .html file was passed, load it directly
    html_content = ""
    if raw and len(raw) < 300 and Path(raw).is_file() and Path(raw).suffix.lower() == ".html":
        html_content = Path(raw).read_text(encoding="utf-8", errors="ignore")
    elif "<html" in raw.lower() or "<!doctype html" in raw.lower():
        html_content = raw
    else:
        # Compile from Markdown or latest matching research dossier into sibling HTML first
        tmp_html = target_pdf.with_suffix(".html")
        res_h = write_html_report(title, raw, str(tmp_html))
        html_content = Path(res_h["path"]).read_text(encoding="utf-8", errors="ignore")

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.set_content(html_content, wait_until="load")
            page.pdf(path=str(target_pdf), format="Letter", print_background=True)
        finally:
            browser.close()

    pdf_bytes = target_pdf.read_bytes() if target_pdf.is_file() else b""
    valid_pdf = pdf_bytes[:5] == b"%PDF-" and len(pdf_bytes) > 2048
    return {
        "ok": valid_pdf,
        "tool": "export_pdf_report",
        "path": str(target_pdf),
        "filename": target_pdf.name,
        "download_url": f"/api/exports/{target_pdf.name}",
        "bytes": len(pdf_bytes),
        "valid_pdf_header": pdf_bytes[:5] == b"%PDF-",
    }
