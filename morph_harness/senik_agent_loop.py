"""Bounded Multi-Tool Chained ReAct Loop + Ambiguity Clarification Gate for MultiAgenticSenik."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_AMBIGUOUS_HIGH_IMPACT_RE = re.compile(
    r"\b(deploy\s+(?:it|the\s+app|now|right\s+now)|refactor\s+everything|delete\s+old\s+records|fix\s+the\s+broken\s+config\s+file|send\s+the\s+report)\b",
    re.I,
)
_SPECIFIC_TARGET_RE = re.compile(
    r"([A-Za-z]:\\[^\s]+|\b[\w-]+\.(?:py|json|yaml|yml|env|md|html|pdf)\b|\b(?:staging|prod|production|localhost|jetson|knox)\b|@[\w.-]+\.\w+)",
    re.I,
)


def check_ambiguity_clarification(prompt: str) -> Optional[Dict[str, Any]]:
    """Pause and ask 1-2 crisp clarifying questions before acting on underspecified high-impact requests."""
    txt = (prompt or "").strip()
    if not txt:
        return None
    if not _AMBIGUOUS_HIGH_IMPACT_RE.search(txt):
        return None
    if _SPECIFIC_TARGET_RE.search(txt):
        return None

    low = txt.lower()
    if "deploy" in low or "config" in low:
        q = (
            "Before I touch any config or trigger a deployment, please clarify:\n"
            "1. Which exact config file path should I inspect and fix?\n"
            "2. Which target environment should it deploy to (local KNOX, Jetson, or staging)?"
        )
    elif "delete" in low:
        q = (
            "Before deleting any records, please confirm:\n"
            "1. Which database/table and date cutoff should be pruned?\n"
            "2. Should I run a dry-run count first?"
        )
    elif "refactor" in low:
        q = (
            "That scope is broad — please specify:\n"
            "1. Which directory or module should I refactor first?\n"
            "2. What acceptance tests must remain green?"
        )
    else:
        q = (
            "Before I proceed, please clarify:\n"
            "1. Which exact target file or recipient should I use?\n"
            "2. Should I stage a draft for your review first?"
        )
    return {
        "clarification_needed": True,
        "reply": q,
        "tool": "clarification_gate",
    }


def detect_multi_step_plan(prompt: str) -> List[str]:
    """Identify compound requests requiring 2-5 chained deterministic tools in one turn."""
    low = (prompt or "").lower()
    steps: List[str] = []
    if re.search(r"\b(cluster\s+health|cluster\s+status|live\s+cluster|jetson\s+and\s+knox)\b", low):
        steps.append("inspect_cluster_telemetry")
    if re.search(r"\b(compute|calculate|math)\b", low) and re.search(r"\d+\s*[\*\+\-/]\s*\d+", low):
        steps.append("run_python_calc")
    if re.search(r"\b(do\s+deep\s+research|deep\s+research\s+on|research\s+.+\s+dossier)\b", low):
        steps.append("deep_research")
    if re.search(r"\b(html\s+report|standalone\s+html|\.html)\b", low):
        steps.append("write_html_report")
    if re.search(r"\b(pdf\s+file|as\s+a\s+real\s+pdf|\.pdf)\b", low):
        steps.append("export_pdf_report")
    if re.search(r"\b(draft\s+an?\s+email|email\s+to\s+|queue\s+it\s+for\s+my\s+approval)\b", low):
        steps.append("draft_email_hitl")
    return steps[:5]


def run_multi_step_agent_loop(
    prompt: str,
    *,
    pulse_daemon: Optional[Any] = None,
    max_steps: int = 5,
) -> Optional[Dict[str, Any]]:
    """Execute 2..max_steps chained tools sequentially, passing verified outputs forward."""
    plan = detect_multi_step_plan(prompt)[:max_steps]
    if len(plan) < 2:
        return None

    from MultiAgenticSenik.morph_harness.senik_abilities import inspect_cluster_telemetry, run_python_calc
    from MultiAgenticSenik.morph_harness.senik_artifact_compiler import export_pdf_report, write_html_report
    from MultiAgenticSenik.morph_harness.senik_email_ability import draft_email_hitl, extract_email_request

    executed: List[Dict[str, Any]] = []
    sections: List[str] = []
    artifacts: List[Dict[str, Any]] = []
    last_html_path = ""
    context_lines: List[str] = []

    for step in plan:
        if step == "inspect_cluster_telemetry":
            res = inspect_cluster_telemetry()
            executed.append({"tool": "inspect_cluster_telemetry", "ok": bool(res.get("ok"))})
            nodes = res.get("nodes") or {}
            line = ", ".join(f"{k}={'ONLINE' if v.get('ok') else 'OFFLINE'}" for k, v in nodes.items())
            context_lines.append(f"Live Cluster Telemetry: {line}")
            sections.append(f"### 1. Live Cluster Telemetry\n- {line}")

        elif step == "run_python_calc":
            m_expr = re.search(r"([0-9][0-9\s\.\+\-\*/\(\)]{2,40}[0-9\)])", prompt)
            expr = m_expr.group(1).strip() if m_expr else "24 * 60 * 7"
            res = run_python_calc(expr)
            executed.append({"tool": "run_python_calc", "ok": bool(res.get("ok")), "result": res.get("result")})
            context_lines.append(f"Verified Math: `{expr}` = **{res.get('result')}**")
            sections.append(f"### 2. Verified Calculation\n- `{expr}` = **{res.get('result')}**")

        elif step == "deep_research":
            from MultiAgenticSenik.morph_harness.senik_research_agent import run_verified_research
            res_r = run_verified_research(prompt, allow_web=True)
            executed.append({"tool": "senik_research_agent", "ok": True, "filename": res_r.filename})
            fname = res_r.path.name if hasattr(res_r, "path") else str(getattr(res_r, "filename", "dossier.md"))
            context_lines.append(f"Research Dossier: `{fname}` ({res_r.reindexed_chunks} chunks)")
            sections.append(f"### Research Dossier\n- Saved `{fname}` ({res_r.summary})")

        elif step == "write_html_report":
            m_path = re.search(r"([A-Za-z]:\\[^'\"`\r\n]+?\.html|[^\s'\"`]+\.html)", prompt, re.I)
            out_p = m_path.group(1) if m_path else ""
            res_h = write_html_report("Senik Compiled Report", "\n\n".join(sections), out_p)
            last_html_path = res_h["path"]
            executed.append({"tool": "write_html_report", "ok": bool(res_h.get("ok")), "path": last_html_path})
            artifacts.append(res_h)
            sections.append(f"### HTML Artifact\n- Written to `{res_h['path']}` ({res_h['bytes']} bytes, download: `{res_h['download_url']}`)")

        elif step == "export_pdf_report":
            m_path = re.search(r"([A-Za-z]:\\[^'\"`\r\n]+?\.pdf|[^\s'\"`]+\.pdf)", prompt, re.I)
            out_p = m_path.group(1) if m_path else ""
            res_p = export_pdf_report(last_html_path or "\n\n".join(sections), out_p, title="Senik Compiled Report")
            executed.append({"tool": "export_pdf_report", "ok": bool(res_p.get("ok")), "path": res_p.get("path")})
            artifacts.append(res_p)
            sections.append(f"### PDF Artifact\n- Written to `{res_p['path']}` ({res_p['bytes']} bytes, valid `%PDF-`: {res_p['valid_pdf_header']})")

        elif step == "draft_email_hitl":
            info = extract_email_request(prompt)
            body = (
                f"Hi {info['recipient']},\n\n"
                + "\n".join(f"- {ln}" for ln in context_lines)
                + "\n\nBest,\nNikolas (drafted by Senik — pending approval)"
            )
            res_e = draft_email_hitl(
                info["recipient"],
                info["subject"],
                body,
                context_summary="; ".join(context_lines),
                pulse_daemon=pulse_daemon,
            )
            executed.append({"tool": "draft_email_hitl", "ok": bool(res_e.get("ok")), "approval_id": res_e.get("approval_id")})
            sections.append(f"### Email Draft Queued (HITL)\n- To: **{res_e['recipient']}** | Approval ID: `{res_e['approval_id']}` | Unsolicited sent: `0`")

    if re.search(r"\bchecklist|action\s+plan\b", prompt, re.I):
        sections.append(
            "### 3. Operational Checklist\n"
            "1. Verify all online nodes stay within VRAM/RAM headroom (`Jetson >= 1,200 MiB`, `KNOX <= 3.5 GiB`).\n"
            "2. Confirm scheduled telemetry & Pulse approval queues have zero stalled jobs.\n"
            "3. Archive verified metrics and keep fallback routes warm."
        )

    return {
        "ok": True,
        "steps_executed": executed,
        "artifacts": artifacts,
        "reply": "\n\n".join(sections),
        "tool": executed[-1]["tool"] if executed else "multi_step_agent",
    }
