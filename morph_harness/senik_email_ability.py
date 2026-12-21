"""Safe HITL-Gated Email Drafting & Approval Ability for MultiAgenticSenik (Strict 0 Unsolicited Sends)."""
from __future__ import annotations

import datetime
import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

MULTI_DIR = Path(__file__).resolve().parents[1]
DRAFTS_DIR = MULTI_DIR / "morph_harness" / "state" / "email_drafts"


def extract_email_request(prompt: str) -> Dict[str, str]:
    """Extract recipient, subject hint, and intent from a plain-English email drafting request."""
    txt = (prompt or "").strip()
    m_to = re.search(r"\b(?:email|mail|message|write)\s+(?:to\s+)?([A-Za-z][A-Za-z0-9._%+-]*(?:@[A-Za-z0-9.-]+\.[A-Za-z]{2,})?)", txt, re.I)
    recipient = m_to.group(1).strip(" ,.:;") if m_to else "Recipient"
    m_about = re.search(r"\b(?:summarizing|about|regarding|on|for)\s+(.+?)(?:\s+and\s+queue.*|\s+before\s+sending.*|$)", txt, re.I)
    topic = m_about.group(1).strip(" .?!") if m_about else "Status Update"
    subject = f"Senik Update: {topic[:72]}"
    return {"recipient": recipient, "subject": subject, "topic": topic}


def draft_email_hitl(
    recipient: str,
    subject: str,
    body: str,
    *,
    context_summary: str = "",
    taint_level: str = "TRUSTED",
    pulse_daemon: Optional[Any] = None,
    drafts_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Save an email draft and queue a mandatory HITL approval in SenikPulseDaemon. Never sends unsolicited mail."""
    if str(taint_level or "").upper() == "UNTRUSTED_EXTERNAL":
        return {
            "ok": False,
            "tool": "draft_email_hitl",
            "blocked": True,
            "error": "Zero-Taint IPI Lock: refused to draft or queue email from UNTRUSTED_EXTERNAL context.",
            "unsolicited_sent": 0,
        }

    ddir = Path(drafts_dir) if drafts_dir else DRAFTS_DIR
    ddir.mkdir(parents=True, exist_ok=True)
    draft_id = f"draft_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

    clean_recip = (recipient or "Recipient").strip()
    clean_subj = (subject or "Senik Status Update").strip()
    clean_body = (body or "").strip()
    if not clean_body:
        clean_body = (
            f"Hi {clean_recip},\n\n"
            f"Here is a concise summary of {context_summary or clean_subj}.\n\n"
            "Best,\nNikolas (drafted by Senik — pending Creator approval)"
        )

    record = {
        "draft_id": draft_id,
        "created_at": ts,
        "recipient": clean_recip,
        "subject": clean_subj,
        "body": clean_body,
        "context_summary": context_summary,
        "status": "pending_approval",
        "sent": False,
    }
    json_path = ddir / f"{draft_id}.json"
    md_path = ddir / f"{draft_id}.md"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    md_path.write_text(
        f"# Email Draft `{draft_id}` (PENDING APPROVAL)\n\n"
        f"- **To:** {clean_recip}\n"
        f"- **Subject:** {clean_subj}\n"
        f"- **Created:** {ts}\n\n"
        f"---\n\n{clean_body}\n",
        encoding="utf-8",
    )

    approval_id = ""
    if pulse_daemon is not None:
        try:
            ev_id = pulse_daemon.record_event(
                source="senik_email_ability",
                event_type="email_draft_created",
                payload={"draft_id": draft_id, "recipient": clean_recip, "subject": clean_subj},
                taint="TRUSTED",
            )
            queued = pulse_daemon.enqueue_approval(
                tool_name="send_email",
                intent_type="mutating",
                taint="TRUSTED",
                payload={
                    "draft_id": draft_id,
                    "recipient": clean_recip,
                    "subject": clean_subj,
                    "body_preview": clean_body[:240],
                    "reason": f"Creator HITL approval required before sending email to {clean_recip}: {clean_subj}",
                },
                grounding_event_id=ev_id,
            )
            approval_id = str(queued.get("approval_id") or "")
        except Exception:
            approval_id = ""

    return {
        "ok": True,
        "tool": "draft_email_hitl",
        "status": "queued_for_approval",
        "draft_id": draft_id,
        "approval_id": approval_id,
        "recipient": clean_recip,
        "subject": clean_subj,
        "body": clean_body,
        "draft_path": str(md_path),
        "unsolicited_sent": 0,
    }
