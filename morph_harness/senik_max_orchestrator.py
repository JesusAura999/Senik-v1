"""
Dual Orchestration Bridge for Senik-Max-15B-MoE (User + Antigravity)
====================================================================
Allows BOTH Nikolas (CLI/WebUI) and Antigravity (programmatic Python/CLI JSON)
to orchestrate `Senik-Max-15B-MoE` on KNOX (`:18089`) with full access to every
Antigravity-grade tool in `DeferredToolRegistry`:
  - Core files & PowerShell (`read_file`, `write_file`, `edit_file`, `run_command`, `manage_task`)
  - Scheduling (`schedule`)
  - Web (`search_web`, `web_search`)
  - MCP (`open_colab_browser_connection`)
  - `tokenade` CLI (`tokenade_explore`, `tokenade_read`, `tokenade_web`, `tokenade_exec`)
  - UI & Skills (`update_steps`, `update_focus`, `ask_question`, `list_skills`, `read_skill`)
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from MultiAgenticSenik.morph_harness.core_immutable import SafetyGuardrails
from MultiAgenticSenik.morph_harness.tools_and_skills import DeferredToolRegistry


_JSON_FENCE_RX = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_XML_FUNC_RX = re.compile(r'<function\s+name=["\']([^"\']+)["\']\s*>\s*(\{.*?\})?(?:</function>)?', re.DOTALL)
_PIPE_TOOL_RX = re.compile(r"<\|tool\|>\s*([A-Za-z0-9_]+)\s*\|\s*(\{.*\})", re.DOTALL)


def _try_parse_dict(blob: str) -> Optional[Dict[str, Any]]:
    s = (blob or "").strip()
    if not s:
        return None
    candidates = [s]
    diff = s.count("{") - s.count("}")
    if 0 < diff <= 3:
        candidates.append(s + ("}" * diff))
    for cand in candidates:
        for parser in (json.loads, ast.literal_eval):
            try:
                obj = parser(cand)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def _extract_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON or XML-wrapped tool invocations (`{"name": ..., "arguments": {...}}` or `<function name="...">`)."""
    raw = (text or "").strip()

    # 0. <|tool|>name|{...} fallback
    pm = _PIPE_TOOL_RX.search(raw)
    if pm:
        fname = pm.group(1).strip()
        fargs = _try_parse_dict(pm.group(2) or "{}") or {}
        return {"name": fname, "arguments": fargs}

    # 1. XML <function name="...">{...} fallback
    xm = _XML_FUNC_RX.search(raw)
    if xm:
        fname = xm.group(1).strip()
        fargs = _try_parse_dict(xm.group(2) or "{}") or {}
        return {"name": fname, "arguments": fargs}

    # 2. Fenced or raw JSON / Python dict
    candidates = [m.group(1) for m in _JSON_FENCE_RX.finditer(raw)]
    if raw.startswith("{") and raw.endswith("}"):
        candidates.insert(0, raw)
    else:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            candidates.append(raw[start : end + 1])

    for cand in candidates:
        obj = _try_parse_dict(cand)
        if isinstance(obj, dict):
            name = obj.get("name") or obj.get("tool")
            args = obj.get("arguments") if "arguments" in obj else obj.get("args", {})
            if isinstance(name, str) and isinstance(args, dict):
                return {"name": name, "arguments": args}
    return None


class SenikMaxOrchestrator:
    """Runs multi-step tool-calling missions on KNOX Senik-Max-15B-MoE (:18089)."""

    def __init__(
        self,
        workspace_dir: Optional[Path] = None,
        endpoint: str = "http://127.0.0.1:18089",
        caller: str = "antigravity",
    ) -> None:
        self.workspace_dir = Path(
            workspace_dir or Path(__file__).resolve().parent.parent
        ).resolve()
        self.endpoint = endpoint.rstrip("/")
        self.caller = caller
        self.safety = SafetyGuardrails()
        self.registry = DeferredToolRegistry(self.workspace_dir, self.safety)

    def _call_llm(
        self,
        messages: List[Dict[str, Any]],
        tools_schema: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 1536,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> Dict[str, Any]:
        # Collapse any system text into one leading system message (llama-server invariant)
        sys_parts = [m["content"] for m in messages if m.get("role") == "system"]
        non_sys = [m for m in messages if m.get("role") != "system"]
        collapsed: List[Dict[str, Any]] = []
        if sys_parts:
            collapsed.append({"role": "system", "content": "\n\n".join(sys_parts)})
        collapsed.extend(non_sys)

        payload: Dict[str, Any] = {
            "model": "senik-max-15b-moe",
            "messages": collapsed,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if tools_schema:
            payload["tools"] = tools_schema
            payload["tool_choice"] = "auto"

        req = urllib.request.Request(
            f"{self.endpoint}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=360) as r:
            res = json.loads(r.read().decode("utf-8"))
        msg = res["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        usage = res.get("usage") or {}
        timings = res.get("timings") or {}
        return {
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": tool_calls,
            "prompt_tokens": int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or timings.get("predicted_n") or 0),
            "reasoning_chars": len(reasoning),
            "prompt_tps": round(float(timings.get("prompt_per_second", 0.0)), 2),
            "decode_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
        }

    def _build_openai_tools(self) -> List[Dict[str, Any]]:
        out = []
        for t in self.registry.active_tools(max_count=18):
            out.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            })
        return out

    def run_mission(
        self,
        goal: str,
        promote_tools: Optional[List[str]] = None,
        max_steps: int = 6,
        enable_thinking: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        # Auto-discover relevant deferred tools via BM25 + explicit promotions
        if promote_tools:
            self.registry.promote(promote_tools)
        self.registry.search_tools(goal, top_k=6, auto_promote=True)

        tools_schema = self._build_openai_tools()
        sys_prompt = (
            f"You are Senik-Max-15B-MoE, an autonomous software engineer orchestrated by {self.caller} on Windows PowerShell.\n"
            "Execute the project step by step using the provided tools:\n"
            "- Plan with update_steps/update_focus, read SPEC & starter files with read_file, write/edit code with write_file/edit_file, run tests with run_command, fix any failures, and call finish ONLY when all tests pass.\n"
            "- Keep tool arguments exact and concise."
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": goal},
        ]
        trace: List[Dict[str, Any]] = []
        final_answer = ""
        parse_repairs = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_reasoning_chars = 0

        for step in range(1, max_steps + 1):
            llm_out = self._call_llm(
                messages,
                tools_schema=tools_schema,
                max_tokens=3072,
                enable_thinking=enable_thinking,
            )
            total_prompt_tokens += llm_out["prompt_tokens"]
            total_completion_tokens += llm_out["completion_tokens"]
            total_reasoning_chars += llm_out["reasoning_chars"]
            raw = llm_out["content"]
            native_calls = llm_out.get("tool_calls") or []

            parsed_calls: List[Dict[str, Any]] = []
            for tc in native_calls:
                fn = tc.get("function") or {}
                fname = fn.get("name", "")
                fargs_raw = fn.get("arguments", "{}")
                fargs = fargs_raw if isinstance(fargs_raw, dict) else (_try_parse_dict(str(fargs_raw)) or {})
                if fname:
                    parsed_calls.append({"id": tc.get("id", f"call_{step}"), "name": fname, "arguments": fargs})

            if not parsed_calls:
                fallback = _extract_tool_call(raw)
                if fallback:
                    parsed_calls.append({"id": f"call_{step}", "name": fallback["name"], "arguments": fallback["arguments"]})

            if not parsed_calls:
                if parse_repairs < 2 and step < max_steps:
                    parse_repairs += 1
                    messages.append({"role": "assistant", "content": raw or "(empty)"})
                    messages.append({
                        "role": "user",
                        "content": "Continue executing the project by invoking the next required tool (read_file, write_file, edit_file, run_command, update_steps, or finish).",
                    })
                    continue
                final_answer = raw
                trace.append({
                    "step": step,
                    "type": "direct_response",
                    "prompt_tokens": llm_out["prompt_tokens"],
                    "completion_tokens": llm_out["completion_tokens"],
                    "decode_tps": llm_out["decode_tps"],
                    "text": raw[:500],
                })
                break

            # Append assistant message once (with native tool_calls if present)
            if native_calls:
                messages.append({"role": "assistant", "content": raw or None, "tool_calls": native_calls})
            else:
                messages.append({"role": "assistant", "content": raw})

            finished = False
            for pc in parsed_calls:
                tname = pc["name"]
                targs = pc["arguments"]
                exec_res = self.registry.execute(tname, targs)
                trace.append({
                    "step": step,
                    "type": "tool_call",
                    "tool": tname,
                    "ok": exec_res.get("ok"),
                    "error": exec_res.get("error", ""),
                    "prompt_tokens": llm_out["prompt_tokens"],
                    "completion_tokens": llm_out["completion_tokens"],
                    "decode_tps": llm_out["decode_tps"],
                    "latency_ms": exec_res.get("latency_ms"),
                })
                compact_obs = json.dumps(exec_res, default=str)[:2600]
                if native_calls:
                    messages.append({"role": "tool", "tool_call_id": pc["id"], "name": tname, "content": compact_obs})
                else:
                    messages.append({"role": "user", "content": f"[TOOL_RESULT {tname}]\n{compact_obs}"})
                if tname == "finish" and exec_res.get("ok"):
                    final_answer = str((exec_res.get("result") or {}).get("summary", ""))
                    finished = True
                    break
            if finished:
                break

        return {
            "ok": True,
            "caller": self.caller,
            "endpoint": self.endpoint,
            "steps_executed": len(trace),
            "tools_used": [t["tool"] for t in trace if t["type"] == "tool_call"],
            "tool_success_count": sum(1 for t in trace if t["type"] == "tool_call" and t.get("ok")),
            "tool_call_count": sum(1 for t in trace if t["type"] == "tool_call"),
            "parse_repairs": parse_repairs,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_reasoning_chars": total_reasoning_chars,
            "final_answer": final_answer,
            "ui_state": self.registry.ui_state.snapshot(),
            "trace": trace,
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    def run_phased_project(
        self,
        phases: List[Dict[str, Any]],
        promote_tools: Optional[List[str]] = None,
        max_steps_per_phase: int = 4,
        enable_thinking: bool = False,
    ) -> Dict[str, Any]:
        """
        Phase-scoped multi-file execution with fresh compacted context per phase
        (keeps prompt strictly <= 2,000 tokens so Q3_gud stays in its peak native tool-calling regime).
        Each phase dict: {"title": str, "goal": str, "verify_cmd": Optional[str]}.
        """
        t0 = time.perf_counter()
        if promote_tools:
            self.registry.promote(promote_tools)

        checklist = [{"title": p["title"], "status": "pending"} for p in phases]
        self.registry.ui_state.update_steps(checklist)

        phase_reports: List[Dict[str, Any]] = []
        all_tools: List[str] = []
        total_ok = 0
        total_calls = 0
        total_repairs = 0
        total_ptok = 0
        total_ctok = 0
        total_steps = 0

        for idx, phase in enumerate(phases):
            checklist[idx]["status"] = "in_progress"
            self.registry.ui_state.update_steps(checklist)
            self.registry.ui_state.update_focus(f"Phase {idx + 1}/{len(phases)}: {phase['title']}")

            p_goal = phase["goal"]
            p_res = self.run_mission(
                goal=p_goal,
                promote_tools=promote_tools,
                max_steps=max_steps_per_phase,
                enable_thinking=enable_thinking,
            )

            # Optional deterministic phase verifier + 1-shot targeted repair
            verify_cmd = phase.get("verify_cmd")
            verify_ok = True
            verify_out = ""
            if verify_cmd:
                vr = self.registry.execute("run_command", {"command": verify_cmd})
                v_exit = (vr.get("result") or {}).get("exit_code", 1) if vr.get("ok") else 1
                verify_out = ((vr.get("result") or {}).get("stdout", "") + "\n" + (vr.get("result") or {}).get("stderr", "")).strip()[-1000:]
                verify_ok = (v_exit == 0)
                if not verify_ok:
                    repair_goal = (
                        f"{p_goal}\n\n[VERIFIER FAILED]\nCommand: {verify_cmd}\nOutput:\n{verify_out}\n"
                        "Fix the exact error with write_file/edit_file and call finish."
                    )
                    rep_res = self.run_mission(
                        goal=repair_goal,
                        promote_tools=promote_tools,
                        max_steps=max_steps_per_phase,
                        enable_thinking=enable_thinking,
                    )
                    # Accumulate repair telemetry
                    p_res["steps_executed"] += rep_res["steps_executed"]
                    p_res["tools_used"].extend(rep_res["tools_used"])
                    p_res["tool_success_count"] += rep_res["tool_success_count"]
                    p_res["tool_call_count"] += rep_res["tool_call_count"]
                    p_res["parse_repairs"] += rep_res["parse_repairs"]
                    p_res["total_prompt_tokens"] += rep_res["total_prompt_tokens"]
                    p_res["total_completion_tokens"] += rep_res["total_completion_tokens"]
                    p_res["wall_s"] = round(p_res["wall_s"] + rep_res["wall_s"], 2)
                    vr2 = self.registry.execute("run_command", {"command": verify_cmd})
                    v_exit2 = (vr2.get("result") or {}).get("exit_code", 1) if vr2.get("ok") else 1
                    verify_out = ((vr2.get("result") or {}).get("stdout", "") + "\n" + (vr2.get("result") or {}).get("stderr", "")).strip()[-1000:]
                    verify_ok = (v_exit2 == 0)

            checklist[idx]["status"] = "done" if verify_ok else "failed"
            self.registry.ui_state.update_steps(checklist)

            all_tools.extend(p_res["tools_used"])
            total_ok += p_res["tool_success_count"]
            total_calls += p_res["tool_call_count"]
            total_repairs += p_res["parse_repairs"]
            total_ptok += p_res["total_prompt_tokens"]
            total_ctok += p_res["total_completion_tokens"]
            total_steps += p_res["steps_executed"]
            phase_reports.append({
                "phase": phase["title"],
                "verify_ok": verify_ok,
                "steps": p_res["steps_executed"],
                "tools_used": p_res["tools_used"],
                "prompt_tokens": p_res["total_prompt_tokens"],
                "completion_tokens": p_res["total_completion_tokens"],
                "wall_s": p_res["wall_s"],
                "verify_tail": verify_out[-300:],
            })

        return {
            "ok": all(pr["verify_ok"] for pr in phase_reports),
            "caller": self.caller,
            "endpoint": self.endpoint,
            "mode": "phased_project",
            "phases_passed": sum(1 for pr in phase_reports if pr["verify_ok"]),
            "phases_total": len(phase_reports),
            "steps_executed": total_steps,
            "tools_used": all_tools,
            "tool_success_count": total_ok,
            "tool_call_count": total_calls,
            "parse_repairs": total_repairs,
            "total_prompt_tokens": total_ptok,
            "total_completion_tokens": total_ctok,
            "ui_state": self.registry.ui_state.snapshot(),
            "phase_reports": phase_reports,
            "wall_s": round(time.perf_counter() - t0, 2),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Orchestrate Senik-Max-15B-MoE (:18089) with full Antigravity toolset")
    ap.add_argument("--goal", required=True)
    ap.add_argument("--caller", default="nikolas")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18089")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--promote", nargs="*", default=[])
    args = ap.parse_args()

    orch = SenikMaxOrchestrator(endpoint=args.endpoint, caller=args.caller)
    res = orch.run_mission(args.goal, promote_tools=args.promote, max_steps=args.max_steps)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
