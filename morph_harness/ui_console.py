"""
Cyber-Cyan Rich Terminal Console for `SenikMorphHarness`
========================================================
Renders Senik's signature Obsidian (`#0A0C10`) & Cyber-Cyan (`#00F0FF`) HUD:
  - Live Morph Regime Badge + 3-Qubit Born-Rule Probability Bars
  - Active Neural Organ, Static KV-Cache Hash, Context Compaction & SIM Generation HUD
  - Collapsible `<think>` Accordion, Tool Call Execution Table, Pre-Stop Verifier Status
  - Slash commands for live morphing, DAG planning, PACE/RRSI self-evolution, skill creation,
    model hot-plugging, ReMem FTS5 inspection, SIM log inspection, and HELIX retraining!
"""

from __future__ import annotations

import json
import sys
from typing import Optional

from rich.box import DOUBLE_EDGE, ROUNDED
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from MultiAgenticSenik.morph_harness.engine import MorphTurnResult, SenikMorphHarness
from MultiAgenticSenik.morph_harness.morph_controller import MORPH_PROFILES, MorphRegime


class SenikMorphConsoleUI:
    """Interactive Cyber-Cyan Rich CLI for SenikMorphHarness."""

    def __init__(self, harness: SenikMorphHarness, console: Optional[Console] = None) -> None:
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
        self.harness = harness
        self.console = console or Console(legacy_windows=False)
        self.show_thoughts: bool = False

    def render_header(self) -> Panel:
        snap = self.harness.status_snapshot()
        online_models = [m["display_name"] for m in snap["models"] if m["online"]]
        sim_s = snap["sim"]
        mem_s = snap["memory"]
        helix_s = snap["helix"]

        banner = Text.assemble(
            ("  ╔══════════════════════════════════════════════════════════════════════════╗\n", "bold #00F0FF"),
            ("  ║  ", "bold #00F0FF"),
            ("◈ SENIK MORPH HARNESS ", "bold #00FFA3"),
            ("· 7-Regime PQC · PACE/RRSI · Full SIM · HELIX  ", "bold #E2E8F0"),
            ("║\n", "bold #00F0FF"),
            ("  ╚══════════════════════════════════════════════════════════════════════════╝\n", "bold #00F0FF"),
            ("  Creator: ", "dim #94A3B8"), ("Nikolas Perez (SENIK AI TECHNOLOGIES LLC)  ", "bold #00F0FF"),
            ("Core Seal: ", "dim #94A3B8"), (f"{snap['core_integrity']['detail']}\n", "bold #00FFA3"),
            ("  Online Organs: ", "dim #94A3B8"),
            (", ".join(online_models[:3]) if online_models else "local_edge Reflex", "bold #FFB800"),
            ("\n  ReMem FTS5: ", "dim #94A3B8"), (f"{mem_s['total_memories']} entries  ", "bold #00F0FF"),
            ("SIM Rounds: ", "dim #94A3B8"), (f"{sim_s['total_rounds_logged']} ({sim_s['accepted_edits']} accepted)  ", "bold #BD00FF"),
            ("HELIX: ", "dim #94A3B8"), (f"{helix_s['sft_verified_count']} SFT / {helix_s['dpo_preference_pairs']} DPO  ", "bold #00FFA3"),
            ("Skills: ", "dim #94A3B8"), (f"{len(snap['skills'])}", "bold #FFB800"),
        )
        return Panel(banner, border_style="#00F0FF", box=DOUBLE_EDGE, style="on #0A0C10")

    def render_commands_bar(self) -> Panel:
        cmds = Text.assemble(
            ("  COMMANDS: ", "bold #00F0FF"),
            ("/morph <regime|auto>", "bold #00FFA3"), (" · ", "dim"),
            ("/models", "bold #FFB800"), (" · ", "dim"),
            ("/plan <goal>", "bold #BD00FF"), (" · ", "dim"),
            ("/evolve", "bold #00FFA3"), (" · ", "dim"),
            ("/sim", "bold #38BDF8"), (" · ", "dim"),
            ("/skill <name>|<desc>|<body...>", "bold #FFB800"), (" · ", "dim"),
            ("/skills", "bold #00F0FF"), (" · ", "dim"),
            ("/tools [query]", "bold #00FFA3"), (" · ", "dim"),
            ("/mem [refine|query]", "bold #BD00FF"), (" · ", "dim"),
            ("/retrain", "bold #FF2E93"), (" · ", "dim"),
            ("/thoughts", "bold #FFB800"), (" · ", "dim"),
            ("/status", "bold #00F0FF"), (" · ", "dim"),
            ("/exit", "bold #FF0055"),
        )
        return Panel(cmds, border_style="#1E293B", box=ROUNDED, style="on #0A0C10")

    def render_turn_result(self, res: MorphTurnResult) -> None:
        reg_enum = MorphRegime[res.regime] if res.regime in MorphRegime.__members__ else MorphRegime.FAST_CHAT
        accent = MORPH_PROFILES[reg_enum].accent_color if not res.safety_blocked else "#FF0055"

        # 1. Born-Rule Probability Mini-Ribbon
        if res.born_probabilities:
            top3 = sorted(res.born_probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
            born_str = " | ".join(f"{k}:{v * 100:.0f}%" for k, v in top3)
        else:
            born_str = "deterministic_gate"

        meta_line = Text.assemble(
            (f" ◈ {res.regime} ", f"bold {accent}"),
            (f"[{res.omni_morph_branch}] ", "dim #94A3B8"),
            ("· Organ: ", "dim #94A3B8"), (f"{res.model_display_name} ", "bold #E2E8F0"),
            (f"(LoRA:{res.lora_used}) " if res.lora_used else "", "bold #FFB800"),
            ("· 3Q-Born: ", "dim #94A3B8"), (f"{born_str} ", "cyan"),
            ("· KV-Prefix: ", "dim #94A3B8"), (f"{res.static_prefix_hash or 'gate'} ", "dim #64748B"),
            ("· ", "dim"), (f"{res.latency_ms:.1f}ms", "bold #00FFA3"),
        )
        self.console.print(meta_line)

        # 2. Optional Collapsible Thoughts
        if res.thoughts and self.show_thoughts:
            self.console.print(
                Panel(
                    res.thoughts[:1500],
                    title="[bold #FFB800]🧠 Internal Reasoning Trace[/]",
                    border_style="#FFB800",
                    box=ROUNDED,
                )
            )

        # 3. Tool Events Table (if any tools ran)
        if res.tool_events:
            tbl = Table(title="🔧 Deferred Tool Execution Trace", box=ROUNDED, border_style="#38BDF8")
            tbl.add_column("#", style="dim", width=3)
            tbl.add_column("Tool", style="bold #00F0FF")
            tbl.add_column("Status", width=10)
            tbl.add_column("Latency", justify="right", width=10)
            for i, ev in enumerate(res.tool_events, 1):
                ok = ev.get("ok", True)
                tbl.add_row(
                    str(i),
                    str(ev.get("tool", "")),
                    "[bold #00FFA3]OK[/]" if ok else f"[bold #FF0055]ERR[/]",
                    f"{ev.get('latency_ms', 0.0):.1f}ms",
                )
            self.console.print(tbl)

        # 4. Main Senik Response Panel
        footer_badges = []
        if res.active_skills:
            footer_badges.append(f"Skills: {', '.join(res.active_skills)}")
        if res.recalled_memories:
            footer_badges.append(f"ReMem: {len(res.recalled_memories)}")
        if res.healed:
            footer_badges.append("Self-Healed ✓")
        if res.verifier_passed:
            footer_badges.append("Pre-Stop Verified ✓")
        if res.helix_harvested.get("dpo"):
            footer_badges.append("HELIX SFT+DPO ✓")
        elif res.helix_harvested.get("sft"):
            footer_badges.append("HELIX SFT ✓")

        subtitle = " · ".join(footer_badges)
        self.console.print(
            Panel(
                Markdown(res.answer or "(empty)"),
                title=f"[bold {accent}]SENIK · {res.regime}[/]",
                subtitle=f"[dim #94A3B8]{subtitle}[/]" if subtitle else None,
                border_style=accent,
                box=ROUNDED,
                style="on #0A0C10",
            )
        )

    def render_models_table(self) -> Table:
        snap = self.harness.status_snapshot()
        tbl = Table(title="🧬 Senik Pluggable Model & Organ Registry", box=ROUNDED, border_style="#00F0FF")
        tbl.add_column("Model ID", style="bold #00F0FF")
        tbl.add_column("Display Name", style="#E2E8F0")
        tbl.add_column("Tier", style="#BD00FF")
        tbl.add_column("Ctx", justify="right")
        tbl.add_column("Tool Cap", justify="right")
        tbl.add_column("Status", justify="center")
        for m in snap["models"]:
            st = "[bold #00FFA3]ONLINE[/]" if m["online"] else "[dim #64748B]STANDBY[/]"
            tbl.add_row(
                m["model_id"],
                m["display_name"],
                m["tier"],
                str(m["context_window"]),
                str(m["max_tool_tokens_budget"]),
                st,
            )
        return tbl

    def handle_command(self, line: str) -> bool:
        """Handles `/...` commands; returns False on `/exit`."""
        parts = line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "/quit"):
            return False
        if cmd == "/thoughts":
            self.show_thoughts = not self.show_thoughts
            self.console.print(f"[bold #FFB800]Thoughts visibility:[/] {self.show_thoughts}")
            return True
        if cmd == "/models":
            self.console.print(self.render_models_table())
            return True
        if cmd == "/morph":
            try:
                self.harness.morph.set_override(regime=arg or "auto")
                self.console.print(f"[bold #00FFA3]Morph override set to:[/] {self.harness.morph.manual_regime_override or 'AUTO (3Q-Born PQC)'}")
            except Exception as exc:
                self.console.print(f"[bold #FF0055]{exc}[/]")
            return True
        if cmd == "/plan":
            plan = self.harness.create_plan(arg or "Upgrade and verify Senik subsystem", use_llm=True)
            tbl = Table(title=f"📐 DAG Plan ({plan.plan_id}): {plan.goal}", box=ROUNDED, border_style="#BD00FF")
            tbl.add_column("Step", style="bold #00F0FF")
            tbl.add_column("Regime", style="#FFB800")
            tbl.add_column("Depends", style="dim")
            tbl.add_column("Title", style="#E2E8F0")
            tbl.add_column("Success Criteria", style="#00FFA3")
            for s in plan.topological_order():
                tbl.add_row(s.step_id, s.regime, ",".join(s.depends_on) or "-", s.title, s.success_criteria)
            self.console.print(tbl)
            return True
        if cmd == "/evolve":
            res = self.harness.evolve_self()
            self.console.print(Panel(json.dumps(res, indent=2), title="[bold #00FFA3]⚡ PACE + RRSI Self-Evolution Round[/]", border_style="#00FFA3"))
            return True
        if cmd == "/sim":
            self.console.print(Panel(self.harness.sim.render_full_sim_for_optimizer(), title="[bold #38BDF8]📜 Full Self-Improvement Memory (SIM)[/]", border_style="#38BDF8"))
            return True
        if cmd == "/skills":
            self.console.print(Panel(json.dumps(self.harness.skills.list_skills(), indent=2), title="[bold #FFB800]🧩 Loaded SKILL.md Bundles[/]", border_style="#FFB800"))
            return True
        if cmd == "/skill":
            segs = [x.strip() for x in arg.split("|")]
            if len(segs) < 3:
                self.console.print("[bold #FF0055]Usage: /skill <name> | <description> | <markdown instructions>[/]")
            else:
                b = self.harness.skills.create_skill(segs[0], segs[1], segs[2])
                self.console.print(f"[bold #00FFA3]Created & activated skill:[/] {b.name} -> {b.path}")
            return True
        if cmd == "/tools":
            if arg:
                hits = self.harness.tools.search_tools(arg, top_k=5, auto_promote=True)
                self.console.print(Panel(json.dumps(hits, indent=2), title=f"[bold #00FFA3]BM25 Tool Search: '{arg}'[/]", border_style="#00FFA3"))
            else:
                self.console.print(Panel(self.harness.tools.render_compact_manifest(1500), title="[bold #00F0FF]🔧 Active Tool Manifest[/]", border_style="#00F0FF"))
            return True
        if cmd == "/mem":
            if arg.lower() == "refine":
                r = self.harness.memory.refine()
                self.console.print(f"[bold #00FFA3]ReMem Refine complete:[/] {r}")
            elif arg:
                recs = self.harness.memory.recall(arg, top_k=5)
                self.console.print(Panel(json.dumps([x.to_dict() for x in recs], indent=2), title=f"[bold #BD00FF]ReMem FTS5 Recall: '{arg}'[/]", border_style="#BD00FF"))
            else:
                self.console.print(f"[bold #00F0FF]ReMem Stats:[/] {self.harness.memory.stats()}")
            return True
        if cmd == "/retrain":
            job = self.harness.retrainer.prepare_flagship_lora_job()
            self.console.print(Panel(json.dumps(job, indent=2), title="[bold #FF2E93]🔥 HELIX Self-Retraining Job Prepared[/]", border_style="#FF2E93"))
            return True
        if cmd == "/status":
            self.console.print(Panel(json.dumps(self.harness.status_snapshot(), indent=2), title="[bold #00F0FF]◈ Full Harness Telemetry[/]", border_style="#00F0FF"))
            return True

        self.console.print(f"[bold #FF0055]Unknown command '{cmd}'.[/]")
        return True

    def run_interactive(self) -> None:
        self.console.print(self.render_header())
        self.console.print(self.render_commands_bar())
        while True:
            try:
                user_in = self.console.input("\n[bold #00F0FF]Nik ❯ [/]").strip()
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[bold #00FFA3]Senik Morph Harness standing by.[/]")
                break
            if not user_in:
                continue
            if user_in.startswith("/"):
                if not self.handle_command(user_in):
                    break
                continue
            try:
                res = self.harness.run_turn(user_in)
                self.render_turn_result(res)
            except Exception as exc:
                self.console.print(
                    Panel(
                        f"[bold #FF0055]Turn interrupted ({type(exc).__name__}):[/] {exc}",
                        title="[bold #FF0055]ORGAN RECOVERY[/]",
                        border_style="#FF0055",
                        box=ROUNDED,
                    )
                )
