"""
Startup sequence for ClipForge.
Handles argument parsing, config loading, doctor, LLM server, project selection, REPL.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.status import Status

from clipforge.config import ROOT, load_config, resolve
from clipforge.evalkit.logging_helpers import get_logger, setup_logging
from clipforge.hardware import detect_profile, get_profile_description

console = Console()


def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="clipforge",
        description="ClipForge — terminal-driven video clip tool",
    )
    p.add_argument("command", nargs="?", choices=["doctor", "repair", "eval"], help="Optional subcommand")
    p.add_argument("--profile", metavar="NAME", help="Override hardware profile")
    p.add_argument("--project", metavar="NAME", help="Open this project on startup")
    p.add_argument("--no-llm", action="store_true", help="Start without LLM")
    p.add_argument("--mock-llm", action="store_true", help="Use mock LLM server")
    p.add_argument("--mock-port", type=int, default=18080, help="Mock LLM server port")
    p.add_argument("--doctor", action="store_true", help="Run full doctor then exit")
    p.add_argument("--quick", action="store_true", help="With doctor: run quick self-test")
    p.add_argument("--full", action="store_true", help="With doctor: run full hash + smoke test")
    p.add_argument("--setup", action="store_true", help="Run setup/bootstrap provisioner then exit")
    return p.parse_args(argv)


def _start_mock_llm(port: int) -> "MockLLMServer":
    from clipforge.llm.mock_server import MockLLMServer, set_default_response, _make_text_response
    srv = MockLLMServer(host="127.0.0.1", port=port)
    srv.start()
    set_default_response(_make_text_response(
        "Mock LLM: I'm ready. This is ClipForge's mock server."
    ))
    return srv


def run(argv: List[str]) -> int:
    import os
    args = _parse_args(argv)

    # --- 1. Load config + profile ---
    with Status("[cyan]Loading config...[/cyan]", console=console):
        try:
            cfg, profile_name = load_config(profile_name=args.profile)
        except Exception as e:
            console.print(f"[red]Config error:[/red] {e}")
            return 1

    # Isolate HF cache inside repo root
    os.environ.setdefault("HF_HOME", str(resolve(cfg.paths.cache) / "hf"))

    # --- Setup logging ---
    setup_logging(
        app_log=cfg.logging.app_log,
        llm_log=cfg.logging.llm_log,
        tools_log=cfg.logging.tools_log,
        log_level=cfg.app.log_level,
        rotate_mb=cfg.logging.rotate_mb,
        rotate_count=cfg.logging.rotate_count,
    )
    log = get_logger("launcher")

    console.print(
        f"[bold cyan]{cfg.app.name}[/bold cyan] v{cfg.app.version}  |  "
        f"Profile: [cyan]{profile_name}[/cyan] — {get_profile_description(profile_name)}"
    )

    # --- Subcommands: repair / setup / doctor / eval ---
    if args.command == "repair" or args.setup:
        from clipforge.bootstrap import provision_all
        try:
            provision_all(repair=(args.command == "repair"))
            return 0
        except Exception as e:
            console.print(f"[red]Repair/setup failed:[/red] {e}")
            return 1

    if args.command == "doctor" or args.doctor:
        from clipforge.doctor import print_doctor_table, run_doctor, run_quick_self_test
        if args.quick:
            results, has_fail = run_quick_self_test(cfg, profile_name=profile_name)
        else:
            results, has_fail = run_doctor(cfg, full=True, profile_name=profile_name)
        print_doctor_table(results)
        return 1 if has_fail else 0

    if args.command == "eval":
        from clipforge.evalkit.evaluator import evaluate_golden_set
        golden_dir = resolve(cfg.paths.eval) / "golden"
        golden_files = list(golden_dir.glob("*.json")) if golden_dir.exists() else []
        if not golden_files:
            console.print(f"[yellow]No golden files found in {golden_dir}.[/yellow]")
            return 0
        for gf in golden_files:
            rep = evaluate_golden_set(gf, [])
            console.print(f"[green]Evaluated {gf.name}:[/green] report -> {rep.report_path}")
        return 0

    # --- 2. Fast doctor ---
    with Status("[cyan]Running fast doctor...[/cyan]", console=console):
        from clipforge.doctor import run_doctor, print_doctor_table
        results, has_fatal = run_doctor(cfg, full=False, profile_name=profile_name)

    # Only print failures/warnings in fast mode
    bad = [r for r in results if r.status not in ("[green]PASS[/green]", "[dim]SKIP[/dim]")]
    if bad:
        print_doctor_table(bad)
    else:
        console.print("[green]✓[/green] Fast doctor: all checks passed.")

    if has_fatal:
        console.print("[red]Fatal doctor issues found. Run ClipForge.bat or `python -m clipforge repair`.[/red]")
        return 1

    # --- 3. LLM server ---
    mock_srv = None
    llm_manager = None

    if args.no_llm:
        console.print("[yellow]LLM disabled (--no-llm). Chat and judging unavailable.[/yellow]")
        from clipforge.llm.server import LlamaServerManager
        llm_manager = LlamaServerManager(cfg, profile_name)
    elif args.mock_llm:
        console.print(f"[cyan]Starting mock LLM server on port {args.mock_port}...[/cyan]")
        mock_srv = _start_mock_llm(args.mock_port)
        from clipforge.llm.server import LlamaServerManager
        llm_manager = LlamaServerManager(cfg, profile_name)
        llm_manager.set_mock(args.mock_port)
        console.print(f"[green]✓[/green] Mock LLM server ready at {llm_manager.base_url}")
    else:
        from clipforge.llm.server import LlamaServerManager
        llm_manager = LlamaServerManager(cfg, profile_name)
        binary = llm_manager._llama_binary()
        if binary:
            with Status("[cyan]Starting llama-server...[/cyan]", console=console) as s:
                ok = llm_manager.start(mode="text")
            if ok:
                console.print(f"[green]✓[/green] llama-server ready at {llm_manager.base_url}")
            else:
                console.print("[yellow]⚠ llama-server failed to start. Chat unavailable.[/yellow]")
        else:
            console.print("[yellow]llama-server binary not found. Chat unavailable. Run setup.bat.[/yellow]")

    # --- 4. Project selection ---
    project_name = args.project
    if project_name is None:
        projects_dir = resolve(cfg.paths.projects)
        projects_dir.mkdir(parents=True, exist_ok=True)
        existing = [d.name for d in projects_dir.iterdir() if d.is_dir()]
        if existing:
            console.print(
                f"[dim]Existing projects:[/dim] {', '.join(sorted(existing))}\n"
                "Use [bold]/open <name>[/bold] or [bold]/new <name>[/bold] in the REPL."
            )
        else:
            console.print("[dim]No projects yet. Use /new <name> to create one.[/dim]")

    # --- 5. REPL ---
    state = {
        "project_name": project_name,
        "llm_manager": llm_manager,
        "mock_srv": mock_srv,
    }

    from clipforge.ui.commands import CommandHandler
    from clipforge.ui.repl import REPL

    cmd_handler = CommandHandler(cfg, profile_name, state)

    def on_slash(cmd: str, cmd_args: list) -> None:
        cmd_handler.dispatch(cmd, cmd_args)
        # Update REPL state from handler state
        repl.project_name = state.get("project_name") or "(no project)"

    def on_chat(text: str) -> str:
        if args.no_llm:
            return "LLM is disabled (--no-llm). Use slash commands."
        if not llm_manager.is_running() and not getattr(llm_manager, '_mock', False):
            return "LLM is not running. Run `python -m clipforge repair` or use --mock-llm."
        from clipforge.llm.client import LLMClient
        import json as _json
        client = LLMClient(llm_manager.base_url, timeout_s=cfg.llm.request_timeout_s)
        proj = state.get("project_name")
        sys_prompt_path = ROOT / "config" / "prompts" / "chat_system_v1.md"
        sys_prompt = (
            sys_prompt_path.read_text(encoding="utf-8")
            if sys_prompt_path.exists()
            else "You are ClipForge, a video editing assistant."
        )
        tools = None
        registry = None
        if proj:
            from clipforge.tools.registry import ToolRegistry
            registry = ToolRegistry(resolve(cfg.paths.projects) / proj)
            tools = registry.get_definitions()

        messages: List[dict] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": text},
        ]
        think = getattr(repl, "_think_mode", cfg.llm.thinking_default)
        try:
            for _ in range(cfg.llm.max_tool_iterations):
                response = client.chat(
                    messages,
                    temperature=cfg.llm.chat_temperature,
                    tools=tools,
                    thinking=think,
                )
                msg = response["choices"][0]["message"]
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls or not registry:
                    return msg.get("content") or "(empty response)"
                messages.append(msg)
                for tc in tool_calls:
                    fn_name = tc["function"]["name"]
                    fn_args = _json.loads(tc["function"]["arguments"])
                    _, _, tool_msg = registry.execute(fn_name, fn_args)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_0"),
                        "content": tool_msg,
                    })
            return "Reached max tool iterations."
        except Exception as e:
            log.exception("Chat error")
            return f"Chat error: {e}"

    repl = REPL(
        cfg=cfg,
        profile_name=profile_name,
        project_name=project_name,
        llm_manager=llm_manager,
        on_chat=on_chat,
        on_slash=on_slash,
    )

    try:
        repl.run()
    finally:
        console.print("\n[dim]Shutting down...[/dim]")
        if llm_manager and not getattr(llm_manager, '_mock', False):
            llm_manager.stop()
        if mock_srv:
            mock_srv.stop()
        log.info("ClipForge exited cleanly.")
        console.print("[dim]Goodbye.[/dim]")
    return 0
