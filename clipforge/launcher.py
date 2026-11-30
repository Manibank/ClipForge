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
    p.add_argument("--profile", metavar="NAME", help="Override hardware profile")
    p.add_argument("--project", metavar="NAME", help="Open this project on startup")
    p.add_argument("--no-llm", action="store_true", help="Start without LLM")
    p.add_argument("--mock-llm", action="store_true", help="Use mock LLM server")
    p.add_argument("--mock-port", type=int, default=18080, help="Mock LLM server port")
    p.add_argument("--doctor", action="store_true", help="Run full doctor then exit")
    p.add_argument("--setup", action="store_true", help="Run setup then exit")
    return p.parse_args(argv)


def _start_mock_llm(port: int) -> "MockLLMServer":
    from clipforge.llm.mock_server import MockLLMServer, set_default_response, _make_text_response
    srv = MockLLMServer(host="127.0.0.1", port=port)
    srv.start()
    set_default_response(_make_text_response(
        "Mock LLM: I'm ready. This is ClipForge's mock server."
    ))
    return srv


def run(argv: List[str]) -> None:
    args = _parse_args(argv)

    # --- 1. Load config + profile ---
    with Status("[cyan]Loading config...[/cyan]", console=console):
        try:
            cfg, profile_name = load_config(profile_name=args.profile)
        except Exception as e:
            console.print(f"[red]Config error:[/red] {e}")
            sys.exit(1)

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

    # --- 2. Fast doctor ---
    with Status("[cyan]Running fast doctor...[/cyan]", console=console):
        from clipforge.doctor import run_doctor, print_doctor_table, CheckResult
        results, has_fatal = run_doctor(cfg, full=False)

    # Only print failures/warnings in fast mode
    bad = [r for r in results if r.status not in ("[green]PASS[/green]", "[dim]SKIP[/dim]")]
    if bad:
        from clipforge.doctor import print_doctor_table
        print_doctor_table(bad)
    else:
        console.print("[green]✓[/green] Fast doctor: all checks passed.")

    if has_fatal:
        console.print("[red]Fatal doctor issues found. Fix them and restart.[/red]")
        sys.exit(1)

    # --- Full doctor mode ---
    if args.doctor:
        from clipforge.doctor import print_doctor_table as pdt
        results2, _ = run_doctor(cfg, full=True)
        pdt(results2)
        sys.exit(0)

    # --- Setup mode ---
    if args.setup:
        console.print("[yellow]Setup mode: not yet implemented. Run setup.bat instead.[/yellow]")
        sys.exit(0)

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
            return "LLM is not running. Use --mock-llm to test, or run setup.bat."
        from clipforge.llm.client import LLMClient
        client = LLMClient(llm_manager.base_url, timeout_s=cfg.llm.request_timeout_s)
        messages = [
            {"role": "system", "content": "You are ClipForge, a video editing assistant."},
            {"role": "user", "content": text},
        ]
        try:
            response = client.chat(messages, temperature=cfg.llm.chat_temperature)
            return response["choices"][0]["message"].get("content", "(empty response)")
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
