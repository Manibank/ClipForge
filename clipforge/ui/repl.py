"""
Terminal REPL: prompt_toolkit input + rich output.
Slash commands are dispatched locally; free text goes to the LLM chat.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from clipforge.config import ClipForgeConfig, resolve
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("ui.repl")
console = Console()

SLASH_COMMANDS = [
    "/new", "/open", "/projects",
    "/ingest", "/scan", "/candidates", "/preview", "/clip",
    "/render", "/facecam", "/captions", "/layout", "/attach", "/assets", "/notes",
    "/undo", "/redo", "/rate", "/label", "/calibrate", "/edit", "/autoedit",
    "/think", "/reset",
    "/queue", "/cancel", "/status", "/cleanup", "/doctor",
    "/config", "/help", "/quit",
    "/hook",
]

_STYLE = Style.from_dict({
    "prompt": "ansicyan bold",
    "": "ansiwhite",
})


class REPL:
    def __init__(
        self,
        cfg: ClipForgeConfig,
        profile_name: str,
        project_name: Optional[str],
        llm_manager: Any,
        on_chat: Callable[[str], str],
        on_slash: Callable[[str, List[str]], None],
    ) -> None:
        self.cfg = cfg
        self.profile_name = profile_name
        self.project_name = project_name or "(no project)"
        self.llm_manager = llm_manager
        self.on_chat = on_chat
        self.on_slash = on_slash
        self._cmd_handler_ref = None
        self._running = False
        self._think_mode = cfg.llm.thinking_default

        history_path = resolve(cfg.paths.cache) / "repl_history"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        self._session: PromptSession = PromptSession(
            history=FileHistory(str(history_path)),
            style=_STYLE,
            completer=WordCompleter(SLASH_COMMANDS, sentence=True),
            complete_while_typing=False,
        )

    def set_command_handler(self, handler: Any) -> None:
        self._cmd_handler_ref = handler

    def _cmd_handler(self) -> Any:
        return self._cmd_handler_ref

    def _status_bar(self) -> str:
        llm_state = "mock" if getattr(self.llm_manager, '_mock', False) else (
            self.llm_manager.mode if self.llm_manager.is_running() else "off"
        )
        think = " [think]" if self._think_mode else ""
        return (
            f"[dim]profile:[/dim][cyan]{self.profile_name}[/cyan]  "
            f"[dim]project:[/dim][green]{self.project_name}[/green]  "
            f"[dim]llm:[/dim][yellow]{llm_state}[/yellow]"
            f"{think}"
        )

    def _print_status(self) -> None:
        console.print(self._status_bar())

    def print_welcome(self) -> None:
        console.print(Panel(
            f"[bold cyan]ClipForge[/bold cyan]  "
            f"[dim]v{self.cfg.app.version}[/dim]\n"
            f"Profile: [cyan]{self.profile_name}[/cyan]  "
            f"Project: [green]{self.project_name}[/green]\n"
            f"Type [bold]/help[/bold] for commands or free text to chat with the AI.",
            title="Welcome",
            border_style="cyan",
        ))

    def _handle_think_toggle(self, args: List[str]) -> None:
        if args and args[0] in ("on", "off"):
            self._think_mode = args[0] == "on"
            console.print(f"[yellow]Thinking mode:[/yellow] {'ON' if self._think_mode else 'OFF'}")
        else:
            console.print(f"[yellow]Thinking mode is:[/yellow] {'ON' if self._think_mode else 'OFF'}. Use /think on|off")

    def run(self) -> None:
        self._running = True
        self.print_welcome()
        self._print_status()

        while self._running:
            try:
                raw = self._session.prompt("cf> ")
            except KeyboardInterrupt:
                console.print("\n[dim]Press Ctrl+C again or type /quit to exit.[/dim]")
                try:
                    raw = self._session.prompt("cf> ")
                except KeyboardInterrupt:
                    self._running = False
                    break
            except EOFError:
                self._running = False
                break

            line = raw.strip()
            if not line:
                continue

            if line.startswith("/"):
                parts = line.split()
                cmd = parts[0].lower()
                args = parts[1:]

                if cmd == "/quit":
                    self._running = False
                    break
                elif cmd == "/think":
                    self._handle_think_toggle(args)
                elif cmd == "/status":
                    self._print_status()
                elif cmd == "/help":
                    self._print_help()
                else:
                    try:
                        self.on_slash(cmd, args)
                    except Exception as e:
                        console.print(f"[red]Error:[/red] {e}")
            else:
                # Route obvious ingest intents directly (URL-only or "ingest ..." / URL)
                try:
                    from clipforge.pipeline.ingest import looks_like_url, normalize_ingest_target

                    cmd_handler = self._cmd_handler()
                    route_ingest = False
                    ingest_args: List[str] = []
                    parts = line.split()
                    if len(parts) == 1 and looks_like_url(parts[0]):
                        kind, _ = normalize_ingest_target(parts[0])
                        route_ingest = kind in ("url", "file")
                        ingest_args = [parts[0]]
                    elif parts and parts[0].lower() == "ingest":
                        tail = line[len(parts[0]):].strip()
                        if tail:
                            ingest_args = tail.split()
                            kind0, _ = normalize_ingest_target(ingest_args[0])
                            route_ingest = kind0 in ("url", "file") or len(ingest_args) > 1

                    if route_ingest and cmd_handler and hasattr(cmd_handler, "ingest_targets"):
                        console.print("[dim]Routing to /ingest (slash form: /ingest <path|url>)[/dim]")
                        cmd_handler.ingest_targets(ingest_args)
                        continue
                except Exception as e:
                    log.debug("Ingest routing check failed: %s", e)

                # Free text → chat
                try:
                    reply = self.on_chat(line)
                    if reply:
                        console.print(Panel(reply, title="[cyan]ClipForge[/cyan]", border_style="dim"))
                except Exception as e:
                    console.print(f"[red]Chat error:[/red] {e}")
                    log.exception("Chat error")

    def _print_help(self) -> None:
        from rich.table import Table
        t = Table(title="ClipForge Commands", show_header=True, header_style="bold cyan")
        t.add_column("Command", style="cyan")
        t.add_column("Description")
        rows = [
            ("/new <name>", "Create a new project"),
            ("/open <name>", "Open an existing project"),
            ("/projects", "List all projects"),
            ("/ingest <path|url|txt>", "Add local video(s), URL(s), or .txt batch list"),
            ("/scan [source]", "Transcribe, compute signals, rank candidates"),
            ("/candidates [--all] [source]", "Show ranked clip candidates (--all for all)"),
            ("/preview <id>", "Fast 360x640 preview render"),
            ("/clip <id>", "Show clip EditSpec"),
            ("/render <id|all|top N>", "Render full 1080x1920 clip(s)"),
            ("/facecam [x y w h|auto|off]", "Show/set/detect/disable the streamer facecam"),
            ("/captions <style|off|best|fast>", "Caption style / quality / disable captions"),
            ("/layout <mode>", "Set default layout mode: crop_fill|split|pip|blurfill|center_crop|stacked"),
            ("/inspect_clip <id>", "Return real facts about a clip: resolution, duration, codecs, layout, captions, facecam, scores, status"),
            ("/edit <id> [text]", "Qwen-directed edit (layout, zoom, cuts, captions)"),
            ("/autoedit <id>", "Automatic preset edit for a clip"),
            ("/attach <path> [alias]", "Attach an image or document"),
            ("/assets", "List registered assets"),
            ("/notes", "List knowledge notes"),
            ("/undo", "Undo last edit"),
            ("/redo", "Redo last undone edit"),
            ("/rate <id> <1-10|up|down> [note]", "Rate a clip (saved to clip-labels.csv)"),
            ("/label <id> <emotion|humor:type>", "Correct a clip's emotion/humor label"),
            ("/calibrate", "Fit rating weights from >=20 labels"),
            ("/hook <id> auto|off|\"<text>\"", "Set auto-extracted or custom hook title (max 8 words, burned at top for 2.5s)"),
            ("/reset", "Clear per-project chat history"),
            ("/queue", "Show job queue"),
            ("/cancel <job>", "Cancel a queued job"),
            ("/status", "Show current status"),
            ("/cleanup", "Show and clean temp/cache"),
            ("/doctor", "Run environment checks"),
            ("/config", "Show effective config"),
            ("/help", "This help"),
            ("/quit", "Exit ClipForge"),
        ]
        for cmd, desc in rows:
            t.add_row(cmd, desc)
        console.print(t)

    def stop(self) -> None:
        self._running = False
