"""
Slash command dispatcher for Phase 0.
Handles: /new, /open, /projects, /status, /doctor, /config, /queue, /cleanup.
Phase 1+ will add: /ingest, /scan, /candidates, /preview, /clip, /render, etc.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.table import Table

from clipforge.config import ClipForgeConfig, resolve
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("ui.commands")
console = Console()


class CommandHandler:
    def __init__(self, cfg: ClipForgeConfig, profile_name: str, state: dict) -> None:
        self.cfg = cfg
        self.profile_name = profile_name
        self.state = state  # Shared mutable state: project_name, llm_manager, etc.

    def dispatch(self, cmd: str, args: List[str]) -> None:
        handlers = {
            "/new": self._cmd_new,
            "/open": self._cmd_open,
            "/projects": self._cmd_projects,
            "/doctor": self._cmd_doctor,
            "/config": self._cmd_config,
            "/queue": self._cmd_queue,
            "/cleanup": self._cmd_cleanup,
            "/ingest": self._cmd_not_ready,
            "/scan": self._cmd_not_ready,
            "/candidates": self._cmd_not_ready,
            "/preview": self._cmd_not_ready,
            "/clip": self._cmd_not_ready,
            "/render": self._cmd_not_ready,
            "/attach": self._cmd_not_ready,
            "/assets": self._cmd_not_ready,
            "/notes": self._cmd_not_ready,
            "/undo": self._cmd_not_ready,
            "/redo": self._cmd_not_ready,
            "/rate": self._cmd_not_ready,
            "/cancel": self._cmd_not_ready,
        }
        handler = handlers.get(cmd)
        if handler:
            handler(args)
        else:
            console.print(f"[red]Unknown command:[/red] {cmd}. Type /help.")

    def _cmd_not_ready(self, args: List[str]) -> None:
        console.print("[yellow]This command is available from Phase 1 onwards.[/yellow]")

    def _cmd_new(self, args: List[str]) -> None:
        if not args:
            console.print("[red]Usage:[/red] /new <project_name>")
            return
        name = args[0]
        proj_dir = resolve(self.cfg.paths.projects) / name
        if proj_dir.exists():
            console.print(f"[yellow]Project '{name}' already exists. Use /open {name}[/yellow]")
            return
        self._create_project(name)
        self.state["project_name"] = name
        console.print(f"[green]Created project:[/green] {name}")

    def _create_project(self, name: str) -> None:
        import json
        proj_dir = resolve(self.cfg.paths.projects) / name
        for sub in ["sources", "work", "assets", "notes", "clips", "renders", "chat"]:
            (proj_dir / sub).mkdir(parents=True, exist_ok=True)
        meta = {
            "name": name,
            "version": 1,
            "sources": [],
            "config_overrides": {},
        }
        with open(proj_dir / "project.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def _cmd_open(self, args: List[str]) -> None:
        if not args:
            console.print("[red]Usage:[/red] /open <project_name>")
            return
        name = args[0]
        proj_dir = resolve(self.cfg.paths.projects) / name
        if not proj_dir.exists():
            console.print(f"[red]Project '{name}' not found. Use /new {name} to create it.[/red]")
            return
        self.state["project_name"] = name
        console.print(f"[green]Opened project:[/green] {name}")

    def _cmd_projects(self, args: List[str]) -> None:
        projects_dir = resolve(self.cfg.paths.projects)
        projects = [d.name for d in projects_dir.iterdir() if d.is_dir()]
        if not projects:
            console.print("[dim]No projects yet. Use /new <name> to create one.[/dim]")
            return
        t = Table(title="Projects", show_header=True, header_style="bold cyan")
        t.add_column("Name")
        t.add_column("Path")
        for p in sorted(projects):
            t.add_row(p, str(projects_dir / p))
        console.print(t)

    def _cmd_doctor(self, args: List[str]) -> None:
        from clipforge.doctor import run_doctor, print_doctor_table
        full = "--full" in args
        console.print(f"[cyan]Running {'full' if full else 'fast'} doctor...[/cyan]")
        results, has_fatal = run_doctor(self.cfg, full=full)
        print_doctor_table(results)
        if has_fatal:
            console.print("[red]Fatal issues found. Fix them before proceeding.[/red]")
        else:
            console.print("[green]Doctor complete — no fatal issues.[/green]")

    def _cmd_config(self, args: List[str]) -> None:
        import yaml
        from rich.syntax import Syntax
        # Print effective config as YAML
        cfg_dict = self.cfg.model_dump()
        cfg_yaml = yaml.dump(cfg_dict, default_flow_style=False, sort_keys=True)
        syntax = Syntax(cfg_yaml, "yaml", theme="monokai", line_numbers=False)
        console.print(syntax)
        console.print(f"[dim]Profile:[/dim] [cyan]{self.profile_name}[/cyan]")

    def _cmd_queue(self, args: List[str]) -> None:
        # Phase 1 will wire up the real queue; for now show placeholder
        console.print("[dim]Job queue: (empty — scheduler available from Phase 1)[/dim]")

    def _cmd_cleanup(self, args: List[str]) -> None:
        import shutil
        tmp = resolve(self.cfg.disk.temp_dir)
        if not tmp.exists():
            console.print("[dim]Temp directory is empty.[/dim]")
            return
        total = sum(f.stat().st_size for f in tmp.rglob("*") if f.is_file())
        total_mb = total / 1e6
        console.print(f"[yellow]Temp directory:[/yellow] {tmp}")
        console.print(f"[yellow]Reclaimable:[/yellow] {total_mb:.1f} MB")
        if args and args[0] == "--confirm":
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True, exist_ok=True)
            console.print("[green]Cleaned.[/green]")
        else:
            console.print("[dim]Run /cleanup --confirm to delete.[/dim]")
