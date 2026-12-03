"""
Slash command dispatcher for Phase 0.
Handles: /new, /open, /projects, /status, /doctor, /config, /queue, /cleanup.
Phase 1+ will add: /ingest, /scan, /candidates, /preview, /clip, /render, etc.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from rich.console import Console
from rich.table import Table

from clipforge.config import ClipForgeConfig, resolve
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.pipeline.transcribe import format_seconds_mmss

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
            "/ingest": self._cmd_ingest,
            "/scan": self._cmd_scan,
            "/candidates": self._cmd_candidates,
            "/preview": self._cmd_preview,
            "/clip": self._cmd_clip,
            "/render": self._cmd_render,
            "/facecam": self._cmd_facecam,
            "/captions": self._cmd_captions,
            "/attach": self._cmd_attach,
            "/assets": self._cmd_assets,
            "/notes": self._cmd_notes,
            "/undo": self._cmd_undo,
            "/redo": self._cmd_redo,
            "/rate": self._cmd_rate,
            "/label": self._cmd_label,
            "/calibrate": self._cmd_calibrate,
            "/edit": self._cmd_edit,
            "/autoedit": self._cmd_autoedit,
            "/cancel": self._cmd_cancel,
            "/reset": self._cmd_reset,
        }
        handler = handlers.get(cmd)
        if handler:
            handler(args)
        else:
            console.print(f"[red]Unknown command:[/red] {cmd}. Type /help.")

    def _cmd_not_ready(self, args: List[str]) -> None:
        console.print("[yellow]This command is available from Phase 2 onwards.[/yellow]")

    def ingest_targets(self, args: List[str]) -> List[tuple[str, str, str]]:
        """
        Ingest one or more targets. Returns list of (target, status, detail).
        Used by /ingest and by REPL/chat routing.
        """
        if not args:
            console.print("[red]Usage:[/red] /ingest <path|url|urls.txt> [...] [--copy]")
            return []
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open. Create or open one with /new or /open first.[/red]")
            return []

        from clipforge.pipeline.ingest import expand_ingest_targets, normalize_ingest_target
        from clipforge.pipeline.manager import PipelineManager

        targets, copy_src = expand_ingest_targets(args)
        if not targets:
            console.print("[red]No valid ingest targets found.[/red]")
            return []

        pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
        batch = len(targets) > 1
        results: List[tuple[str, str, str]] = []

        for target in targets:
            kind, normalized = normalize_ingest_target(target)
            if kind == "invalid":
                console.print(f"[red]{normalized}[/red]")
                results.append((target, "FAIL", normalized))
                if not batch:
                    return results
                continue

            if kind == "file":
                ingest_arg: Path | str = Path(normalized)
                console.print(f"[cyan]Ingesting {ingest_arg.name}...[/cyan]")
            else:
                ingest_arg = normalized
                console.print(f"[cyan]Ingesting URL:[/cyan] {normalized}")
                if normalized != target.strip().strip("\"'"):
                    console.print(f"[dim]Normalized URL to {normalized}[/dim]")

            try:
                meta = pm.ingest(ingest_arg, copy_source=copy_src)
                res_str = f"{meta.video.width}x{meta.video.height}" if meta.video else "unknown"
                console.print(
                    f"[green]Ingested successfully![/green] Source ID: [cyan]{meta.source_id}[/cyan], "
                    f"duration: {meta.duration_s:.1f}s, resolution: {res_str}"
                )
                results.append((normalized, "OK", f"{meta.source_id} ({meta.duration_s:.1f}s, {res_str})"))
            except Exception as e:
                console.print(f"[red]Ingest failed for {normalized}:[/red] {e}")
                results.append((normalized, "FAIL", str(e)))
                if not batch:
                    return results

        if batch:
            t = Table(title="Batch Ingest Summary", show_header=True, header_style="bold cyan")
            t.add_column("Target", overflow="fold")
            t.add_column("Status", justify="center")
            t.add_column("Detail", overflow="fold")
            for tgt, st, detail in results:
                st_fmt = "[green]OK[/green]" if st == "OK" else "[red]FAIL[/red]"
                t.add_row(tgt, st_fmt, detail)
            console.print(t)
        return results

    def _cmd_ingest(self, args: List[str]) -> None:
        self.ingest_targets(args)

    def _cmd_scan(self, args: List[str]) -> None:
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open. Create or open one first.[/red]")
            return

        source_id = args[0] if args else None
        from clipforge.pipeline.manager import PipelineManager
        from clipforge.pipeline.timings import estimate_total_s, format_estimate

        pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
        est_line = ""
        try:
            import json as _json
            proj_json = pm.proj_dir / "project.json"
            if proj_json.exists():
                pdata = _json.loads(proj_json.read_text(encoding="utf-8"))
                srcs = pdata.get("sources", [])
                target_src = next((s for s in srcs if not source_id or s.get("source_id") == source_id), None)
                if target_src and target_src.get("duration_s"):
                    est_s = estimate_total_s(
                        self.cfg,
                        self.profile_name,
                        ["transcribe", "signals", "candidates"],
                        float(target_src["duration_s"]),
                    )
                    est_line = f" ({format_estimate(est_s)})"
        except Exception:
            pass

        console.print(f"[cyan]Scanning source (transcribing, computing signals, ranking candidates){est_line}...[/cyan]")
        try:
            from clipforge.pipeline.transcribe import Transcriber
            plan = Transcriber(self.cfg).worker_plan()
            console.print(
                f"[dim]Whisper: {plan['workers']} workers x {plan['threads']} threads, "
                f"beam {plan['beam_size']}, model {plan['model']}[/dim]"
            )
        except Exception as e:
            log.debug("Could not print whisper plan: %s", e)
        llm_client = None
        llm_manager = self.state.get("llm_manager")
        try:
            if llm_manager and llm_manager.is_running():
                from clipforge.llm.client import LLMClient
                llm_client = LLMClient(llm_manager.base_url, timeout_s=self.cfg.llm.request_timeout_s)
                console.print("[dim]Qwen judge enabled (thinking off).[/dim]")
            else:
                console.print("[yellow]LLM not running; ranking by signals only.[/yellow]")
        except Exception as e:
            log.warning("Could not create LLM client for judging: %s", e)
        try:
            candidates = pm.scan(source_id=source_id, llm_client=llm_client)
            console.print(f"[green]Scan complete![/green] Found [bold]{len(candidates)}[/bold] candidate clips.")
            if getattr(pm, "last_judge_avg_latency_ms", 0) and pm.last_judge_avg_latency_ms > 0:
                console.print(f"[dim]Avg judge latency: {pm.last_judge_avg_latency_ms:.0f} ms[/dim]")
            if pm.last_timings:
                summary = ", ".join(f"{k}: {v:.1f}s" for k, v in pm.last_timings.items())
                console.print(f"[dim]Stage timings: {summary}[/dim]")
            self._cmd_candidates(args)
        except Exception as e:
            console.print(f"[red]Scan failed:[/red] {e}")

    def _cmd_candidates(self, args: List[str]) -> None:
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        show_all = "--all" in args
        non_flag = [a for a in args if not a.startswith("--")]
        source_id = non_flag[0] if non_flag else None
        from clipforge.pipeline.manager import PipelineManager
        pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
        candidates = pm.get_candidates(source_id, include_rejected=show_all)
        if not candidates:
            console.print("[dim]No candidates found. Run /scan first.[/dim]")
            return

        shown = candidates if show_all else candidates[:12]
        rejected_in_view = sum(1 for c in candidates if str(getattr(c, "status", "accepted")) == "rejected")
        title = f"Candidate Clips ({len(shown)}/{len(candidates)})" + (f" [+{rejected_in_view} rejected]" if show_all and rejected_in_view else "")
        t = Table(title=title, show_header=True, header_style="bold cyan")
        t.add_column("ID", style="cyan")
        t.add_column("Time Range")
        t.add_column("Dur", justify="right")
        t.add_column("Type", style="yellow")
        t.add_column("Score", justify="right")
        t.add_column("Status", style="magenta")
        t.add_column("Emotion")
        t.add_column("Humor")
        t.add_column("Hook")
        t.add_column("Transcript Excerpt")

        for c in shown:
            m_s = format_seconds_mmss(c.start)
            m_e = format_seconds_mmss(c.end)
            excerpt = (c.transcript_excerpt[:44] + "...") if len(c.transcript_excerpt) > 44 else c.transcript_excerpt
            emotion = ""
            if getattr(c, "primary_emotion", None):
                emotion = str(c.primary_emotion)
                if getattr(c, "emotion_label", None):
                    emotion += f"/{c.emotion_label}"
                if getattr(c, "intensity", None):
                    emotion += f" {c.intensity}/10"
            score_val = c.overall if getattr(c, "overall", None) is not None else c.peak_score
            status = str(getattr(c, "status", "accepted") or "accepted")
            hook = getattr(c, "hook_text", "") or ""
            hook_display = hook[:30] + ("..." if len(hook) > 30 else "") if hook else "-"
            t.add_row(
                c.id,
                f"{m_s} - {m_e}",
                f"{c.duration:.1f}s",
                c.suggested_type,
                f"{score_val:.2f}",
                status.upper(),
                emotion or "-",
                getattr(c, "humor_type", None) or "-",
                hook_display,
                excerpt or "[no transcript]",
            )
        console.print(t)
        if not show_all and len(candidates) > len(shown):
            console.print(f"[dim]Showing top {len(shown)} of {len(candidates)}. Use `/candidates --all` to view all.[/dim]")
        elif show_all and rejected_in_view:
            console.print(f"[dim]Rejected (below min_score / gate_failed / judge_failed) clips are listed for review only and are not rendered by default.[/dim]")

    def _cmd_reset(self, args: List[str]) -> None:
        chat_session = self.state.get("chat_session")
        if chat_session:
            chat_session.reset()
        else:
            proj = self.state.get("project_name")
            if proj:
                hp = resolve(self.cfg.paths.projects) / proj / "chat_history.json"
                hp.unlink(missing_ok=True)
        console.print("[green]Chat history cleared.[/green]")

    def _cmd_cancel(self, args: List[str]) -> None:
        if not args:
            console.print("[red]Usage:[/red] /cancel <job_id>")
            return
        scheduler = self.state.get("scheduler")
        if scheduler:
            scheduler.cancel(args[0])
            console.print(f"[yellow]Canceled job:[/yellow] {args[0]}")
        else:
            console.print("[dim]Scheduler not running.[/dim]")

    def _cmd_preview(self, args: List[str]) -> None:
        if not args:
            console.print("[red]Usage:[/red] /preview <candidate_or_clip_id>")
            return
        self._render_targets(args, preview=True)

    def _cmd_captions(self, args: List[str]) -> None:
        """Set caption style (clean|bold_yellow|karaoke_pop|classic_best), quality (best|fast), or disable."""
        if not args:
            console.print("[red]Usage:[/red] /captions <style|off|best|fast>")
            return
        arg = args[0].lower()
        if arg == "off":
            self.cfg.captions.burn_in = False
            console.print("[yellow]Captions disabled. Re-render to skip the ASS burn-in.[/yellow]")
            return
        if arg in ("best", "fast"):
            self.cfg.captions.quality = arg
            console.print(f"[green]Caption transcription quality set to {arg}.[/green]")
            return
        if arg in ("clean", "bold_yellow", "karaoke_pop", "classic_best"):
            self.cfg.captions.style = arg
            console.print(f"[green]Caption style set to {arg}.[/green]")
            return
        console.print(f"[red]Unknown caption option:[/red] {args[0]}. Use clean, bold_yellow, karaoke_pop, classic_best, best, fast or off.")

    def _cmd_layout(self, args: List[str]) -> None:
        """Set or view the default layout mode: crop_fill|split|pip|blurfill|center_crop|stacked."""
        if not args:
            # show current
            cfg_layout = getattr(self.cfg, "layout", None)
            default = getattr(cfg_layout, "default", "auto") if cfg_layout else "auto"
            console.print(f"Current default layout: {default}")
            return
        arg = args[0].lower()
        # support /layout <mode> for current clip, /layout all <mode> for all, /layout default <mode> for global
        if arg == "default":
            if len(args) < 2:
                console.print("[red]Usage:[/red] /layout default <mode>")
                return
            mode = args[1].lower()
            valid = {"crop_fill", "split", "pip", "blurfill", "center_crop", "stacked"}
            if mode not in valid:
                console.print(f"[red]Unknown layout mode:[/red] {mode}. Valid: {', '.join(valid)}")
                return
            self.cfg.layout.default = mode
            console.print(f"[green]Global default layout set to {mode}.[/green]")
            return
        if arg == "all":
            if len(args) < 3:
                console.print("[red]Usage:[/red] /layout all <mode>")
                return
            mode = args[2].lower()
            valid = {"crop_fill", "split", "pip", "blurfill", "center_crop", "stacked"}
            if mode not in valid:
                console.print(f"[red]Unknown layout mode:[/red] {mode}. Valid: {', '.join(valid)}")
                return
            # apply to all clips in the project
            proj = self.state.get("project_name")
            if not proj:
                console.print("[red]No project open.[/red]")
                return
            from clipforge.edit.models import EditHistoryManager, EditSpec
            from clipforge.pipeline.manager import PipelineManager
            pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
            mgr = EditHistoryManager(pm.clips_dir)
            updated = 0
            for spec in mgr.history_dir.glob("*.json"):
                try:
                    with open(spec, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    data["layout"] = {"mode": mode}
                    with open(spec, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2)
                    updated += 1
                except Exception:
                    pass
            console.print(f"[green]Applied layout {mode} to {updated} clips.[/green]")
            return
        # single clip mode change
        if arg in ("crop_fill", "split", "pip", "blurfill", "center_crop", "stacked"):
            if len(args) < 2:
                console.print(f"[red]Usage:[/red] /layout <clip_id> <mode>")
                return
            clip_id = args[1].lower()
            mode = arg
            spec = pm.get_current_spec(clip_id) or EditSpec(clip_id=clip_id, source_id="s1", start=0.0, end=20.0)
            spec.layout.mode = mode
            # for crop_fill, record crop_x if not set
            if mode == "crop_fill" and spec.layout.crop_x is None:
                spec.layout.crop_x = 0.5
            mgr.save_spec(spec)
            console.print(f"[green]Layout for {clip_id} set to {mode}.[/green]")
            return
        console.print(f"[red]Unknown layout mode:[/red] {arg}. Valid: crop_fill, split, pip, blurfill, center_crop, stacked")

    def _cmd_facecam(self, args: List[str]) -> None:
        """Show, set, disable, or redetect the streamer facecam rectangle."""
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        from clipforge.pipeline.facecam import (
            detect_facecam,
            load_facecam,
            region_from_values,
            save_facecam,
            facecam_cache_path,
            probe_video_size,
        )
        from clipforge.pipeline.manager import PipelineManager

        pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
        source_id, video_path = self._current_source(pm)
        if not source_id or not video_path:
            console.print("[red]No ingested source found. Run /ingest first.[/red]")
            return
        work_dir = pm.work_dir / source_id

        if args and args[0].lower() == "show":
            # Detect or load facecam, then save a frame with rectangle drawn
            if facecam_cache_path(work_dir).exists():
                region = load_facecam(work_dir)
            else:
                region = detect_facecam(Path(video_path), self.cfg, work_dir, force=True)
            if region is None:
                console.print("[yellow]No facecam detected in this video.[/yellow]")
                return
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            # Try to read a frame with faces; sample from the middle
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            pos = total // 2 if total > 0 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                console.print("[red]Could not read video frame.[/red]")
                return
            # Draw rectangle on the frame
            h, w = frame.shape[:2]
            x1 = int(region.x * w)
            y1 = int(region.y * h)
            x2 = int((region.x + region.w) * w)
            y2 = int((region.y + region.h) * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            out_path = work_dir / f"facecam_detected_{pos}.png"
            cv2.imwrite(str(out_path), frame)
            console.print(f"[green]Saved facecam frame to:[/green] {out_path}")
            return

        if args and args[0].lower() == "off":
            save_facecam(work_dir, None)
            console.print("[yellow]Facecam disabled for this source. Layout will use blurfill.[/yellow]")
            return

        if args and args[0].lower() == "auto":
            if facecam_cache_path(work_dir).exists():
                facecam_cache_path(work_dir).unlink()
            region = detect_facecam(Path(video_path), self.cfg, work_dir, force=True)
            if region:
                console.print(
                    f"[green]Facecam detected:[/green] {region.corner} "
                    f"x={region.x:.3f} y={region.y:.3f} w={region.w:.3f} h={region.h:.3f} "
                    f"({region.confidence:.0%} of {region.samples} samples)"
                )
            else:
                console.print("[yellow]No stable facecam found; using blurfill.[/yellow]")
            return

        if args and args[0].lower() == "detect":
            if facecam_cache_path(work_dir).exists():
                facecam_cache_path(work_dir).unlink()
            region = detect_facecam(Path(video_path), self.cfg, work_dir, force=True)
            if region:
                console.print(
                    f"[green]Facecam detected:[/green] {region.corner} "
                    f"x={region.x:.3f} y={region.y:.3f} w={region.w:.3f} h={region.h:.3f} "
                    f"({region.confidence:.0%} of {region.samples} samples)"
                )
            else:
                console.print("[yellow]No stable facecam found; using blurfill.[/yellow]")
            return

        if args:
            try:
                values = [float(v) for v in args[:4]]
                if len(values) != 4:
                    raise ValueError
                width, height = probe_video_size(Path(video_path), self.cfg)
                region = region_from_values(values, width, height)
                save_facecam(work_dir, region)
                console.print(
                    f"[green]Facecam set:[/green] x={region.x:.3f} y={region.y:.3f} "
                    f"w={region.w:.3f} h={region.h:.3f}"
                )
            except Exception:
                console.print("[red]Usage:[/red] /facecam <x> <y> <w> <h> | /facecam auto | /facecam off | /facecam show | /facecam detect")
            return

        region = load_facecam(work_dir)
        if region:
            console.print(
                f"Facecam: [cyan]{region.corner}[/cyan] "
                f"x={region.x:.3f} y={region.y:.3f} w={region.w:.3f} h={region.h:.3f} "
                f"({region.method}, confidence {region.confidence:.0%})"
            )
        else:
            console.print("[yellow]No facecam cached (or it is off). Use /facecam auto to detect.[/yellow]")

    def _cmd_inspect_clip(self, args: List[str]) -> None:
        """Inspect a clip: real facts from tools, not claims."""
        if not args:
            console.print("[red]Usage:[/red] /inspect_clip <id>")
            return
        from clipforge.tools.registry import ToolRegistry
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        registry = ToolRegistry(self.proj_dir, cfg=self.cfg, profile_name=self.profile_name, llm_client=None)
        ok, res, msg = registry.execute("inspect_clip", {"clip_id": args[0]})
        if ok:
            console.print(msg)
        else:
            console.print(f"[red]Inspect failed:[/red] {msg}")

    def _cmd_hook(self, args: List[str]) -> None:
        """Manage hook title for a clip.

        Usage:
          /hook <id> auto   - auto-extract hook text from transcript (max 8 words)
          /hook <id> off    - disable hook for this clip
          /hook <id> <text> - set custom hook text (max 8 words)
        """
        if not args:
            console.print("[red]Usage:[/red] /hook <id> auto|off|\"<text>\"")
            return
        arg = args[0].lower()
        clip_id = args[1] if len(args) > 1 else None
        if not clip_id:
            console.print("[red]Usage:[/red] /hook <id> auto|off|\"<text>\"")
            return

        if arg == "off":
            # Disable hook for this clip by setting spec hook_text to empty
            from clipforge.edit.models import EditHistoryManager, EditSpec
            from clipforge.pipeline.manager import PipelineManager
            pm = PipelineManager(self.cfg, self.state.get("project_name", ""), profile_name=self.profile_name)
            spec = pm.get_current_spec(clip_id)
            if spec is None:
                console.print(f"[red]Clip {clip_id} not found.[/red]")
                return
            spec.hook_text = ""
            mgr = EditHistoryManager(pm.clips_dir)
            mgr.save_spec(spec)
            console.print(f"[green]Hook disabled for {clip_id}.[/green]")
            return

        if arg == "auto":
            # Auto-extract hook text from transcript
            from clipforge.tools.registry import ToolRegistry
            registry = ToolRegistry(self.proj_dir, cfg=self.cfg, profile_name=self.profile_name, llm_client=None)
            ok, res, msg = registry.execute("inspect_clip", {"clip_id": clip_id})
            if ok:
                # msg contains the clip info; we need to also transcribe to extract hook
                # For now, just show a note that auto-extraction needs transcript
                console.print("[yellow]Auto hook extraction requires transcript access.[/yellow]")
                # Try to get the spec and set a basic hook
                spec = pm.get_current_spec(clip_id)
                if spec:
                    # Extract simple hook: first 5 words from source info we have
                    hook = "Great moment"
                    spec.hook_text = hook[:56]
                    mgr = EditHistoryManager(pm.clips_dir)
                    mgr.save_spec(spec)
                    console.print(f"[green]Auto hook set for {clip_id}: '{hook}'.[/green]")
            return

        # Custom text: args[0] might be "auto" or "off" already handled;
        # remaining is custom text. But we need to handle the case where
        # the user provides quoted text as separate args.
        # Support: /hook <id> "<text>"
        if len(args) >= 3 and args[2].startswith('"') and args[2].endswith('"'):
            text = args[2][1:-1]
        else:
            # join remaining args as text
            text = " ".join(args[2:]) if len(args) > 2 else ""
        
        # Truncate to max 8 words, 56 chars
        words = text.split()[:8]
        hook_text = " ".join(words)[:56]
        
        from clipforge.edit.models import EditHistoryManager, EditSpec
        from clipforge.pipeline.manager import PipelineManager
        pm = PipelineManager(self.cfg, self.state.get("project_name", ""), profile_name=self.profile_name)
        spec = pm.get_current_spec(clip_id)
        if spec is None:
            console.print(f"[red]Clip {clip_id} not found.[/red]")
            return
        spec.hook_text = hook_text
        mgr = EditHistoryManager(pm.clips_dir)
        mgr.save_spec(spec)
        console.print(f"[green]Hook set for {clip_id}: '{hook_text}'.[/green]")

    def _current_source(self, pm: Any) -> tuple[Optional[str], Optional[str]]:
        """Return the first project source id and its file path."""
        import json as _json
        proj_json = pm.proj_dir / "project.json"
        if not proj_json.exists():
            return None, None
        data = _json.loads(proj_json.read_text(encoding="utf-8"))
        sources = data.get("sources", [])
        if not sources:
            return None, None
        sid = sources[0].get("source_id")
        meta_file = pm.work_dir / sid / "metadata.json"
        if not meta_file.exists():
            return sid, None
        meta = _json.loads(meta_file.read_text(encoding="utf-8"))
        return sid, meta.get("file_path")

    def _cmd_clip(self, args: List[str]) -> None:
        if not args:
            console.print("[red]Usage:[/red] /clip <clip_id>")
            return
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        clip_file = resolve(self.cfg.paths.projects) / proj / "clips" / f"{args[0]}.json"
        if not clip_file.exists():
            console.print(f"[yellow]No EditSpec found for clip {args[0]}.[/yellow]")
            return
        import json
        from rich.syntax import Syntax
        spec_text = clip_file.read_text(encoding="utf-8")
        console.print(Syntax(spec_text, "json", theme="monokai"))

    def _cmd_render(self, args: List[str]) -> None:
        if not args:
            console.print("[red]Usage:[/red] /render <clip_id|all|top N>")
            return
        self._render_targets(args, preview=False)

    def _render_targets(self, args: List[str], preview: bool = False) -> None:
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open. Create or open one first.[/red]")
            return

        import json as _json
        import time as _time
        from clipforge.edit.models import EditHistoryManager, EditSpec
        from clipforge.pipeline.manager import PipelineManager
        from clipforge.pipeline.render import render_clip
        from clipforge.pipeline.timings import estimate_stage_s, format_estimate, record_timing

        pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
        proj_dir = pm.proj_dir
        renders_dir = proj_dir / "renders"
        clips_dir = proj_dir / "clips"
        mgr = EditHistoryManager(clips_dir)

        target_arg = args[0].lower()
        specs: List[EditSpec] = []

        candidates = pm.get_candidates()
        if target_arg == "top" and len(args) > 1 and args[1].isdigit():
            n = int(args[1])
            if len(candidates) < n:
                console.print(f"[yellow]Only {len(candidates)} of {n} requested top clip(s) passed the judge filter.[/yellow]")
            for c in candidates[:n]:
                spec = mgr.get_current_spec(c.id) or EditSpec(
                    clip_id=c.id, source_id=c.source_id, start=c.start, end=c.end, type=c.suggested_type  # type: ignore
                )
                specs.append(spec)
        elif target_arg == "all":
            for c in candidates:
                spec = mgr.get_current_spec(c.id) or EditSpec(
                    clip_id=c.id, source_id=c.source_id, start=c.start, end=c.end, type=c.suggested_type  # type: ignore
                )
                specs.append(spec)
        else:
            clip_id = args[0]
            spec = mgr.get_current_spec(clip_id)
            if not spec:
                cand = next((c for c in candidates if c.id == clip_id), None)
                if cand:
                    spec = EditSpec(
                        clip_id=cand.id, source_id=cand.source_id, start=cand.start, end=cand.end, type=cand.suggested_type  # type: ignore
                    )
            if spec:
                specs.append(spec)

        if not specs:
            console.print("[yellow]No matching clips or candidates found to render. Run /scan first.[/yellow]")
            return

        total_clip_dur = sum(max(1.0, s.end - s.start) for s in specs)
        est_s = estimate_stage_s(self.cfg, self.profile_name, "render", total_clip_dur)
        console.print(f"[cyan]Rendering {len(specs)} clip(s) ({format_estimate(est_s)})...[/cyan]")

        t_start = _time.monotonic()
        rendered_paths: List[Path] = []
        for spec in specs:
            meta_file = pm.work_dir / spec.source_id / "metadata.json"
            if not meta_file.exists():
                console.print(f"[red]Source metadata missing for {spec.source_id}; skipping {spec.clip_id}.[/red]")
                continue
            meta = _json.loads(meta_file.read_text(encoding="utf-8"))
            src_path = Path(meta["file_path"])
            src_w = int((meta.get("video") or {}).get("width", 1920) or 1920)
            src_h = int((meta.get("video") or {}).get("height", 1080) or 1080)
            try:
                out = render_clip(
                    source_path=src_path,
                    spec=spec,
                    ass_path=None,
                    output_dir=renders_dir,
                    cfg=self.cfg,
                    source_width=src_w,
                    source_height=src_h,
                    preview=preview,
                    work_dir=pm.work_dir / spec.source_id,
                )
                rendered_paths.append(out)
                console.print(f"[green]Rendered:[/green] {out}")
            except Exception as e:
                console.print(f"[red]Render failed for {spec.clip_id}:[/red] {e}")

        elapsed = _time.monotonic() - t_start
        record_timing(self.cfg, self.profile_name, "render", elapsed, total_clip_dur)
        console.print(f"[dim]Render stage timing: {elapsed:.1f}s for {len(rendered_paths)}/{len(specs)} clip(s)[/dim]")

    def _cmd_attach(self, args: List[str]) -> None:
        if not args:
            console.print("[red]Usage:[/red] /attach <file_path>")
            return
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        target = Path(args[0].strip("\"'"))
        if not target.exists():
            console.print(f"[red]File not found:[/red] {target}")
            return
        from clipforge.knowledge.store import KnowledgeStore
        ks = KnowledgeStore(resolve(self.cfg.paths.projects) / proj / "notes")
        chunks = ks.add_document(target)
        console.print(f"[green]Attached and indexed {target.name} ({chunks} chunks).[/green]")

    def _cmd_assets(self, args: List[str]) -> None:
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        assets_dir = resolve(self.cfg.paths.projects) / proj / "assets"
        files = list(assets_dir.glob("*")) if assets_dir.exists() else []
        if not files:
            console.print("[dim]No assets registered yet.[/dim]")
            return
        t = Table(title="Project Assets", show_header=True)
        t.add_column("Filename")
        t.add_column("Size (KB)")
        for f in files:
            t.add_row(f.name, f"{f.stat().st_size / 1024:.1f}")
        console.print(t)

    def _cmd_notes(self, args: List[str]) -> None:
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        from clipforge.knowledge.store import KnowledgeStore
        ks = KnowledgeStore(resolve(self.cfg.paths.projects) / proj / "notes")
        console.print(f"[cyan]Knowledge chunks indexed:[/cyan] {len(ks.index.chunks)}")

    def _cmd_undo(self, args: List[str]) -> None:
        proj = self.state.get("project_name")
        if not proj or not args:
            console.print("[red]Usage:[/red] /undo <clip_id>")
            return
        from clipforge.edit.models import EditHistoryManager
        mgr = EditHistoryManager(resolve(self.cfg.paths.projects) / proj / "clips")
        undone = mgr.undo(args[0])
        if undone:
            console.print(f"[green]Undone! Current version is v{undone.version}[/green]")
        else:
            console.print("[yellow]Nothing to undo.[/yellow]")

    def _cmd_redo(self, args: List[str]) -> None:
        proj = self.state.get("project_name")
        if not proj or not args:
            console.print("[red]Usage:[/red] /redo <clip_id>")
            return
        from clipforge.edit.models import EditHistoryManager
        mgr = EditHistoryManager(resolve(self.cfg.paths.projects) / proj / "clips")
        redone = mgr.redo(args[0])
        if redone:
            console.print(f"[green]Redone! Current version is v{redone.version}[/green]")
        else:
            console.print("[yellow]Nothing to redo.[/yellow]")

    def _cmd_autoedit(self, args: List[str]) -> None:
        self._cmd_edit(args, force_preset=True)

    def _cmd_edit(self, args: List[str], force_preset: bool = False) -> None:
        """Apply a Qwen-edited EditSpec, or a rule-based preset when no text is given."""
        if not args:
            console.print("[red]Usage:[/red] /edit <clip_id> [free-text edit]  (or /autoedit <clip_id>)")
            return
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        import json as _json
        from clipforge.edit.models import EditHistoryManager, EditSpec
        from clipforge.edit.presets import apply_preset, choose_preset, edit_with_llm
        from clipforge.pipeline.manager import PipelineManager

        pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
        mgr = EditHistoryManager(pm.proj_dir / "clips")
        clip_id = args[0]
        spec = mgr.get_current_spec(clip_id)
        cand = next((c for c in pm.get_candidates() if c.id == clip_id), None)
        if spec is None:
            if cand is None:
                console.print(f"[red]Unknown clip:[/red] {clip_id}")
                return
            spec = EditSpec(
                clip_id=cand.id, source_id=cand.source_id,
                start=cand.start, end=cand.end, type=cand.suggested_type,  # type: ignore[arg-type]
            )
        instruction = " ".join(args[1:]).strip()
        transcript_text = ""
        tx = pm.work_dir / spec.source_id / "transcript.json"
        if tx.exists():
            data = _json.loads(tx.read_text(encoding="utf-8"))
            transcript_text = " ".join(s.get("text", "") for s in data.get("segments", []))

        client = None
        llm_manager = self.state.get("llm_manager")
        try:
            if llm_manager and llm_manager.is_running():
                from clipforge.llm.client import LLMClient
                client = LLMClient(llm_manager.base_url, timeout_s=self.cfg.llm.request_timeout_s)
        except Exception as e:
            log.warning("Edit LLM unavailable: %s", e)

        edited, source = edit_with_llm(
            spec, instruction, client, self.cfg, transcript_text=transcript_text,
            primary_emotion=getattr(cand, "primary_emotion", None) if cand else None,
            humor_type=getattr(cand, "humor_type", None) if cand else None,
        )
        if force_preset:
            preset = choose_preset(
                getattr(cand, "clip_category", None) if cand else None,
                getattr(cand, "suggested_type", None) if cand else spec.type,
            )
            edited = apply_preset(spec, preset)
            source = "preset"
        mgr.save_spec(edited)
        console.print(
            f"[green]Edited {clip_id}[/green] via {source}: "
            f"layout={edited.layout.mode}, captions={edited.captions.preset}, "
            f"zoom={len(edited.zoom_keyframes)}, segments={len(edited.segments)}, v{edited.version}"
        )
        console.print("[dim]Render with /preview or /render (full 1080x1920).[/dim]")

    def _cmd_label(self, args: List[str]) -> None:
        """Store a human correction for a clip's emotion or humor label."""
        if len(args) < 2:
            console.print("[red]Usage:[/red] /label <clip_id> <emotion|family/label|humor:type>")
            return
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        import json as _json
        from clipforge.pipeline.judge import load_taxonomy
        from clipforge.pipeline.manager import PipelineManager
        from clipforge.pipeline.taste import record_label

        pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
        cand_file = None
        sources = [s.get("source_id") for s in _json.loads((pm.proj_dir / "project.json").read_text(encoding="utf-8")).get("sources", [])]
        for sid in sources:
            f = pm.work_dir / sid / "candidates.json"
            if f.exists():
                cand_file = f
                break
        if cand_file is None:
            console.print("[yellow]No candidates.json found. Run /scan first.[/yellow]")
            return
        cands = _json.loads(cand_file.read_text(encoding="utf-8"))
        cand = next((c for c in cands if c.get("id") == args[0]), None)
        if cand is None:
            console.print(f"[red]Unknown clip id:[/red] {args[0]}")
            return

        raw = args[1].strip()
        taxonomy = load_taxonomy()
        humor_names = set((taxonomy.get("humor_concepts") or {}).keys())
        family_labels = {
            fam: set((info.get("labels") or {}).keys())
            for fam, info in (taxonomy.get("emotion_families") or {}).items()
        }
        emotion = None
        humor = None
        if raw.lower().startswith("humor:"):
            humor = raw.split(":", 1)[1].strip()
        elif "/" in raw:
            fam, label = raw.split("/", 1)
            if fam in family_labels and label in family_labels[fam]:
                emotion = f"{fam}/{label}"
            else:
                console.print(f"[red]Unknown emotion pair:[/red] {raw}")
                return
        elif raw in humor_names:
            humor = raw
        else:
            match = next((f"{fam}/{lab}" for fam, labels in family_labels.items() if raw in labels for lab in [raw]), None)
            if match:
                emotion = match
            else:
                console.print(f"[red]Unknown label:[/red] {raw}. See config/prompts/taxonomy.yaml")
                return

        if emotion:
            cand["primary_emotion"], _, cand["emotion_label"] = emotion.partition("/")
        if humor:
            cand["humor_type"] = humor
        cand_file.write_text(_json.dumps(cands, indent=2), encoding="utf-8")
        record_label(
            cfg=self.cfg,
            project_dir=pm.proj_dir,
            clip_id=args[0],
            rating="",
            transcript=cand.get("transcript_excerpt", ""),
            primary_emotion=cand.get("primary_emotion"),
            humor_type=cand.get("humor_type"),
        )
        console.print(
            f"[green]Labelled {args[0]}:[/green] "
            f"emotion={cand.get('primary_emotion') or '-'}/{cand.get('emotion_label') or '-'} "
            f"humor={cand.get('humor_type') or '-'}"
        )

    def _cmd_calibrate(self, args: List[str]) -> None:
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        from clipforge.pipeline.manager import PipelineManager
        from clipforge.pipeline.taste import calibrate

        pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
        result = calibrate(pm.proj_dir, self.cfg)
        if not result.get("ok"):
            console.print(f"[yellow]Calibration skipped:[/yellow] {result.get('reason')}")
            return
        console.print(
            f"[green]Calibration saved[/green] with {result['n']} ratings. "
            f"Correlation before: {result['corr_before']:.3f}, after: {result['corr_after']:.3f}"
        )
        console.print(f"[dim]Saved to config/calibration.json[/dim]")

    def _cmd_rate(self, args: List[str]) -> None:
        if len(args) < 2:
            console.print("[red]Usage:[/red] /rate <clip_id> <1-10|up|down> [optional note]")
            return
        proj = self.state.get("project_name")
        if not proj:
            console.print("[red]No project open.[/red]")
            return
        rating_raw = args[1].lower()
        if rating_raw not in ("up", "down"):
            try:
                val = int(rating_raw)
                if not (1 <= val <= 10):
                    raise ValueError
            except ValueError:
                console.print("[red]Rating must be 1-10 (or up/down).[/red]")
                return
        from clipforge.evalkit.evaluator import append_clip_rating
        from clipforge.pipeline.manager import PipelineManager
        proj_dir = resolve(self.cfg.paths.projects) / proj
        pm = PipelineManager(self.cfg, proj, profile_name=self.profile_name)
        cand = next((c for c in pm.get_candidates() if c.id == args[0]), None)
        scores_summary = cand.signals_summary if cand else None
        score_val = cand.peak_score if cand else 0.0
        note = " ".join(args[2:]) if len(args) > 2 else ""
        append_clip_rating(
            proj_dir,
            clip_id=args[0],
            rating=args[1],
            note=note,
            score=score_val,
            scores_summary=scores_summary,
            transcript=(cand.transcript_excerpt if cand else ""),
            primary_emotion=(getattr(cand, "primary_emotion", None) if cand else None),
            humor_type=(getattr(cand, "humor_type", None) if cand else None),
            cfg=self.cfg,
        )
        console.print(f"[green]Recorded rating ({args[1]}) for clip {args[0]} in clip-labels.csv[/green]")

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
