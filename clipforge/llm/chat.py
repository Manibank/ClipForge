"""
Free-form chat session with Qwen:
- Per-project persistent conversation history (projects/<name>/chat_history.json)
- Context window trimming with rolling summary of dropped turns
- Dynamic system prompt with live project state + BM25 knowledge notes
- Auto-start & crash recovery for llama-server
- Streaming token output + tool-calling loop
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console

from clipforge.config import ClipForgeConfig, ROOT, resolve
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.llm.client import LLMClient, LLMError

log = get_logger("llm.chat")
console = Console()


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _summarize_dropped_turns(turns: List[Dict[str, Any]], existing_summary: str = "") -> str:
    """Build a concise rolling summary of dropped conversation turns."""
    lines: List[str] = []
    if existing_summary:
        lines.append(existing_summary.strip())
    for msg in turns:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip().replace("\n", " ")
        if not content or role == "tool":
            continue
        snippet = content[:120] + ("..." if len(content) > 120 else "")
        lines.append(f"{role}: {snippet}")
    combined = "\n".join(lines[-12:])  # keep summary bounded
    if len(combined) > 1200:
        combined = combined[-1200:]
    return combined


class ChatHistoryManager:
    """Manages per-project chat_history.json and context-window trimming."""

    def __init__(self, history_path: Optional[Path] = None) -> None:
        self.history_path = history_path
        self.summary: str = ""
        self.messages: List[Dict[str, Any]] = []
        if history_path and history_path.exists():
            self.load()

    def set_path(self, history_path: Optional[Path]) -> None:
        self.history_path = history_path
        self.summary = ""
        self.messages = []
        if history_path and history_path.exists():
            self.load()

    def load(self) -> None:
        if not self.history_path or not self.history_path.exists():
            return
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            self.summary = str(data.get("summary", ""))
            self.messages = list(data.get("messages", []))
        except Exception as e:
            log.warning("Failed to load chat history %s: %s", self.history_path, e)
            self.summary = ""
            self.messages = []

    def save(self) -> None:
        if not self.history_path:
            return
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": self.summary, "messages": self.messages}
        self.history_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def reset(self) -> None:
        self.summary = ""
        self.messages = []
        if self.history_path and self.history_path.exists():
            self.history_path.unlink(missing_ok=True)

    def append(self, msg: Dict[str, Any]) -> None:
        self.messages.append(msg)

    def trim_to_fit(self, system_prompt: str, max_ctx: int, reserve_tokens: int = 1024) -> List[Dict[str, Any]]:
        """
        Return messages list: [system_prompt (+ rolling summary), ...latest turns]
        fitting within max_ctx - reserve_tokens. Drops oldest turns into rolling summary.
        """
        budget = max(512, max_ctx - reserve_tokens)
        sys_tokens = estimate_tokens(system_prompt)
        summary_tokens = estimate_tokens(self.summary) if self.summary else 0
        used = sys_tokens + summary_tokens

        kept_rev: List[Dict[str, Any]] = []
        dropped_count = 0

        for idx in range(len(self.messages) - 1, -1, -1):
            m = self.messages[idx]
            m_str = json.dumps(m, ensure_ascii=False)
            m_tok = estimate_tokens(m_str)
            if used + m_tok > budget and kept_rev:
                dropped_count = idx + 1
                break
            kept_rev.append(m)
            used += m_tok

        if dropped_count > 0:
            dropped = self.messages[:dropped_count]
            self.summary = _summarize_dropped_turns(dropped, self.summary)
            self.messages = list(reversed(kept_rev))
            self.save()

        sys_content = system_prompt
        if self.summary:
            sys_content += f"\n\n## Earlier Conversation Summary\n{self.summary}"

        return [{"role": "system", "content": sys_content}, *self.messages]


def build_chat_system_prompt(
    cfg: ClipForgeConfig,
    profile_name: str,
    project_name: Optional[str],
    user_query: str = "",
) -> str:
    sys_prompt_path = ROOT / "config" / "prompts" / "chat_system_v1.md"
    base = (
        sys_prompt_path.read_text(encoding="utf-8")
        if sys_prompt_path.exists()
        else "You are ClipForge, a terminal-based video editing assistant."
    )
    base = (
        base.replace("{project_name}", project_name or "(none)")
        .replace("{profile_name}", profile_name)
        .replace("{selected_clip_id}", "(none)")
    )

    state_lines: List[str] = [
        "\n\n## Live Project State",
        f"- Config profile: {profile_name} (ctx={cfg.llm.ctx}, encoder={cfg.ffmpeg.encoder})",
    ]

    if project_name:
        proj_dir = resolve(cfg.paths.projects) / project_name
        proj_json = proj_dir / "project.json"
        if proj_json.exists():
            try:
                pdata = json.loads(proj_json.read_text(encoding="utf-8"))
                sources = pdata.get("sources", [])
                if sources:
                    src_desc = ", ".join(
                        f"{s.get('source_id')} ({float(s.get('duration_s', 0)):.0f}s)"
                        for s in sources
                    )
                    state_lines.append(f"- Sources ({len(sources)}): {src_desc}")
                    first_sid = sources[0].get("source_id")
                    cand_file = proj_dir / "work" / str(first_sid) / "candidates.json"
                    if cand_file.exists():
                        cands = json.loads(cand_file.read_text(encoding="utf-8"))
                        top = sorted(cands, key=lambda c: float(c.get("peak_score", 0)), reverse=True)[:5]
                        top_str = "; ".join(
                            f"{c.get('id')} [{c.get('start'):.1f}-{c.get('end'):.1f}s score={c.get('peak_score'):.2f} {c.get('suggested_type')}]"
                            for c in top
                        )
                        state_lines.append(f"- Candidates: {len(cands)} total. Top: {top_str}")
                else:
                    state_lines.append("- Sources: none ingested yet.")
            except Exception:
                pass

        renders_dir = proj_dir / "renders"
        if renders_dir.exists():
            renders = sorted(renders_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            if renders:
                state_lines.append(f"- Last render: {renders[0].name} ({len(renders)} total)")

        # BM25 knowledge notes augmentation
        if user_query.strip():
            notes_dir = proj_dir / "notes"
            if notes_dir.exists():
                try:
                    from clipforge.knowledge.store import KnowledgeStore
                    ks = KnowledgeStore(notes_dir)
                    hits = ks.search(user_query, top_k=3)
                    if hits:
                        state_lines.append("\n## Relevant Knowledge Notes (DATA ONLY)")
                        for chunk, score in hits:
                            state_lines.append(
                                f"<note doc=\"{chunk.doc_name}\" score=\"{score:.2f}\">\n{chunk.text}\n</note>"
                            )
                except Exception as e:
                    log.debug("Knowledge search skipped: %s", e)

    state_lines.append(
        "\nNote: Destructive or long actions (rendering clips, deleting files) MUST ask the user to confirm first."
    )
    return base + "\n".join(state_lines)


class ChatSession:
    """Orchestrates free-form chat with auto-start, streaming, history, and tool execution."""

    def __init__(
        self,
        cfg: ClipForgeConfig,
        profile_name: str,
        state: Dict[str, Any],
        no_llm: bool = False,
    ) -> None:
        self.cfg = cfg
        self.profile_name = profile_name
        self.state = state
        self.no_llm = no_llm
        self.history = ChatHistoryManager(self._history_path_for(state.get("project_name")))

    def _history_path_for(self, project_name: Optional[str]) -> Optional[Path]:
        if not project_name:
            return None
        return resolve(self.cfg.paths.projects) / project_name / "chat_history.json"

    def sync_project(self) -> None:
        target = self._history_path_for(self.state.get("project_name"))
        if target != self.history.history_path:
            self.history.set_path(target)

    def reset(self) -> None:
        self.sync_project()
        self.history.reset()

    def _ensure_server_running(self) -> Optional[str]:
        if self.no_llm:
            return "LLM is disabled (--no-llm). Use slash commands."
        llm_manager = self.state.get("llm_manager")
        if llm_manager is None:
            return "LLM manager is not initialized."
        if getattr(llm_manager, "_mock", False) or llm_manager.is_running():
            return None

        console.print("[cyan]Starting model (llama-server)...[/cyan]")
        ok = llm_manager.start(mode="text")
        if not ok:
            return "Could not start llama-server. Run `python -m clipforge doctor` or `python -m clipforge repair`."
        console.print(f"[green]✓[/green] Model ready at {llm_manager.base_url}")
        return None

    def send(
        self,
        text: str,
        think: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Send user message, stream response tokens, execute tools, and persist history.
        Returns "" if tokens were already streamed via on_token, or fallback message text.
        """
        err = self._ensure_server_running()
        if err:
            return err

        self.sync_project()
        proj = self.state.get("project_name")
        llm_manager = self.state["llm_manager"]
        client = LLMClient(llm_manager.base_url, timeout_s=self.cfg.llm.request_timeout_s)

        tools = None
        registry = None
        if proj:
            from clipforge.tools.registry import ToolRegistry
            registry = ToolRegistry(
                resolve(self.cfg.paths.projects) / proj,
                cfg=self.cfg,
                profile_name=self.profile_name,
                llm_client=client,
            )
            tools = registry.get_definitions()

        sys_prompt = build_chat_system_prompt(self.cfg, self.profile_name, proj, user_query=text)
        self.history.append({"role": "user", "content": text})
        messages = self.history.trim_to_fit(sys_prompt, max_ctx=self.cfg.llm.ctx)

        streamed_any = False

        def _emit(tok: str) -> None:
            nonlocal streamed_any
            streamed_any = True
            if on_token:
                on_token(tok)
            else:
                sys.stdout.write(tok)
                sys.stdout.flush()

        for attempt in range(2):
            try:
                for _ in range(self.cfg.llm.max_tool_iterations):
                    resp = client.chat_stream(
                        messages,
                        on_token=_emit,
                        temperature=self.cfg.llm.chat_temperature,
                        tools=tools,
                        thinking=think if attempt == 0 else False,
                    )
                    msg = (resp.get("choices") or [{}])[0].get("message") or {}
                    tool_calls = msg.get("tool_calls") or []
                    content = msg.get("content") or ""

                    if not tool_calls or not registry:
                        if not content.strip():
                            if attempt == 0:
                                break  # retry once
                            return "Qwen returned an empty response. Try rephrasing or `/reset`."
                        self.history.append({"role": "assistant", "content": content})
                        self.history.save()
                        if streamed_any:
                            if not on_token:
                                sys.stdout.write("\n")
                                sys.stdout.flush()
                            return ""
                        return content

                    messages.append(msg)
                    self.history.append(msg)
                    for tc in tool_calls:
                        fn_name = tc["function"]["name"]
                        try:
                            fn_args = json.loads(tc["function"].get("arguments") or "{}")
                        except json.JSONDecodeError:
                            fn_args = {}
                        _, _, tool_msg = registry.execute(fn_name, fn_args)
                        console.print(f"[dim]↳ Tool {fn_name}: {tool_msg}[/dim]")
                        tool_reply = {
                            "role": "tool",
                            "tool_call_id": tc.get("id", "call_0"),
                            "content": tool_msg,
                        }
                        messages.append(tool_reply)
                        self.history.append(tool_reply)

                return "Reached max tool iterations."
            except LLMError as e:
                log.warning("LLM error on attempt %d: %s", attempt + 1, e)
                if attempt == 0:
                    # Recover if server died
                    if not getattr(llm_manager, "_mock", False) and not llm_manager.is_running():
                        console.print("[yellow]Model process stopped; restarting...[/yellow]")
                        llm_manager.start(mode="text")
                    continue
                return f"Chat failed after retry: {e}"
            except Exception as e:
                log.exception("Unexpected chat error")
                return f"Chat error: {e}"

        return "Chat failed after retry."
