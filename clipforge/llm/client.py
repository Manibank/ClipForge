"""
LLM client: wraps llama-server's OpenAI-compatible API.
Handles structured output, repair loop, logging.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from clipforge.evalkit.logging_helpers import log_llm_call

T = TypeVar("T", bound=BaseModel)


def json_schema_response_format(schema_type: Type[T]) -> Dict[str, Any]:
    """OpenAI-style json_schema response format derived from a pydantic model."""
    try:
        schema = schema_type.model_json_schema()
    except Exception:
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": getattr(schema_type, "__name__", "clipforge_response"),
            "schema": schema,
            "strict": False,
        },
    }


class LLMError(Exception):
    pass


class LLMClient:
    def __init__(self, base_url: str, timeout_s: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout_s

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}/v1/chat/completions"
        try:
            r = httpx.post(url, json=payload, timeout=self.timeout)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as e:
            raise LLMError(f"HTTP error: {e}") from e

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        max_tokens: int = 1024,
        thinking: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": "default",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if response_format:
            payload["response_format"] = response_format
        payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        resp = self._post(payload)

        # If model spent its budget on reasoning_content and returned empty content,
        # retry once with thinking disabled and a larger max_tokens budget.
        choices = resp.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            tool_calls = msg.get("tool_calls") or []
            if not content and reasoning and not tool_calls:
                retry_payload = dict(payload)
                retry_payload["chat_template_kwargs"] = {"enable_thinking": False}
                retry_payload["max_tokens"] = max(int(max_tokens) * 2, 2048)
                resp = self._post(retry_payload)
        return resp

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        on_token: Optional[Callable[[str], None]] = None,
        temperature: float = 0.7,
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 1024,
        thinking: bool = False,
    ) -> Dict[str, Any]:
        """
        Stream chat completions via SSE when supported, falling back to non-streaming JSON
        (e.g. for mock servers). Returns an OpenAI-style response dict.
        """
        payload: Dict[str, Any] = {
            "model": "default",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        url = f"{self.base_url}/v1/chat/completions"
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls_map: Dict[int, Dict[str, Any]] = {}

        try:
            with httpx.stream("POST", url, json=payload, timeout=self.timeout) as r:
                r.raise_for_status()
                ctype = (r.headers.get("content-type") or "").lower()
                if "text/event-stream" not in ctype:
                    data = json.loads(r.read().decode("utf-8"))
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    text = msg.get("content") or ""
                    if text and on_token and not msg.get("tool_calls"):
                        on_token(text)
                    return data

                for raw_line in r.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content")
                    if tok:
                        content_parts.append(tok)
                        if on_token:
                            on_token(tok)
                    rtok = delta.get("reasoning_content")
                    if rtok:
                        reasoning_parts.append(rtok)
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_map.setdefault(
                            idx,
                            {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
        except httpx.HTTPError as e:
            raise LLMError(f"HTTP error: {e}") from e

        full_content = "".join(content_parts)
        full_reasoning = "".join(reasoning_parts)
        tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map.keys())]

        if not full_content.strip() and full_reasoning.strip() and not tool_calls:
            resp = self.chat(
                messages,
                temperature=temperature,
                tools=tools,
                max_tokens=max(int(max_tokens) * 2, 2048),
                thinking=False,
            )
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            if msg.get("content") and on_token and not msg.get("tool_calls"):
                on_token(msg["content"])
            return resp

        msg_out: Dict[str, Any] = {"role": "assistant", "content": full_content}
        if tool_calls:
            msg_out["tool_calls"] = tool_calls
        return {"choices": [{"message": msg_out}]}

    def chat_structured(
        self,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        temperature: float = 0.2,
        max_retries: int = 2,
        prompt_version: str = "unknown",
        mode: str = "text",
        response_format: Optional[Dict[str, Any]] = None,
        max_tokens: int = 512,
    ) -> tuple[Optional[T], int]:
        """
        Chat with structured JSON output + repair loop.
        Returns (parsed_model_or_None, retry_count).
        On permanent failure returns (None, retries).
        """
        if response_format is None:
            response_format = {"type": "json_object"}
        retries = 0
        last_error: Optional[str] = None
        cur_messages = list(messages)

        t0 = time.monotonic()
        for attempt in range(max_retries + 1):
            try:
                raw = self.chat(
                    cur_messages,
                    temperature=temperature,
                    response_format=response_format,
                    thinking=False,
                    max_tokens=max_tokens,
                )
                content = raw["choices"][0]["message"].get("content", "")
                tokens_in = raw.get("usage", {}).get("prompt_tokens", 0)
                tokens_out = raw.get("usage", {}).get("completion_tokens", 0)
                latency = (time.monotonic() - t0) * 1000

                try:
                    data = json.loads(content)
                    parsed = schema.model_validate(data)
                    log_llm_call(prompt_version, mode, tokens_in, tokens_out,
                                 latency, valid=True, retries=retries)
                    return parsed, retries
                except (json.JSONDecodeError, ValidationError) as e:
                    last_error = str(e)
                    retries += 1
                    if attempt < max_retries:
                        # Feed error back for repair
                        cur_messages = cur_messages + [
                            {"role": "assistant", "content": content},
                            {"role": "user", "content": (
                                f"Your response was invalid. Error: {last_error}\n"
                                "Please respond with valid JSON only."
                            )},
                        ]
            except LLMError as e:
                last_error = str(e)
                retries += 1

        latency = (time.monotonic() - t0) * 1000
        log_llm_call(prompt_version, mode, 0, 0, latency,
                     valid=False, retries=retries, error=last_error)
        return None, retries

    def wait_for_health(self, timeout_s: int = 60) -> bool:
        """Poll /health until the server responds or timeout."""
        url = f"{self.base_url}/health"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                r = httpx.get(url, timeout=2)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(0.5)
        return False
