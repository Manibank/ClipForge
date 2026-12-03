"""
LLM client: wraps llama-server's OpenAI-compatible API.
Handles structured output, repair loop, logging.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from clipforge.evalkit.logging_helpers import log_llm_call

T = TypeVar("T", bound=BaseModel)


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

    def chat_structured(
        self,
        messages: List[Dict[str, Any]],
        schema: Type[T],
        temperature: float = 0.2,
        max_retries: int = 2,
        prompt_version: str = "unknown",
        mode: str = "text",
    ) -> tuple[Optional[T], int]:
        """
        Chat with structured JSON output + repair loop.
        Returns (parsed_model_or_None, retry_count).
        On permanent failure returns (None, retries).
        """
        response_format = {
            "type": "json_object",
        }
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
