"""
Mock LLM server: minimal OpenAI-compatible HTTP API for testing.
Supports chat completions with tools and response_format.
Scripted responses can be queued; can emit invalid JSON on demand.
Run as: python -m clipforge.llm.mock_server [--port PORT]
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Scripted response queue (global, thread-safe)
# ---------------------------------------------------------------------------

_script_lock = threading.Lock()
_response_queue: List[Dict[str, Any]] = []
_default_response: Optional[Dict[str, Any]] = None


def queue_response(response: Dict[str, Any]) -> None:
    """Queue a response to be returned by the next chat completions call."""
    with _script_lock:
        _response_queue.append(response)


def set_default_response(response: Optional[Dict[str, Any]]) -> None:
    """Set a default response when the queue is empty."""
    global _default_response
    with _script_lock:
        _default_response = response


def clear_queue() -> None:
    with _script_lock:
        _response_queue.clear()


def _pop_response() -> Optional[Dict[str, Any]]:
    with _script_lock:
        if _response_queue:
            return _response_queue.pop(0)
        return _default_response


# ---------------------------------------------------------------------------
# Default scripted responses
# ---------------------------------------------------------------------------

def _make_text_response(content: str, model: str = "mock-qwen") -> Dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }


def _make_tool_call_response(
    tool_name: str, arguments: Dict[str, Any], model: str = "mock-qwen"
) -> Dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(arguments),
                    },
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 15, "completion_tokens": 25, "total_tokens": 40},
    }


def _make_invalid_json_response() -> Dict[str, Any]:
    """Return a response whose content is invalid JSON (for repair-loop testing)."""
    return _make_text_response("{ invalid json }")


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class _MockHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass  # Suppress default access log

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/health", "/v1/health"):
            self._send_json({"status": "ok"})
        elif self.path == "/v1/models":
            self._send_json({
                "object": "list",
                "data": [{"id": "mock-qwen", "object": "model"}],
            })
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            self._send_json({"error": "bad request"}, 400)
            return

        if self.path in ("/v1/chat/completions", "/chat/completions"):
            response = _pop_response()
            if response is None:
                # Default: echo a helpful status message
                response = _make_text_response(
                    "Mock LLM: I'm the mock server. The queue is empty."
                )
            self._send_json(response)
        else:
            self._send_json({"error": "not found"}, 404)


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------

class MockLLMServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8080) -> None:
        self.host = host
        self.port = port
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._server = HTTPServer((self.host, self.port), _MockHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    # Convenience helpers for scripting in tests
    def queue_text(self, content: str) -> None:
        queue_response(_make_text_response(content))

    def queue_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> None:
        queue_response(_make_tool_call_response(tool_name, arguments))

    def queue_invalid_json(self) -> None:
        queue_response(_make_invalid_json_response())

    def queue_raw(self, response: Dict[str, Any]) -> None:
        queue_response(response)

    def clear(self) -> None:
        clear_queue()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ClipForge Mock LLM Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    # Set a friendly default
    set_default_response(_make_text_response(
        "Mock LLM server running. Configure scripted responses via the Python API."
    ))

    srv = MockLLMServer(host=args.host, port=args.port)
    srv.start()
    print(f"Mock LLM server listening on {srv.base_url}")
    print("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.stop()
        print("Stopped.")
