"""Minimal zero-dependency MCP stdio server using only Python 3.10+ stdlib."""
from __future__ import annotations

import asyncio
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
import inspect
import json
import sys
import threading
import types
from typing import Any, Callable, Union, get_args, get_origin, get_type_hints

from . import __version__

SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
DEFAULT_PROTOCOL_VERSION = "2025-06-18"
JSONRPC_VERSION = "2.0"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class _ValidationError(ValueError):
    """Internal validation error for tool/prompt arguments."""


def _is_union_origin(origin: Any) -> bool:
    return origin is Union or origin is getattr(types, "UnionType", object())


def _type_to_schema(annotation: Any) -> dict[str, Any]:
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    if annotation is type(None):
        return {"type": "null"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}
    if annotation is dict:
        return {"type": "object"}
    if annotation is list:
        return {"type": "array"}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is list:
        if args:
            return {"type": "array", "items": _type_to_schema(args[0])}
        return {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    if _is_union_origin(origin):
        return {"anyOf": [_type_to_schema(arg) for arg in args]}
    return {}


def _check_type(value: Any, annotation: Any, param_name: str) -> None:
    if annotation is inspect.Parameter.empty or annotation is Any:
        return
    if annotation is type(None):
        if value is not None:
            raise _ValidationError(f"Parameter '{param_name}' must be null")
        return
    if annotation is bool:
        if not isinstance(value, bool):
            raise _ValidationError(f"Parameter '{param_name}' must be a boolean")
        return
    if annotation is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise _ValidationError(f"Parameter '{param_name}' must be an integer")
        return
    if annotation is float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise _ValidationError(f"Parameter '{param_name}' must be a number")
        return
    if annotation is str:
        if not isinstance(value, str):
            raise _ValidationError(f"Parameter '{param_name}' must be a string")
        return
    if annotation is dict:
        if not isinstance(value, dict):
            raise _ValidationError(f"Parameter '{param_name}' must be an object")
        return
    if annotation is list:
        if not isinstance(value, list):
            raise _ValidationError(f"Parameter '{param_name}' must be an array")
        return

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is list:
        if not isinstance(value, list):
            raise _ValidationError(f"Parameter '{param_name}' must be an array")
        if args:
            elem_type = args[0]
            for idx, item in enumerate(value):
                _check_type(item, elem_type, f"{param_name}[{idx}]")
        return

    if origin is dict:
        if not isinstance(value, dict):
            raise _ValidationError(f"Parameter '{param_name}' must be an object")
        return

    if _is_union_origin(origin):
        for option in args:
            try:
                _check_type(value, option, param_name)
                return
            except _ValidationError:
                continue
        raise _ValidationError(f"Parameter '{param_name}' has invalid type")


def _safe_type_hints(func: Callable[..., Any]) -> dict[str, Any]:
    try:
        return get_type_hints(func)
    except Exception:
        return {}


def _bind_and_validate(
    kind: str,
    signature: inspect.Signature,
    annotations: dict[str, Any],
    arguments: Any,
) -> dict[str, Any]:
    if arguments is None:
        args_dict: dict[str, Any] = {}
    elif isinstance(arguments, dict):
        args_dict = arguments
    else:
        raise _ValidationError(f"{kind} arguments must be an object")

    params = signature.parameters
    unknown = [k for k in args_dict if k not in params]
    if unknown:
        raise _ValidationError(f"Unexpected argument(s): {', '.join(unknown)}")

    missing = [
        name
        for name, param in params.items()
        if param.default is inspect.Parameter.empty and name not in args_dict
    ]
    if missing:
        raise _ValidationError(f"Missing required argument(s): {', '.join(missing)}")

    for name, value in args_dict.items():
        annotation = annotations.get(name, params[name].annotation)
        _check_type(value, annotation, name)

    return args_dict


@dataclass
class _ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    signature: inspect.Signature
    annotations: dict[str, Any]
    func: Callable[..., Any]
    is_async: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }

    def bind_and_validate(self, arguments: Any) -> dict[str, Any]:
        return _bind_and_validate("Tool", self.signature, self.annotations, arguments)


@dataclass
class _PromptSpec:
    name: str
    description: str
    arguments: list[dict[str, Any]]
    signature: inspect.Signature
    annotations: dict[str, Any]
    func: Callable[..., Any]
    is_async: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "arguments": self.arguments,
        }

    def bind_and_validate(self, arguments: Any) -> dict[str, Any]:
        return _bind_and_validate("Prompt", self.signature, self.annotations, arguments)


def _make_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": err}


def _make_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result}


def _format_tool_success(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return {
            "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
            "structuredContent": result,
            "isError": False,
        }
    if isinstance(result, str):
        return {
            "content": [{"type": "text", "text": result}],
            "isError": False,
        }
    return {
        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
        "isError": False,
    }


def _format_tool_error(exc: Exception) -> dict[str, Any]:
    text = str(exc) or exc.__class__.__name__
    return {
        "content": [{"type": "text", "text": text}],
        "isError": True,
    }


class FastMCP:
    """Drop-in minimal replacement for mcp.server.fastmcp.FastMCP over stdio."""

    def __init__(
        self,
        name: str,
        lifespan: Callable[["FastMCP"], AbstractAsyncContextManager[Any]] | None = None,
        version: str = __version__,
    ) -> None:
        self.name = name
        self.version = version
        self._lifespan = lifespan
        self._tools: dict[str, _ToolSpec] = {}
        self._prompts: dict[str, _PromptSpec] = {}

    def tool(self, name: str | None = None, description: str | None = None):
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or func.__name__
            tool_desc = description if description is not None else inspect.cleandoc(func.__doc__ or "")
            sig = inspect.signature(func)
            hints = _safe_type_hints(func)

            properties: dict[str, Any] = {}
            required: list[str] = []
            annotations: dict[str, Any] = {}

            for param_name, param in sig.parameters.items():
                ann = hints.get(param_name, param.annotation)
                annotations[param_name] = ann
                prop_schema = _type_to_schema(ann)
                if param.default is inspect.Parameter.empty:
                    required.append(param_name)
                else:
                    prop_schema = {**prop_schema, "default": param.default}
                properties[param_name] = prop_schema

            input_schema: dict[str, Any] = {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            }

            self._tools[tool_name] = _ToolSpec(
                name=tool_name,
                description=tool_desc,
                input_schema=input_schema,
                signature=sig,
                annotations=annotations,
                func=func,
                is_async=inspect.iscoroutinefunction(func),
            )
            return func

        return decorator

    def prompt(self, name: str | None = None, description: str | None = None):
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            prompt_name = name or func.__name__
            prompt_desc = description if description is not None else inspect.cleandoc(func.__doc__ or "")
            sig = inspect.signature(func)
            hints = _safe_type_hints(func)

            arguments: list[dict[str, Any]] = []
            annotations: dict[str, Any] = {}
            for param_name, param in sig.parameters.items():
                annotations[param_name] = hints.get(param_name, param.annotation)
                arguments.append(
                    {
                        "name": param_name,
                        "required": param.default is inspect.Parameter.empty,
                    }
                )

            self._prompts[prompt_name] = _PromptSpec(
                name=prompt_name,
                description=prompt_desc,
                arguments=arguments,
                signature=sig,
                annotations=annotations,
                func=func,
                is_async=inspect.iscoroutinefunction(func),
            )
            return func

        return decorator

    async def _invoke_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or tool_name not in self._tools:
            return _format_tool_error(_ValidationError(f"Unknown tool: {tool_name!r}"))
        spec = self._tools[tool_name]
        try:
            kwargs = spec.bind_and_validate(params.get("arguments"))
            if spec.is_async:
                result = await spec.func(**kwargs)
            else:
                result = spec.func(**kwargs)
        except Exception as exc:
            return _format_tool_error(exc)
        return _format_tool_success(result)

    async def _invoke_prompt(self, params: dict[str, Any]) -> dict[str, Any]:
        prompt_name = params.get("name")
        if not isinstance(prompt_name, str) or prompt_name not in self._prompts:
            raise _ValidationError(f"Unknown prompt: {prompt_name!r}")
        spec = self._prompts[prompt_name]
        kwargs = spec.bind_and_validate(params.get("arguments"))
        if spec.is_async:
            text = await spec.func(**kwargs)
        else:
            text = spec.func(**kwargs)
        return {
            "description": spec.description,
            "messages": [
                {
                    "role": "user",
                    "content": {"type": "text", "text": str(text)},
                }
            ],
        }

    async def handle_message(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return _make_error(None, INVALID_REQUEST, "Invalid Request: expected JSON object")

        has_id = "id" in message
        req_id = message.get("id")
        method = message.get("method")

        if message.get("jsonrpc") != JSONRPC_VERSION or not isinstance(method, str):
            if has_id:
                return _make_error(req_id, INVALID_REQUEST, "Invalid Request")
            return None

        # Notifications do not have an id and must not receive a response.
        if not has_id:
            return None

        params = message.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            return _make_error(req_id, INVALID_PARAMS, "Params must be an object")

        if method == "initialize":
            client_version = params.get("protocolVersion")
            negotiated = (
                client_version
                if isinstance(client_version, str) and client_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return _make_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": self.name,
                        "version": self.version,
                    },
                },
            )

        if method == "ping":
            return _make_result(req_id, {})

        if method == "tools/list":
            return _make_result(
                req_id,
                {"tools": [spec.to_dict() for spec in self._tools.values()]},
            )

        if method == "tools/call":
            result = await self._invoke_tool(params)
            return _make_result(req_id, result)

        if method == "prompts/list":
            return _make_result(
                req_id,
                {"prompts": [spec.to_dict() for spec in self._prompts.values()]},
            )

        if method == "prompts/get":
            try:
                result = await self._invoke_prompt(params)
            except _ValidationError as exc:
                return _make_error(req_id, INVALID_PARAMS, str(exc))
            except Exception as exc:
                return _make_error(req_id, INTERNAL_ERROR, str(exc) or exc.__class__.__name__)
            return _make_result(req_id, result)

        if method == "resources/list":
            return _make_result(req_id, {"resources": []})

        if method == "resources/templates/list":
            return _make_result(req_id, {"resourceTemplates": []})

        return _make_error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    @asynccontextmanager
    async def _default_lifespan(self):
        yield {}

    async def _serve_stdio(self, in_stream: Any, out_stream: Any) -> None:
        loop = asyncio.get_running_loop()
        write_lock = threading.Lock()
        eof_event = asyncio.Event()
        in_flight: dict[Any, asyncio.Task[Any]] = {}

        def send_json(payload: dict[str, Any]) -> None:
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            with write_lock:
                if hasattr(out_stream, "encoding"):
                    out_stream.write(line)
                else:
                    out_stream.write(line.encode("utf-8"))
                out_stream.flush()

        def on_line(raw_text: str) -> None:
            stripped = raw_text.strip()
            if not stripped:
                return
            try:
                msg = json.loads(stripped)
            except ValueError as exc:
                send_json(_make_error(None, PARSE_ERROR, f"Parse error: {exc}"))
                return

            if isinstance(msg, dict) and msg.get("method") == "notifications/cancelled" and "id" not in msg:
                params = msg.get("params")
                if isinstance(params, dict) and "requestId" in params:
                    target = in_flight.get(params["requestId"])
                    if target is not None and not target.done():
                        target.cancel()
                return

            track_key = None
            if isinstance(msg, dict) and "id" in msg:
                candidate = msg.get("id")
                if isinstance(candidate, (str, int)) and not isinstance(candidate, bool):
                    track_key = candidate

            async def run_message(parsed: Any = msg, key: Any = track_key) -> None:
                try:
                    response = await self.handle_message(parsed)
                    if response is not None:
                        send_json(response)
                except asyncio.CancelledError:
                    raise
                finally:
                    if key is not None and in_flight.get(key) is asyncio.current_task():
                        in_flight.pop(key, None)

            task = loop.create_task(run_message())
            if track_key is not None:
                in_flight[track_key] = task

        def reader_thread() -> None:
            try:
                while True:
                    chunk = in_stream.readline()
                    if not chunk:
                        break
                    if isinstance(chunk, (bytes, bytearray)):
                        text = chunk.decode("utf-8", errors="replace")
                    else:
                        text = chunk
                    loop.call_soon_threadsafe(on_line, text)
            finally:
                loop.call_soon_threadsafe(eof_event.set)

        lifespan_ctx = self._lifespan(self) if self._lifespan is not None else self._default_lifespan()
        async with lifespan_ctx:
            thread = threading.Thread(target=reader_thread, daemon=True)
            thread.start()
            await eof_event.wait()
            if in_flight:
                await asyncio.gather(*list(in_flight.values()), return_exceptions=True)

    def run(self, transport: str = "stdio", stdin: Any = None, stdout: Any = None) -> None:
        if transport != "stdio":
            raise ValueError(f"Unsupported transport: {transport!r}")
        in_stream = stdin if stdin is not None else getattr(sys.stdin, "buffer", sys.stdin)
        out_stream = stdout if stdout is not None else getattr(sys.stdout, "buffer", sys.stdout)
        old_stdout = sys.stdout
        sys.stdout = sys.stderr
        try:
            asyncio.run(self._serve_stdio(in_stream, out_stream))
        finally:
            sys.stdout = old_stdout
