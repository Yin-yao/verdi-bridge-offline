import ast
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from verdi_bridge.server import create_server  # noqa: E402
from verdi_bridge.stdio_mcp import DEFAULT_PROTOCOL_VERSION, PARSE_ERROR, METHOD_NOT_FOUND  # noqa: E402


class FakeClient:
    def __init__(self) -> None:
        self.closed = False
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def close(self) -> None:
        self.closed = True

    def status(self):
        self.calls.append(("status", ()))
        return {"cursor": ["ns", "100"], "signals_total": 0}

    def browse(self, scope: str = "/", offset: int = 0, limit: int = 500):
        self.calls.append(("browse", (scope, offset, limit)))
        return {"scope": scope, "scopes": [], "signals": [], "next_offset": None}

    def add_signals(self, signals: list[str]):
        self.calls.append(("add_signals", (signals,)))
        return {"added": signals}

    def set_cursor(self, time_val: str, unit: str = "ns"):
        if time_val == "NaN":
            raise ValueError("time must be numeric")
        self.calls.append(("set_cursor", (time_val, unit)))
        return {"cursor": [unit, time_val]}

    def set_window(self, start: str, end: str, unit: str = "ns"):
        self.calls.append(("set_window", (start, end, unit)))
        return {"window": [start, end, unit]}

    def before_error(self, error_time: str, period: str | None = None, cycles: int = 20,
                     unit: str = "ns", clock_signal: str | None = None,
                     window: str | None = None):
        self.calls.append(("before_error", (error_time, period, cycles, unit, clock_signal, window)))
        return {"cursor": [unit, "156000"], "cycles": cycles}

    def sample(self, signals: list[str], times: list[str], unit: str = "ns",
               radix: str = "Bin", budget_ms: int = 2000):
        if "/tb/sleepy" in signals:
            time.sleep(0.4)
        self.calls.append(("sample", (signals, times, unit, radix, budget_ms)))
        return {"samples": {s: ["0" for _ in times] for s in signals}}

    def count_changes(self, signals: list[str], start: str, end: str, unit: str = "ns",
                      budget_ms: int = 2000):
        return {"signals": []}

    def sample_on_clock(self, clock: str, signals: list[str], start: str, end: str,
                        unit: str = "ns", radix: str = "Hex", edge: str = "rising",
                        sample: str = "pre", max_cycles: int = 64, budget_ms: int = 2000):
        return {"rows": []}

    def trace_driver(self, signal: str):
        return {"signal": signal, "drivers": []}

    def source(self, signal: str, start: int = 1, count: int = 80):
        return {"lines": []}

    def goto_source(self, scope: str, line: int):
        return {"scope": scope, "line": line}

    def find_transitions(self, signal: str, start: str, end: str, max: int = 64,
                         unit: str = "ns", radix: str = "Bin", budget_ms: int = 200):
        return {"signals": []}

    def get_value_changes(self, signals: list[str], start: str, end: str, max: int = 64,
                          unit: str = "ns", radix: str = "Bin", budget_ms: int = 200):
        return {"signals": []}

    def find_signals(self, pattern: str, scope: str = "/", max: int = 100,
                     depth: int = 16, glob: bool = False, budget_ms: int = 1000):
        return {"matches": []}

    def measure_clock(self, signal: str, around_time: str, unit: str = "ns",
                      window: str | None = None, max: int = 256):
        return {"period": "10"}

    def read_log(self, path: str, pattern: str = "ERROR", max_lines: int = 40):
        return {"lines": []}

    def source_file(self, file: str, start: int = 1, count: int = 80):
        return {"lines": []}


class StdioMcpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FakeClient()
        self.server = create_server(self.client)  # type: ignore[arg-type]

    def _handle(self, msg):
        return asyncio.run(self.server.handle_message(msg))

    def test_initialize_negotiation_and_notification(self) -> None:
        resp = self._handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            }
        )
        self.assertIsNotNone(resp)
        assert resp is not None
        self.assertEqual(resp["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(resp["result"]["serverInfo"]["name"], "verdi-bridge")
        self.assertIn("tools", resp["result"]["capabilities"])
        self.assertIn("prompts", resp["result"]["capabilities"])

        fallback = self._handle(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {"protocolVersion": "1999-01-01"},
            }
        )
        assert fallback is not None
        self.assertEqual(fallback["result"]["protocolVersion"], DEFAULT_PROTOCOL_VERSION)

        notif = self._handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertIsNone(notif)

    def test_ping_and_unknown_method(self) -> None:
        ping = self._handle({"jsonrpc": "2.0", "id": 10, "method": "ping"})
        assert ping is not None
        self.assertEqual(ping["result"], {})

        unknown = self._handle({"jsonrpc": "2.0", "id": 11, "method": "does/not/exist"})
        assert unknown is not None
        self.assertEqual(unknown["error"]["code"], METHOD_NOT_FOUND)

    def test_tools_list_schemas(self) -> None:
        resp = self._handle({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        assert resp is not None
        tools = {t["name"]: t for t in resp["result"]["tools"]}
        self.assertEqual(len(tools), 18)

        sample_schema = tools["sample_signals"]["inputSchema"]
        self.assertEqual(sample_schema["required"], ["signals", "times"])
        self.assertEqual(
            sample_schema["properties"]["signals"],
            {"type": "array", "items": {"type": "string"}},
        )
        self.assertEqual(sample_schema["properties"]["unit"]["default"], "ns")

        jump_schema = tools["jump_before_error"]["inputSchema"]
        self.assertEqual(jump_schema["required"], ["error_time"])
        self.assertIn("anyOf", jump_schema["properties"]["period"])
        self.assertIsNone(jump_schema["properties"]["period"]["default"])

        find_schema = tools["find_signals"]["inputSchema"]
        self.assertEqual(find_schema["required"], ["pattern"])
        self.assertEqual(find_schema["properties"]["glob"], {"type": "boolean", "default": False})

    def test_tools_call_success_and_errors(self) -> None:
        ok = self._handle(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "jump_before_error",
                    "arguments": {"error_time": "356", "period": "10"},
                },
            }
        )
        assert ok is not None
        self.assertFalse(ok["result"]["isError"])
        self.assertEqual(ok["result"]["structuredContent"]["cursor"], ["ns", "156000"])

        # Missing required argument
        missing = self._handle(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "set_cursor", "arguments": {}},
            }
        )
        assert missing is not None
        self.assertTrue(missing["result"]["isError"])

        # Unknown argument
        extra = self._handle(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "session_status", "arguments": {"bogus": 1}},
            }
        )
        assert extra is not None
        self.assertTrue(extra["result"]["isError"])

        # bool passed to int parameter must fail validation
        bool_as_int = self._handle(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "browse_scope",
                    "arguments": {"offset": True},
                },
            }
        )
        assert bool_as_int is not None
        self.assertTrue(bool_as_int["result"]["isError"])

        # Runtime exception from tool implementation
        runtime_err = self._handle(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "set_cursor", "arguments": {"time": "NaN"}},
            }
        )
        assert runtime_err is not None
        self.assertTrue(runtime_err["result"]["isError"])
        self.assertIn("numeric", runtime_err["result"]["content"][0]["text"])

    def test_prompts_list_and_get(self) -> None:
        listed = self._handle({"jsonrpc": "2.0", "id": 9, "method": "prompts/list"})
        assert listed is not None
        prompts = listed["result"]["prompts"]
        self.assertEqual([p["name"] for p in prompts], ["debug_failure"])

        got = self._handle(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "prompts/get",
                "params": {
                    "name": "debug_failure",
                    "arguments": {"error_time": "100ns", "clock_period": "10ns"},
                },
            }
        )
        assert got is not None
        text = got["result"]["messages"][0]["content"]["text"]
        self.assertIn("100ns", text)
        self.assertIn("10ns", text)

    def test_stdio_subprocess_concurrency_and_lifecycle(self) -> None:
        runner = (
            "import sys; "
            f"sys.path.insert(0, {str(SRC_DIR)!r}); "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
            "from test_stdio_mcp import FakeClient; "
            "from verdi_bridge.server import create_server; "
            "c = FakeClient(); "
            "create_server(c).run(transport='stdio'); "
            "assert c.closed, 'bridge.close() was not called'"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", runner],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None

        def send(obj) -> None:
            proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
            proc.stdin.flush()

        def recv() -> dict:
            line = proc.stdout.readline()
            self.assertTrue(line, "unexpected EOF from stdio server")
            return json.loads(line.decode("utf-8"))

        # Invalid JSON parse error check
        proc.stdin.write(b"{not valid json\n")
        proc.stdin.flush()
        parse_err = recv()
        self.assertEqual(parse_err["error"]["code"], PARSE_ERROR)

        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
        init_resp = recv()
        self.assertEqual(init_resp["id"], 1)

        send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools_resp = recv()
        self.assertEqual(len(tools_resp["result"]["tools"]), 18)

        # Concurrency check: slow tool takes ~0.4s; ping sent right after must return first (<0.3s)
        send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "sample_signals",
                    "arguments": {"signals": ["/tb/sleepy"], "times": ["0"]},
                },
            }
        )
        time.sleep(0.05)
        t0 = time.monotonic()
        send({"jsonrpc": "2.0", "id": 4, "method": "ping"})
        first = recv()
        elapsed = time.monotonic() - t0
        self.assertEqual(first["id"], 4)
        self.assertLess(elapsed, 0.3)

        second = recv()
        self.assertEqual(second["id"], 3)
        self.assertFalse(second["result"]["isError"])

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait(timeout=5)
        self.assertEqual(rc, 0, f"server exited with {rc}, stderr={stderr_out}")

    def test_zero_third_party_dependencies(self) -> None:
        stdlib_names = getattr(sys, "stdlib_module_names", None)
        self.assertIsNotNone(stdlib_names, "Python 3.10+ stdlib_module_names required")
        assert stdlib_names is not None

        pkg_dir = SRC_DIR / "verdi_bridge"
        for py_file in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, stdlib_names, f"Non-stdlib import {top} in {py_file.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        self.assertIn(top, stdlib_names, f"Non-stdlib import {top} in {py_file.name}")


if __name__ == "__main__":
    unittest.main()
