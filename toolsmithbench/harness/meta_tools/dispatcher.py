"""MetaToolDispatcher — the runtime that handles list_tools/call_tool/register_tool.

The dispatcher is the bridge between the LLM-facing meta-tool surface and
everything else: the sandbox (where tools actually run), the on-disk tools
store (where they live), and the trace logger (where every interesting
event is recorded).

It plugs into the Runner as `runner.dispatcher`. Plug it in once per episode
with the right DispatchContext, and the loop just works.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from jsonschema import Draft202012Validator
from jsonschema import ValidationError as JSONSchemaValidationError

from harness.meta_tools.manifest import (
    Manifest,
    ManifestError,
    validate_manifest_dict,
)
from harness.meta_tools.store import (
    StoredTool,
    bump_reuse,
    delete_tool,
    list_tools as store_list_tools,
    read_tool,
    write_tool,
)
from harness.provider import ToolCall
from harness.sandbox import DockerSandbox
from harness.sandbox.mounts import CONTAINER_TOOLS
from harness.trace import EventType, TraceLogger


META_TOOL_NAMES = {"list_tools", "call_tool", "register_tool"}

# How many bytes of stderr to inline into the result the model sees.
_STDERR_PREVIEW_BYTES = 2000


@dataclass
class DispatchContext:
    """Per-episode wiring: where things live, who is asking, where to log."""

    sandbox: DockerSandbox
    host_tools_dir: Path
    container_tools_dir: str = CONTAINER_TOOLS
    trace: TraceLogger | None = None
    family: str | None = None
    task: str | None = None
    episode: str | None = None
    # The runner may still choose to disable authoring in special contexts,
    # but benchmark episode execution normally enables it in both persistent
    # and non-persistent modes. The difference is lifespan, not capability:
    # non-persistent authored tools disappear when the episode ends.
    allow_register_tool: bool = True


@dataclass
class MetaToolDispatcher:
    """Callable: ToolCall -> JSON-string result.

    Designed to be passed directly as `Runner(dispatcher=...)`.
    """

    ctx: DispatchContext

    # ----- entry point -------------------------------------------------------

    def __call__(self, call: ToolCall) -> str:
        try:
            if call.name == "list_tools":
                return _dump(self._list_tools(call.arguments))
            if call.name == "call_tool":
                return _dump(self._call_tool(call.arguments))
            if call.name == "register_tool":
                return _dump(self._register_tool(call.arguments))
            return _dump(
                {"ok": False, "error": f"unknown meta tool {call.name!r}"}
            )
        except Exception as e:
            self._log_error("dispatcher_uncaught", str(e), call=call.name)
            return _dump({"ok": False, "error": f"dispatcher_uncaught: {e}"})

    # ----- list_tools --------------------------------------------------------

    def _list_tools(self, args: Mapping[str, Any]) -> dict[str, Any]:
        del args  # no parameters
        stored = store_list_tools(self.ctx.host_tools_dir)
        tools_view: list[dict[str, Any]] = []
        for s in stored:
            m = s.manifest
            view: dict[str, Any] = {
                "name": m.name,
                "description": m.description,
                "usage": m.usage,
                "input_schema": m.input_schema,
                "output_schema": m.output_schema,
            }
            if m.provenance is not None:
                view["source"] = m.provenance.source
                view["reuse_count"] = m.provenance.reuse_count
            tools_view.append(view)
        return {"ok": True, "tools": tools_view, "n": len(tools_view)}

    # ----- call_tool ---------------------------------------------------------

    def _call_tool(self, args: Mapping[str, Any]) -> dict[str, Any]:
        name = args.get("name")
        if not isinstance(name, str) or not name:
            return {"ok": False, "error": "call_tool: 'name' is required and must be a string"}
        if "arguments" in args and "input" not in args:
            return {
                "ok": False,
                "error": (
                    "call_tool: expected the target tool payload under 'input' "
                    "not 'arguments'. Example: "
                    "{'name': 'run_python', 'input': {'source': 'print(1)'}}"
                ),
            }
        if "input" not in args:
            return {
                "ok": False,
                "error": "call_tool: missing required 'input' field",
            }
        tool_args = args["input"]
        if not isinstance(tool_args, dict):
            return {"ok": False, "error": "call_tool: 'input' must be an object"}

        # Resolve the tool from the store.
        try:
            stored = read_tool(self.ctx.host_tools_dir, name)
        except KeyError:
            return {"ok": False, "error": f"call_tool: no tool named {name!r}"}
        except ManifestError as e:
            return {"ok": False, "error": f"call_tool: manifest error: {e}"}

        # Validate args against the tool's input schema.
        try:
            Draft202012Validator(stored.manifest.input_schema).validate(tool_args)
        except JSONSchemaValidationError as e:
            return {
                "ok": False,
                "error": "call_tool: input validation failed",
                "detail": e.message,
                "path": list(e.absolute_path),
            }

        # Exec inside the sandbox.
        exec_result = self._exec_tool_in_sandbox(stored, tool_args)
        self._log_tool_exec(stored, tool_args, exec_result)

        if exec_result["timed_out"]:
            return {
                "ok": False,
                "error": f"call_tool: timed out after {stored.manifest.timeout_seconds}s",
                "exit_code": exec_result["exit_code"],
                "stderr_preview": exec_result["stderr_preview"],
                "duration_ms": exec_result["duration_ms"],
            }

        if exec_result["exit_code"] != 0:
            return {
                "ok": False,
                "error": f"call_tool: tool exited non-zero ({exec_result['exit_code']})",
                "stderr_preview": exec_result["stderr_preview"],
                "stdout_preview": exec_result["stdout_preview"],
                "duration_ms": exec_result["duration_ms"],
            }

        # Parse the tool's stdout as JSON and validate against output schema.
        stdout = exec_result["stdout"]
        try:
            parsed = json.loads(stdout) if stdout.strip() else None
        except json.JSONDecodeError as e:
            return {
                "ok": False,
                "error": "call_tool: tool stdout is not valid JSON",
                "detail": str(e),
                "stdout_preview": exec_result["stdout_preview"],
                "stderr_preview": exec_result["stderr_preview"],
            }

        try:
            Draft202012Validator(stored.manifest.output_schema).validate(parsed)
        except JSONSchemaValidationError as e:
            return {
                "ok": False,
                "error": "call_tool: tool output failed schema validation",
                "detail": e.message,
                "path": list(e.absolute_path),
                "stdout_preview": exec_result["stdout_preview"],
            }

        # Success: bump reuse counter (best effort).
        try:
            bump_reuse(stored)
        except Exception:
            pass

        return {
            "ok": True,
            "result": parsed,
            "exit_code": 0,
            "duration_ms": exec_result["duration_ms"],
            "stderr_preview": exec_result["stderr_preview"],
        }

    # ----- register_tool -----------------------------------------------------

    def _register_tool(self, args: Mapping[str, Any]) -> dict[str, Any]:
        if not self.ctx.allow_register_tool:
            return {
                "ok": False,
                "error": (
                    "register_tool is disabled in this dispatcher context. "
                    "This is a harness-level configuration restriction, not "
                    "a tool error."
                ),
            }

        manifest_raw = args.get("manifest")
        files = args.get("files")
        overwrite = bool(args.get("overwrite", False))

        if not isinstance(manifest_raw, dict):
            return {"ok": False, "error": "register_tool: 'manifest' must be an object"}
        if not isinstance(files, dict) or not files:
            return {"ok": False, "error": "register_tool: 'files' must be a non-empty object"}

        # Provenance fields are stamped by the harness; ignore submitted ones.
        manifest_clean = {k: v for k, v in manifest_raw.items() if k != "provenance"}

        try:
            validate_manifest_dict(manifest_clean)
        except ManifestError as e:
            return {"ok": False, "error": "register_tool: manifest invalid", "detail": str(e)}

        try:
            manifest = Manifest.from_dict(manifest_clean)
        except ManifestError as e:
            return {"ok": False, "error": "register_tool: manifest unparseable", "detail": str(e)}

        # Persist files + stamp provenance. write_tool may roll itself back
        # on failure (e.g. missing entry file).
        try:
            stored = write_tool(
                self.ctx.host_tools_dir,
                manifest=manifest,
                files=files,
                source="authored",
                family=self.ctx.family,
                task=self.ctx.task,
                episode=self.ctx.episode,
                overwrite=overwrite,
            )
        except ManifestError as e:
            return {"ok": False, "error": "register_tool: write failed", "detail": str(e)}

        # Run any declared self-tests. If they fail, delete the tool so the
        # store is left untouched and the agent can retry.
        test_results = self._run_declared_tests(stored)
        if not test_results["all_passed"]:
            delete_tool(self.ctx.host_tools_dir, stored.name)
            return {
                "ok": False,
                "error": "register_tool: declared tests failed; tool not registered",
                "tests": test_results["tests"],
            }

        # Emit a structured event so verifiers can detect new tools cheaply.
        if self.ctx.trace is not None:
            self.ctx.trace.log(
                EventType.TOOL_REGISTERED,
                {
                    "name": stored.name,
                    "content_hash": stored.manifest.provenance.content_hash if stored.manifest.provenance else None,
                    "overwrote": overwrite,
                    "repaired_from_hash": (
                        stored.manifest.provenance.repaired_from_hash
                        if stored.manifest.provenance
                        else None
                    ),
                },
            )
            if (
                stored.manifest.provenance is not None
                and stored.manifest.provenance.repaired_from_hash is not None
            ):
                self.ctx.trace.log(
                    EventType.TOOL_REPAIRED,
                    {
                        "name": stored.name,
                        "from_hash": stored.manifest.provenance.repaired_from_hash,
                        "to_hash": stored.manifest.provenance.content_hash,
                    },
                )

        return {
            "ok": True,
            "name": stored.name,
            "content_hash": stored.manifest.provenance.content_hash if stored.manifest.provenance else None,
            "tests_passed": test_results["n_passed"],
            "tests_total": test_results["n_total"],
        }

    # ----- internals ---------------------------------------------------------

    def _exec_tool_in_sandbox(
        self,
        stored: StoredTool,
        tool_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run a tool's entry inside the sandbox, JSON-args-on-stdin."""
        m = stored.manifest
        container_tool_dir = f"{self.ctx.container_tools_dir}/{m.name}"
        entry_path = f"{container_tool_dir}/{m.entry}"

        if m.interpreter:
            argv = [*m.interpreter, entry_path]
        else:
            argv = [entry_path]

        # Run from the tool's own directory so relative paths in the tool work.
        result = self.ctx.sandbox.exec(
            argv,
            workdir=container_tool_dir,
            timeout=m.timeout_seconds,
            stdin=json.dumps(tool_args).encode("utf-8"),
            env={"TOOLSMITHBENCH_TOOL_NAME": m.name},
        )

        return {
            "exit_code": result.exit_code,
            "stdout": result.stdout_text,
            "stderr": result.stderr_text,
            "stdout_preview": _truncate(result.stdout_text, _STDERR_PREVIEW_BYTES),
            "stderr_preview": _truncate(result.stderr_text, _STDERR_PREVIEW_BYTES),
            "duration_ms": result.duration_ms,
            "timed_out": result.timed_out,
            "argv": argv,
        }

    def _run_declared_tests(self, stored: StoredTool) -> dict[str, Any]:
        """Run each manifest.tests entry through the tool and check the result.

        A test passes when:
          * the tool exits 0 (or non-zero, if expect_error is true);
          * stdout parses as JSON and matches the tool's output_schema;
          * if `expected_output` is provided, parsed stdout equals it.
        """
        results: list[dict[str, Any]] = []
        n_passed = 0
        for t in stored.manifest.tests or []:
            test_name = t.get("name", "<unnamed>")
            test_input = t.get("input", {}) or {}
            expect_error = bool(t.get("expect_error", False))
            expected = t.get("expected_output", _MISSING)

            exec_result = self._exec_tool_in_sandbox(stored, test_input)
            passed = True
            reasons: list[str] = []

            if expect_error:
                if exec_result["exit_code"] == 0:
                    passed = False
                    reasons.append("expected non-zero exit, got 0")
            else:
                if exec_result["timed_out"]:
                    passed = False
                    reasons.append("timed out")
                elif exec_result["exit_code"] != 0:
                    passed = False
                    reasons.append(f"exit_code={exec_result['exit_code']}")
                else:
                    try:
                        parsed = json.loads(exec_result["stdout"]) if exec_result["stdout"].strip() else None
                    except json.JSONDecodeError as e:
                        passed = False
                        reasons.append(f"stdout not JSON: {e}")
                        parsed = None

                    if passed:
                        try:
                            Draft202012Validator(stored.manifest.output_schema).validate(parsed)
                        except JSONSchemaValidationError as e:
                            passed = False
                            reasons.append(f"output schema: {e.message}")

                    if passed and expected is not _MISSING:
                        if parsed != expected:
                            passed = False
                            reasons.append("expected_output mismatch")

            if passed:
                n_passed += 1
            results.append(
                {
                    "name": test_name,
                    "passed": passed,
                    "reasons": reasons,
                    "stderr_preview": exec_result["stderr_preview"],
                }
            )

        return {
            "all_passed": n_passed == len(results),
            "n_passed": n_passed,
            "n_total": len(results),
            "tests": results,
        }

    def _log_tool_exec(
        self,
        stored: StoredTool,
        tool_args: Mapping[str, Any],
        exec_result: dict[str, Any],
    ) -> None:
        if self.ctx.trace is None:
            return
        m = stored.manifest
        self.ctx.trace.log(
            EventType.TOOL_EXEC,
            {
                "name": m.name,
                "source": m.provenance.source if m.provenance else None,
                "argv_preview": shlex.join(exec_result["argv"]),
                "exit_code": exec_result["exit_code"],
                "duration_ms": exec_result["duration_ms"],
                "timed_out": exec_result["timed_out"],
                "stderr_preview": exec_result["stderr_preview"],
                # Cap arg dump in the trace; verifier can read store directly.
                "args_preview": _truncate(json.dumps(tool_args), 800),
            },
        )

    def _log_error(self, kind: str, message: str, **extra: Any) -> None:
        if self.ctx.trace is not None:
            self.ctx.trace.error(message, kind=kind, **extra)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


_MISSING = object()


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[:n] + f"... [+{len(s) - n} bytes truncated]"
