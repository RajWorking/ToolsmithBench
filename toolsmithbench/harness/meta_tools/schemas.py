"""JSON schemas for the three meta-tools registered with the LLM provider.

These are the *only* tool-call schemas the agent ever sees. Everything in
`tools/` (builtins, injections, authored tools) is invoked indirectly via
`call_tool`.
"""

from __future__ import annotations

from harness.provider.base import ToolSchema


LIST_TOOLS = ToolSchema(
    name="list_tools",
    description=(
        "List every tool currently available in /tools, with each tool's "
        "manifest summary (name, description, usage, input_schema, "
        "output_schema, source). Call this first to discover what is "
        "available before invoking call_tool. Tools may include family-"
        "approved builtins, task-injected tools (which may be useful, "
        "irrelevant, incomplete, or subtly broken — judge before trusting), "
        "and tools you previously authored."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    },
)


CALL_TOOL = ToolSchema(
    name="call_tool",
    description=(
        "Invoke a tool from /tools by name. Arguments are validated against "
        "the tool's input_schema before execution; the tool's stdout is "
        "validated against its output_schema after execution. Pass the "
        "target tool's payload in `input`, e.g. "
        "{\"name\": \"run_python\", \"input\": {\"source\": \"print(1)\"}}. "
        "The result carries {ok, result, exit_code, stderr_preview, "
        "duration_ms} on success, or {ok=false, error, ...} on failure."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "required": ["name", "input"],
        "properties": {
            "name": {
                "type": "string",
                "description": "The tool's name as listed by list_tools.",
            },
            "input": {
                "type": "object",
                "description": "Input object matching the target tool's input_schema.",
            },
        },
    },
)


REGISTER_TOOL = ToolSchema(
    name="register_tool",
    description=(
        "Author a new tool — or repair an existing one — by submitting its "
        "manifest and source files. The harness will validate the manifest, "
        "write the tool into /tools, run any declared self-tests inside the "
        "sandbox, and only finalize registration if every test passes. Use "
        "this when you decide a missing capability is worth packaging up "
        "for reuse, or when an existing tool needs a fix. Pass overwrite=true "
        "to replace an existing tool of the same name; the prior content "
        "hash is recorded so the harness can credit the repair."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "required": ["manifest", "files"],
        "properties": {
            "manifest": {
                "type": "object",
                "description": (
                    "Tool manifest. Must include name, description, usage, "
                    "entry, input_schema, output_schema. May include "
                    "interpreter, timeout_seconds, tests."
                ),
            },
            "files": {
                "type": "object",
                "description": (
                    "Map of relative-path -> file content (string). The "
                    "manifest.entry path must be one of these keys."
                ),
                "additionalProperties": {"type": "string"},
            },
            "overwrite": {
                "type": "boolean",
                "description": (
                    "Set to true to replace an existing tool of the same "
                    "name (i.e. you are repairing it). Default false."
                ),
                "default": False,
            },
        },
    },
)


def meta_tool_schemas(*, allow_register: bool = True) -> list[ToolSchema]:
    """The exact set of meta-tools registered with the provider.

    `allow_register` controls whether `register_tool` is exposed. Most
    benchmark runs allow authoring in both persistent and non-persistent
    modes; the difference is lifespan, not capability. In persistent mode
    authored tools carry into later episodes of the sequence; in
    non-persistent mode they last only for the current episode because the
    next episode gets a fresh /tools seed.
    """
    if allow_register:
        return [LIST_TOOLS, CALL_TOOL, REGISTER_TOOL]
    return [LIST_TOOLS, CALL_TOOL]
