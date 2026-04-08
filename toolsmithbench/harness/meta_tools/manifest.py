"""Tool manifest schema, validation, and on-disk persistence.

Every tool inside `tools/` is a directory `tools/<name>/` containing:
  - `manifest.json` — the dataclass below, JSON-serialized
  - `entry`        — the executable (or `entry.py`, `entry.sh`, ...)
  - `tests/`       — optional, ships test inputs/expected outputs

Manifests are validated with jsonschema. Provenance fields are stamped by the
harness, never by the agent — even if the agent puts them in the submitted
manifest, they will be overwritten on register_tool.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema import ValidationError as JSONSchemaValidationError


# JSON Schema for the manifest itself. Kept strict so the agent gets fast,
# specific feedback when it tries to register a malformed tool.
MANIFEST_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "name",
        "description",
        "usage",
        "entry",
        "input_schema",
        "output_schema",
    ],
    "properties": {
        "name": {
            "type": "string",
            "pattern": "^[a-z][a-z0-9_]{0,63}$",
            "description": "Lowercase identifier; underscores ok; <=64 chars.",
        },
        "description": {"type": "string", "minLength": 1, "maxLength": 2000},
        "usage": {"type": "string", "minLength": 1, "maxLength": 4000},
        "entry": {
            "type": "string",
            "minLength": 1,
            "maxLength": 256,
            "description": (
                "Path inside the tool dir to the executable to invoke "
                "(e.g. 'entry', 'entry.py', 'main.sh'). The harness execs "
                "it from the tool's directory."
            ),
        },
        "interpreter": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Optional argv prefix used to launch the entry, e.g. "
                "['python3'] or ['bash']. Default: run entry directly."
            ),
        },
        "input_schema": {
            "type": "object",
            "description": "JSON Schema for the call_tool args dict.",
        },
        "output_schema": {
            "type": "object",
            "description": "JSON Schema the entry's stdout (parsed as JSON) must satisfy.",
        },
        "timeout_seconds": {"type": "number", "minimum": 0.1, "maximum": 600},
        "tests": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "input"],
                "properties": {
                    "name": {"type": "string"},
                    "input": {"type": "object"},
                    "expected_output": {},  # any JSON value, optional
                    "expect_error": {"type": "boolean"},
                },
            },
        },
        "provenance": {
            "type": "object",
            "description": (
                "Stamped by the harness on register_tool; if present in a "
                "submitted manifest it is ignored and overwritten."
            ),
        },
    },
}

_MANIFEST_VALIDATOR = Draft202012Validator(MANIFEST_JSON_SCHEMA)

ProvenanceSource = Literal["builtin", "injected", "authored"]


class ManifestError(ValueError):
    """Raised when a manifest is missing, malformed, or fails validation."""


@dataclass
class ManifestProvenance:
    source: ProvenanceSource
    content_hash: str
    created_at: float
    last_modified_at: float
    family: str | None = None  # task family that owns the tool, when applicable
    task: str | None = None    # task within the family that registered the tool
    episode: str | None = None
    reuse_count: int = 0
    last_used_at: float | None = None
    repaired_from_hash: str | None = None  # set when an injected tool is edited

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ManifestProvenance":
        return cls(**d)


@dataclass
class Manifest:
    name: str
    description: str
    usage: str
    entry: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    interpreter: list[str] = field(default_factory=list)
    timeout_seconds: float = 30.0
    tests: list[dict[str, Any]] = field(default_factory=list)
    provenance: ManifestProvenance | None = None

    # ----- (de)serialization -------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "usage": self.usage,
            "entry": self.entry,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
        }
        if self.interpreter:
            d["interpreter"] = list(self.interpreter)
        d["timeout_seconds"] = self.timeout_seconds
        if self.tests:
            d["tests"] = list(self.tests)
        if self.provenance is not None:
            d["provenance"] = self.provenance.to_dict()
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Manifest":
        validate_manifest_dict(raw)
        prov = raw.get("provenance")
        return cls(
            name=raw["name"],
            description=raw["description"],
            usage=raw["usage"],
            entry=raw["entry"],
            input_schema=raw["input_schema"],
            output_schema=raw["output_schema"],
            interpreter=list(raw.get("interpreter", [])),
            timeout_seconds=float(raw.get("timeout_seconds", 30.0)),
            tests=list(raw.get("tests", [])),
            provenance=ManifestProvenance.from_dict(prov) if prov else None,
        )


def validate_manifest_dict(raw: dict[str, Any]) -> None:
    """Raise ManifestError if `raw` does not match the manifest schema."""
    try:
        _MANIFEST_VALIDATOR.validate(raw)
    except JSONSchemaValidationError as e:
        path = "/".join(str(p) for p in e.absolute_path) or "<root>"
        raise ManifestError(f"manifest invalid at {path}: {e.message}") from e


# ---------------------------------------------------------------------------
# Disk I/O
# ---------------------------------------------------------------------------


def load_manifest(tool_dir: Path) -> Manifest:
    """Read and validate `<tool_dir>/manifest.json`."""
    path = tool_dir / "manifest.json"
    if not path.exists():
        raise ManifestError(f"no manifest.json in {tool_dir}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ManifestError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(raw, dict):
        raise ManifestError(f"{path} top-level must be an object")
    return Manifest.from_dict(raw)


def save_manifest(tool_dir: Path, manifest: Manifest) -> None:
    """Write `<tool_dir>/manifest.json` from a Manifest dataclass."""
    tool_dir.mkdir(parents=True, exist_ok=True)
    path = tool_dir / "manifest.json"
    path.write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------


def hash_tool_dir(tool_dir: Path) -> str:
    """Stable content hash of every file in the tool directory.

    The hash covers `entry*`, `tests/`, and any other source files; it
    deliberately excludes `manifest.json` so updating provenance fields does
    not change the hash.
    """
    hasher = hashlib.sha256()
    for p in sorted(tool_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "manifest.json":
            continue
        rel = p.relative_to(tool_dir).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(p.read_bytes())
        hasher.update(b"\n")
    return hasher.hexdigest()


def stamp_new_provenance(
    *,
    source: ProvenanceSource,
    content_hash: str,
    family: str | None = None,
    task: str | None = None,
    episode: str | None = None,
    repaired_from_hash: str | None = None,
) -> ManifestProvenance:
    now = time.time()
    return ManifestProvenance(
        source=source,
        content_hash=content_hash,
        created_at=now,
        last_modified_at=now,
        family=family,
        task=task,
        episode=episode,
        reuse_count=0,
        last_used_at=None,
        repaired_from_hash=repaired_from_hash,
    )
