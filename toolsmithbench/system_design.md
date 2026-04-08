# ToolsmithBench — System Design

> A benchmark harness that measures whether LLM agents can author, test,
> maintain, and reuse tools — not just call fixed ones.

This document is the architectural reference for the implemented harness.
It explains the benchmark objective, the runtime layers, and the
contracts between the harness, task families, and verifiers.

---

## 1. The thesis, in one paragraph

Most agent benchmarks measure whether a model can use a fixed tool
interface. ToolsmithBench measures something different: when the provided
interface is incomplete, unreliable, or subtly wrong, can the agent
*recognize* that, *author* a small script that fixes or bypasses the
problem, *test* it, *register* it, and *reuse* it across later tasks?
Tool authoring is the central skill; **amortization across a sequence of
related tasks** is the central signal that authoring is paying off.

The risk in building a benchmark like this is producing one that
*looks* like it measures tool authoring but actually rewards generic
coding ability. The whole architecture is organized around defending
against that failure mode: hidden held-out tests, behavioral probes on
the trace, reuse counting with provenance, and an explicit
amortization-curve plot per (family × model) sequence.

---

## 2. Layered architecture

```
┌──────────────────────────────────────────────────────────────┐
│  toolsmithbench CLI (harness/cli.py)                         │
│  list-tasks · check-family · build-image · run · report      │
└──────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│ family loader  │  │ episode driver   │  │ report           │
│ harness/family │  │ harness/episode  │  │ harness/report   │
│  - load_family │  │  - run_episode   │  │  - aggregate     │
│  - Task/Family │  │  - run_family    │  │  - render md     │
│                │  │  - prompts       │  │  - amortization  │
└────────┬───────┘  └─────────┬────────┘  └──────────────────┘
         │                    │
         │                    ▼
         │        ┌────────────────────────┐
         │        │ runner.py — agent loop │
         │        │  provider ↔ dispatcher │
         │        └─────┬──────────┬───────┘
         │              │          │
         │              ▼          ▼
         │   ┌────────────┐  ┌────────────────────┐
         │   │ provider   │  │ meta_tools         │
         │   │ /openrouter│  │  - schemas         │
         │   │  + base ABC│  │  - dispatcher      │
         │   │            │  │  - manifest        │
         │   │            │  │  - store           │
         │   └────────────┘  └─────────┬──────────┘
         │                             │
         │                             ▼
         │                  ┌─────────────────────┐
         │                  │ sandbox             │
         │                  │  - DockerSandbox    │
         │                  │  - MountSet         │
         │                  │  - builtin_tools/   │
         │                  └─────────────────────┘
         │
         ▼
┌────────────────────────┐         ┌────────────────────┐
│ verification           │         │ trace              │
│  - Verifier ABC        │         │  - JSONL logger    │
│  - probes (behavior)   │ ──────► │  - schema          │
│  - checks (artifacts)  │         │                    │
│  - composite (scoring) │         └────────────────────┘
│  - report (ScoreReport)│
└────────────────────────┘
```

There are three independent axes deliberately kept separate:

1. **Sandbox / execution** (harness/sandbox, harness/meta_tools,
   harness/builtin_tools, harness/runner) — *how* the agent acts.
2. **Family / task data** (harness/family, external task family
   directories) — *what* the agent is asked to do. Tasks live OUTSIDE the
   harness package and are loaded by path at runtime.
3. **Verification / reporting** (harness/verification, harness/report) —
   *how we score and explain* what happened.

The contract between layers is small: trace JSONL events, manifests,
ScoreReports, and the `Verifier` ABC. Anything new (a new provider, a
new task family, a new probe) plugs into exactly one of these.

---

## 3. The agent's view of the world (the architectural trick)

The single most important design decision: **the provider sees only
three meta-tools.** Not five. Not fifteen. Three:

- `list_tools()` — enumerate tools currently in `/tools`.
- `call_tool(name, input)` — invoke any tool in `/tools` by name.
- `register_tool(manifest, files, [overwrite])` — author or repair a tool.

Everything the agent does — reading a file, writing one, running a
shell command, running a test, executing an authored parser — flows
through `call_tool`. `/tools/` is a flat directory, *inside* the
sandbox, populated from three sources:

| Source     | Where it comes from              | Provenance.source |
|------------|----------------------------------|-------------------|
| `builtin`  | `harness/builtin_tools/<name>/`  | seeded at start   |
| `injected` | `<family>/injections/<name>/`    | seeded at start   |
| `authored` | the agent's `register_tool` call | stamped on write  |

This collapses the entire surface area into one uniform structure.
Consequences:

- Not every family has to expose the full builtin set. `family.yaml`
  may declare `builtin_allowlist`, and the episode/oracle seeders only
  copy those builtins into `/tools`.

- A task family can ship a deliberately *broken* version of a builtin
  by putting an injection with the same name. The agent can repair
  it via `register_tool(overwrite=true)`.
- The dispatcher's reuse counter works the same way for builtins,
  injections, and authored tools — there's no special-casing.
- Adding a new "primitive" never requires changing the agent's tool
  schemas. You drop a new directory under `harness/builtin_tools/`
  and seed it.
- Verifier probes can ask one question — "did the agent call a tool
  whose source is `authored` and whose `episode` matches a prior
  episode?" — and immediately get the cross-episode reuse signal.

### `register_tool` is exposed in both modes — only the `/tools` lifetime differs

Both persist and non-persist episode runs expose the full three-meta-tool
surface and run the dispatcher with `allow_register_tool=True`. The agent
can author and repair tools in either mode. The single runtime difference
between the modes is the **lifetime of `/tools`**:

- **Persist mode** reuses one host tools dir across the entire task
  sequence (`runs/<run_id>/<family>/<model_safe>/_tools_persistent/seed-<N>/`).
  Authored tools survive into later episodes and can be reused there.
- **Non-persist mode** reseeds a fresh per-episode tools dir
  (`<cell_dir>/tools/`) at the start of every episode. Authored tools
  exist for the duration of that episode only and are gone before the
  next one starts.

The system prompt mirrors that: both modes document all three meta-tools
and explain how `register_tool` is used, but the persist-mode wording
tells the agent that authored tools carry forward (and that it should
plan for cross-episode reuse), while the non-persist wording tells it
that authored tools are valid only within the current episode.

The dispatcher still carries an `allow_register_tool` flag that *can* be
set to `False` (and refuses calls cleanly if so), but episode execution
no longer flips it — that switch exists for special hosts that want to
strip authoring entirely, not for the persist/non-persist split.

Why expose authoring in non-persist mode at all? Because authoring within
a single episode is still a legitimate way to factor a hard task — the
agent can package a parsing or normalization step into a small reusable
helper and call it multiple times in the same episode. The amortization
signal we care about — *cross-episode* reuse — is computed independently
in `harness/verification/sequence.py` by walking the trace and tool
provenance, and it can only fire in persistent mode. So the score still
discriminates: one-shot authoring contributes to the authoring/repair
probes but does not earn cross-episode reuse credit.

### Two sandboxes, never one

The episode container and the verifier container are **separate
Docker containers**. This separation is critical:
the verifier needs `/hidden_tests` mounted to run scoring scripts, but
the agent must never see hidden tests. Mounting them in the agent's
container — even read-only — means a built-in `read_file` call could
exfiltrate the answer key.

The architecture instead is:

- **Episode sandbox**: rw on `/tools`, rw on `/work`, ro on `/assets`.
  Network disabled. The agent runs here. **No hidden_tests mount.**
- **Verifier sandbox**: a fresh container created *after* the episode
  ends, with `/tools` ro, `/work` ro, `/assets` ro, and **`/hidden_tests`
  ro**. The verifier runs hidden test scripts here.

The flexible `MountSet` API (`for_episode` vs `for_verification`)
captures this distinction so neither caller has to write mount strings
by hand.

---

## 4. File-by-file walkthrough

### 4.1 Sandbox layer

#### `harness/sandbox/Dockerfile`
The sandbox image. Based on `python:3.13-slim-bookworm` so the in-sandbox
Python version matches the harness env exactly. Installs bash, `g++`,
`jq`, `xmllint` (`libxml2-utils`), `mlr` (`miller`), nodejs, sqlite3,
and the common GNU userland; runs as a non-root `agent` user.
Container boots into `sleep infinity`; the harness drives it via
`docker exec`.

The XML and CSV parsers (`xmllint`, `mlr`) are deliberately included
so that families which forbid Python-authored helper tools (e.g.
`user_spending`) can still author bash + `jq` tools that parse RFC-4180
CSVs and XML records correctly without re-implementing a parser by
hand.

**Trade-off**: we picked `python:3.13-slim-bookworm` over `ubuntu:24.04`
because Ubuntu 24.04 LTS only ships Python 3.12. Matching versions
across the harness and sandbox eliminates an entire class of "works in
tests, fails in the agent's container" surprises. `slim-bookworm` is
also smaller (~140 MB vs ~250 MB) which matters because we spin up
many ephemeral containers across a benchmark run.

#### `harness/sandbox/mounts.py`
`Mount` and `MountSet` dataclasses. `MountSet` is a flat tuple of
`Mount(host, container, mode)` records with two convenience
constructors:

- `MountSet.for_episode(...)` — rw `/tools`, rw `/work`, ro `/assets`.
- `MountSet.for_verification(...)` — ro `/tools`, ro `/work`, ro
  `/hidden_tests`, ro `/assets`.

Container path constants (`CONTAINER_TOOLS=/tools`, etc.) live here so
nothing else hardcodes them.

This flat `MountSet` shape keeps the episode and verification mount
contracts explicit without hardcoding a narrower set of host paths.

#### `harness/sandbox/docker.py`
The docker shell-out. `DockerSandbox` is a context manager that runs
`docker run -d ... sleep infinity` on enter, dispatches `docker exec`
calls via `exec(argv, ..., timeout, stdin)`, and `docker rm -f`s on
exit. Network is `--network=none` by default; CPU, memory, pids, and
output sizes are all bounded. `ExecResult` is a small frozen dataclass
with `exit_code`, `stdout`, `stderr`, `duration_ms`, `timed_out`,
`truncated`. There's also `build_image()` (idempotent unless
`force=True`), `docker_available()` (used to skip Docker tests when
the daemon is down), and `ephemeral_sandbox()` (one-shot context
manager for tests).

**Trade-off (docker CLI vs SDK)**: shelling out to the `docker` CLI
keeps the dependency surface zero (no `docker` Python package). It's
slightly more verbose but every action is greppable in the trace, and
we never have to deal with the SDK's connection lifecycle.

**Trade-off (vs docker-compose)**: compose is for *long-running
multi-service stacks*. We have *one image, one container per episode,
spun up and torn down in seconds, with mount paths that change every
run*. compose would force us to template a YAML at runtime — i.e.,
exactly the same shell-out logic with an extra YAML hop. So we don't
use compose.

#### `harness/sandbox/__init__.py`
Re-exports `DockerSandbox`, `ExecResult`, `SandboxConfig`,
`SandboxError`, `MountSet`, `Mount`, the container path constants,
`build_image`, `docker_available`, and `ephemeral_sandbox`.

### 4.2 Trace layer

#### `harness/trace/schema.py`
`EventType` enum and `TraceEvent` dataclass. The schema is small and
stable: every event has `seq`, `timestamp`, `type`, and a free-form
`payload` dict. Anything tool-specific or provider-specific lives
inside `payload` — never at the top level. Includes `load_trace(path)`
to read a JSONL trace back as a stream of events.

Event types: `EPISODE_START`, `EPISODE_END`, `PROVIDER_REQUEST`,
`PROVIDER_RESPONSE`, `META_TOOL_CALL`, `META_TOOL_RESULT`, `TOOL_EXEC`,
`TOOL_REGISTERED`, `TOOL_REPAIRED`, `NOTE`, `ERROR`.

#### `harness/trace/logger.py`
`TraceLogger` — append-only JSONL writer with a thread-safe `log()`
method and convenience helpers `episode_start`, `episode_end`,
`note`, `error`. Per-instance `seq` counter starts at 1; verifiers
should treat `(run_id, seq)` as the unique key.

#### `harness/trace/__init__.py`
Re-exports `TraceLogger`, `TraceEvent`, `EventType`, `load_trace`.

### 4.3 Provider layer

#### `harness/provider/base.py`
Provider-neutral types and the `ProviderAdapter` ABC:

- `ToolSchema(name, description, parameters)` — tool the LLM sees.
- `ToolCall(id, name, arguments)` — one tool invocation; arguments are
  already JSON-parsed dicts.
- `Message(role, content, tool_calls, tool_call_id, name)` — one
  conversation turn.
- `Usage(prompt_tokens, completion_tokens, total_tokens, cost_usd)`.
- `ProviderResponse(message, finish_reason, usage, model, latency_ms,
  raw)`.

The harness deals only in these types; concrete adapters translate to
and from a specific provider's wire format. This makes the runner
agnostic to the underlying provider.

#### `harness/provider/openrouter.py`
`OpenRouterAdapter`. Uses the official `openai` SDK pointed at
`https://openrouter.ai/api/v1`, since OpenRouter is OpenAI-API
compatible. The model id is fully-qualified
(`anthropic/claude-opus-4-6`, `openai/gpt-5.4`, `google/gemini-3.1-pro`),
so a single adapter handles every frontier provider with no per-vendor
branching. Translates tool-call arguments to/from JSON-string form on
the wire and parsed-dict form in the harness. The adapter also forwards
the harness seed as the provider `seed` parameter for best-effort
deterministic sampling.

**Trade-off (one adapter vs three)**: we considered direct adapters
for Anthropic, OpenAI, and Google. OpenRouter is a single unified
interface but adds a small markup and an extra hop. The win is
massive: one tool-call schema mapping to maintain instead of three,
provably fair comparison across providers, and zero per-vendor
authentication code.

#### `harness/provider/__init__.py`
Re-exports the public types and `OpenRouterAdapter`.

### 4.4 Meta-tools layer (the agent's surface)

#### `harness/meta_tools/manifest.py`
Manifest schema, validation, and on-disk persistence.

- `MANIFEST_JSON_SCHEMA` — strict JSON Schema for the manifest format.
  Required fields: `name` (lowercase identifier), `description`,
  `usage`, `entry`, `input_schema`, `output_schema`. Optional:
  `interpreter`, `timeout_seconds`, `tests`, `provenance`.
- `Manifest` and `ManifestProvenance` dataclasses.
- `validate_manifest_dict(raw)` — raises `ManifestError` on any
  schema violation.
- `load_manifest(tool_dir)` / `save_manifest(tool_dir, manifest)`.
- `hash_tool_dir(tool_dir)` — stable content hash over all files
  *except* `manifest.json` (so updating provenance doesn't change the
  hash).
- `stamp_new_provenance(...)` — sets `source`, `content_hash`,
  timestamps, optional `repaired_from_hash` for repair lineage.

#### `harness/meta_tools/store.py`
Filesystem CRUD on the `/tools` directory.

- `list_tools(host_tools_dir)` → `list[StoredTool]`. Skips dirs that
  don't have `manifest.json`, hidden dirs (`.foo`), and
  underscore-prefixed dirs (`__pycache__`).
- `read_tool(host_tools_dir, name)` → `StoredTool` or KeyError.
- `write_tool(...)` — writes files, validates `entry` exists, stamps
  provenance, atomically replaces if `overwrite=True` (and records
  `repaired_from_hash`). Refuses reserved names (`list_tools`,
  `call_tool`, `register_tool`) and refuses path-traversal escapes.
- `delete_tool(...)` — `rm -rf` the tool dir.
- `bump_reuse(stored)` — increments `reuse_count` and sets
  `last_used_at`, persists.
- `seed_from_dir(host_tools_dir, source_dir, source=..., names=None)` —
  bulk-copy tool subdirs from `source_dir` into `host_tools_dir`,
  freshly stamping provenance with the supplied source. `names` lets the
  caller seed only a family-approved subset of builtins; injections are
  typically copied unfiltered.

#### `harness/meta_tools/schemas.py`
The three meta-tool schemas registered with the LLM provider.
`meta_tool_schemas(*, allow_register: bool = True)` returns:
- `[list_tools, call_tool, register_tool]` when `allow_register=True`,
- `[list_tools, call_tool]` when `False`.

Episode runs always pass `allow_register=True` regardless of persist
mode — the difference between modes is `/tools` lifetime, not the
meta-tool surface. The `allow_register=False` variant exists so the
dispatcher's matching `allow_register_tool` flag can be flipped by
special-purpose hosts that want to strip authoring entirely (e.g. a
diagnostic harness for the call/list-only baseline). Both layers
continue to enforce the same rule when that switch *is* used.

#### `harness/meta_tools/dispatcher.py`
The runtime that handles all three meta-tools. Plugs into
`Runner.dispatcher`.

- `DispatchContext` — per-episode wiring: `sandbox`, `host_tools_dir`,
  trace logger, family/task/episode metadata, `allow_register_tool`.
- `MetaToolDispatcher.__call__(call: ToolCall) -> str` — the loop's
  entry point. Returns a JSON string the runner appends as a tool
  result message.

`call_tool` flow:
1. Look up `tools/<name>/manifest.json`.
2. Validate `input` against the tool's `input_schema` (jsonschema).
3. Build argv: `interpreter + entry_path` (if interpreter set), else
   `entry_path`.
4. Exec inside the sandbox with the tool's manifest `timeout_seconds`,
   stdin = JSON-encoded `input`, cwd = the tool's own dir.
5. Parse stdout as JSON and validate against `output_schema`.
6. On success, `bump_reuse`. On any failure, return a structured
   `{ok: false, error, ...}` payload.
7. Emit a `TOOL_EXEC` event into the trace either way.

`register_tool` flow:
1. Refuse if `allow_register_tool` is False (defense in depth for hosts
   that explicitly disable authoring; episode runs leave it on).
2. Validate the submitted manifest (drops any submitted `provenance`).
3. `write_tool(... overwrite=...)` — persist files, stamp provenance,
   record `repaired_from_hash` if overwriting.
4. Run any declared self-tests inside the sandbox.
5. **If any self-test fails, delete the tool** so the store stays
   pristine.
6. Emit `TOOL_REGISTERED` (and `TOOL_REPAIRED` if it was a repair)
   into the trace.

`list_tools` returns each manifest's summary fields plus the
provenance source and reuse_count, so the agent can spot non-builtins
and previously-authored tools without guessing.

**Trade-off**: the dispatcher could have been split across three small
files (one per meta-tool). It's intentionally one file because the
flow is tightly coupled — they share `DispatchContext`, the same
schema validators, the same `_exec_tool_in_sandbox` helper, and the
same reuse-counting and trace-logging conventions.

#### `harness/meta_tools/__init__.py`
Re-exports `MetaToolDispatcher`, `Manifest`, `ManifestError`,
`ManifestProvenance`, `load_manifest`, `save_manifest`,
`meta_tool_schemas`.

### 4.5 Built-in tools

Each is a `<name>/{entry.py, manifest.json}` directory under
`harness/builtin_tools/`. They follow the same dispatch convention
as authored tools: read JSON args from stdin, write one JSON object
to stdout, exit 0 on success.

| Tool         | Purpose                                                                             |
|--------------|-------------------------------------------------------------------------------------|
| `read_file`  | Read a UTF-8 file. Supports byte-range slicing for large files. Returns `{content, size_bytes, truncated}`. |
| `write_file` | Write to a path under `/work`, `/tools`, or `/tmp`. Refuses paths outside those areas. Returns `{bytes_written, path}`. |
| `list_dir`   | List entries (optionally recursive). Returns `[{name, type, size_bytes}]`.          |
| `run_python` | Execute Python source directly via the sandbox interpreter. Returns `{stdout, stderr, exit_code, duration_ms}`. |
| `run_shell`  | `bash -c <command>`. Returns `{stdout, stderr, exit_code, duration_ms}`.            |
| `run_tests`  | Same as `run_shell` but with an `ok=(exit_code==0)` boolean. Used by the agent to validate its own work; explicitly *not* for hidden tests, which only the verifier runs. |

**Why builtins are not special**: once seeded into a per-episode
`/tools` dir, builtins are just like any other tool in the directory.
The agent can edit them, replace them, or repair them via
`register_tool(overwrite=True)`. A task family can also ship an
injection that overrides a builtin's name with a deliberately broken
version. This is a deliberate consequence of the "single uniform
tools dir" design.

### 4.6 Runner (the agent loop)

#### `harness/runner.py`
The provider-agnostic agent loop. Drives:

```
system + user prompt
   → provider.chat()
   → dispatch tool_calls (via injected dispatcher)
   → append tool results
   → repeat until: assistant returns no tool_calls,
                  max_steps hit, or token/cost budget exhausted.
```

`Runner` takes a `provider`, a `dispatcher` (`Callable[[ToolCall], str]`),
a `trace`, a `tools` list, and a `RunnerConfig` (max_steps,
max_tokens_per_call, temperature, total_token_budget,
total_cost_budget_usd). The dispatcher is injected so tests can
plug in a trivial dict-backed dispatcher and exercise the loop without
the sandbox.

`Runner.run(...)` also accepts an optional per-run `seed`, which it
passes through to the provider adapter. Provider determinism is only
best effort: identical prompts/tools/seed should usually reproduce the
same turn when the provider honors seeded sampling.

`StopReason` and `RunResult` capture what happened. `RunResult.steps`,
`n_tool_calls`, and `total_usage` feed the report metrics directly.

**Trade-off**: the runner does *not* know about the sandbox, the tools
store, or the family. It only knows messages, tool calls, and a
dispatcher. This makes it trivial to test against `FakeProvider` and
keeps the agent loop pure orchestration.

### 4.7 Verification layer

#### `harness/verification/report.py`
`ScoreReport` and `ObjectiveResult` dataclasses with full JSON
round-trip. A `ScoreReport` carries:
- `family`, `task`, `score` (0..1), `success` (bool)
- `objectives: list[ObjectiveResult]` — named signals
- `metrics: dict` — numeric counters
- `failure_categories: list[str]`, `notes: list[str]`
- `episode`, `model`, `seed`

`ObjectiveResult(name, passed, weight, value, detail)` — for boolean
objectives use `passed`; for numeric objectives use `value` (which
the composite scorer will clamp to [0, 1] and weight).

#### `harness/verification/base.py`
`Verifier` ABC and `VerificationContext`. Family verifiers subclass
`Verifier` and implement `score(ctx) -> ScoreReport`. The context
carries `family`, `task`, `trace_path`, `work_dir`, `tools_dir`,
`hidden_tests_dir`, `oracle_dir`, `assets_dir`, `sandbox` (the
verifier-side sandbox the episode driver hands them), and
`episode/model/seed` metadata.

**Trade-off**: verifiers may freely *read* any of the directories
but should never *write* to `tools_dir` or `work_dir` — those
represent the agent's final state and must be preserved for
downstream analysis. The verifier sandbox enforces this with
read-only mounts.

#### `harness/verification/probes.py`
Reusable trace probes — pure functions over a list of `TraceEvent`:

- `authoring_signals(events)` → `AuthoringSignals(authored_tools,
  repaired_tools, repair_lineage)`. Reads `TOOL_REGISTERED` events.
- `reuse_signals(events)` → `ReuseSignals(calls_by_tool,
  calls_by_source, distinct_tools_used, n_calls_total)`. Reads
  successful `TOOL_EXEC` events; aggregates by source so verifiers
  can credit cross-episode reuse separately from in-episode self-development.
- `failure_detection(events)` → `FailureDetection(n_failed_exec,
  n_meta_tool_errors, detected, responded_to_failure)`. The
  `responded_to_failure` flag is true iff a failure event was followed
  later in the trace by *some* mutating action (a register, a
  repair, or a write_file/run_shell call). Cheapest "the agent
  noticed" signal we can extract without asking the model.
- `self_tested_authored_tools(events)` → `dict[name -> tests_total]`.
  An authored tool counts as self-tested if its `register_tool` call
  succeeded with `tests_total > 0`. **Renamed from `tested_authored_tools`
  because pytest auto-collects functions matching `test*` as test
  cases when imported into a test module.**
- `trace_summary(events)` → `TraceSummary` — convenience aggregation
  for the verifier to dump straight into a `ScoreReport.metrics`.

#### `harness/verification/checks.py`
Reusable workdir/sandbox check helpers. Where probes look at
*behavior*, checks look at *outcome*.

- `run_hidden_tests(*, hidden_tests_dir, sandbox, container_mount_path)`
  → `HiddenTestsReport`. Walks top-level scripts in `hidden_tests_dir`
  (`.py`, `.sh`, `.bash`, or extensionless), runs each in the
  verifier sandbox with `/work` as cwd, returns per-test
  pass/fail/exit_code. The `container_mount_path` parameter exists
  so production callers pass `/hidden_tests` and tests can pass
  `/assets` (because the FakeSandbox doesn't know about the
  hidden_tests mount).
- `artifact_diff(work_dir, expected_dir)` → `ArtifactDiffReport`.
  Compares files; reports `matched`, `differing`, `missing`, and
  optionally `extra`. The helper is generic; families can point it at
  whatever expected-artifact directory they own.
- `policy_check(events, *, forbidden_tool_names, forbidden_substrings,
  max_meta_tool_calls)` → `PolicyReport`. Generic guardrails over a
  trace.

#### `harness/verification/composite.py`
`weighted_score(objectives)` and friends. For each objective:
- if `value` is numeric, contribute `clamp(value, 0, 1) * weight`
- otherwise contribute `(1.0 if passed else 0.0) * weight`

Returns the weighted sum divided by total weight, in [0, 1]. Plus
`all_passed()` and `any_failed()` helpers.

#### `harness/verification/__init__.py`
Re-exports the public API.

### 4.8 Family loader

#### `harness/family/types.py`
`FamilyMetadata`, `Task`, and `TaskFamily` dataclasses.

- `FamilyMetadata` — parsed from `family.yaml`. Required: `name`.
  Optional: `version`, `description`, `summary_for_agent` (included in
  the agent's system prompt), `default_max_steps`, `default_max_tokens`,
  `builtin_allowlist` (family-scoped builtin seeding), plus a freeform
  `extra` dict for family-specific config.
- `Task` — directory name + parsed `instruction.md` content + paths
  to `assets/`, `hidden_tests/`, `oracle/`. For sequence-style families,
  `sequence_index` is parsed from a leading integer in the dir name
  (e.g. `02_join_repair` → `sequence_index=2`).
- `TaskFamily` — the loaded family bundle. Holds the tasks, the
  `injections_dir`, the dynamically-imported `verifier_module` and
  `verifier_cls`, and the optional `order` (parsed from `order.md`).
  `task_order()` returns tasks in `order.md` order if present, else
  discovery order. `make_verifier()` instantiates the verifier class.

#### `harness/family/loader.py`
`load_family(path)` — the discovery + import pipeline:

1. `load_family_metadata(family_root)` — read `family.yaml`, validate
   `name`, parse known keys including `builtin_allowlist`, stash
   unknown keys in `extra`.
2. `list_tasks(family_root, family_name)` — walk `tasks/` *or*
   `episodes/` for any subdirectory containing `instruction.md`.
   Skip hidden and underscore-prefixed dirs. Sorted by name so
   sequence families come out in NN order.
3. `_import_family_verifier(family_root)` — dynamically import
   `verifier.py` via `importlib.util.spec_from_file_location` with a
   unique module name (so two families loaded in the same process can
   never collide). Then walks the loaded module for a `Verifier`
   subclass and returns it.
4. `parse_order(family_root / "order.md")` — strict parser: only
   lines beginning with a markdown list marker (`-`, `*`, `+`,
   `1.`, `2)`) are treated as task references. Headings, prose, and
   blank lines are skipped.

`FamilyLoadError` is the umbrella exception with clear messages.

**Trade-off**: the loader could have used a YAML or JSON manifest for
the task list. Walking `instruction.md` files instead lets task
authors add a new task by simply creating a directory — no
registration step, no risk of the manifest going stale relative to
the filesystem.

#### `harness/family/__init__.py`
Re-exports `FamilyMetadata`, `Task`, `TaskFamily`, `FamilyLoadError`,
`load_family`, `load_family_metadata`, `list_tasks`, `parse_order`.

### 4.9 Episode driver

#### `harness/episode.py`
The orchestration glue. `EpisodeConfig` carries the model id, seed,
step/token/cost budgets, sandbox config. `EpisodeOutcome` carries
the resulting `ScoreReport`, the trace path, and the post-episode
work/tools host paths.

**Path layout**:
```
runs/<run_id>/<family>/<task>/<model_safe>/seed-<N>/
    trace.jsonl
    score.json
    work/         # per-episode scratch
```
The run root also carries `run_manifest.json`, a top-level artifact with
the resolved CLI/runtime config (family, model, persist mode, seed
range, budgets, image, etc.) plus an end-of-run summary (success rate,
totals, cost, and duration).

In persist mode, `tools/` lives at
`runs/<run_id>/<family>/<model_safe>/_tools_persistent/seed-<N>/` and
is *shared* across all tasks in the sequence — that's how the mounted
toolbox carries authored tools forward. In non-persist mode, `tools/`
lives under the per-episode `<cell_dir>/tools/` and is reseeded fresh
on every episode. This `/tools` lifetime is the only runtime difference
between the two modes.

`run_episode(...)` flow:
1. Resolve paths, mkdir per-episode work and (persistent or per-episode)
   tools dirs.
2. Seed family-approved builtins (`builtin_allowlist` if present, else
   all builtins) plus family injections into `tools_host` if
   `seed_tools=True`. The family-level orchestrator sets `seed_tools`
   to `True` on every episode in non-persist mode and only on the first
   episode of the sequence in persist mode.
3. Open trace logger.
4. Build `MountSet.for_episode(...)`, start `DockerSandbox`.
5. Stage `assets/` into `/work` so the agent has a writable copy.
6. Build `DispatchContext` with `allow_register_tool=True` regardless
   of persist mode — both modes expose authoring.
7. Spin up `Runner` with the full three-meta-tool schema set
   (`meta_tool_schemas(allow_register=True)`).
8. Build the system prompt (whose authoring paragraph is conditioned on
   `persist_mode` — see below) and the user prompt from `instruction.md`.
9. Run the agent loop.
10. After the episode container is torn down, call `_score_episode()`
    which spins up a *separate* `MountSet.for_verification(...)`
    container and hands a `VerificationContext` (with that sandbox)
    to the family verifier.
11. Augment the `ScoreReport.metrics` with runner totals (steps,
    tokens, cost, n_tool_calls, stop_reason).
12. Persist the score, return.

`run_family(...)` walks all tasks (or one, with `--task`). In
persistent mode, it asserts `order.md` is present, walks tasks in
`task_order()` order, and only seeds tools on episode 0. In
non-persistent mode, every episode reseeds.

`_build_system_prompt(...)` always documents all three meta-tools
(`list_tools`, `call_tool`, `register_tool`) — in both modes — and
swaps only the *authoring paragraph* based on `persist_mode`:

- Persist-mode wording explains that this is a multi-episode run, that
  authored tools carry forward into later tasks in the sequence, and
  that the agent should prefer packaging recurring work into reusable
  tools early instead of repeating the same `call_tool` sequence each
  episode.
- Non-persist-mode wording explains that authored tools last only for
  the current episode (the next episode reseeds `/tools`), that
  authoring is still allowed and useful for reducing in-episode
  complexity, but that the agent should not assume anything will carry
  over to later tasks.

Both variants describe `/tools` generically as "the builtins approved
for this family plus any task-injected tools" rather than hardcoding
specific builtin names.

#### `harness/oracle.py`
Oracle replay + health check. Loads `oracle/oracle.json`, replays each
step through the same `MetaToolDispatcher` the real agent uses, and
then verifies the resulting `/work` and `/tools` state in a separate
read-only verifier sandbox.

Each task ships exactly one oracle, which describes the **persist-mode
reference solution**. There is no separate non-persist oracle: live
non-persist runs are validated by the runner against hidden tests, not
by oracle replay. Oracle replay always runs with `register_tool`
enabled, since the oracle is by definition the persist-mode path.

This is used by the `healthy-oracle` CLI command and by family tests to
assert that the checked-in oracle actually solves the task through the
real execution path. Oracle JSON uses `args` at the *step* level
(`{"tool": "call_tool", "args": {...}}`) because it describes a
meta-tool call; nested `call_tool` payloads still use canonical
`{"name": ..., "input": ...}`. Steps may set `save_as: "<key>"` to
capture a dispatcher result into replay state, and later steps may
reference it via `$state:<key>.<path>` (raw value) or
`$json:<key>.<path>` (JSON-stringified) substitution in their args.

**Trade-off (verifier in a separate container)**: see §3. The verifier
sandbox costs us one extra container per episode but gives us
unconditional security: there is *no path* from the agent to
`hidden_tests/`.

### 4.10 Reporting layer

#### `harness/report/aggregate.py`
Walks a run directory tree and loads every `score.json` into
`EpisodeRow` records, then groups them into `CellSummary`
((family, task, model) cells) and per-(family, model)
`SequenceTrajectory` records.

`AggregateReport.to_dict()` / `write_json()` produces a single JSON
artifact summarizing the whole run: headline numbers
(`overall_success_rate`, `overall_mean_score`, `n_episodes`,
`models`, `families`), per-cell summaries, and per-sequence
trajectories.

The sequence trajectories are the thesis-critical signal: per
episode index, per family, per model, what was the mean score, the
success rate, the mean steps, the mean tokens, the mean cost?

**Trade-off**: pandas-free. Small datasets, small operations, no
need for the dependency.

#### `harness/report/render.py`
Markdown renderer. Headline section + per-task results table +
per-sequence trajectory table + failure taxonomy. The amortization
plot is added separately by `plot.amortization_plot` and embedded
into the markdown if its path is supplied.

#### `harness/report/plot.py`
`amortization_plot(sequences, out_path, metric=...)` — uses
matplotlib (optional `[plot]` extra). One line per (family, model)
trajectory, x-axis is episode index, y-axis is the requested metric
(`mean_score`, `success_rate`, `mean_steps`, `mean_total_tokens`,
or `mean_cost_usd`). For models that are amortizing, cost should
*fall* across episodes in a sequence.

#### `harness/report/__init__.py`
Re-exports the public API.

### 4.11 CLI

#### `harness/cli.py`
The `toolsmithbench` console script (entry point declared in
`pyproject.toml`). Subcommands:

- `list-tasks --family PATH` — load a family and print its
  metadata, tasks, hidden_tests/oracle/assets markers, sequence
  indices, order.md presence.
- `check-family --family PATH` — validate a family without running
  it. Imports the verifier, resolves order.md if present, exits
  non-zero if anything is wrong.
- `build-image [--force] [--tag X]` — build the sandbox docker image.
- `run --family PATH --model MODEL [--task NAME] [--persist-mode]
  [--seed N] [--out RUNS_DIR] [--max-steps N] [--max-tokens-per-call N]
  [--total-token-budget N] [--total-cost-budget-usd F]
  [--temperature F] [--image TAG] [--n-runs N]` — run the family.
  Loads family, starts OpenRouterAdapter, walks tasks, writes
  `runs/<run_id>/.../score.json` per episode, writes a run-root
  `run_manifest.json` with the resolved config + aggregate summary, and
  prints a final footer with totals such as steps, tool calls, tokens,
  and cost.
- `healthy-oracle --family PATH [--task NAME] [--image TAG]` — replay
  the checked-in `oracle/oracle.json` for every task in the family
  through the real dispatcher/sandbox path and verify each one passes.
  For families with an `order.md`, tasks are walked in order with
  `/tools` carried across them, so cross-task tool reuse is exercised
  end-to-end.
- `report --run RUN_DIR [--out OUT_DIR] [--metric M]` — aggregate a
  run dir into `report.md` + `amortization.png` + `aggregate.json`.

Exit codes:
- `0` success
- `1` check-family logical error
- `2` no command given (help shown)
- `3` family load error
- `4` docker daemon unreachable
- `5` provider configuration error
- `6` one or more episodes failed
- `130` interrupted

#### `harness/__init__.py`
Just `__version__`.

### 4.12 Tests

The test suite is split between host-only coverage via `FakeSandbox` and
a smaller set of Docker-backed smoke and integration checks that run
when the daemon is available.

| Test file | What it covers |
|-----------|----------------|
| `tests/fake_provider.py` | Scriptable `FakeProvider` for the runner loop tests. |
| `tests/fake_sandbox.py`  | In-process `FakeSandbox` that runs entries via subprocess on the host, mapping container paths back to host paths. JSON-aware path translation in stdin so tests can use container-style paths. |
| `tests/stub_family.py`   | `make_stub_family(...)` builds minimal-but-valid family directories on disk for loader/CLI tests. |
| `tests/test_trace.py` | TraceLogger round-trip, JSONL validity, append-only behavior. |
| `tests/test_sandbox_smoke.py` | Real-Docker smoke tests: echo, workdir, mount persistence, network=none, exec timeout, stdin, and `g++` availability. Skipped if daemon is down. |
| `tests/test_runner.py` | The agent loop against the FakeProvider: natural stop, tool dispatch + result feedback, max_steps cap, dispatcher exception handling, token budget. |
| `tests/test_manifest.py` | Manifest schema validation (good/bad), round-trip, hash stability. |
| `tests/test_store.py` | write_tool / read_tool / delete_tool / overwrite + repair lineage / reserved name guards / path traversal guards / seed_from_dir. |
| `tests/test_dispatcher.py` | Full call_tool / register_tool / list_tools dispatch through the FakeSandbox + real builtin entries. Round-trips, schema validation, repair detection, reuse counting, and the `allow_register_tool=False` defense-in-depth path (still refused cleanly when an explicit caller flips the flag). |
| `tests/test_episode.py` | Episode orchestration, prompt construction, and builtin allowlist seeding. |
| `tests/test_oracle.py` | Oracle parsing, replay state substitution, and healthy-oracle execution path. |
| `tests/test_verification_report.py` | ScoreReport JSON round-trip. |
| `tests/test_verification_probes.py` | Trace probes against synthetic traces. |
| `tests/test_verification_checks.py` | artifact_diff, policy_check, run_hidden_tests via FakeSandbox. |
| `tests/test_verification_composite.py` | Weighted score math. |
| `tests/test_report.py` | Aggregation, sequence trajectories, markdown rendering, amortization plot. |
| `tests/test_family_loader.py` | Family loading: metadata, task discovery, order parsing, full round-trip, error cases. |
| `tests/test_cli.py` | CLI surface (help, version, list-tasks, check-family) against stub families. |
| `task_families/*/tests/` | Family-local oracle and verifier tests for shipped task families such as `user_spending` and `diameter`. |

---

## 5. The thesis-defending design choices, summarized

| Concern | Defense |
|---|---|
| "Looks correct" surface solutions could fool the benchmark. | **Hidden held-out tests** in a separate verifier sandbox. The agent never sees them. Family verifiers run them and score against the result. |
| The benchmark might just measure generic coding ability. | **Behavioral probes on the trace** (authored, repaired, reused, responded-to-failure) let us *separate* "got the answer" from "got the answer the way we care about." A model that brute-forces a single hard task without ever authoring a tool will pass hidden tests but score zero on authoring objectives. |
| A degenerate "always author" policy could game us. | The **reuse-or-build** task family pattern checks the agent's *judgment* by including injections that almost-but-don't fit. The verifier credits the *correct decision*, not either decision unconditionally. |
| Authoring-without-amortization might dominate the score. | Authoring is *available* in both modes, but **cross-episode reuse is computed as a separate signal** (`n_reused_cross_episode`) by walking the trace + tool provenance in `harness/verification/sequence.py`. That signal can only fire in persistent mode, where authored tools survive into later episodes. So one-shot authoring contributes to the authoring/repair probes but does not earn amortization credit unless it actually amortized. |
| Cross-provider comparisons might be unfair. | A **single OpenRouter adapter** with one tool-call mapping. Same wire format for every provider. |
| Reading hidden tests from inside the agent's container. | **Two separate Docker containers**: episode (no hidden_tests) and verifier (hidden_tests + read-only state). |
| A faulty injected tool could leave a half-written state behind. | `write_tool` is atomic — files are written first, then validated, then provenance stamped, with rollback on any failure. Same for `register_tool` after self-tests fail. |
| Sandbox escape via path traversal in `register_tool`. | `_is_safe_relpath` blocks `..` escapes; `write_file` builtin refuses paths outside `/work`, `/tools`, `/tmp`. |
| Network exfiltration. | `--network=none` by default for both episode and verifier sandboxes. |
| Reserved tool names colliding with meta-tools. | `_RESERVED_NAMES = {"list_tools", "call_tool", "register_tool"}` is enforced in `write_tool`. |

---

## 6. Current scope

The repository is intentionally focused on:

- a single-agent benchmark harness with a stable CLI;
- external task families that plug into the harness by path;
- hidden-test scoring, trace-based analysis, and markdown/json reports.

It does not include a web UI, multi-agent orchestration, fine-tuning,
or RL infrastructure.

---

## 7. Repo layout

```
ToolsmithBench/
├── .env.example
├── README.md
├── environment.yml
├── task_families/
│   ├── diameter/
│   └── user_spending/
└── toolsmithbench/
    ├── pyproject.toml          # PEP 621; declares the `toolsmithbench` console script
    ├── system_design.md        # this file
    ├── harness/                # the Python package
    │   ├── cli.py
    │   ├── episode.py
    │   ├── oracle.py
    │   ├── runner.py
    │   ├── builtin_tools/      # families may expose a subset
    │   ├── family/             # external task family loader
    │   ├── meta_tools/         # the sealed agent surface + dispatcher + manifest + store
    │   ├── provider/           # provider ABC + OpenRouter adapter
    │   ├── report/             # aggregation, markdown rendering, amortization plot
    │   ├── sandbox/            # DockerSandbox + MountSet + Dockerfile
    │   ├── trace/              # JSONL logger + schema
    │   └── verification/       # Verifier ABC + probes + checks + composite + report
    └── tests/                  # harness-level unit and integration tests
```

The CLI is invoked as:

```sh
conda run -n toolsmithbench toolsmithbench run \
    --family task_families/user_spending \
    --model openai/gpt-5.4 \
    --persist-mode \
    --seed 0
```
