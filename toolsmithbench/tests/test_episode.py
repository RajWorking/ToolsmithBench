"""Tests for episode orchestration: path layout and multi-seed loop logic."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import pytest

from harness.episode import (
    EpisodeConfig,
    EpisodeOutcome,
    _build_system_prompt,
    episode_paths,
    persistent_tools_dir,
    run_episode,
    run_family,
)
from harness.verification import ScoreReport

from tests.stub_family import make_stub_family
from harness.family import load_family


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _cfg(seed: int = 0, model: str = "test/model") -> EpisodeConfig:
    return EpisodeConfig(model=model, seed=seed)


def test_episode_paths_include_seed(tmp_path):
    family = load_family(make_stub_family(tmp_path / "fam"))
    task = family.tasks[0]
    paths = episode_paths(runs_root=tmp_path, family=family, task=task, config=_cfg(seed=3))
    assert "seed-3" in str(paths["cell_dir"])


def test_persistent_tools_dir_isolates_seeds(tmp_path):
    family = load_family(make_stub_family(tmp_path / "fam"))
    dir0 = persistent_tools_dir(runs_root=tmp_path, family=family, config=_cfg(seed=0))
    dir1 = persistent_tools_dir(runs_root=tmp_path, family=family, config=_cfg(seed=1))
    assert dir0 != dir1
    assert "seed-0" in str(dir0)
    assert "seed-1" in str(dir1)


def test_persistent_tools_dir_same_seed_same_path(tmp_path):
    family = load_family(make_stub_family(tmp_path / "fam"))
    a = persistent_tools_dir(runs_root=tmp_path, family=family, config=_cfg(seed=5))
    b = persistent_tools_dir(runs_root=tmp_path, family=family, config=_cfg(seed=5))
    assert a == b


# ---------------------------------------------------------------------------
# run_family loop structure — mock run_episode to capture call args
# ---------------------------------------------------------------------------


def _make_fake_outcome(task_name: str, seed: int) -> EpisodeOutcome:
    sr = ScoreReport(
        family="stub", task=task_name, score=1.0, success=True,
        episode=task_name, model="test/model", seed=seed,
    )
    return EpisodeOutcome(
        score_report=sr,
        trace_path=Path("/dev/null"),
        work_host=Path("/dev/null"),
        tools_host=Path("/dev/null"),
    )


@patch("harness.episode.run_episode")
def test_non_persist_multi_seed_per_task(mock_run, tmp_path):
    """Non-persist: each task runs n_runs times with incremented seeds."""
    family = load_family(make_stub_family(tmp_path / "fam"))

    mock_run.side_effect = lambda **kw: _make_fake_outcome(kw["task"].name, kw["config"].seed)

    outcomes = run_family(
        family=family,
        provider=MagicMock(),
        config=_cfg(seed=10),
        runs_root=tmp_path / "runs",
        persist_mode=False,
        n_runs_override=3,
    )

    # 2 tasks × 3 runs = 6 outcomes
    assert len(outcomes) == 6

    # All episodes should have seed_tools=True in non-persist mode.
    for call in mock_run.call_args_list:
        assert call.kwargs["seed_tools"] is True

    # Seeds should be 10, 11, 12 for each task.
    seeds_per_task: dict[str, list[int]] = {}
    for call in mock_run.call_args_list:
        name = call.kwargs["task"].name
        seed = call.kwargs["config"].seed
        seeds_per_task.setdefault(name, []).append(seed)
    for task_seeds in seeds_per_task.values():
        assert task_seeds == [10, 11, 12]


@patch("harness.episode.run_episode")
def test_persist_multi_seed_replays_full_sequence(mock_run, tmp_path):
    """Persist mode: each seed replays the FULL task sequence independently."""
    root = make_stub_family(tmp_path / "fam", sequence=True, with_order=True)
    family = load_family(root)

    mock_run.side_effect = lambda **kw: _make_fake_outcome(kw["task"].name, kw["config"].seed)

    outcomes = run_family(
        family=family,
        provider=MagicMock(),
        config=_cfg(seed=0),
        runs_root=tmp_path / "runs",
        persist_mode=True,
        n_runs_override=3,
    )

    # 2 tasks × 3 seeds = 6 outcomes
    assert len(outcomes) == 6

    # Execution order: seed-0 full sequence, then seed-1, then seed-2.
    call_order = [
        (c.kwargs["config"].seed, c.kwargs["task"].name)
        for c in mock_run.call_args_list
    ]
    task_names = [family.task_order()[0].name, family.task_order()[1].name]
    expected = [
        (0, task_names[0]), (0, task_names[1]),
        (1, task_names[0]), (1, task_names[1]),
        (2, task_names[0]), (2, task_names[1]),
    ]
    assert call_order == expected


@patch("harness.episode.run_episode")
def test_persist_seed_tools_only_at_sequence_start(mock_run, tmp_path):
    """In persist mode, seed_tools is True only for the first task of each seed."""
    root = make_stub_family(tmp_path / "fam", sequence=True, with_order=True)
    family = load_family(root)

    mock_run.side_effect = lambda **kw: _make_fake_outcome(kw["task"].name, kw["config"].seed)

    run_family(
        family=family,
        provider=MagicMock(),
        config=_cfg(seed=0),
        runs_root=tmp_path / "runs",
        persist_mode=True,
        n_runs_override=2,
    )

    seed_tools_flags = [
        (c.kwargs["config"].seed, c.kwargs["task"].name, c.kwargs["seed_tools"])
        for c in mock_run.call_args_list
    ]
    task_names = [family.task_order()[0].name, family.task_order()[1].name]
    # First task of each seed: True; second task: False
    assert seed_tools_flags == [
        (0, task_names[0], True),
        (0, task_names[1], False),
        (1, task_names[0], True),
        (1, task_names[1], False),
    ]


@patch("harness.episode.run_episode")
def test_persist_default_n_runs_is_one(mock_run, tmp_path):
    """Without --n-runs, persist mode runs the sequence once."""
    root = make_stub_family(tmp_path / "fam", sequence=True, with_order=True)
    family = load_family(root)

    mock_run.side_effect = lambda **kw: _make_fake_outcome(kw["task"].name, kw["config"].seed)

    outcomes = run_family(
        family=family,
        provider=MagicMock(),
        config=_cfg(seed=42),
        runs_root=tmp_path / "runs",
        persist_mode=True,
        n_runs_override=None,
    )

    assert len(outcomes) == 2  # 2 tasks, 1 seed
    seeds = [c.kwargs["config"].seed for c in mock_run.call_args_list]
    assert seeds == [42, 42]


@patch("harness.episode.run_episode")
def test_persist_requires_order_md(mock_run, tmp_path):
    """Persist mode without order.md raises RuntimeError."""
    root = make_stub_family(tmp_path / "fam", with_order=False)
    family = load_family(root)

    with pytest.raises(RuntimeError, match="order.md"):
        run_family(
            family=family,
            provider=MagicMock(),
            config=_cfg(),
            runs_root=tmp_path / "runs",
            persist_mode=True,
        )


def test_build_system_prompt_describes_tools_generically(tmp_path):
    family = load_family(make_stub_family(tmp_path / "fam", builtin_allowlist=["read_file", "write_file"]))
    prompt = _build_system_prompt(family, family.tasks[0], persist_mode=True)
    assert "approved for this family" in prompt
    assert "run_shell" not in prompt
    assert "run_python" not in prompt
    assert "run_tests" not in prompt
    assert "list_dir" not in prompt
    assert "multi-episode run" in prompt
    assert "later tasks often require the same kinds of" in prompt
    assert "prefer authoring a tool with register_tool instead of stitching together a long one-off call_tool sequence" in prompt
    assert "authoring early is usually the right strategy" in prompt
    assert "If you expect to repeat raw file reads, writes, compile steps, or executable runs" in prompt
    assert "Illustrative register_tool example:" in prompt
    assert '"name": "line_counter"' in prompt
    assert "After registration succeeds, invoke the new tool through call_tool" in prompt


def test_build_system_prompt_non_persist_keeps_authoring_but_scopes_lifetime(tmp_path):
    family = load_family(make_stub_family(tmp_path / "fam", builtin_allowlist=["read_file", "write_file"]))
    prompt = _build_system_prompt(family, family.tasks[0], persist_mode=False)
    assert "register_tool(manifest, files, [overwrite])" in prompt
    assert "authored tools last only for the current episode" in prompt
    assert "starts from a fresh /tools seed" in prompt
    assert "prefer authoring a tool with register_tool instead of stitching together a long one-off call_tool sequence" in prompt
    assert "Authoring is still preferred when it simplifies the current episode" in prompt
    assert "do not assume it will carry over to later tasks" in prompt
    assert "Illustrative register_tool example:" in prompt
    assert "Tool authoring is disabled" not in prompt


@patch("harness.episode._score_episode")
@patch("harness.episode.Runner")
@patch("harness.episode._stage_assets_into_work")
@patch("harness.episode.DockerSandbox")
@patch("harness.episode.seed_from_dir")
def test_run_episode_seeds_only_family_allowed_builtins(
    mock_seed_from_dir,
    mock_sandbox_cls,
    mock_stage_assets,
    mock_runner_cls,
    mock_score_episode,
    tmp_path,
):
    del mock_stage_assets
    root = make_stub_family(
        tmp_path / "fam",
        builtin_allowlist=["read_file", "write_file"],
    )
    family = load_family(root)
    task = family.tasks[0]

    mock_sandbox_cls.return_value.__enter__.return_value = MagicMock()
    mock_runner_cls.return_value.run.return_value = SimpleNamespace(
        error=None,
        steps=0,
        n_tool_calls=0,
        total_usage=SimpleNamespace(total_tokens=0, cost_usd=0.0),
        stop_reason=SimpleNamespace(name="completed"),
    )
    mock_score_episode.return_value = ScoreReport(
        family=family.name,
        task=task.name,
        score=1.0,
        success=True,
        episode=task.name,
        model="test/model",
        seed=0,
    )

    run_episode(
        family=family,
        task=task,
        provider=MagicMock(),
        config=_cfg(),
        runs_root=tmp_path / "runs",
        persist_mode=False,
        seed_tools=True,
    )

    builtin_seed_calls = [
        call for call in mock_seed_from_dir.call_args_list
        if call.kwargs.get("source") == "builtin"
    ]
    assert len(builtin_seed_calls) == 1
    assert builtin_seed_calls[0].kwargs["names"] == ["read_file", "write_file"]
    tools = mock_runner_cls.call_args.kwargs["tools"]
    assert [tool.name for tool in tools] == ["list_tools", "call_tool", "register_tool"]
    dispatcher = mock_runner_cls.call_args.kwargs["dispatcher"]
    assert dispatcher.ctx.allow_register_tool is True
    assert mock_runner_cls.return_value.run.call_args.kwargs["seed"] == 0
