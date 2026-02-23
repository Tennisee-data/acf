"""Tests for parallel stage execution in PipelineRunner."""

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from orchestrator.runner import ParallelGroup, PipelineRunner
from orchestrator.state_machine import StateMachine
from schemas.pipeline_state import (
    PipelineState,
    RunStatus,
    Stage,
    StageResult,
    StageStatus,
)


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------


def _make_state(current_stage: Stage = Stage.TESTING, tmp_path: Path | None = None) -> PipelineState:
    """Create a minimal PipelineState for testing."""
    artifacts = str(tmp_path) if tmp_path else "/tmp/test-run"
    return PipelineState(
        run_id="test-run-001",
        feature_description="Add a test feature",
        status=RunStatus.RUNNING,
        current_stage=current_stage,
        project_dir="/tmp/project",
        artifacts_dir=artifacts,
    )


def _make_state_machine(state: PipelineState) -> StateMachine:
    """Create a StateMachine from a state, writing to a temp dir."""
    artifacts_dir = Path(state.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return StateMachine(state, artifacts_dir)


class _FakeRunner:
    """Thin stand-in that has enough attributes for ``_run_parallel_stages``."""

    def __init__(self):
        self.console = MagicMock()
        self.cancellation_check = None
        self.ws_callback = None
        self._current_run_id = None
        self._parallel_enabled = True
        self.plugin_registry = MagicMock()
        self.extension_loader = None

        # Record which stages ran and in what threads
        self.stage_runs: list[tuple[Stage, str]] = []
        self._lock = threading.Lock()

        # Build handlers that just record themselves
        self._handlers: dict[Stage, Any] = {}
        for s in Stage:
            self._handlers[s] = self._make_handler(s)

    def _make_handler(self, stage: Stage):
        def handler(state: PipelineState) -> tuple[bool, str | None]:
            with self._lock:
                self.stage_runs.append((stage, threading.current_thread().name))
            time.sleep(0.05)  # small delay to prove concurrency
            return True, None
        return handler

    # Methods borrowed from PipelineRunner (bind them)
    _find_parallel_group = PipelineRunner._find_parallel_group
    _run_parallel_stages = PipelineRunner._run_parallel_stages
    _print_stage_start = PipelineRunner._print_stage_start
    _send_ws_update = PipelineRunner._send_ws_update
    _run_plugins_for_stage = lambda self, *a, **kw: (True, None)
    _run_extensions_for_stage = lambda self, *a, **kw: (True, None)

    _PARALLEL_GROUPS = PipelineRunner._PARALLEL_GROUPS
    _STAGE_TO_GROUP = PipelineRunner._STAGE_TO_GROUP


# ---------------------------------------------------------------------------
# Tests: parallel group detection
# ---------------------------------------------------------------------------


class TestFindParallelGroup:
    def test_returns_group_for_member_stage(self):
        runner = _FakeRunner()
        group = runner._find_parallel_group(Stage.SECRETS_SCAN)
        assert group is not None
        assert Stage.SECRETS_SCAN in group.stages
        assert group.anchor == Stage.DOCKER_BUILD

    def test_returns_none_for_non_parallel_stage(self):
        runner = _FakeRunner()
        assert runner._find_parallel_group(Stage.TESTING) is None
        assert runner._find_parallel_group(Stage.VERIFICATION) is None

    def test_returns_none_when_parallel_disabled(self):
        runner = _FakeRunner()
        runner._parallel_enabled = False
        assert runner._find_parallel_group(Stage.SECRETS_SCAN) is None


# ---------------------------------------------------------------------------
# Tests: parallel group configuration
# ---------------------------------------------------------------------------


class TestParallelGroupConfig:
    def test_all_group_stages_are_valid_pipeline_stages(self):
        """Every stage listed in a group must be a valid Stage enum member."""
        valid_stages = set(Stage)
        for group in PipelineRunner._PARALLEL_GROUPS:
            for stage in group.stages:
                assert stage in valid_stages, f"{stage} is not a valid Stage"

    def test_anchor_is_member(self):
        """Anchor must be one of the group's stages."""
        for group in PipelineRunner._PARALLEL_GROUPS:
            assert group.anchor in group.stages

    def test_groups_are_disjoint(self):
        """No stage appears in more than one group."""
        seen: set[Stage] = set()
        for group in PipelineRunner._PARALLEL_GROUPS:
            for stage in group.stages:
                assert stage not in seen, f"{stage} appears in multiple groups"
                seen.add(stage)

    def test_lookup_covers_all_members(self):
        """_STAGE_TO_GROUP maps every member stage."""
        for group in PipelineRunner._PARALLEL_GROUPS:
            for stage in group.stages:
                assert stage in PipelineRunner._STAGE_TO_GROUP
                assert PipelineRunner._STAGE_TO_GROUP[stage] is group


# ---------------------------------------------------------------------------
# Tests: _run_parallel_stages
# ---------------------------------------------------------------------------


class TestRunParallelStages:
    def test_all_stages_in_group_execute(self, tmp_path):
        runner = _FakeRunner()
        state = _make_state(Stage.COVERAGE, tmp_path)
        sm = _make_state_machine(state)

        group = PipelineRunner._PARALLEL_GROUPS[0]  # secrets, dep_audit, docker
        ok, err = runner._run_parallel_stages(state, sm, group)

        assert ok is True
        assert err is None

        # All three stages ran
        ran_stages = {s for s, _ in runner.stage_runs}
        assert ran_stages == set(group.stages)

    def test_stages_run_concurrently(self, tmp_path):
        """Stages must execute in different threads (proving concurrency)."""
        runner = _FakeRunner()
        state = _make_state(Stage.COVERAGE, tmp_path)
        sm = _make_state_machine(state)

        group = PipelineRunner._PARALLEL_GROUPS[0]
        runner._run_parallel_stages(state, sm, group)

        threads_used = {t for _, t in runner.stage_runs}
        # With 3 stages, at least 2 distinct threads should be used
        # (main thread is not used by ThreadPoolExecutor)
        assert len(threads_used) >= 2

    def test_anchor_becomes_current_stage(self, tmp_path):
        runner = _FakeRunner()
        state = _make_state(Stage.COVERAGE, tmp_path)
        sm = _make_state_machine(state)

        group = PipelineRunner._PARALLEL_GROUPS[0]
        runner._run_parallel_stages(state, sm, group)

        assert state.current_stage == group.anchor

    def test_state_stages_marked_completed(self, tmp_path):
        runner = _FakeRunner()
        state = _make_state(Stage.COVERAGE, tmp_path)
        sm = _make_state_machine(state)

        group = PipelineRunner._PARALLEL_GROUPS[0]
        runner._run_parallel_stages(state, sm, group)

        for stage in group.stages:
            result = state.stages[stage.value]
            assert result.status == StageStatus.COMPLETED

    def test_failure_in_one_stage_fails_group(self, tmp_path):
        runner = _FakeRunner()

        def failing_handler(state):
            return False, "simulated failure"

        runner._handlers[Stage.DEPENDENCY_AUDIT] = failing_handler

        state = _make_state(Stage.COVERAGE, tmp_path)
        sm = _make_state_machine(state)

        group = PipelineRunner._PARALLEL_GROUPS[0]
        ok, err = runner._run_parallel_stages(state, sm, group)

        assert ok is False
        assert "dependency_audit" in err
        assert "simulated failure" in err

    def test_exception_in_handler_is_caught(self, tmp_path):
        runner = _FakeRunner()

        def exploding_handler(state):
            raise RuntimeError("boom")

        runner._handlers[Stage.DOCKER_BUILD] = exploding_handler

        state = _make_state(Stage.COVERAGE, tmp_path)
        sm = _make_state_machine(state)

        group = PipelineRunner._PARALLEL_GROUPS[0]
        ok, err = runner._run_parallel_stages(state, sm, group)

        assert ok is False
        assert "boom" in err

    def test_cancellation_stops_stage(self, tmp_path):
        runner = _FakeRunner()
        runner.cancellation_check = lambda: True  # always cancelled

        state = _make_state(Stage.COVERAGE, tmp_path)
        sm = _make_state_machine(state)

        group = PipelineRunner._PARALLEL_GROUPS[0]
        ok, err = runner._run_parallel_stages(state, sm, group)

        assert ok is False
        assert "Cancelled" in err


# ---------------------------------------------------------------------------
# Tests: state machine transitions from anchor stages
# ---------------------------------------------------------------------------


class TestAnchorTransitions:
    """Verify the state machine allows transitions from each anchor to the
    expected next stage in the happy path."""

    def test_docker_build_to_rollback_strategy(self, tmp_path):
        state = _make_state(Stage.DOCKER_BUILD, tmp_path)
        sm = _make_state_machine(state)
        assert sm.can_transition(Stage.ROLLBACK_STRATEGY)

    def test_config_to_docs(self, tmp_path):
        state = _make_state(Stage.CONFIG, tmp_path)
        sm = _make_state_machine(state)
        assert sm.can_transition(Stage.DOCS)

    def test_code_review_to_policy(self, tmp_path):
        state = _make_state(Stage.CODE_REVIEW, tmp_path)
        sm = _make_state_machine(state)
        assert sm.can_transition(Stage.POLICY)


# ---------------------------------------------------------------------------
# Tests: ParallelGroup dataclass
# ---------------------------------------------------------------------------


class TestParallelGroupDataclass:
    def test_frozen(self):
        g = ParallelGroup(stages=(Stage.DOCS, Stage.CODE_REVIEW), anchor=Stage.CODE_REVIEW)
        with pytest.raises(AttributeError):
            g.anchor = Stage.DOCS

    def test_equality(self):
        g1 = ParallelGroup(stages=(Stage.DOCS,), anchor=Stage.DOCS)
        g2 = ParallelGroup(stages=(Stage.DOCS,), anchor=Stage.DOCS)
        assert g1 == g2
