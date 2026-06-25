"""Checklist tests for agent role spec files (Tasks 5-8).

These tests assert that the agent spec .md files exist and contain
the required section markers and API/CLI keywords.  An empty or
skeleton spec fails every keyword check, giving a hard guarantee that
specs are complete before shipping.
"""
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _read(rel: str) -> str:
    path = REPO_ROOT / rel
    assert path.exists(), f"Missing spec file: {path}"
    text = path.read_text()
    assert text.strip(), f"Spec file is empty: {path}"
    return text


# ---------------------------------------------------------------------------
# researcher.md
# ---------------------------------------------------------------------------


class TestResearcherSpec:
    @pytest.fixture(autouse=True)
    def content(self):
        self._text = _read("agents/researcher.md")

    def _has(self, s: str) -> bool:
        return s in self._text

    def test_required_sections(self):
        for section in ("## Goal", "## Tools", "## Inputs", "## Outputs", "## Guardrails"):
            assert self._has(section), f"researchers.md missing section: {section!r}"

    def test_api_calls_present(self):
        assert self._has("library()"), "researcher.md must reference library()"
        assert self._has("submit("), "researcher.md must reference submit("

    def test_no_forbidden_calls(self):
        # Researcher must NOT call evaluate/write_verdict/promote
        assert not self._has("api.evaluate"), "researcher must not call evaluate"
        assert not self._has("api.write_verdict"), "researcher must not call write_verdict"
        assert not self._has("api.promote"), "researcher must not call promote"

    def test_example_expressions(self):
        # At least 3 real operators used in concrete examples
        assert self._has("ts_zscore"), "researcher.md missing ts_zscore example"
        assert self._has("rank("), "researcher.md missing rank( example"
        assert self._has("returns("), "researcher.md missing returns( example"

    def test_budget_guardrail(self):
        assert self._has("n_trials"), "researcher.md must mention n_trials budget"

    def test_operators_list(self):
        for op in ("ts_mean", "ts_std", "decay_linear", "winsorize", "demean", "dollar_volume"):
            assert self._has(op), f"researcher.md missing operator {op!r} in genome list"


# ---------------------------------------------------------------------------
# monitor.md
# ---------------------------------------------------------------------------


class TestMonitorSpec:
    @pytest.fixture(autouse=True)
    def content(self):
        self._text = _read("agents/monitor.md")

    def _has(self, s: str) -> bool:
        return s in self._text

    def test_required_sections(self):
        for section in ("## Goal", "## Tools", "## Inputs", "## Outputs", "## Guardrails"):
            assert self._has(section), f"monitor.md missing section: {section!r}"

    def test_status_call(self):
        assert self._has("status("), "monitor.md must reference status("

    def test_requeue_stale(self):
        assert self._has("requeue_stale"), "monitor.md must reference requeue_stale"

    def test_results_call(self):
        assert self._has("results("), "monitor.md must reference results("

    def test_output_format_present(self):
        assert self._has("queued="), "monitor.md must show output format with queued="
        assert self._has("completed"), "monitor.md must mention completed in output"
        assert self._has("failed"), "monitor.md must mention failed in output"

    def test_no_forbidden_calls(self):
        assert not self._has("api.submit"), "monitor must not call submit"
        assert not self._has("api.evaluate"), "monitor must not call evaluate"
        assert not self._has("api.promote"), "monitor must not call promote"


# ---------------------------------------------------------------------------
# evaluator.md
# ---------------------------------------------------------------------------


class TestEvaluatorSpec:
    @pytest.fixture(autouse=True)
    def content(self):
        self._text = _read("agents/evaluator.md")

    def _has(self, s: str) -> bool:
        return s in self._text

    def test_required_sections(self):
        for section in ("## Goal", "## Tools", "## Inputs", "## Guardrails",
                        "PROMOTION BAR", "Verdict schema"):
            assert self._has(section), f"evaluator.md missing section: {section!r}"

    def test_api_calls_present(self):
        assert self._has("evaluate("), "evaluator.md must reference evaluate("
        assert self._has("write_verdict("), "evaluator.md must reference write_verdict("
        assert self._has("promote("), "evaluator.md must reference promote("

    def test_evaluate_return_keys(self):
        """All 9 keys guaranteed by api.evaluate() must appear."""
        for key in ("ic_ir_oos", "ic_mean_oos", "ic_tstat_oos",
                    "deflated_sharpe", "max_corr_to_library",
                    "ic_decay", "ic_decay_sane", "n_trials"):
            assert self._has(key), f"evaluator.md missing evaluate() key: {key!r}"

    def test_verdict_schema_keys(self):
        """contract §5.3 keys must all appear in the verdict schema block."""
        for key in ('"decision"', '"score"', '"metrics_snapshot"',
                    'ic_ir_oos', 'ic_mean_oos', 'deflated_sharpe',
                    'max_corr_to_library', '"rationale"',
                    '"suggested_next"', '"evaluated_by"', '"evaluated_at"'):
            assert self._has(key), f"evaluator.md verdict schema missing key: {key!r}"

    def test_promotion_bar_thresholds(self):
        assert self._has("deflated_sharpe > 0"), \
            "evaluator.md must state deflated_sharpe > 0 bar"
        assert self._has("max_corr_to_library < 0.5"), \
            "evaluator.md must state max_corr_to_library < 0.5 bar"
        assert self._has("ic_decay_sane"), \
            "evaluator.md must reference ic_decay_sane in promotion bar"
        assert self._has("bonferroni_t_threshold"), \
            "evaluator.md must reference bonferroni_t_threshold"

    def test_decision_values(self):
        for d in ("promote", "iterate", "reject"):
            assert self._has(d), f"evaluator.md must mention decision value {d!r}"

    def test_no_submit(self):
        assert not self._has("api.submit"), "evaluator must not call submit"


# ---------------------------------------------------------------------------
# AGENTS.md
# ---------------------------------------------------------------------------


class TestAgentsMd:
    @pytest.fixture(autouse=True)
    def content(self):
        self._text = _read("AGENTS.md")

    def _has(self, s: str) -> bool:
        return s in self._text

    def test_worker_command(self):
        assert self._has("alpha worker --workers"), \
            "AGENTS.md must show 'alpha worker --workers'"

    def test_serve_command(self):
        assert self._has("alpha serve"), "AGENTS.md must show 'alpha serve'"

    def test_role_specs_referenced(self):
        for spec in ("researcher.md", "monitor.md", "evaluator.md"):
            assert self._has(spec), f"AGENTS.md must reference {spec}"

    def test_suggested_next_loop(self):
        assert self._has("suggested_next"), \
            "AGENTS.md must describe the suggested_next feedback loop"

    def test_human_supervised_note(self):
        assert self._has("human-supervised"), \
            "AGENTS.md must include human-supervised caution"

    def test_data_setup_commands(self):
        assert self._has("alpha data fetch"), "AGENTS.md must show 'alpha data fetch'"
        assert self._has("alpha data precompute-returns"), \
            "AGENTS.md must show 'alpha data precompute-returns'"

    def test_submit_flow_described(self):
        assert self._has("submit"), "AGENTS.md must describe submit flow"

    def test_promotion_bar_mentioned(self):
        assert self._has("deflated-Sharpe"), \
            "AGENTS.md must mention deflated-Sharpe in iteration loop"
