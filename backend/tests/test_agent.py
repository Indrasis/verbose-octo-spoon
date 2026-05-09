"""Tests for agent behavior."""

import pytest

from app.agents.rag_agent import _extract_calculation
from app.agents.tools import calculator


def test_extract_calculation_from_message() -> None:
    """The agent can identify arithmetic work."""

    assert _extract_calculation("calculate 12 * (3 + 2)") == "12 * (3 + 2)"


def test_extract_calculation_ignores_plain_year_question() -> None:
    """The agent does not treat current-news years as calculator requests."""

    assert _extract_calculation("what is the latest AI news in 2026?") is None


def test_calculator_evaluates_safe_expression() -> None:
    """The calculator evaluates numeric expressions."""

    assert calculator("12 * (3 + 2)") == "60"


def test_calculator_rejects_non_numeric_expression() -> None:
    """The calculator rejects unsupported expressions."""

    with pytest.raises(ValueError):
        calculator("__import__('os').system('dir')")
