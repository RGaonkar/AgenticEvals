from agentic_evals.pipeline import _exact_match


def test_exact_match_is_case_and_space_insensitive() -> None:
    assert _exact_match("Hello   World", " hello world ") == 1.0


def test_exact_match_handles_missing_reference() -> None:
    assert _exact_match("hello", None) == 0.0
