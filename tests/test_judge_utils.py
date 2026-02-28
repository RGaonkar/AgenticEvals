from agentic_evals.judges.trajectory import _normalize_text


def test_normalize_text_compacts_whitespace_and_case() -> None:
    assert _normalize_text("  Hello   WORLD ") == "hello world"
