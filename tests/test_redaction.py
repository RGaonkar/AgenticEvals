from agentic_evals.pipeline import _redact_text


def test_redact_text_has_marker() -> None:
    out = _redact_text("secret text")
    assert out is not None
    assert out.startswith("<redacted")
