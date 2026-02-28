from agentic_evals.datasets.browsecomp import decrypt_with_canary


def _encrypt_for_test(text: str, canary: str) -> str:
    import base64
    import hashlib

    key = hashlib.sha256(canary.encode("utf-8")).digest()
    raw = text.encode("utf-8")
    encrypted = bytes(byte ^ key[i % len(key)] for i, byte in enumerate(raw))
    return base64.b64encode(encrypted).decode("utf-8")


def test_decrypt_with_canary_roundtrip() -> None:
    canary = "browsecomp:123e4567-e89b-12d3-a456-426614174000"
    plain = "What is 2+2?"
    encrypted = _encrypt_for_test(plain, canary)
    assert decrypt_with_canary(encrypted, canary) == plain
