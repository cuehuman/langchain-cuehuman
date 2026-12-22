"""The receipt check, against a receipt made by CueHuman's own receipt code (tests/fixtures/receipt_v1.json)."""

from __future__ import annotations

import base64
import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from langchain_cuehuman import verify_receipt

FIXTURE = json.loads((Path(__file__).parent.parent / "fixtures" / "receipt_v1.json").read_text())
REQUEST, RECEIPT, JWKS = FIXTURE["request"], FIXTURE["receipt"], FIXTURE["jwks"]


def with_changed_signature(algorithm: str) -> dict[str, Any]:
    changed = copy.deepcopy(RECEIPT)
    for entry in changed["jws"]["signatures"]:
        protected = entry["protected"]
        if json.loads(base64.urlsafe_b64decode(protected + "=" * (-len(protected) % 4)))["alg"] == algorithm:
            entry["signature"] = entry["signature"][:20] + ("A" if entry["signature"][20] != "A" else "B") + entry["signature"][21:]
    return changed


def test_a_receipt_from_cuehuman_verifies_with_both_signatures() -> None:
    """The fixture has form numbers, a non-ASCII character, an attachment and a file: the canonical JSON must agree on all of them."""
    check = verify_receipt(REQUEST, RECEIPT, jwks=JWKS)
    assert (check.valid, check.hash_matches, check.rsa, check.ml_dsa) == (True, True, "verified", "verified")
    assert check.signatures_checked == ["PS512", "ML-DSA-87"]


@pytest.mark.parametrize(
    "path, value",
    [
        (("comment",), "Approved without checking."),
        (("result", "values", "amount"), 1),
        (("human", "email"), "someone.else@example.com"),
        (("verification", "verified_at"), "2026-08-21T00:00:00.000Z"),
        (("attachments", 0, "sha512"), "cd" * 64),
    ],
)
def test_a_request_changed_after_the_fact_does_not_verify(path: tuple[Any, ...], value: Any) -> None:
    changed = copy.deepcopy(REQUEST)
    target = changed
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    check = verify_receipt(changed, RECEIPT, jwks=JWKS)
    assert (check.valid, check.hash_matches) == (False, False)


def test_expiring_links_are_not_part_of_the_receipt() -> None:
    """A download link is new on every read, so a later read of the same request must still verify."""
    later = copy.deepcopy(REQUEST)
    later["result"]["files"][0]["download_url"] = "https://files.example.com/a-newer-link"
    later["attachments"][0]["download_url"] = "https://files.example.com/a-newer-link"
    assert verify_receipt(later, RECEIPT, jwks=JWKS).valid


@pytest.mark.parametrize("algorithm, field", [("PS512", "rsa"), ("ML-DSA-87", "ml_dsa")])
def test_a_wrong_signature_makes_the_receipt_not_valid(algorithm: str, field: str) -> None:
    check = verify_receipt(REQUEST, with_changed_signature(algorithm), jwks=JWKS)
    assert check.valid is False and check.hash_matches is True
    assert getattr(check, field) == "failed"


def test_a_receipt_signed_with_unknown_keys_is_not_valid() -> None:
    strangers = {"keys": [{**key, "kid": "unknown1"} for key in JWKS["keys"]]}
    assert verify_receipt(REQUEST, RECEIPT, jwks=strangers).valid is False


def _no_ml_dsa_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """`cryptography` before 47: the module does not exist."""
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.asymmetric.mldsa", None)


def _ml_dsa_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    """`cryptography` 47, or a build on an OpenSSL without ML-DSA: the module exists and refuses the key."""
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives.asymmetric import mldsa

    def refuse(data: bytes) -> None:
        raise UnsupportedAlgorithm("ML-DSA-87 is not supported by this backend.")

    monkeypatch.setattr(mldsa.MLDSA87PublicKey, "from_public_bytes", refuse)


@pytest.mark.parametrize("make_unavailable", [_no_ml_dsa_module, _ml_dsa_unsupported])
def test_where_ml_dsa_cannot_be_checked_the_receipt_passes_on_hash_and_rsa_and_says_so(make_unavailable: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Greg's decision of 2026-12-22: pass, and state plainly that the second signature was not checked."""
    make_unavailable(monkeypatch)

    check = verify_receipt(REQUEST, RECEIPT, jwks=JWKS)
    assert (check.valid, check.rsa, check.ml_dsa, check.signatures_checked) == (True, "verified", "not_checked", ["PS512"])
    assert "the second signature (ML-DSA-87) was not checked" in str(check)

    # The RSA signature still has to hold.
    assert verify_receipt(REQUEST, with_changed_signature("PS512"), jwks=JWKS).valid is False


def test_an_unanswered_request_has_no_valid_receipt() -> None:
    assert verify_receipt({**REQUEST, "receipt_hash": None}, RECEIPT, jwks=JWKS).valid is False
