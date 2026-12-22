"""Checking CueHuman's signed receipt of an answer.

Every answered request has a receipt: a SHA-512 hash of the request the human answered and
what they submitted, signed twice, with RSA (`PS512`) and with ML-DSA-87. Checking it shows
that the request and the answer you hold are the ones CueHuman recorded.

This needs the `receipts` extra:  pip install "langchain-cuehuman[receipts]"

    request = client.get_request(request_id)
    check = verify_receipt(request, client.get_receipt(request_id), jwks=client.get_jwks())
    if not check.valid:
        ...  # Do not act on the answer.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from ._generated import RECEIPT_V1_KEYS, RECEIPT_VERSION
from .client import DEFAULT_API_URL

VERIFIED = "verified"
FAILED = "failed"
NOT_CHECKED = "not_checked"

_INSTALL = 'The receipt check needs the `receipts` extra: pip install "langchain-cuehuman[receipts]"'


@dataclass(frozen=True)
class ReceiptCheck:
    """The result of checking a receipt. `valid` is the answer; the rest says what was checked."""

    hash_matches: bool
    """The request and answer you hold produce the hash CueHuman signed."""
    rsa: str
    """The RSA (`PS512`) signature: `verified`, `failed`, or `not_checked` when the hash did not match."""
    ml_dsa: str
    """The ML-DSA-87 signature: `verified`, `failed`, or `not_checked` when this install cannot check it."""

    @property
    def valid(self) -> bool:
        """True when the hash matches, the RSA signature is verified and the second signature did not fail."""
        return self.hash_matches and self.rsa == VERIFIED and self.ml_dsa != FAILED

    @property
    def signatures_checked(self) -> list[str]:
        return [name for name, state in (("PS512", self.rsa), ("ML-DSA-87", self.ml_dsa)) if state == VERIFIED]

    def __str__(self) -> str:
        if not self.hash_matches:
            return "Not valid: the request or the answer differs from what CueHuman recorded."
        if self.rsa != VERIFIED or self.ml_dsa == FAILED:
            return "Not valid: a signature on the receipt is wrong."
        if self.ml_dsa == NOT_CHECKED:
            return (
                "Valid. The RSA signature was checked; the second signature (ML-DSA-87) was not checked, "
                "because this install of `cryptography` cannot check it."
            )
        return "Valid. Both signatures were checked."


_REFUSED = ReceiptCheck(hash_matches=False, rsa=NOT_CHECKED, ml_dsa=NOT_CHECKED)


def _base64url(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _without(value: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in keys}


def receipt_input(request: Mapping[str, Any]) -> dict[str, Any]:
    """The values a version 1 receipt's hash covers, built from a request as the API returns it.

    Links that expire (`download_url`) and an attachment's `upload_status` are not part of it.
    """
    verification = request.get("verification") or {}
    result = request.get("result")
    if result and isinstance(result.get("files"), list):
        result = {**result, "files": [_without(file, "download_url") for file in result["files"]]}
    derived = {
        "receipt_version": RECEIPT_VERSION,
        "attachments": [_without(item, "download_url", "upload_status") for item in request.get("attachments") or []],
        "verification_method": verification.get("method"),
        "verified_contact": verification.get("verified_contact"),
        "verified_at": verification.get("verified_at"),
        "verified_ip": verification.get("verified_ip"),
        "verified_user_agent": verification.get("verified_user_agent"),
        "verification_facts": verification.get("facts"),
        "result": result,
    }
    return {key: derived[key] if key in derived else request.get(key) for key in RECEIPT_V1_KEYS}


def verify_receipt(request: Mapping[str, Any], receipt: Mapping[str, Any], *, jwks: Mapping[str, Any] | None = None) -> ReceiptCheck:
    """Checks a receipt against the request it was issued for.

    `request` is what `get_request` returned and `receipt` what `get_receipt` returned.
    `jwks` is what `get_jwks` returned; when not given, the keys are read from CueHuman.

    Where the installed `cryptography` cannot check ML-DSA-87, the result is still valid on
    the hash and the RSA signature, with `ml_dsa` set to `not_checked`: that signature was not
    looked at, so nothing is known about it. A signature that was checked and is wrong always
    makes the result not valid.
    """
    try:
        import rfc8785
        from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding, rsa
    except ImportError as error:
        raise ImportError(_INSTALL) from error
    try:
        from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PublicKey
    except ImportError:  # `cryptography` before 47, which cannot check the second signature.
        MLDSA87PublicKey = None  # type: ignore[assignment,misc]

    if not request.get("receipt_hash") or receipt.get("version") != RECEIPT_VERSION:
        return _REFUSED  # Not answered yet, or a receipt version this package does not know.

    # The hash: SHA-512 over the RFC 8785 canonical JSON of the values the receipt covers.
    digest = hashlib.sha512(rfc8785.dumps(receipt_input(request))).hexdigest()
    jws = receipt.get("jws") or {}
    signatures = jws.get("signatures") or []
    if digest != request["receipt_hash"] or digest != receipt.get("hash"):
        return _REFUSED
    if _base64url(str(jws.get("payload", ""))) != digest.encode() or len(signatures) != 2:
        return _REFUSED

    if jwks is None:
        api_url = (os.environ.get("CUEHUMAN_API_URL") or DEFAULT_API_URL).rstrip("/")
        jwks = httpx.get(f"{api_url}/.well-known/jwks.json", timeout=30.0).json()
    keys = jwks.get("keys") or []

    # Two signatures over the hash, one of each kind, each made with a key the receipt names.
    state = {"PS512": FAILED, "ML-DSA-87": FAILED}
    seen: set[str] = set()
    for entry in signatures:
        try:
            header = json.loads(_base64url(entry["protected"]))
        except (ValueError, KeyError, TypeError):
            return ReceiptCheck(hash_matches=True, rsa=FAILED, ml_dsa=FAILED)
        algorithm = header.get("alg")
        if sorted(header) != ["alg", "kid"] or algorithm not in state or algorithm in seen:
            return ReceiptCheck(hash_matches=True, rsa=FAILED, ml_dsa=FAILED)
        seen.add(algorithm)
        key = next((key for key in keys if key.get("kid") == header["kid"] and key.get("alg") == algorithm), None)
        if key is None:
            continue  # No such public key: this signature stays failed.
        signed = f"{entry['protected']}.{jws['payload']}".encode("ascii")
        try:
            signature = _base64url(entry["signature"])
            if algorithm == "PS512":
                numbers = rsa.RSAPublicNumbers(int.from_bytes(_base64url(key["e"]), "big"), int.from_bytes(_base64url(key["n"]), "big"))
                pss = padding.PSS(mgf=padding.MGF1(hashes.SHA512()), salt_length=64)
                numbers.public_key().verify(signature, signed, pss, hashes.SHA512())
            elif MLDSA87PublicKey is None:
                state[algorithm] = NOT_CHECKED
                continue
            else:
                MLDSA87PublicKey.from_public_bytes(_base64url(key["pub"])).verify(signature, signed)
        except UnsupportedAlgorithm:  # `cryptography` 47, or a build on an OpenSSL without ML-DSA.
            state[algorithm] = NOT_CHECKED if algorithm == "ML-DSA-87" else FAILED
            continue
        except (InvalidSignature, ValueError, KeyError):
            continue  # This signature stays failed.
        state[algorithm] = VERIFIED
    return ReceiptCheck(hash_matches=True, rsa=state["PS512"], ml_dsa=state["ML-DSA-87"])
