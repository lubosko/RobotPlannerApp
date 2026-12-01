# SPDX-License-Identifier: Apache-2.0
"""Optional Ed25519 licence verification; no private keys are stored here."""

import base64
from datetime import date, datetime, timezone
import json
from pathlib import Path

from .errors import DriverError


def canonical_payload(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def verify_licence(folder, product, serial, public_keys):
    """Return a verified matching payload; keys are raw Ed25519 public bytes.

    Other products/serials are ignored. Any valid matching licence suffices;
    matching files that all fail verification produce LICENCE_INVALID.
    """
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as error:
        raise DriverError("LICENCE_INVALID", f"The optional cryptography package is missing or cannot be loaded: {error}") from error
    candidates = []
    try:
        for path in sorted(Path(folder).glob("*.rpplicense")):
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
                payload = document["payload"]
                if payload.get("product") == product and payload.get("serial") == serial:
                    candidates.append(document)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue
    except OSError as error:
        raise DriverError("LICENCE_INVALID", f"Cannot read licence folder: {error}") from error
    if not candidates:
        raise DriverError("LICENCE_REQUIRED", "No licence for this product and serial")
    reasons = []
    for document in candidates:
        try:
            if type(document["licence"]) is not int or document["licence"] != 1:
                raise ValueError("Unsupported licence format")
            payload = document["payload"]
            key = public_keys[document["key_id"]]
            if isinstance(key, bytes):
                key = Ed25519PublicKey.from_public_bytes(key)
            if not isinstance(key, Ed25519PublicKey):
                raise ValueError("Expected an Ed25519 public key")
            signature = base64.b64decode(document["signature"], validate=True)
            key.verify(signature, canonical_payload(payload))
            if payload["product"] != product or payload["serial"] != serial:
                raise ValueError("Licence identity mismatch")
            if not isinstance(payload["customer"], str) or not isinstance(payload["features"], list) or any(not isinstance(v, str) for v in payload["features"]):
                raise ValueError("Invalid customer or features")
            date.fromisoformat(payload["issued"])
            expires = payload["expires"]
            if expires is not None and date.fromisoformat(expires) < datetime.now(timezone.utc).date():
                raise ValueError("Licence has expired")
            return payload
        except Exception as error:
            reasons.append(f"{type(error).__name__}: {error}")
    raise DriverError("LICENCE_INVALID", "No valid matching licence: " + "; ".join(reasons))
