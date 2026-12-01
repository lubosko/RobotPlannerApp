# SPDX-License-Identifier: Apache-2.0
"""Errors a driver can return across the protocol boundary."""

ERROR_CODES = frozenset("""
REQUEST_INVALID SDK_MISSING DEVICE_NOT_FOUND DEVICE_AMBIGUOUS DEVICE_BUSY
DEVICE_LOST LICENCE_REQUIRED LICENCE_INVALID SETTINGS_INVALID CAPTURE_TIMEOUT
CAPTURE_FAILED ALIGNMENT_FAILED OUTPUT_INVALID INTERNAL
""".split())


class DriverError(Exception):
    def __init__(self, code, message, *, fatal=False):
        if code not in ERROR_CODES:
            raise ValueError(f"Unknown driver error code: {code}")
        super().__init__(message)
        self.code = code
        self.fatal = bool(fatal)
