"""Bounded ASCII bracket frames for RobotPlanner.Link.v2."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import re

from .robot_link import RobotLinkError


class CodecError(RobotLinkError):
    def __init__(self, code, raw=b""):
        super().__init__(code)
        self.raw = raw.decode("ascii", errors="replace") if isinstance(raw, bytes) else raw


class BracketSplitter:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, chunk):
        """Yield complete frames; retain only an incomplete bounded frame."""
        for byte in chunk:
            if not self.buffer:
                if byte in b" \r\n":
                    continue
                if byte != ord("["):
                    raise CodecError("ESTUN_INVALID_FRAME", bytes([byte]))
            elif byte == ord("["):
                raise CodecError("ESTUN_INVALID_FRAME", bytes(self.buffer) + b"[")
            self.buffer.append(byte)
            if len(self.buffer) > 512:
                raise CodecError("ESTUN_FRAME_TOO_LARGE", bytes(self.buffer))
            if byte == ord("]"):
                raw = bytes(self.buffer)
                self.buffer.clear()
                yield raw


def _numeric(token, integer=False):
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", token):
        raise ValueError("Invalid numeric field")
    try:
        value = Decimal(token)
    except InvalidOperation as error:
        raise ValueError("Invalid numeric field") from error
    if not value.is_finite() or (integer and value != value.to_integral_value()):
        raise ValueError("Invalid numeric field")
    if integer:
        # Bound integers before converting potentially enormous exponents.
        if abs(value) > 2_147_483_647:
            raise ValueError("Integer field out of range")
        return int(value)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite numeric field")
    return value


@dataclass(frozen=True)
class Hello:
    protocol: int
    robot_code: int
    program_rev: int
    features: int
    last_cmd_seq: int
    last_result: int
    last_detail: int


@dataclass(frozen=True)
class Status:
    poll_seq: int
    last_cmd_seq: int
    last_result: int
    last_detail: int
    valid: int
    state: int
    mode: int
    alarm: int
    tool: int
    dout: int
    pose: tuple
    axes: tuple | None


def parse_frame(raw):
    try:
        if len(raw) > 512:
            raise CodecError("ESTUN_FRAME_TOO_LARGE", raw)
        text = raw.decode("ascii") if isinstance(raw, bytes) else raw
        if not text.startswith("[") or not text.endswith("]"):
            raise ValueError("Missing brackets")
        numeric, separator, apos = text[1:-1].partition(";")
        tokens = numeric.split(",")
        kind = _numeric(tokens[0], True)
        if kind == 1 and len(tokens) == 8 and not separator:
            values = [_numeric(token, True) for token in tokens[1:]]
            if values[3] < 0 or not 0 <= values[4] <= 999_999_999 or values[5] not in range(4):
                raise ValueError("Invalid HELLO fields")
            return Hello(*values)
        if kind != 2 or len(tokens) != 17 or not separator:
            raise ValueError("Invalid frame shape")
        values = [_numeric(token, True) for token in tokens[1:11]]
        if not 1 <= values[0] <= 999_999_999 or not 0 <= values[1] <= 999_999_999 or values[2] not in range(4) or not 0 <= values[4] <= 127:
            raise ValueError("Invalid STATUS fields")
        pose = tuple(_numeric(token) for token in tokens[11:])
        axes = None
        if values[4] & 64:
            sections = apos.split(";")
            if len(sections) < 2:
                raise ValueError("Invalid APOS sections")
            axis_values = [_numeric(token.strip()) for token in sections[1].split(",")[:6]]
            if len(axis_values) < 6:
                raise ValueError("Missing APOS axes")
            axes = tuple(axis_values[:6])
        return Status(*values, pose, axes)
    except (ValueError, UnicodeError, IndexError, OverflowError) as error:
        raise CodecError("ESTUN_INVALID_FRAME", raw) from error


def format_reply(kind, echo, cmd_seq=0, skill=0, parameters=(0,) * 8):
    if not isinstance(parameters, (tuple, list)) or len(parameters) != 8:
        raise CodecError("ESTUN_INVALID_FRAME")
    fields = [kind, echo, cmd_seq, skill] + list(parameters)
    if any(type(value) is not int for value in fields):
        raise CodecError("ESTUN_INVALID_FRAME")
    raw = ("[" + ",".join(map(str, fields)) + "]").encode("ascii")
    if len(raw) > 80:
        raise CodecError("ESTUN_FRAME_TOO_LARGE", raw)
    return raw
