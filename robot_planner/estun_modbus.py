"""Read-only ESTUN ModbusTCP pose and status readers."""

from __future__ import annotations

import math
import socket
import struct
import time

DEFAULT_ADDRESS_OFFSET = 0
DEFAULT_WORD_ORDER = "low_first"
DEFAULT_BYTE_ORDER = "big"


class EstunStatusError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _validate(host, port, timeout, address, count):
    if (not host or not 1 <= port <= 65535 or not 0 < timeout <= 10
            or not 0 <= address <= 65535 or not 1 <= count <= 16
            or address + count > 65536):
        raise EstunStatusError("ESTUN_MODBUS_CONFIGURATION_INVALID")


def _read_registers(connection, address, count):
    transaction_id = 0x5250
    request = struct.pack(">HHHBBHH", transaction_id, 0, 6, 1, 3, address, count)
    connection.sendall(request)
    header = _receive_exact(connection, 7)
    received_id, protocol, length, unit = struct.unpack(">HHHB", header)
    if received_id != transaction_id or protocol != 0 or unit != 1:
        raise EstunStatusError("ESTUN_MODBUS_FRAME_INVALID")
    if length == 3:
        payload = _receive_exact(connection, 2)
        if payload[0] == 0x83:
            raise EstunStatusError("ESTUN_MODBUS_EXCEPTION")
        raise EstunStatusError("ESTUN_MODBUS_FRAME_INVALID")
    if length != 3 + 2 * count:
        raise EstunStatusError("ESTUN_MODBUS_FRAME_INVALID")
    payload = _receive_exact(connection, length - 1)
    if payload[:2] != bytes((3, 2 * count)):
        raise EstunStatusError("ESTUN_MODBUS_FRAME_INVALID")
    return list(struct.unpack(">" + "H" * count, payload[2:]))


def read_holding_registers(host: str, address: int, count: int,
                           port: int = 502, timeout: float = 1.0) -> list[int]:
    """Read a bounded register range with function 03 only."""
    _validate(host, port, timeout, address, count)
    try:
        with socket.create_connection((host, port), timeout=timeout) as connection:
            connection.settimeout(timeout)
            return _read_registers(connection, address, count)
    except (OSError, TimeoutError) as error:
        raise EstunStatusError("ESTUN_MODBUS_UNAVAILABLE") from error


def decode_status_word(word: int, source: str = "modbus_unverified") -> dict:
    modes = [name for bit, name in ((0, "manual"), (1, "automatic"), (2, "remote")) if word & (1 << bit)]
    return {
        "status_word": word,
        "mode": modes[0] if len(modes) == 1 else "unknown",
        "servo_enabled": bool(word & (1 << 3)),
        "running": bool(word & (1 << 4)),
        "error_active": bool(word & (1 << 5)),
        "program_running": bool(word & (1 << 6)),
        "robot_moving": bool(word & (1 << 7)),
        "source": source,
    }


def read_status_word(host: str, port: int = 502, timeout: float = 1.0) -> dict:
    """Keep the legacy, unverified PDU address 1 for register 40004.

    Address mapping must be checked before authorizing motion.
    """
    word = read_holding_registers(host, 1, 1, port, timeout)[0]
    return decode_status_word(word, "modbus_status_address_1_unverified")


def decode_pose(raw: dict[int, int], word_order: str = DEFAULT_WORD_ORDER,
                byte_order: str = DEFAULT_BYTE_ORDER) -> dict:
    """Decode manual register numbers; units remain unverified.

    byte_order describes the bytes inside each word, independently of word_order.
    """
    if word_order not in ("low_first", "high_first") or byte_order not in ("big", "little"):
        raise EstunStatusError("ESTUN_MODBUS_CONFIGURATION_INVALID")
    try:
        values = []
        for register in range(40138, 40150, 2):
            words = [raw[register], raw[register + 1]]
            if word_order == "low_first":
                words.reverse()
            packed = b"".join(word.to_bytes(2, byte_order) for word in words)
            values.append(struct.unpack(">f", packed)[0])
        jog = raw[40133]
        status = decode_status_word(raw[40004])
    except KeyError as error:
        raise EstunStatusError("ESTUN_MODBUS_FRAME_INCOMPLETE") from error
    if not all(math.isfinite(value) for value in values):
        raise EstunStatusError("ESTUN_MODBUS_POSE_NONFINITE")
    return {"jog_system": {0: "joint", 1: "world", 2: "tool"}.get(jog, "unknown"),
            "values": values, "status": status, "raw": dict(raw), "source": "modbus_unverified"}


def read_pose(host: str, port: int = 502, timeout: float = 1.0,
              address_offset: int = DEFAULT_ADDRESS_OFFSET,
              word_order: str = DEFAULT_WORD_ORDER,
              byte_order: str = DEFAULT_BYTE_ORDER) -> dict:
    """Read on one connection; PDU = register - 40001 + address_offset.

    Function 03 only. Separate requests are not an atomic snapshot. Defaults
    follow low word first, with network byte order pending pendant comparison.
    """
    if (not isinstance(address_offset, int)
            or word_order not in ("low_first", "high_first")
            or byte_order not in ("big", "little")):
        raise EstunStatusError("ESTUN_MODBUS_CONFIGURATION_INVALID")
    ranges = ((40004, 1), (40133, 1), (40138, 12))
    for start, count in ranges:
        _validate(host, port, timeout, start - 40001 + address_offset, count)
    raw = {}
    try:
        with socket.create_connection((host, port), timeout=timeout) as connection:
            connection.settimeout(timeout)
            for index, (start, count) in enumerate(ranges):
                if index:
                    time.sleep(0.06)
                words = _read_registers(connection, start - 40001 + address_offset, count)
                raw.update((start + index, word) for index, word in enumerate(words))
    except (OSError, TimeoutError) as error:
        raise EstunStatusError("ESTUN_MODBUS_UNAVAILABLE") from error
    return decode_pose(raw, word_order, byte_order)


def _receive_exact(connection: socket.socket, count: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < count:
        chunk = connection.recv(count - len(chunks))
        if not chunk:
            raise EstunStatusError("ESTUN_MODBUS_FRAME_INCOMPLETE")
        chunks.extend(chunk)
    return bytes(chunks)
