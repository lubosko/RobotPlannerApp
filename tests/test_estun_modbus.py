"""Read-only Modbus status probe tests."""

import struct
import unittest
from unittest.mock import patch

from robot_planner.estun_modbus import EstunStatusError, read_status_word


class FakeSocket:
    def __init__(self, response):
        self.response = response
        self.sent = b""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def settimeout(self, _):
        pass

    def sendall(self, payload):
        self.sent += payload

    def recv(self, count):
        part, self.response = self.response[:count], self.response[count:]
        return part


class EstunModbusTests(unittest.TestCase):
    def test_reads_only_status_register_and_decodes_automatic_state(self):
        word = (1 << 1) | (1 << 3) | (1 << 6)
        fake = FakeSocket(struct.pack(">HHHB", 0x5250, 0, 5, 1) + b"\x03\x02" + struct.pack(">H", word))
        with patch("robot_planner.estun_modbus.socket.create_connection", return_value=fake):
            result = read_status_word("192.168.6.68")
        self.assertEqual(fake.sent, struct.pack(">HHHBBHH", 0x5250, 0, 6, 1, 3, 1, 1))
        self.assertEqual(result["mode"], "automatic")
        self.assertTrue(result["program_running"])
        self.assertFalse(result["error_active"])

    def test_rejects_invalid_or_incomplete_response(self):
        fake = FakeSocket(struct.pack(">HHHB", 0x5250, 0, 5, 1) + b"\x03\x02")
        with patch("robot_planner.estun_modbus.socket.create_connection", return_value=fake):
            with self.assertRaisesRegex(EstunStatusError, "ESTUN_MODBUS_FRAME_INCOMPLETE"):
                read_status_word("192.168.6.68")

    def test_conflicting_mode_bits_are_unknown(self):
        word = (1 << 0) | (1 << 1)
        fake = FakeSocket(struct.pack(">HHHB", 0x5250, 0, 5, 1) + b"\x03\x02" + struct.pack(">H", word))
        with patch("robot_planner.estun_modbus.socket.create_connection", return_value=fake):
            result = read_status_word("192.168.6.68")
        self.assertEqual(result["mode"], "unknown")


if __name__ == "__main__":
    unittest.main()
