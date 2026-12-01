"""Host checks for the bounded bracket codec."""

import unittest

from robot_planner.link_codecs import BracketSplitter, CodecError, Hello, Status, format_reply, parse_frame


HELLO = b"[1,2,7910,11,1,0,0,0]"
STATUS = b"[2,1,0,0,0,64,0,0,0,0,0,1,2,3,4,5,6;0; 1,2,3,4,5,6,0,0,0,0,0,0,0,0,0,0;]"


class CodecTests(unittest.TestCase):
    def test_apos_second_section_first_six_only(self):
        header = STATUS.split(b";", 1)[0]
        for apos in (b"text;1,2,3,4,5,6", b"0;1,2,3,4,5,6,ignored;extra;sections"):
            self.assertEqual(parse_frame(header + b";" + apos + b"]").axes, (1, 2, 3, 4, 5, 6))
        for apos in (b"0", b"0;1,2,3,4,5", b"0;nan,2,3,4,5,6"):
            with self.assertRaises(CodecError):
                parse_frame(header + b";" + apos + b"]")

    def test_controller_integer_and_sequence_bounds(self):
        self.assertEqual(parse_frame(HELLO.replace(b"7910", b"2147483647")).robot_code, 2147483647)
        self.assertEqual(parse_frame(STATUS.replace(b",0,0,0,0,0,1,2", b",0,0,2147483647,0,0,1,2")).alarm, 2147483647)
        for raw in (HELLO.replace(b"7910", b"2147483648"),
                    HELLO.replace(b",0,0,0]", b",1000000000,1,0]"),
                    STATUS.replace(b"[2,1,", b"[2,1000000000,"),
                    STATUS.replace(b"[2,1,0,", b"[2,1,1000000000,")):
            with self.assertRaises(CodecError):
                parse_frame(raw)

    def test_split_and_coalesced_frames(self):
        splitter = BracketSplitter()
        self.assertEqual(list(splitter.feed(HELLO[:7])), [])
        self.assertEqual(list(splitter.feed(HELLO[7:] + b" \r\n" + STATUS)), [HELLO, STATUS])
        self.assertIsInstance(parse_frame(HELLO), Hello)
        self.assertEqual(parse_frame(STATUS).axes, (1, 2, 3, 4, 5, 6))
        self.assertIsInstance(parse_frame(STATUS), Status)

    def test_garbage_and_oversized_frame(self):
        for raw, code in ((b"garbage", "ESTUN_INVALID_FRAME"),
                          (b"[" + b"0" * 512, "ESTUN_FRAME_TOO_LARGE"),
                          (b"[[", "ESTUN_INVALID_FRAME")):
            with self.subTest(raw=raw[:10]):
                with self.assertRaises(CodecError) as caught:
                    list(BracketSplitter().feed(raw))
                self.assertEqual(caught.exception.code, code)

    def test_nonfinite_text_fractional_integer_and_invalid_apos(self):
        for raw in (HELLO.replace(b"7910", b"nan"), HELLO.replace(b"7910", b"inf"),
                    HELLO.replace(b"7910", b"robot"), HELLO.replace(b"7910", b"7910.5"),
                    STATUS.replace(b"1,2,3,4,5,6,0", b"nan,2,3,4,5,6,0")):
            with self.subTest(raw=raw):
                with self.assertRaises(CodecError):
                    parse_frame(raw)
        self.assertEqual(parse_frame(HELLO.replace(b"7910", b"7910.0")).robot_code, 7910)

    def test_twelve_integer_bounded_reply(self):
        for raw in (format_reply(1, 2), format_reply(2, 999999999),
                    format_reply(3, 999999999, 999999999, 10)):
            self.assertLessEqual(len(raw), 80)
            values = raw[1:-1].split(b",")
            self.assertEqual(len(values), 12)
            self.assertEqual([str(int(value)).encode() for value in values], values)

    def test_parameter_shape_types_and_length_are_bounded(self):
        for parameters in ((0,) * 7, (0,) * 9, (False,) * 8, (1.5,) * 8):
            with self.assertRaisesRegex(CodecError, "ESTUN_INVALID_FRAME"):
                format_reply(3, 1, 1, 3, parameters)
        with self.assertRaisesRegex(CodecError, "ESTUN_FRAME_TOO_LARGE"):
            format_reply(3, 999999999, 999999999, 3, (999999999,) * 8)
