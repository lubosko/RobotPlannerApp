# SPDX-License-Identifier: Apache-2.0
"""Small PNG encoder and integrity reader for 8-bit RGB and grey images."""

import struct
import zlib
from pathlib import Path

import numpy as np

SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def write_png(path, image):
    image = np.asarray(image)
    if image.dtype != np.uint8 or not (image.ndim == 2 or image.ndim == 3 and image.shape[2] == 3):
        raise ValueError("PNG input must be uint8 grey or RGB")
    height, width = image.shape[:2]
    if not width or not height:
        raise ValueError("PNG dimensions must be positive")
    kind = 2 if image.ndim == 3 else 0
    rows = b"".join(b"\0" + row.tobytes() for row in image)
    data = SIGNATURE + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, kind, 0, 0, 0))
    if kind == 2:
        data += _chunk(b"sRGB", b"\0")
    Path(path).write_bytes(data + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(b"IEND", b""))


def read_png(path):
    """Read and check noninterlaced 8-bit RGB/grey, including all five filters."""
    data = Path(path).read_bytes()
    if not data.startswith(SIGNATURE):
        raise ValueError("Invalid PNG signature")
    offset, compressed, header, ended = 8, bytearray(), None, False
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("Truncated PNG chunk")
        size = struct.unpack_from(">I", data, offset)[0]
        kind = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + size]
        if offset + size + 12 > len(data) or zlib.crc32(kind + body) != struct.unpack_from(">I", data, offset + 8 + size)[0]:
            raise ValueError("PNG chunk checksum mismatch")
        if header is None and kind != b"IHDR":
            raise ValueError("PNG header must come first")
        if kind == b"IHDR":
            if header is not None or size != 13:
                raise ValueError("Invalid PNG header")
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            compressed.extend(body)
        elif kind == b"IEND":
            if size or offset + 12 != len(data):
                raise ValueError("Invalid PNG end")
            ended = True
            break
        elif kind[0] & 32 == 0:
            raise ValueError("Unsupported critical PNG chunk")
        offset += size + 12
    if not ended or header is None:
        raise ValueError("Incomplete PNG")
    width, height, bits, kind, compression, filtering, interlace = header
    if not width or not height or bits != 8 or kind not in (0, 2) or compression or filtering or interlace:
        raise ValueError("Expected noninterlaced 8-bit grey or RGB PNG")
    channels = 3 if kind == 2 else 1
    stride = width * channels
    expected = height * (stride + 1)
    decoder = zlib.decompressobj()
    raw = decoder.decompress(compressed, expected + 1)
    if len(raw) != expected or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid PNG data size")
    rows = np.frombuffer(raw, np.uint8).reshape(height, stride + 1)
    output = np.empty((height, stride), dtype=np.uint8)
    for y, row in enumerate(rows):
        mode = int(row[0])
        current = row[1:].copy()
        previous = output[y - 1] if y else np.zeros(stride, np.uint8)
        if mode == 0:
            pass
        elif mode == 2:
            current = (current.astype(np.uint16) + previous).astype(np.uint8)
        elif mode in (1, 3, 4):
            # Reconstruct one channel-offset group at a time for filter 1.
            if mode == 1:
                for channel in range(channels):
                    current[channel::channels] = np.cumsum(current[channel::channels], dtype=np.uint64).astype(np.uint8)
            else:
                for x in range(stride):
                    left = int(current[x - channels]) if x >= channels else 0
                    up = int(previous[x])
                    corner = int(previous[x - channels]) if x >= channels else 0
                    if mode == 3:
                        predictor = (left + up) // 2
                    else:
                        p = left + up - corner
                        distances = (abs(p - left), abs(p - up), abs(p - corner))
                        predictor = (left, up, corner)[distances.index(min(distances))]
                    current[x] = (int(current[x]) + predictor) & 255
        else:
            raise ValueError("Unknown PNG filter")
        output[y] = current
    shape = (height, width, 3) if channels == 3 else (height, width)
    return output.reshape(shape)
