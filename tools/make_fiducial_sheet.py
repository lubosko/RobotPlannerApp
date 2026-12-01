"""Print sheet with four ArUco reference markers for the plate (DICT_6X6_250, IDs 0-3).

Run with the camera environment, which has OpenCV with ArUco:

    .venv-camera\\Scripts\\python.exe tools\\make_fiducial_sheet.py

Writes an A4 PDF and PNG at 300 dpi to docs/markers/. Print at 100 % (no
"fit to page"); the 50 mm scale bar on the sheet checks the printed size.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 300
MM = DPI / 25.4
MARKER_MM = 25.0
QUIET_MM = 6.0  # white border around each marker; the detector needs it
A4_MM = (210.0, 297.0)
DICTIONARY = cv2.aruco.DICT_6X6_250
PLACES = {
    0: "vľavo hore",
    1: "vpravo hore",
    2: "vpravo dole",
    3: "vľavo dole",
}


def px(mm):
    return int(round(mm * MM))


def marker_image(marker_id):
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    side = px(MARKER_MM)
    image = cv2.aruco.generateImageMarker(dictionary, marker_id, side)
    return Image.fromarray(image).convert("L")


def font(size_mm):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, px(size_mm))
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    sheet = Image.new("L", (px(A4_MM[0]), px(A4_MM[1])), 255)
    draw = ImageDraw.Draw(sheet)
    title, label, small = font(6), font(7), font(3.5)
    draw.text((px(15), px(12)), "Referenčné značky ArUco DICT_6X6_250 – 25 mm", font=title, fill=0)
    draw.text((px(15), px(22)), "Tlačiť v mierke 100 % (bez prispôsobenia na stranu). Strih po prerušovanej čiare.", font=small, fill=0)
    cell_w, cell_h = 90.0, 105.0
    origins = {0: (15.0, 35.0), 1: (105.0, 35.0), 3: (15.0, 145.0), 2: (105.0, 145.0)}
    for marker_id, (x, y) in origins.items():
        # Dashed cut line around the marker with its quiet zone.
        box = (x + 20 - QUIET_MM, y + 10 - QUIET_MM, x + 20 + MARKER_MM + QUIET_MM, y + 10 + MARKER_MM + QUIET_MM)
        left, top, right, bottom = (px(v) for v in box)
        for start in range(left, right, px(4)):
            draw.line((start, top, min(start + px(2), right), top), fill=120, width=2)
            draw.line((start, bottom, min(start + px(2), right), bottom), fill=120, width=2)
        for start in range(top, bottom, px(4)):
            draw.line((left, start, left, min(start + px(2), bottom)), fill=120, width=2)
            draw.line((right, start, right, min(start + px(2), bottom)), fill=120, width=2)
        sheet.paste(marker_image(marker_id), (px(x + 20), px(y + 10)))
        draw.text((px(x + 20), px(y + 10 + MARKER_MM + QUIET_MM + 4)), f"ID {marker_id}", font=label, fill=0)
        draw.text((px(x + 20), px(y + 10 + MARKER_MM + QUIET_MM + 15)), f"nalepiť: {PLACES[marker_id]}", font=small, fill=0)
        draw.text((px(x + 20), px(y + 10 + MARKER_MM + QUIET_MM + 21)), "(popis nalepiť nemusíš)", font=small, fill=90)
    # Scale bar to check the print.
    y = px(270)
    draw.line((px(15), y, px(65), y), fill=0, width=4)
    for tick in range(0, 51, 10):
        draw.line((px(15 + tick), y - px(2), px(15 + tick), y + px(2)), fill=0, width=3)
    draw.text((px(70), y - px(2.5)), "50 mm – po vytlačení zmeraj; značka má mať 25 mm", font=small, fill=0)
    out = Path(__file__).resolve().parents[1] / "docs" / "markers"
    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / "aruco_6x6_250_id0-3_25mm.png", dpi=(DPI, DPI))
    sheet.convert("RGB").save(out / "aruco_6x6_250_id0-3_25mm.pdf", resolution=DPI)
    print(out)


if __name__ == "__main__":
    main()
