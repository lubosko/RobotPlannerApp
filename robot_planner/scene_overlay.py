"""Draw a detection result over the camera's colour image (T-071).

The assistant service and the person approving a motion in the Robot Planner
window have to look at the same picture: the colour frame, the detection
region, every detected candidate with a number and a short label, and the
point a pick would aim at.  This module is the pure drawing function behind
that picture; it reads no camera, no database and no clock, and it writes no
file.  The caller passes the frame, the candidates and the optional region,
labels and pick point, and receives PNG bytes.

Coordinates stay in the frame of the original colour image, the same frame
``rgbd.detect_parts`` reports in ``bbox_px`` and ``centroid_px``.  The drawing
is done after the image has been scaled down, so a line keeps its stated width
instead of being shrunk with the image.
"""

from __future__ import annotations

from io import BytesIO
import math
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont

# Colours are deliberately strong: they must stay distinguishable from a
# workpiece, a plate, a shadow and each other.
_REGION_COLOR = (255, 214, 0)
_CANDIDATE_COLOR = (0, 190, 0)
_CLIPPED_COLOR = (255, 140, 0)
_LABEL_BACKGROUND = (24, 24, 24)
_LABEL_COLOR = (255, 255, 255)
_PICK_COLOR = (220, 32, 32)

_FONT_SIZE = 16
_LABEL_PADDING = 4
_BOX_WIDTH = 3
_REGION_WIDTH = 1
_PICK_RADIUS = 14

_FONT_CANDIDATES = ("arial.ttf", "DejaVuSans.ttf")
_TRAILING_NUMBER = re.compile(r"(\d+)$")


def render_scene(
    color_png,
    candidates,
    *,
    region=None,
    labels=None,
    pick_px=None,
    max_width=1280,
) -> bytes:
    """Return the colour image with the detection result drawn over it.

    ``color_png`` is a file path (``pathlib.Path`` or ``str``) or the content of
    a PNG/JPEG image (``bytes``).  ``candidates`` is the list of candidate dicts
    ``rgbd.detect_parts`` returns; only ``candidate_id``, ``bbox_px`` and the
    optional ``clipped`` flag are read.  ``region`` is the normalised
    ``[x, y, width, height]`` detection window.  ``labels`` maps a candidate id
    to a short text that is drawn after the candidate's number.  ``pick_px`` is
    the ``(u, v)`` pick point in pixels of the original image.

    The image is scaled down to at most ``max_width`` pixels wide, never
    enlarged, and only then drawn on.  A candidate without a label shows its
    number alone; the number is the trailing integer of its id.  The result is
    PNG bytes.

    ``ValueError`` is raised for an image that cannot be read, ``max_width``
    below 64, a candidate box that is not four non-negative integers inside the
    image, and a region outside ``0..1``.  A pick point outside the image is not
    an error; it is simply not drawn.
    """

    if isinstance(max_width, bool) or not isinstance(max_width, int):
        raise ValueError("max_width must be an integer of at least 64")
    if max_width < 64:
        raise ValueError("max_width must be at least 64")

    image = _load_color_image(color_png)
    width, height = image.size
    scale = min(1.0, max_width / width)
    output_width = max(1, int(round(width * scale)))
    output_height = max(1, int(round(height * scale)))
    if (output_width, output_height) != (width, height):
        image = image.resize((output_width, output_height), Image.Resampling.LANCZOS)

    scale_x = output_width / width
    scale_y = output_height / height

    if labels is not None and not hasattr(labels, "get"):
        raise ValueError("labels must be a mapping of candidate id to text")

    checked = []
    for position, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise ValueError("each candidate must be a mapping")
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("candidate_id must be a non-empty string")
        box = _check_bbox(candidate.get("bbox_px"), width, height, candidate_id)
        text = str(_candidate_number(candidate_id, position))
        label = labels.get(candidate_id) if labels is not None else None
        if label is not None:
            text = f"{text}  {label}"
        checked.append(
            {
                "box": box,
                "clipped": bool(candidate.get("clipped", False)),
                "text": text,
            }
        )

    region_box = _check_region(region) if region is not None else None
    pick = _check_pick_point(pick_px) if pick_px is not None else None

    draw = ImageDraw.Draw(image)
    font = _load_font(_FONT_SIZE)

    if region_box is not None:
        left = _pixel(region_box[0] * width * scale_x, output_width)
        top = _pixel(region_box[1] * height * scale_y, output_height)
        right = _pixel((region_box[0] + region_box[2]) * width * scale_x, output_width) - 1
        bottom = _pixel((region_box[1] + region_box[3]) * height * scale_y, output_height) - 1
        right = max(left, min(right, output_width - 1))
        bottom = max(top, min(bottom, output_height - 1))
        draw.rectangle([left, top, right, bottom], outline=_REGION_COLOR, width=_REGION_WIDTH)

    for item in checked:
        x, y, box_width, box_height = item["box"]
        left = _pixel(x * scale_x, output_width)
        top = _pixel(y * scale_y, output_height)
        right = max(left, _pixel((x + box_width) * scale_x, output_width) - 1)
        bottom = max(top, _pixel((y + box_height) * scale_y, output_height) - 1)
        right = min(right, output_width - 1)
        bottom = min(bottom, output_height - 1)
        colour = _CLIPPED_COLOR if item["clipped"] else _CANDIDATE_COLOR
        draw.rectangle([left, top, right, bottom], outline=colour, width=_BOX_WIDTH)
        _draw_label(draw, font, item["text"], left, top, output_width, output_height)

    if pick is not None:
        # A pick point outside the frame is skipped rather than clamped onto
        # the border, where it would look like a real aim point.
        centre_x = int(round(pick[0] * scale_x))
        centre_y = int(round(pick[1] * scale_y))
        if 0 <= centre_x < output_width and 0 <= centre_y < output_height:
            draw.ellipse(
                [
                    centre_x - _PICK_RADIUS,
                    centre_y - _PICK_RADIUS,
                    centre_x + _PICK_RADIUS,
                    centre_y + _PICK_RADIUS,
                ],
                outline=_PICK_COLOR,
                width=2,
            )
            draw.line(
                [(centre_x - _PICK_RADIUS, centre_y), (centre_x + _PICK_RADIUS, centre_y)],
                fill=_PICK_COLOR,
                width=2,
            )
            draw.line(
                [(centre_x, centre_y - _PICK_RADIUS), (centre_x, centre_y + _PICK_RADIUS)],
                fill=_PICK_COLOR,
                width=2,
            )

    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _load_color_image(source) -> Image.Image:
    """Decode the colour frame as RGB, or raise ``ValueError``.

    A path and the file's content are both accepted.  EXIF orientation is not
    applied: the boxes arrive in the pixel frame of the decoded image, so
    turning the pixels afterwards would move them away from their parts.
    """

    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if not data:
            raise ValueError("unreadable image data")
        try:
            with Image.open(BytesIO(data)) as opened:
                return opened.convert("RGB")
        except (OSError, SyntaxError, ValueError) as exc:
            raise ValueError("unreadable image data") from exc
    if isinstance(source, (str, Path)):
        try:
            with Image.open(source) as opened:
                return opened.convert("RGB")
        except (OSError, SyntaxError, ValueError) as exc:
            raise ValueError("unreadable image data") from exc
    raise ValueError("color_png must be image bytes or a file path")


def _candidate_number(candidate_id: str, position: int) -> int:
    match = _TRAILING_NUMBER.search(candidate_id)
    if match is not None:
        return int(match.group(1))
    # An id without a number would otherwise leave the picture unlabelled;
    # fall back to the position so every candidate still has a distinct number.
    return position + 1


def _check_bbox(box, width: int, height: int, candidate_id: str) -> tuple[int, int, int, int]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"bbox_px of {candidate_id} must be four integers")
    values = []
    for value in box:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"bbox_px of {candidate_id} must be four integers")
        values.append(value)
    x, y, box_width, box_height = values
    if x < 0 or y < 0 or box_width <= 0 or box_height <= 0:
        raise ValueError(
            f"bbox_px of {candidate_id} must be non-negative with positive width and height"
        )
    if x + box_width > width or y + box_height > height:
        raise ValueError(f"bbox_px of {candidate_id} lies outside the image")
    return x, y, box_width, box_height


def _check_region(region) -> tuple[float, float, float, float]:
    if not isinstance(region, (list, tuple)) or len(region) != 4:
        raise ValueError("region must be four fractions")
    values = []
    for value in region:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("region must be four fractions")
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("region must lie within 0..1")
        values.append(value)
    x, y, box_width, box_height = values
    if x + box_width > 1.0 + 1e-9 or y + box_height > 1.0 + 1e-9:
        raise ValueError("region must lie within 0..1")
    return x, y, box_width, box_height


def _check_pick_point(pick_px) -> tuple[float, float]:
    if not isinstance(pick_px, (list, tuple)) or len(pick_px) != 2:
        raise ValueError("pick_px must be two pixel coordinates")
    values = []
    for value in pick_px:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("pick_px must be two pixel coordinates")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("pick_px must be two pixel coordinates")
        values.append(value)
    # A point outside the frame is not drawn, but it is not an error either:
    # the caller may show a pick the detector rejected.
    return values[0], values[1]


def _pixel(value: float, limit: int) -> int:
    """Round a coordinate and keep it inside ``0..limit``."""

    return max(0, min(limit, int(round(value))))


def _load_font(size: int):
    for name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_label(draw, font, text: str, box_left: int, box_top: int, width: int, height: int):
    """Draw the filled label box above the candidate, or inside it at the top.

    The text may contain Slovak letters.  If the font cannot measure or render
    it, the number alone is drawn; a missing glyph never breaks the picture.
    """

    label_text = text
    try:
        box = draw.textbbox((0, 0), label_text, font=font)
    except (OSError, ValueError, UnicodeError):
        label_text = text.split(" ", 1)[0]
        try:
            box = draw.textbbox((0, 0), label_text, font=font)
        except (OSError, ValueError, UnicodeError):
            return

    text_width = box[2] - box[0]
    text_height = box[3] - box[1]
    label_width = text_width + 2 * _LABEL_PADDING
    label_height = text_height + 2 * _LABEL_PADDING
    left = min(max(0, box_left), max(0, width - label_width))
    top = box_top - label_height
    if top < 0:
        top = box_top
    top = min(max(0, top), max(0, height - label_height))
    draw.rectangle(
        [left, top, left + label_width - 1, top + label_height - 1],
        fill=_LABEL_BACKGROUND,
    )
    try:
        draw.text(
            (left + _LABEL_PADDING - box[0], top + _LABEL_PADDING - box[1]),
            label_text,
            font=font,
            fill=_LABEL_COLOR,
        )
    except (OSError, ValueError, UnicodeError):
        # The dark box is still a readable marker of where the candidate is.
        pass
