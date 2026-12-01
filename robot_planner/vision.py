"""Test-image teaching; validation is explicitly limited to simulation evidence."""

from io import BytesIO
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def synthetic_image() -> bytes:
    image = Image.new("RGB", (640, 480), "#e7ecef")
    draw = ImageDraw.Draw(image)
    points = []
    for i in range(96):
        angle = i * 2 * math.pi / 96
        radius = 118 if i % 8 in (0, 1, 2, 3) else 99
        points.append((320 + radius * math.cos(angle), 240 + radius * math.sin(angle)))
    draw.polygon(points, fill="#42576a")
    draw.ellipse((284, 204, 356, 276), fill="#e7ecef")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def normalize_image(data: bytes) -> bytes:
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("IMAGE_TOO_LARGE")
    with Image.open(BytesIO(data)) as source:
        if source.width * source.height > 16_000_000:
            raise ValueError("IMAGE_TOO_LARGE")
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1280, 1280))
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()


def _crop_box(roi: list[float], width: int, height: int):
    if len(roi) != 4 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in roi):
        raise ValueError("INVALID_ROI")
    x, y, crop_width, crop_height = roi
    if min(crop_width, crop_height) < 0.03 or x + crop_width > 1.000001 or y + crop_height > 1.000001:
        raise ValueError("INVALID_ROI")
    return (
        int(x * width),
        int(y * height),
        int((x + crop_width) * width),
        int((y + crop_height) * height),
    )


def descriptor(path: Path, roi: list[float]):
    with Image.open(path) as image:
        box = _crop_box(roi, image.width, image.height)
        crop = image.crop(box)
    gray = ImageOps.grayscale(crop).resize((24, 24))
    values = list(gray.get_flattened_data())
    mean = sum(values) / len(values)
    scale = max(1.0, (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5)
    return [(v - mean) / scale for v in values]


def compare(reference, candidate):
    error = sum((a - b) ** 2 for a, b in zip(reference, candidate)) / len(reference)
    return max(0.0, 1.0 - error / 2.0)


def polar_signature(
    path: Path,
    roi: list[float],
    mask=None,
    angles: int = 48,
    radii: int = 8,
    inner: float = 0.25,
):
    """Grey values of the crop on a polar grid around its centre.

    The grid runs from ``inner`` to the edge of the crop, so the signature of a
    part covers the same relative radii no matter how the part is turned.  A
    pixel outside ``mask`` (the depth foreground of the crop, indexed as
    ``mask[y][x]``) is left out.  The result is normalised like ``descriptor``,
    so a global exposure change does not matter.  ``None`` marks a sample that
    falls outside the crop or the mask.
    """

    angles = max(8, int(angles))
    radii = max(2, int(radii))
    with Image.open(path) as image:
        box = _crop_box(roi, image.width, image.height)
        gray = ImageOps.grayscale(image.crop(box))
    width, height = gray.size
    if mask is not None and (len(mask) != height or len(mask[0]) != width):
        # The mask does not line up with the crop (a rounded ROI box, a mask
        # from another window): compare without it rather than sample wrongly.
        mask = None
    centre_x, centre_y = width / 2.0 - 0.5, height / 2.0 - 0.5
    radius = 0.5 * min(width, height)
    values = []
    for ring in range(radii):
        fraction = inner + (1.0 - inner) * ring / (radii - 1)
        for step in range(angles):
            theta = 2.0 * math.pi * step / angles
            x = int(round(centre_x + fraction * radius * math.cos(theta)))
            y = int(round(centre_y + fraction * radius * math.sin(theta)))
            if not (0 <= x < width and 0 <= y < height):
                values.append(None)
                continue
            if mask is not None and not mask[y][x]:
                values.append(None)
                continue
            values.append(gray.getpixel((x, y)))
    present = [value for value in values if value is not None]
    # The exposure is normalised on the inner rings, which lie on the part for
    # both the learned sample and the candidate.  Using only the values that
    # survived the mask would make a masked and an unmasked crop of the same
    # part scale differently as soon as their masks cover different areas.
    core = [value for value in values[: max(4, (radii // 2) * angles)] if value is not None]
    basis = core if len(core) >= 4 else present
    if len(basis) < 4:
        return values
    mean = sum(basis) / len(basis)
    scale = max(1.0, (sum((value - mean) ** 2 for value in basis) / len(basis)) ** 0.5)
    return [None if value is None else (value - mean) / scale for value in values]


def compare_signatures(reference, candidate, angles: int = 48):
    """Compare two polar signatures over every circular shift of the candidate.

    A shift is a rotation of the part around its centre, so the best shift makes
    the score independent of the angle the part lies at.  Samples missing from
    either signature are ignored.
    """

    angles = max(8, int(angles))
    if not reference or len(reference) != len(candidate) or len(reference) % angles:
        return 0.0
    best = 0.0
    for shift in range(angles):
        error = 0.0
        count = 0
        for index in range(len(reference)):
            row, column = divmod(index, angles)
            other = row * angles + (column + shift) % angles
            first, second = reference[index], candidate[other]
            if first is None or second is None:
                continue
            error += (first - second) ** 2
            count += 1
        if count < 4:
            continue
        best = max(best, max(0.0, 1.0 - (error / count) / 2.0))
    return best
