// Oriented boxes for the AI vision page.
//
// A box is kept as the four corner points the server sends and reads back:
// `ai.dataset.confirm` takes a list of four [x, y] corners in crop pixels, and
// `propose_obb_labels` answers `corners_px` in the same shape. Editing the
// corner list directly means moving or rotating a box cannot change its
// polygon through a centre/size/angle round trip.

export type Corners = [number, number][];

function finitePair(point: any): boolean {
  return (
    Array.isArray(point) &&
    point.length === 2 &&
    typeof point[0] === "number" &&
    Number.isFinite(point[0]) &&
    typeof point[1] === "number" &&
    Number.isFinite(point[1])
  );
}

/** True when the value is exactly four finite [x, y] corners. */
export function isCorners(value: any): value is Corners {
  return Array.isArray(value) && value.length === 4 && value.every(finitePair);
}

export function cloneCorners(corners: Corners): Corners {
  return corners.map(([x, y]) => [x, y] as [number, number]);
}

export function centroid(corners: Corners): [number, number] {
  let sumX = 0;
  let sumY = 0;
  for (const [x, y] of corners) {
    sumX += x;
    sumY += y;
  }
  return [sumX / corners.length, sumY / corners.length];
}

export function translate(
  corners: Corners,
  dx: number,
  dy: number,
): Corners {
  return corners.map(([x, y]) => [x + dx, y + dy] as [number, number]);
}

/** Rotate a box around its own centre, in radians. */
export function rotate(corners: Corners, radians: number): Corners {
  const [cx, cy] = centroid(corners);
  const cos = Math.cos(radians);
  const sin = Math.sin(radians);
  return corners.map(([x, y]) => {
    const dx = x - cx;
    const dy = y - cy;
    return [cx + dx * cos - dy * sin, cy + dx * sin + dy * cos] as [
      number,
      number,
    ];
  });
}

/** The inside of a box, by the usual crossing test on its four corners. */
export function pointInBox(corners: Corners, x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, j = corners.length - 1; i < corners.length; j = i++) {
    const [xi, yi] = corners[i];
    const [xj, yj] = corners[j];
    if (
      yi > y !== yj > y &&
      x < ((xj - xi) * (y - yi)) / (yj - yi) + xi
    )
      inside = !inside;
  }
  return inside;
}

/** An axis-aligned square centred on `x`, `y`, used for a brand new box. */
export function squareAt(x: number, y: number, side: number): Corners {
  const half = side / 2;
  return [
    [x + half, y + half],
    [x - half, y + half],
    [x - half, y - half],
    [x + half, y - half],
  ];
}

/** Corners of a box given as centre, size and rotation. */
export function panelCorners(
  center: [number, number],
  size: [number, number],
  angle: number,
): Corners {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const [cx, cy] = center;
  const [width, height] = size;
  const alongX = (width / 2) * cos;
  const alongY = (width / 2) * sin;
  const acrossX = -(height / 2) * sin;
  const acrossY = (height / 2) * cos;
  return [
    [cx + alongX + acrossX, cy + alongY + acrossY],
    [cx - alongX + acrossX, cy - alongY + acrossY],
    [cx - alongX - acrossX, cy - alongY - acrossY],
    [cx + alongX - acrossX, cy + alongY - acrossY],
  ];
}

/**
 * The corners of one `ai.test` detection, or null when the answer carries no
 * geometry for it.
 *
 * The four corners are preferred; a centre, size and angle answer the same
 * question and are accepted so the page keeps working when the server sends
 * the box in that shape. When neither is present nothing is drawn: a box is
 * never invented at the detection's centre.
 */
export function detectionCorners(detection: any): Corners | null {
  if (!detection) return null;
  if (isCorners(detection.corners_px)) return cloneCorners(detection.corners_px);
  const center = detection.center_px;
  const size = detection.size_px;
  if (
    finitePair(center) &&
    Array.isArray(size) &&
    size.length === 2 &&
    size.every((value: any) => typeof value === "number" && Number.isFinite(value)) &&
    typeof detection.angle_rad === "number" &&
    Number.isFinite(detection.angle_rad)
  ) {
    return panelCorners(center as [number, number], size as [number, number], detection.angle_rad);
  }
  return null;
}

export function polygonPoints(corners: Corners): string {
  return corners.map(([x, y]) => `${x},${y}`).join(" ");
}
