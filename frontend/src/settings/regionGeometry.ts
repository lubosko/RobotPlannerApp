// Geometry for the detection-region picker (T-046).
//
// The region is `[x, y, width, height]` as fractions of the colour image,
// exactly as the server reads it in `robot_planner/rgbd.py::_region_pixels`:
// x0 = x * width, x1 = (x + width) * width, so the rectangle must lie inside
// the image. The picker keeps the rectangle inside the image and at least
// MIN_REGION_SIZE on each side. Values written to the settings draft are
// rounded to four decimals and are numbers.

export type Region = [number, number, number, number];
export type Point = { x: number; y: number };
export type Rect = { x: number; y: number; width: number; height: number };
export type Corner = "nw" | "ne" | "sw" | "se";

export const MIN_REGION_SIZE = 0.02;

// One step is the smallest value the draft keeps, so all arithmetic that ends
// in a draft value is done in whole steps. This makes x + width <= 1 exact
// after rounding instead of depending on floating point.
const STEPS = 10_000;
const MIN_STEPS = Math.round(MIN_REGION_SIZE * STEPS);

export const clamp = (value: number, min: number, max: number): number =>
  Math.min(Math.max(value, min), max);

export const rectFromRegion = (region: Region): Rect => ({
  x: region[0],
  y: region[1],
  width: region[2],
  height: region[3],
});

// A single value on the four-decimal grid, for a number field that is typed
// instead of drawn.
export const roundRegionValue = (value: number): number =>
  Math.round(clamp(value, 0, 1) * STEPS) / STEPS;

// Snaps a rectangle to the four-decimal grid the draft stores and enforces the
// limits the server checks: inside the image, a positive size and at least
// MIN_REGION_SIZE on each side.
export const rectToRegion = (rect: Rect): Region => {
  const x = clamp(Math.round(rect.x * STEPS), 0, STEPS - MIN_STEPS);
  const y = clamp(Math.round(rect.y * STEPS), 0, STEPS - MIN_STEPS);
  const width = clamp(Math.round(rect.width * STEPS), MIN_STEPS, STEPS - x);
  const height = clamp(Math.round(rect.height * STEPS), MIN_STEPS, STEPS - y);
  return [x / STEPS, y / STEPS, width / STEPS, height / STEPS];
};

const fitRect = (rect: Rect): Rect => {
  const width = clamp(rect.width, MIN_REGION_SIZE, 1);
  const height = clamp(rect.height, MIN_REGION_SIZE, 1);
  return {
    x: clamp(rect.x, 0, 1 - width),
    y: clamp(rect.y, 0, 1 - height),
    width,
    height,
  };
};

// A new rectangle from the point the drag started at to the current point. A
// drag shorter than the minimum grows away from the anchor, so the rectangle
// keeps the minimum size without jumping to the other side.
export const drawRect = (anchor: Point, point: Point): Rect => {
  const start = { x: clamp(anchor.x, 0, 1), y: clamp(anchor.y, 0, 1) };
  const end = { x: clamp(point.x, 0, 1), y: clamp(point.y, 0, 1) };
  let left = Math.min(start.x, end.x);
  let right = Math.max(start.x, end.x);
  let top = Math.min(start.y, end.y);
  let bottom = Math.max(start.y, end.y);
  if (right - left < MIN_REGION_SIZE) {
    if (end.x < start.x) left = right - MIN_REGION_SIZE;
    else right = left + MIN_REGION_SIZE;
  }
  if (bottom - top < MIN_REGION_SIZE) {
    if (end.y < start.y) top = bottom - MIN_REGION_SIZE;
    else bottom = top + MIN_REGION_SIZE;
  }
  if (left < 0) {
    right -= left;
    left = 0;
  }
  if (right > 1) {
    left -= right - 1;
    right = 1;
  }
  if (top < 0) {
    bottom -= top;
    top = 0;
  }
  if (bottom > 1) {
    top -= bottom - 1;
    bottom = 1;
  }
  return fitRect({
    x: left,
    y: top,
    width: right - left,
    height: bottom - top,
  });
};

// The body drag: same size, moved by the pointer delta. The clamp keeps it
// inside the image, so a drag past a border stops there.
export const moveRect = (origin: Rect, delta: Point): Rect =>
  fitRect({
    x: origin.x + delta.x,
    y: origin.y + delta.y,
    width: origin.width,
    height: origin.height,
  });

// The corner drag: the opposite corner stays fixed and the dragged corner
// cannot pass it closer than the minimum size.
export const resizeRect = (origin: Rect, corner: Corner, point: Point): Rect => {
  const fixedLeft = origin.x;
  const fixedTop = origin.y;
  const fixedRight = origin.x + origin.width;
  const fixedBottom = origin.y + origin.height;
  let left = fixedLeft;
  let top = fixedTop;
  let right = fixedRight;
  let bottom = fixedBottom;
  const x = clamp(point.x, 0, 1);
  const y = clamp(point.y, 0, 1);
  switch (corner) {
    case "nw":
      left = clamp(x, 0, fixedRight - MIN_REGION_SIZE);
      top = clamp(y, 0, fixedBottom - MIN_REGION_SIZE);
      break;
    case "ne":
      right = clamp(x, fixedLeft + MIN_REGION_SIZE, 1);
      top = clamp(y, 0, fixedBottom - MIN_REGION_SIZE);
      break;
    case "sw":
      left = clamp(x, 0, fixedRight - MIN_REGION_SIZE);
      bottom = clamp(y, fixedTop + MIN_REGION_SIZE, 1);
      break;
    case "se":
      right = clamp(x, fixedLeft + MIN_REGION_SIZE, 1);
      bottom = clamp(y, fixedTop + MIN_REGION_SIZE, 1);
      break;
  }
  return fitRect({
    x: left,
    y: top,
    width: right - left,
    height: bottom - top,
  });
};

// The draft holds text when it was loaded from a profile (SettingsProvider
// types it as four strings) and numbers after a drag. A rectangle the server
// would reject reads as null, so the picker can say so instead of drawing an
// image area that does not mean anything.
export const regionFromDraft = (values: readonly unknown[]): Region | null => {
  if (!Array.isArray(values) || values.length !== 4) return null;
  const numbers = values.map((value) =>
    typeof value === "number" ? value : Number(value),
  );
  if (numbers.some((value) => !Number.isFinite(value))) return null;
  const [x, y, width, height] = numbers;
  if (x < 0 || y < 0 || width <= 0 || height <= 0) return null;
  // The tolerance matches the server's own 1.000001 margin.
  if (x + width > 1.000001 || y + height > 1.000001) return null;
  return [x, y, width, height];
};

// Size of the region on the plate, for the operator to judge it. Lens
// distortion is ignored: this is a display value, not a measurement.
export const regionSizeMm = (
  region: Region,
  imageWidth: number,
  imageHeight: number,
  planeDepthM: number,
  fx: number,
  fy: number,
): { width: number; height: number } | null => {
  if (
    !(imageWidth > 0) ||
    !(imageHeight > 0) ||
    !(planeDepthM > 0) ||
    !(fx > 0) ||
    !(fy > 0)
  ) {
    return null;
  }
  return {
    width: (region[2] * imageWidth * planeDepthM * 1000) / fx,
    height: (region[3] * imageHeight * planeDepthM * 1000) / fy,
  };
};
