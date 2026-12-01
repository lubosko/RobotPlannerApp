// How much of a window the masks hide (docs/visual_edit.md, batch 3, point 2).
//
// The page warns before Teach when the training masks cover more than half of
// the model window, and before FIND when the run-time masks cover more than
// half of the search window. The value is an estimate: overlapping masks are
// counted twice and a rotated model window is measured by its axis-aligned
// bounding box, because the warning only needs to tell "most" from "a part".

import type { ModelWindow, Rect } from "./types";

const intersection = (
  first: Rect,
  second: Rect,
): number => {
  const left = Math.max(first[0], second[0]);
  const top = Math.max(first[1], second[1]);
  const right = Math.min(first[0] + first[2], second[0] + second[2]);
  const bottom = Math.min(first[1] + first[3], second[1] + second[3]);
  if (right <= left || bottom <= top) return 0;
  return (right - left) * (bottom - top);
};

/** The share of the normalised search window covered by normalised masks. */
export function runtimeMaskCoverage(masks: Rect[], search: Rect): number {
  const area = search[2] * search[3];
  if (area <= 0) return 0;
  const covered = masks.reduce(
    (total, mask) => total + intersection(mask, search),
    0,
  );
  return Math.min(1, covered / area);
}

/** The share of the pixel model window under the pixel training masks. */
export function trainingMaskCoverage(
  masks: Rect[],
  model: ModelWindow | null,
): number {
  if (!model) return 0;
  const [width, height] = model.size_px;
  if (width <= 0 || height <= 0) return 0;
  const cosine = Math.abs(Math.cos(model.angle_rad));
  const sine = Math.abs(Math.sin(model.angle_rad));
  const boxWidth = width * cosine + height * sine;
  const boxHeight = width * sine + height * cosine;
  const box: Rect = [
    model.center_px[0] - boxWidth / 2,
    model.center_px[1] - boxHeight / 2,
    boxWidth,
    boxHeight,
  ];
  const covered = masks.reduce(
    (total, mask) => total + intersection(mask, box),
    0,
  );
  return Math.min(1, covered / (width * height));
}

/** The percentage the warning text shows; rounded up so 50.4 is never "50". */
export function coveragePercent(coverage: number): number {
  return Math.ceil(coverage * 100);
}
