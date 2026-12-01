// The image area of the Vision page (T-081).
//
// One picture carries every overlay of the edited process: the normalised search
// window, the run-time masks, the GPM model window (a rotated box in pixels), the
// training masks (pixels), the model origin and the blob seed. After FIND it
// draws each VisionResult.v1 part: its corners, its outline points, the origin
// arrow along the part angle and its number. Stage 3 draws the four corners of
// each read barcode with its text beside them.
//
// The SVG viewBox is the image's pixel size, so every number drawn here is the
// same pixel the server sent. The search window and the masks use the rectangle
// helpers of the settings region picker (settings/regionGeometry.ts).

import { useEffect, useRef, useState } from "react";
import { Alert } from "@mui/material";
import { useTranslation } from "react-i18next";
import {
  centroid,
  detectionCorners,
  panelCorners,
  pointInBox,
  polygonPoints,
  type Corners,
} from "../ai/obb";
import {
  clamp,
  drawRect,
  moveRect,
  rectFromRegion,
  rectToRegion,
  resizeRect,
  type Corner,
  type Rect as BoxRect,
} from "../settings/regionGeometry";
import type {
  ChildResult,
  ChildToolType,
  EditMode,
  ModelWindow,
  Point,
  Rect,
  VisionResult,
} from "./types";
import { isBarcodeType } from "./types";

const HANDLE_PX = 16;
const MIN_MODEL_PX = 8;
const MAX_MASKS = 10;
const CORNERS: Corner[] = ["nw", "ne", "sw", "se"];

type RegionMode = "search" | "runtime" | "train";
type WindowTarget = "model" | "child" | "color";

type Drag =
  | {
      kind: "region";
      pointerId: number;
      mode: RegionMode;
      index: number;
      action:
        | { type: "draw"; anchor: Point }
        | { type: "move"; start: Point; origin: BoxRect }
        | { type: "resize"; corner: Corner; origin: BoxRect };
      // The list the drag started from: the masks of `runtime` or `train`.
      base: Rect[];
    }
  | {
      kind: "window-draw";
      target: WindowTarget;
      pointerId: number;
      anchor: Point;
    }
  | {
      kind: "window-move";
      target: WindowTarget;
      pointerId: number;
      start: Point;
      origin: ModelWindow;
    };

const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

const pointOf = (value: unknown): Point | null =>
  Array.isArray(value) && value.length === 2 && finite(value[0]) && finite(value[1])
    ? [value[0], value[1]]
    : null;

function regionToPixels(rect: Rect, width: number, height: number): Rect {
  const x = Math.round(rect[0] * width);
  const y = Math.round(rect[1] * height);
  const w = Math.max(1, Math.round(rect[2] * width));
  const h = Math.max(1, Math.round(rect[3] * height));
  return [x, y, w, h];
}

function pixelsToRegion(
  rect: Rect,
  width: number,
  height: number,
): Rect {
  if (width <= 0 || height <= 0) return [0, 0, 1, 1];
  return [
    clamp(rect[0] / width, 0, 1),
    clamp(rect[1] / height, 0, 1),
    clamp(rect[2] / width, 0.001, 1),
    clamp(rect[3] / height, 0.001, 1),
  ];
}

function inside(rect: Rect, point: Point): boolean {
  return (
    point[0] >= rect[0] &&
    point[0] <= rect[0] + rect[2] &&
    point[1] >= rect[1] &&
    point[1] <= rect[1] + rect[3]
  );
}

function cornerHit(rect: Rect, point: Point, width: number, height: number): Corner | null {
  const toleranceX = width > 0 ? HANDLE_PX / width : 0.02;
  const toleranceY = height > 0 ? HANDLE_PX / height : 0.02;
  const places: Record<Corner, Point> = {
    nw: [rect[0], rect[1]],
    ne: [rect[0] + rect[2], rect[1]],
    sw: [rect[0], rect[1] + rect[3]],
    se: [rect[0] + rect[2], rect[1] + rect[3]],
  };
  for (const corner of CORNERS) {
    const place = places[corner];
    if (
      Math.abs(point[0] - place[0]) <= toleranceX &&
      Math.abs(point[1] - place[1]) <= toleranceY
    ) {
      return corner;
    }
  }
  return null;
}

// A run-time mask must stay inside the search window; a drag past its border is
// clipped instead of being stored outside the window.
function clipToWindow(rect: Rect, window: Rect): Rect {
  const left = Math.max(rect[0], window[0]);
  const top = Math.max(rect[1], window[1]);
  const right = Math.min(rect[0] + rect[2], window[0] + window[2]);
  const bottom = Math.min(rect[1] + rect[3], window[1] + window[3]);
  if (right - left < 0.005 || bottom - top < 0.005) {
    return window;
  }
  return rectToRegion({
    x: left,
    y: top,
    width: right - left,
    height: bottom - top,
  });
}

function outlineText(points: unknown): string | null {
  if (!Array.isArray(points)) return null;
  const pairs = points
    .map(pointOf)
    .filter((value): value is Point => value !== null);
  if (pairs.length < 2) return null;
  // GPM outline points are unordered edge samples: joined into one line they
  // zigzag across the part and hide it (seen 2026-11-23). Each point becomes a
  // zero-length segment that the round line cap draws as a dot.
  return pairs.map(([x, y]) => `M${x} ${y}h0`).join("");
}

function resultCorners(part: any): Corners | null {
  return detectionCorners(part);
}

// A child result carries the moved window in `window_px`; an incomplete value
// is not drawn rather than guessed.
function windowValue(value: unknown): ModelWindow | null {
  const raw = value as any;
  const center = pointOf(raw?.center_px);
  const size = Array.isArray(raw?.size_px) ? raw.size_px : null;
  if (
    !center ||
    !size ||
    size.length < 2 ||
    !finite(size[0]) ||
    !finite(size[1]) ||
    size[0] <= 0 ||
    size[1] <= 0 ||
    !finite(raw?.angle_rad)
  ) {
    return null;
  }
  return {
    center_px: center,
    size_px: [size[0], size[1]],
    angle_rad: raw.angle_rad,
  };
}

function childLabel(
  child: ChildResult,
  measurement: { length_mm?: number | null; length_px?: number | null } | undefined,
  fallback: string,
): string {
  if (child.type === "color_sort") {
    if (child.color_id === null || child.color_id === undefined) {
      return `${child.name ?? ""}`;
    }
    return `${child.name ?? ""}: ID ${child.color_id}`;
  }
  if (isBarcodeType(child.type)) {
    return `${child.name ?? ""}: ${child.found && child.text ? child.text : fallback}`;
  }
  if (!child.found) return `${child.name ?? ""}: ${fallback}`;
  if (measurement && finite(measurement.length_mm)) {
    return `${child.name ?? ""}: ${measurement.length_mm.toFixed(2)} mm`;
  }
  if (measurement && finite(measurement.length_px)) {
    return `${child.name ?? ""}: ${measurement.length_px.toFixed(2)} px`;
  }
  if (finite(child.length_px)) {
    return `${child.name ?? ""}: ${child.length_px.toFixed(2)} px`;
  }
  return `${child.name ?? ""}`;
}

// The short arrow of a part origin: clockwise from +x, in the image frame where
// y grows downwards (docs/VISION_TOOLS.md, VisionResult.v1).
function angleArrow(center: Point, angle: number, length: number) {
  const dx = Math.cos(angle);
  const dy = Math.sin(angle);
  const tip: Point = [center[0] + dx * length, center[1] + dy * length];
  const base: Point = [
    center[0] + dx * (length - 7),
    center[1] + dy * (length - 7),
  ];
  const nx = -dy * 4;
  const ny = dx * 4;
  return {
    line: `${center[0]},${center[1]} ${tip[0]},${tip[1]}`,
    head: `${tip[0]},${tip[1]} ${base[0] + nx},${base[1] + ny} ${base[0] - nx},${base[1] - ny}`,
  };
}

export type VisionImageProps = {
  src: string;
  imageSize: [number, number] | null;
  searchWindow: Rect;
  runtimeMasks: Rect[];
  trainingMask: Rect[];
  modelWindow: ModelWindow | null;
  childWindow: ModelWindow | null;
  childType: ChildToolType | null;
  colorArea: ModelWindow | null;
  originPx: Point | null;
  seedPx: Point | null;
  result: VisionResult | null;
  selectedPart: number | null;
  mode: EditMode;
  disabled: boolean;
  onImageSize: (size: [number, number]) => void;
  onSearchWindow: (rect: Rect) => void;
  onRuntimeMasks: (rects: Rect[]) => void;
  onTrainingMask: (rects: Rect[]) => void;
  onModelWindow: (window: ModelWindow) => void;
  onChildWindow: (window: ModelWindow) => void;
  onColorArea: (window: ModelWindow | null) => void;
  onOrigin: (point: Point | null) => void;
  onSeed: (point: Point) => void;
  onSelectPart: (index: number) => void;
};

export function VisionImage({
  src,
  imageSize,
  searchWindow,
  runtimeMasks,
  trainingMask,
  modelWindow,
  childWindow,
  childType,
  colorArea,
  originPx,
  seedPx,
  result,
  selectedPart,
  mode,
  disabled,
  onImageSize,
  onSearchWindow,
  onRuntimeMasks,
  onTrainingMask,
  onModelWindow,
  onChildWindow,
  onColorArea,
  onOrigin,
  onSeed,
  onSelectPart,
}: VisionImageProps) {
  const { t } = useTranslation();
  const wrapper = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<Drag | null>(null);
  const [broken, setBroken] = useState(false);

  useEffect(() => {
    setBroken(false);
  }, [src]);

  const width = imageSize?.[0] ?? 0;
  const height = imageSize?.[1] ?? 0;

  const pointerPx = (
    event: React.PointerEvent<HTMLDivElement>,
  ): Point | null => {
    const element = wrapper.current;
    if (!element) return null;
    const bounds = element.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) return null;
    if (width <= 0 || height <= 0) return null;
    return [
      clamp(((event.clientX - bounds.left) / bounds.width) * width, 0, width),
      clamp(((event.clientY - bounds.top) / bounds.height) * height, 0, height),
    ];
  };

  const applyRegion = (
    drag: Extract<Drag, { kind: "region" }>,
    rect: Rect,
  ) => {
    if (drag.mode === "search") {
      onSearchWindow(rect);
      return;
    }
    if (drag.mode === "runtime") {
      const next = drag.base.slice();
      next[drag.index] = clipToWindow(rect, searchWindow);
      onRuntimeMasks(next);
      return;
    }
    const next = drag.base.slice();
    next[drag.index] = regionToPixels(rect, width, height);
    onTrainingMask(next);
  };

  const beginRegion = (
    event: React.PointerEvent<HTMLDivElement>,
    normalized: Point,
    regionMode: RegionMode,
  ) => {
    const masks: Rect[] =
      regionMode === "search"
        ? [searchWindow]
        : regionMode === "runtime"
          ? runtimeMasks
          : trainingMask.map((mask) => pixelsToRegion(mask, width, height));
    let index = -1;
    let origin: BoxRect | null = null;
    // A corner is checked before the body, so a handle just outside the border
    // still resizes instead of starting a new rectangle.
    for (let position = masks.length - 1; position >= 0; position -= 1) {
      const corner = cornerHit(masks[position], normalized, width, height);
      if (corner) {
        event.currentTarget.setPointerCapture(event.pointerId);
        dragRef.current = {
          kind: "region",
          pointerId: event.pointerId,
          mode: regionMode,
          index: position,
          action: {
            type: "resize",
            corner,
            origin: rectFromRegion(masks[position]),
          },
          base: masks,
        };
        return;
      }
    }
    for (let position = masks.length - 1; position >= 0; position -= 1) {
      if (inside(masks[position], normalized)) {
        index = position;
        origin = rectFromRegion(masks[position]);
        break;
      }
    }
    // The vision service accepts at most ten run-time and ten training masks.
    if (!origin && regionMode !== "search" && masks.length >= MAX_MASKS) {
      return;
    }
    event.currentTarget.setPointerCapture(event.pointerId);
    if (origin && index >= 0) {
      dragRef.current = {
        kind: "region",
        pointerId: event.pointerId,
        mode: regionMode,
        index,
        action: {
          type: "move",
          start: normalized,
          origin,
        },
        base: masks,
      };
      return;
    }
    const anchor =
      regionMode === "runtime"
        ? ([
            clamp(normalized[0], searchWindow[0], searchWindow[0] + searchWindow[2]),
            clamp(
              normalized[1],
              searchWindow[1],
              searchWindow[1] + searchWindow[3],
            ),
          ] as Point)
        : normalized;
    dragRef.current = {
      kind: "region",
      pointerId: event.pointerId,
      mode: regionMode,
      index: regionMode === "search" ? 0 : masks.length,
      action: { type: "draw", anchor },
      base: masks,
    };
    // A single click on the image leaves the drawn rectangle alone until the
    // pointer moves, the same as the detection-region picker.
  };

  const handlePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || dragRef.current || width <= 0 || height <= 0) return;
    if (event.pointerType === "mouse" && event.button !== 0) return;
    const pointer = pointerPx(event);
    if (!pointer) return;
    const normalized: Point = [pointer[0] / width, pointer[1] / height];
    if (mode === "origin") {
      onOrigin(pointer);
      return;
    }
    if (mode === "blob") {
      onSeed(pointer);
      return;
    }
    if (mode === "model" || mode === "child" || mode === "color") {
      const target: WindowTarget =
        mode === "model" ? "model" : mode === "child" ? "child" : "color";
      const active =
        target === "model"
          ? modelWindow
          : target === "child"
            ? childWindow
            : colorArea;
      const corners = active
        ? panelCorners(active.center_px, active.size_px, active.angle_rad)
        : null;
      event.currentTarget.setPointerCapture(event.pointerId);
      if (corners && active && pointInBox(corners, pointer[0], pointer[1])) {
        dragRef.current = {
          kind: "window-move",
          target,
          pointerId: event.pointerId,
          start: pointer,
          origin: active,
        };
      } else {
        dragRef.current = {
          kind: "window-draw",
          target,
          pointerId: event.pointerId,
          anchor: pointer,
        };
      }
      return;
    }
    if (mode === "search" || mode === "runtime" || mode === "train") {
      beginRegion(event, normalized, mode);
    }
  };

  const handlePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const pointer = pointerPx(event);
    if (!pointer) return;
    const normalized: Point = [pointer[0] / width, pointer[1] / height];
    if (drag.kind === "window-draw") {
      const center: Point = [
        (drag.anchor[0] + pointer[0]) / 2,
        (drag.anchor[1] + pointer[1]) / 2,
      ];
      const window: ModelWindow = {
        center_px: center,
        size_px: [
          Math.max(MIN_MODEL_PX, Math.abs(pointer[0] - drag.anchor[0])),
          Math.max(MIN_MODEL_PX, Math.abs(pointer[1] - drag.anchor[1])),
        ],
        angle_rad: 0,
      };
      if (drag.target === "model") onModelWindow(window);
      else if (drag.target === "child") onChildWindow(window);
      else onColorArea(window);
      return;
    }
    if (drag.kind === "window-move") {
      const dx = pointer[0] - drag.start[0];
      const dy = pointer[1] - drag.start[1];
      const window: ModelWindow = {
        ...drag.origin,
        center_px: [drag.origin.center_px[0] + dx, drag.origin.center_px[1] + dy],
      };
      if (drag.target === "model") onModelWindow(window);
      else if (drag.target === "child") onChildWindow(window);
      else onColorArea(window);
      return;
    }
    if (drag.kind !== "region") return;
    if (drag.action.type === "draw") {
      const point =
        drag.mode === "runtime"
          ? ([
              clamp(normalized[0], searchWindow[0], searchWindow[0] + searchWindow[2]),
              clamp(
                normalized[1],
                searchWindow[1],
                searchWindow[1] + searchWindow[3],
              ),
            ] as Point)
          : normalized;
      applyRegion(
        drag,
        rectToRegion(
          drawRect(
            { x: drag.action.anchor[0], y: drag.action.anchor[1] },
            { x: point[0], y: point[1] },
          ),
        ),
      );
      return;
    }
    if (drag.action.type === "move") {
      applyRegion(
        drag,
        rectToRegion(
          moveRect(drag.action.origin, {
            x: normalized[0] - drag.action.start[0],
            y: normalized[1] - drag.action.start[1],
          }),
        ),
      );
      return;
    }
    applyRegion(
      drag,
      rectToRegion(
        resizeRect(drag.action.origin, drag.action.corner, {
          x: normalized[0],
          y: normalized[1],
        }),
      ),
    );
  };

  const handlePointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    dragRef.current = null;
    const element = event.currentTarget;
    if (element.hasPointerCapture(event.pointerId)) {
      element.releasePointerCapture(event.pointerId);
    }
  };

  const parts = result && Array.isArray(result.parts) ? result.parts : [];

  return (
    <div className="vision-image-wrap">
      <div
        ref={wrapper}
        className="vision-image"
        style={{
          touchAction: "none",
          cursor: mode === "none" ? "default" : "crosshair",
        }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      >
        <img
          src={src}
          alt={t("visionImageAlt")}
          draggable={false}
          onLoad={(event) => {
            const image = event.currentTarget;
            if (image.naturalWidth > 0 && image.naturalHeight > 0) {
              onImageSize([image.naturalWidth, image.naturalHeight]);
            }
          }}
          onError={() => setBroken(true)}
        />
        {!broken && width > 0 && height > 0 && (
          <svg
            className="vision-overlay"
            viewBox={`0 0 ${width} ${height}`}
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            <rect
              className="vision-search-window"
              x={searchWindow[0] * width}
              y={searchWindow[1] * height}
              width={searchWindow[2] * width}
              height={searchWindow[3] * height}
            />
            {CORNERS.map((corner) => {
              const x =
                (searchWindow[0] + (corner === "ne" || corner === "se" ? searchWindow[2] : 0)) *
                width;
              const y =
                (searchWindow[1] + (corner === "sw" || corner === "se" ? searchWindow[3] : 0)) *
                height;
              return (
                <circle
                  key={`search-${corner}`}
                  className="vision-handle"
                  cx={x}
                  cy={y}
                  r={7}
                />
              );
            })}
            {runtimeMasks.map((mask, index) => (
              <rect
                key={`runtime-${index}`}
                className="vision-runtime-mask"
                x={mask[0] * width}
                y={mask[1] * height}
                width={mask[2] * width}
                height={mask[3] * height}
              />
            ))}
            {trainingMask.map((mask, index) => (
              <rect
                key={`train-${index}`}
                className="vision-training-mask"
                x={mask[0]}
                y={mask[1]}
                width={mask[2]}
                height={mask[3]}
              />
            ))}
            {modelWindow && (
              <polygon
                className="vision-model-window"
                points={polygonPoints(
                  panelCorners(
                    modelWindow.center_px,
                    modelWindow.size_px,
                    modelWindow.angle_rad,
                  ),
                )}
              />
            )}
            {childWindow && (
              <>
                <polygon
                  className="vision-child-window"
                  points={polygonPoints(
                    panelCorners(
                      childWindow.center_px,
                      childWindow.size_px,
                      childWindow.angle_rad,
                    ),
                  )}
                />
                {childType === "edge_pair" &&
                  (() => {
                    const arrow = angleArrow(
                      childWindow.center_px,
                      childWindow.angle_rad,
                      Math.max(20, childWindow.size_px[0] / 2),
                    );
                    return (
                      <>
                        <polyline
                          className="vision-child-arrow"
                          points={arrow.line}
                        />
                        <polygon
                          className="vision-child-arrow-head"
                          points={arrow.head}
                        />
                      </>
                    );
                  })()}
              </>
            )}
            {colorArea && (
              <polygon
                className="vision-color-area"
                points={polygonPoints(
                  panelCorners(
                    colorArea.center_px,
                    colorArea.size_px,
                    colorArea.angle_rad,
                  ),
                )}
              />
            )}
            {originPx && (
              <g className="vision-origin">
                <circle cx={originPx[0]} cy={originPx[1]} r={9} />
                <line
                  x1={originPx[0] - 16}
                  y1={originPx[1]}
                  x2={originPx[0] + 16}
                  y2={originPx[1]}
                />
                <line
                  x1={originPx[0]}
                  y1={originPx[1] - 16}
                  x2={originPx[0]}
                  y2={originPx[1] + 16}
                />
              </g>
            )}
            {seedPx && (
              <g className="vision-seed">
                <circle cx={seedPx[0]} cy={seedPx[1]} r={10} />
                <line
                  x1={seedPx[0] - 18}
                  y1={seedPx[1]}
                  x2={seedPx[0] + 18}
                  y2={seedPx[1]}
                />
                <line
                  x1={seedPx[0]}
                  y1={seedPx[1] - 18}
                  x2={seedPx[0]}
                  y2={seedPx[1] + 18}
                />
              </g>
            )}
            {parts.map((part, index) => {
              const corners = resultCorners(part);
              const outline = outlineText(part.outline_px);
              const center =
                pointOf(part.center_px) ?? (corners ? centroid(corners) : null);
              const angle =
                finite(part.angle_rad) ? part.angle_rad : null;
              const arrow =
                center && angle !== null ? angleArrow(center, angle, 30) : null;
              const invalidated = !!part.invalidated;
              const className = [
                "vision-part",
                invalidated ? "invalidated" : "",
                selectedPart === index ? "selected" : "",
              ]
                .filter(Boolean)
                .join(" ");
              return (
                <g key={`part-${index}`} className={className}>
                  {corners && (
                    <polygon
                      className="vision-part-box"
                      points={polygonPoints(corners)}
                    />
                  )}
                  {outline && (
                    <path className="vision-part-outline" d={outline} />
                  )}
                  {arrow && (
                    <>
                      <polyline className="vision-part-angle" points={arrow.line} />
                      <polygon
                        className="vision-part-angle-head"
                        points={arrow.head}
                      />
                    </>
                  )}
                  {Array.isArray(part.children) &&
                    part.children.map((child: ChildResult, childIndex: number) => {
                      const moved = windowValue(child.window_px);
                      const measurement = part.measurements?.[
                        child.name ?? ""
                      ];
                      const edge1 = pointOf(child.edge1_px);
                      const edge2 = pointOf(child.edge2_px);
                      const barcode = isBarcodeType(child.type);
                      // The four corners zxing-cpp reports for the read code.
                      const codeCorners = barcode
                        ? resultCorners(child)
                        : null;
                      const codeText =
                        child.found && child.text
                          ? child.text
                          : t("visionCodeNotRead");
                      const codeLabel = codeCorners
                        ? [
                            Math.min(...codeCorners.map((point) => point[0])),
                            Math.max(
                              12,
                              Math.min(...codeCorners.map((point) => point[1])) -
                                8,
                            ),
                          ]
                        : null;
                      return (
                        <g key={`child-${index}-${childIndex}`}>
                          {moved && (
                            <polygon
                              className={
                                child.type === "color_sort"
                                  ? "vision-child-run vision-child-run-color"
                                  : barcode
                                    ? "vision-child-run vision-child-run-barcode"
                                    : "vision-child-run"
                              }
                              points={polygonPoints(
                                panelCorners(
                                  moved.center_px,
                                  moved.size_px,
                                  moved.angle_rad,
                                ),
                              )}
                            />
                          )}
                          {child.type === "edge_pair" && edge1 && edge2 && (
                            <>
                              <line
                                className="vision-edge-line"
                                x1={edge1[0]}
                                y1={edge1[1]}
                                x2={edge2[0]}
                                y2={edge2[1]}
                              />
                              <circle
                                className="vision-edge-point"
                                cx={edge1[0]}
                                cy={edge1[1]}
                                r={4}
                              />
                              <circle
                                className="vision-edge-point"
                                cx={edge2[0]}
                                cy={edge2[1]}
                                r={4}
                              />
                            </>
                          )}
                          {codeCorners && (
                            <polygon
                              className="vision-code-corners"
                              points={polygonPoints(codeCorners)}
                            />
                          )}
                          {codeCorners && codeLabel ? (
                            <text
                              className="vision-code-label"
                              x={codeLabel[0]}
                              y={codeLabel[1]}
                            >
                              {`${child.name ?? ""}: ${codeText}`}
                            </text>
                          ) : (
                            moved &&
                            barcode && (
                              <text
                                className="vision-child-label"
                                x={moved.center_px[0]}
                                y={moved.center_px[1] - 8}
                              >
                                {childLabel(
                                  child,
                                  measurement,
                                  t("visionCodeNotRead"),
                                )}
                              </text>
                            )
                          )}
                          {moved && !barcode && (
                            <text
                              className="vision-child-label"
                              x={moved.center_px[0]}
                              y={moved.center_px[1] - 8}
                            >
                              {childLabel(
                                child,
                                measurement,
                                t("visionEdgeNotFound"),
                              )}
                            </text>
                          )}
                        </g>
                      );
                    })}
                </g>
              );
            })}
          </svg>
        )}
        {!broken &&
          parts.map((part, index) => {
            const corners = resultCorners(part);
            const center =
              pointOf(part.center_px) ?? (corners ? centroid(corners) : null);
            if (!center || width <= 0 || height <= 0) return null;
            const invalidated = !!part.invalidated;
            return (
              <span
                key={`marker-${index}`}
                className={[
                  "vision-part-marker",
                  invalidated ? "invalidated" : "",
                  selectedPart === index ? "selected" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                style={{
                  left: `${(center[0] / width) * 100}%`,
                  top: `${(center[1] / height) * 100}%`,
                }}
                title={invalidated ? t("visionPartInvalidated") : undefined}
                onPointerDown={(event) => {
                  event.stopPropagation();
                  onSelectPart(index);
                }}
              >
                {invalidated ? "NG" : index + 1}
              </span>
            );
          })}
      </div>
      {broken && (
        <Alert severity="error">{t("visionImageBroken")}</Alert>
      )}
    </div>
  );
}
