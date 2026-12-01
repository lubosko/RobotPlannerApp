// The detection-region picker of the cell poses tab (T-046).
//
// The operator draws the region of `inspect_a` or `inspect_b` on a live camera
// image instead of typing four fractions. The numbers stay in the settings
// draft (`useSettings().cell`), so the existing Save cell profile button is
// still the only way the region reaches the server; the trial below only asks
// the server what it would find and writes nothing.
//
// Sources:
// - `/teaching/capture?source=camera` (robot_planner/api.py): `asset_id`, `url`
//   and `capture.color.width/height` plus `capture.projection_intrinsic.fx/fy`.
// - `/teaching/detect/{asset_id}` (same file): the result of
//   `robot_planner/rgbd.py::detect_parts` with the region drawn here, or the
//   saved one when no region is sent.
//
// The image is valid for this pose only after "Move to pose". The last pose
// check is shown as a warning, but it never blocks the capture.

import { useEffect, useRef, useState } from "react";
import { Alert, Button, Stack, Typography } from "@mui/material";
import { PhotoCamera, PlayArrow } from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { api } from "../api";
import {
  drawRect,
  moveRect,
  rectFromRegion,
  rectToRegion,
  regionSizeMm,
  resizeRect,
  type Corner,
  type Point,
  type Rect,
  type Region,
} from "./regionGeometry";

// The fields of `detect_parts` the image and the line below it use. Everything
// is optional on read: an older server may not answer every key.
type DetectionCandidate = {
  centroid_px?: number[];
  bbox_px?: number[];
  // The fitted rectangle's four corners in image pixels, in order around it
  // (T-049). Older servers answer no outline; the box is then the fallback.
  outline_px?: number[][];
};

// A part the region does not select (T-047): its box, pick point and footprint
// in image pixels. `detect_parts` keeps it out of the candidates and reports it
// only as a count, so the picker draws it grey to show which object that is.
// Since T-049 it also carries the fitted outline.
type DetectionOutsideObject = {
  bbox_px?: number[];
  centroid_px?: number[];
  footprint_m?: number[];
  outline_px?: number[][];
};

// A leftover blob inside the region that belongs to no part (T-047): drawn red
// with its area and height, because the operator has to remove it or shrink the
// region around it when the scene is uncertain.
type DetectionBlob = {
  bbox_px?: number[];
  pixels?: number;
  area_mm2?: number;
  max_height_mm?: number;
  over_limit?: boolean;
};

type DetectionTrial = {
  plane_depth_m?: number;
  analysis_region?: number[];
  candidates?: DetectionCandidate[];
  outside_region_count?: number;
  outside_objects?: DetectionOutsideObject[];
  uncertain?: boolean;
  empty_confirmed?: boolean;
  unassigned_scene_pixels?: number;
  largest_unassigned_blob_pixels?: number;
  unassigned_blobs?: DetectionBlob[];
  unassigned_blob_limit_pixels?: number;
  unassigned_area_limit_pixels?: number;
  region_margin_mm?: number;
  // Leftover blobs excused as pieces of a detected object (T-048, T-049).
  fragment_count?: number;
};

// One pointer drag. The rectangle is committed to the draft on every move, so
// the number fields and the millimetre size follow the pointer.
type Drag =
  | { kind: "draw"; pointerId: number; anchor: Point }
  | { kind: "move"; pointerId: number; start: Point; origin: Rect }
  | {
      kind: "resize";
      pointerId: number;
      corner: Corner;
      origin: Rect;
    };

const CORNERS: Corner[] = ["nw", "ne", "sw", "se"];
const FALLBACK_MARGIN_MM = 60;
// A leftover blob can be a handful of pixels, which would be invisible under a
// border. Every overlay box is therefore anchored at its centre and never
// shrinks below this size around it (T-047). CSS `max()` mixes the percentage
// of the true box with this pixel floor.
const MIN_OVERLAY_PX = 8;

function overlayBox(bbox: number[], imageWidth: number, imageHeight: number) {
  const [x, y, width, height] = bbox;
  return {
    left: `${((x + width / 2) / imageWidth) * 100}%`,
    top: `${((y + height / 2) / imageHeight) * 100}%`,
    width: `max(${(width / imageWidth) * 100}%, ${MIN_OVERLAY_PX}px)`,
    height: `max(${(height / imageHeight) * 100}%, ${MIN_OVERLAY_PX}px)`,
  };
}

// The outline polygon of one part in image pixels (T-049). The fitted rectangle
// is what the detector measures, so a part lying at an angle is drawn as it
// lies instead of as the much larger axis-aligned box. An older server answers
// no outline, and then the box is the fallback. Null means nothing to draw.
function outlinePoints(
  outline: number[][] | undefined,
  bbox: number[] | undefined,
): string | null {
  if (
    Array.isArray(outline) &&
    outline.length === 4 &&
    outline.every(
      (corner) =>
        Array.isArray(corner) &&
        corner.length === 2 &&
        corner.every((value) => Number.isFinite(Number(value))),
    )
  ) {
    return outline
      .map((corner) => `${Number(corner[0])},${Number(corner[1])}`)
      .join(" ");
  }
  if (Array.isArray(bbox) && bbox.length === 4) {
    const [x, y, width, height] = bbox;
    return `${x},${y} ${x + width},${y} ${x + width},${y + height} ${x},${y + height}`;
  }
  return null;
}

export type RegionPickerProps = {
  // Only the two inspection poses carry a detection region.
  poseKey: "inspect_a" | "inspect_b";
  // The region in the settings draft. Null means the four values are not a
  // rectangle the server would accept.
  region: Region | null;
  // Empty for a new, unsaved cell: the trial needs a stored profile.
  cellProfileId: string;
  // Technician with control, no busy server and no skill running.
  canCapture: boolean;
  // `state.pose_check` of the last arrival at a taught pose.
  poseCheck: any;
  onChange: (region: Region) => void;
};

export function RegionPicker({
  poseKey,
  region,
  cellProfileId,
  canCapture,
  poseCheck,
  onChange,
}: RegionPickerProps) {
  const { t } = useTranslation();
  const [asset, setAsset] = useState<any>(null);
  const [trial, setTrial] = useState<DetectionTrial | null>(null);
  // The region the shown trial was run with, so a later drag can say that the
  // result belongs to the previous rectangle instead of passing it off as the
  // current one.
  const [trialRegion, setTrialRegion] = useState<Region | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [detecting, setDetecting] = useState(false);
  const imageRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<Drag | null>(null);
  // The trial result is computed with the camera-to-base transform of the
  // profile that is saved now, so a different profile invalidates it even
  // though the image itself still belongs to this pose.
  const profileRef = useRef(cellProfileId);
  useEffect(() => {
    if (profileRef.current === cellProfileId) return;
    profileRef.current = cellProfileId;
    setTrial(null);
    setTrialRegion(null);
    setMessage(null);
  }, [cellProfileId]);
  const busy = capturing || detecting;

  const imageWidth = Number(asset?.capture?.color?.width) || 0;
  const imageHeight = Number(asset?.capture?.color?.height) || 0;
  const fx = Number(asset?.capture?.projection_intrinsic?.fx) || 0;
  const fy = Number(asset?.capture?.projection_intrinsic?.fy) || 0;
  const rect = region ? rectFromRegion(region) : null;
  const planeDepth = Number(trial?.plane_depth_m) || 0;
  const size =
    region && planeDepth > 0
      ? regionSizeMm(region, imageWidth, imageHeight, planeDepth, fx, fy)
      : null;
  const marginMm =
    Number(trial?.region_margin_mm) > 0
      ? Math.round(Number(trial?.region_margin_mm))
      : FALLBACK_MARGIN_MM;

  // The pose check belongs to one pose at a time; a check for another skill, a
  // check against another cell profile or an arrival outside tolerance means
  // the picture may not show this pose.
  const poseMatches =
    !!poseCheck &&
    poseCheck.skill === poseKey &&
    poseCheck.within_tolerance === true &&
    (!cellProfileId || poseCheck.cell_profile_id === cellProfileId);

  const trialStale =
    !!trial &&
    !!trialRegion &&
    (!region ||
      trialRegion[0] !== region[0] ||
      trialRegion[1] !== region[1] ||
      trialRegion[2] !== region[2] ||
      trialRegion[3] !== region[3]);

  const errorText = (error: unknown) => {
    const code = (error as Error).message || "ERROR";
    return t(code, { defaultValue: code });
  };

  // Pointer position as a fraction of the displayed image. The image fills the
  // wrapper, so its rectangle is the right box for every overlay.
  const pointFromEvent = (event: React.PointerEvent<any>): Point | null => {
    const element = imageRef.current;
    if (!element) return null;
    const bounds = element.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) return null;
    return {
      x: (event.clientX - bounds.left) / bounds.width,
      y: (event.clientY - bounds.top) / bounds.height,
    };
  };

  const detect = async (assetId: string, target: Region) => {
    if (!cellProfileId) return;
    setDetecting(true);
    setMessage(null);
    try {
      const result = await api<DetectionTrial>(
        `/teaching/detect/${encodeURIComponent(assetId)}`,
        {
          cell_profile_id: cellProfileId,
          location: poseKey,
          // The drawn region is tried before it is saved; the server accepts
          // it in the same shape the profile stores.
          region: target,
        },
      );
      setTrial(result);
      setTrialRegion(target);
    } catch (error) {
      setTrial(null);
      setTrialRegion(null);
      setMessage(t("regionTrialFailed", { error: errorText(error) }));
    } finally {
      setDetecting(false);
    }
  };

  const capture = async () => {
    if (busy) return;
    setCapturing(true);
    setMessage(null);
    // A new image invalidates the previous result and its plate distance.
    setTrial(null);
    setTrialRegion(null);
    let captured: any = null;
    try {
      captured = await api("/teaching/capture?source=camera", {});
      setAsset(captured);
    } catch (error) {
      setMessage(t("regionCaptureFailed", { error: errorText(error) }));
    } finally {
      setCapturing(false);
    }
    const width = Number(captured?.capture?.color?.width) || 0;
    const height = Number(captured?.capture?.color?.height) || 0;
    // The first trial also supplies the plate depth the millimetre size
    // needs; without a saved profile or a valid region it is skipped.
    if (!captured?.asset_id || !region || !cellProfileId) return;
    if (width > 0 && height > 0) await detect(captured.asset_id, region);
  };

  const finishDrag = (event: React.PointerEvent<HTMLElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    dragRef.current = null;
    const element = event.currentTarget;
    if (element.hasPointerCapture(event.pointerId)) {
      element.releasePointerCapture(event.pointerId);
    }
  };

  // A drag on the image that does not start on the region draws a new
  // rectangle. The draft changes on the first move, so a plain click on the
  // image leaves the region as it is.
  const beginDraw = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!asset || capturing || dragRef.current) return;
    if (event.pointerType === "mouse" && event.button !== 0) return;
    const point = pointFromEvent(event);
    if (!point) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = { kind: "draw", pointerId: event.pointerId, anchor: point };
  };

  const drawTo = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.kind !== "draw" || drag.pointerId !== event.pointerId) return;
    const point = pointFromEvent(event);
    if (!point) return;
    onChange(rectToRegion(drawRect(drag.anchor, point)));
  };

  const beginMove = (event: React.PointerEvent<HTMLDivElement>) => {
    event.stopPropagation();
    if (!region || capturing || dragRef.current) return;
    if (event.pointerType === "mouse" && event.button !== 0) return;
    const point = pointFromEvent(event);
    if (!point) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = {
      kind: "move",
      pointerId: event.pointerId,
      start: point,
      origin: rectFromRegion(region),
    };
  };

  const moveTo = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.kind !== "move" || drag.pointerId !== event.pointerId) return;
    const point = pointFromEvent(event);
    if (!point) return;
    onChange(
      rectToRegion(
        moveRect(drag.origin, {
          x: point.x - drag.start.x,
          y: point.y - drag.start.y,
        }),
      ),
    );
  };

  const beginResize = (
    corner: Corner,
    event: React.PointerEvent<HTMLSpanElement>,
  ) => {
    event.stopPropagation();
    if (!region || capturing || dragRef.current) return;
    if (event.pointerType === "mouse" && event.button !== 0) return;
    const point = pointFromEvent(event);
    if (!point) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = {
      kind: "resize",
      pointerId: event.pointerId,
      corner,
      origin: rectFromRegion(region),
    };
  };

  const resizeTo = (event: React.PointerEvent<HTMLSpanElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.kind !== "resize" || drag.pointerId !== event.pointerId) {
      return;
    }
    const point = pointFromEvent(event);
    if (!point) return;
    onChange(rectToRegion(resizeRect(drag.origin, drag.corner, point)));
  };

  return (
    <Stack gap={1}>
      {message && (
        <Alert severity="error" onClose={() => setMessage(null)}>
          {message}
        </Alert>
      )}
      <div className="region-actions">
        <Button
          variant="outlined"
          startIcon={<PhotoCamera />}
          disabled={!canCapture || busy}
          onClick={() => void capture()}
        >
          {t(capturing ? "regionCapturing" : "regionCapture")}
        </Button>
        {cellProfileId && (
          <Button
            variant="outlined"
            startIcon={<PlayArrow />}
            disabled={!canCapture || !asset || !region || busy}
            onClick={() => {
              if (asset && region) void detect(asset.asset_id, region);
            }}
          >
            {t(detecting ? "regionTrialRunning" : "regionTrial")}
          </Button>
        )}
      </div>

      {!cellProfileId && (
        <Alert severity="info">{t("regionNeedsSavedCell")}</Alert>
      )}
      {!region && (
        <Alert severity="warning">{t("regionInvalidValues")}</Alert>
      )}
      {(asset || poseCheck) && !poseMatches && (
        <Alert severity="warning">{t("regionPoseWarning")}</Alert>
      )}
      {asset && imageWidth > 0 && imageHeight > 0 ? (
        <>
          <div
            ref={imageRef}
            className="region-image"
            onPointerDown={beginDraw}
            onPointerMove={drawTo}
            onPointerUp={finishDrag}
            onPointerCancel={finishDrag}
          >
            <img
              src={asset.url}
              alt={t("regionCaptureAlt")}
              draggable={false}
            />
            {Array.isArray(trial?.analysis_region) &&
              trial.analysis_region.length === 4 && (
                <span
                  className="region-analysis"
                  title={t("regionAnalysisLegend", { margin: marginMm })}
                  style={{
                    left: `${trial.analysis_region[0] * 100}%`,
                    top: `${trial.analysis_region[1] * 100}%`,
                    width: `${trial.analysis_region[2] * 100}%`,
                    height: `${trial.analysis_region[3] * 100}%`,
                  }}
                />
              )}
            <svg
              className="region-outline-layer"
              viewBox={`0 0 ${imageWidth} ${imageHeight}`}
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              {(trial?.candidates ?? []).map((candidate, index) => {
                const points = outlinePoints(
                  candidate.outline_px,
                  candidate.bbox_px,
                );
                if (!points) return null;
                return (
                  <polygon
                    key={`candidate-outline-${index}`}
                    className="region-candidate-outline"
                    points={points}
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}
              {(trial?.outside_objects ?? []).map((object, index) => {
                const points = outlinePoints(
                  object.outline_px,
                  object.bbox_px,
                );
                if (!points) return null;
                return (
                  <polygon
                    key={`outside-outline-${index}`}
                    className="region-outside-outline"
                    points={points}
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}
            </svg>
            {(trial?.candidates ?? []).map((candidate, index) => {
              const centroid = candidate.centroid_px;
              if (!Array.isArray(centroid) || centroid.length !== 2) {
                return null;
              }
              return (
                <span
                  key={index}
                  className="region-candidate-marker"
                  title={t("regionCandidateTitle", { index: index + 1 })}
                  style={{
                    left: `${(centroid[0] / imageWidth) * 100}%`,
                    top: `${(centroid[1] / imageHeight) * 100}%`,
                  }}
                >
                  {index + 1}
                </span>
              );
            })}
            {(trial?.unassigned_blobs ?? []).map((blob, index) => {
              const bbox = blob.bbox_px;
              if (!Array.isArray(bbox) || bbox.length !== 4) return null;
              const area = Number(blob.area_mm2) || 0;
              const height = Number(blob.max_height_mm) || 0;
              return (
                <span
                  key={`blob-${index}`}
                  className={
                    blob.over_limit
                      ? "region-blob-box region-blob-box-over-limit"
                      : "region-blob-box"
                  }
                  style={overlayBox(bbox, imageWidth, imageHeight)}
                >
                  <span className="region-blob-label">
                    {t("regionBlobLabel", {
                      area: Math.round(area),
                      height: height.toFixed(1),
                    })}
                  </span>
                </span>
              );
            })}
            {rect && (
              <div
                className="region-box"
                style={{
                  left: `${rect.x * 100}%`,
                  top: `${rect.y * 100}%`,
                  width: `${rect.width * 100}%`,
                  height: `${rect.height * 100}%`,
                }}
                onPointerDown={beginMove}
                onPointerMove={moveTo}
                onPointerUp={finishDrag}
                onPointerCancel={finishDrag}
              >
                {CORNERS.map((corner) => (
                  <span
                    key={corner}
                    className={`region-handle region-handle-${corner}`}
                    onPointerDown={(event) => beginResize(corner, event)}
                    onPointerMove={resizeTo}
                    onPointerUp={finishDrag}
                    onPointerCancel={finishDrag}
                  />
                ))}
              </div>
            )}
          </div>
          <div className="region-legend">
            <span>
              <span className="region-swatch region-swatch-selection" />
              {t("regionSelectionLegend")}
            </span>
            {trial && (
              <span>
                <span className="region-swatch region-swatch-analysis" />
                {t("regionAnalysisLegend", { margin: marginMm })}
              </span>
            )}
            {(trial?.outside_objects?.length ?? 0) > 0 && (
              <span>
                <span className="region-swatch region-swatch-outside" />
                {t("regionOutsideLegend")}
              </span>
            )}
            {(trial?.unassigned_blobs?.length ?? 0) > 0 && (
              <span>
                <span className="region-swatch region-swatch-blob" />
                {t("regionBlobLegend")}
              </span>
            )}
          </div>
          <Typography variant="caption" color="text.secondary">
            {t("regionUseImageHint")}
          </Typography>
        </>
      ) : null}

      <Stack gap={0.5}>
        <Typography variant="caption" color="text.secondary">
          {size
            ? t("regionSize", {
                width: size.width.toFixed(1),
                height: size.height.toFixed(1),
              })
            : t("regionSizeUnknown")}
        </Typography>
        {trial ? (
          <>
            <Typography
              variant="caption"
              color={trialStale ? "warning.main" : "text.secondary"}
            >
              {t(trialStale ? "regionTrialStale" : "regionLastTrial")}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              {t("regionCandidates", {
                count: trial.candidates?.length ?? 0,
              })}
              {" · "}
              {t("regionOutside", {
                count: Number(trial.outside_region_count) || 0,
              })}
              {" · "}
              {t("regionFragments", {
                count: Number(trial.fragment_count) || 0,
              })}
            </Typography>
            <Typography
              variant="caption"
              color={trial.uncertain ? "error" : "text.secondary"}
            >
              {t(trial.uncertain ? "regionUncertain" : "regionCertain", {
                scene: Number(trial.unassigned_scene_pixels) || 0,
                sceneLimit: Number(trial.unassigned_area_limit_pixels) || 0,
                blob: Number(trial.largest_unassigned_blob_pixels) || 0,
                blobLimit: Number(trial.unassigned_blob_limit_pixels) || 0,
              })}
            </Typography>
            {trial.empty_confirmed && (
              <Typography variant="caption" color="success.main">
                {t("regionEmptyConfirmed")}
              </Typography>
            )}
          </>
        ) : (
          <Typography variant="caption" color="text.secondary">
            {detecting ? t("regionTrialRunning") : t("regionNoTrial")}
          </Typography>
        )}
        <Typography variant="caption" color="text.secondary">
          {t("regionSaveHint")}
        </Typography>
      </Stack>
    </Stack>
  );
}
