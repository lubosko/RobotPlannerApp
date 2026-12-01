// Draft, validation and conversion helpers of the Path v1 page.
//
// The form keeps millimetres as text, exactly as the operator types them; the
// server keeps metres and whole mm/s (docs/PATH_V1.md, Data). Every length
// conversion goes through frontend/src/units.ts.

import { metresFromMm, mmText, mmValue } from "../units";
import { actionsFromProfile, pointActionsBody } from "./actions";
import type {
  PathAsset,
  PathParameters,
  PathPoint,
  PathPreview,
  PathZMode,
  TaughtCell,
} from "./types";

export const HEIGHT_MIN_MM = 0;
export const HEIGHT_MAX_MM = 200;
export const APPROACH_MIN_MM = 10;
export const APPROACH_MAX_MM = 300;
export const SPEED_MIN_MM_S = 5;
export const SPEED_MAX_MM_S = 400;
export const POINTS_MIN = 2;
export const POINTS_MAX = 200;
/** Above this depth spread the clicked point sits on an edge or a steep face. */
export const DEPTH_SPREAD_WARNING_M = 0.003;
const NAME_MAX_LENGTH = 120;

export function defaultPathParameters(): PathParameters {
  return {
    name: "",
    heightMm: String(HEIGHT_MIN_MM + 10),
    approachMm: "50",
    speed: "20",
    zMode: "plane",
  };
}

const toTriple = (value: unknown): [number, number, number] => {
  if (Array.isArray(value) && value.length === 3) {
    const numbers = value.map(Number);
    if (numbers.every((entry) => Number.isFinite(entry))) {
      return numbers as [number, number, number];
    }
  }
  return [0, 0, 0];
};

const toPixel = (value: unknown): [number, number] => {
  if (Array.isArray(value) && value.length === 2) {
    const numbers = value.map(Number);
    if (numbers.every((entry) => Number.isFinite(entry))) {
      return numbers as [number, number];
    }
  }
  return [0, 0];
};

/** A point from the answer of `paths.point_from_pixel`. */
export function pointFromPixelAnswer(answer: any, key: string): PathPoint {
  return {
    key,
    pixel_px: toPixel(answer?.pixel_px),
    surface_base_m: toTriple(answer?.surface_base_m),
    depth_spread_m:
      typeof answer?.depth_spread_m === "number" &&
      Number.isFinite(answer.depth_spread_m)
        ? answer.depth_spread_m
        : null,
    process: false,
    actions: [],
  };
}

/** A point read back from a saved path profile. */
export function pointFromProfile(raw: any, index: number): PathPoint {
  return {
    // A saved profile carries no point id; the index is unique within it.
    key: `saved-${index}`,
    pixel_px: toPixel(raw?.pixel_px),
    surface_base_m: toTriple(raw?.surface_base_m),
    depth_spread_m:
      typeof raw?.depth_spread_m === "number" &&
      Number.isFinite(raw.depth_spread_m)
        ? raw.depth_spread_m
        : null,
    process: raw?.process === true,
    // Old paths have no actions; they load as an empty list.
    actions: actionsFromProfile(raw?.actions),
  };
}

export type LoadedPath = {
  parameters: PathParameters;
  points: PathPoint[];
  taughtCell: TaughtCell;
  assetId: string;
};

/** Restores the form from a saved profile (`kind = "paths"`). */
export function pathFromProfile(profile: any): LoadedPath {
  const zMode: PathZMode = profile?.z_mode === "per_point" ? "per_point" : "plane";
  return {
    parameters: {
      name: String(profile?.name ?? ""),
      heightMm: mmText(Number(profile?.height_above_surface_m ?? 0.01)),
      approachMm: mmText(Number(profile?.approach_m ?? 0.05)),
      speed: String(profile?.speed_mm_s ?? 20),
      zMode,
    },
    points: Array.isArray(profile?.points)
      ? profile.points.map((point: any, index: number) => pointFromProfile(point, index))
      : [],
    taughtCell: {
      id: String(profile?.cell_profile_id ?? ""),
      revision:
        typeof profile?.cell_profile_revision === "number"
          ? profile.cell_profile_revision
          : null,
    },
    assetId: String(profile?.asset_id ?? ""),
  };
}

/** The body `paths.preview` and `paths.save` describe (docs/PATH_V1.md, Data). */
export function buildPathBody(
  parameters: PathParameters,
  points: PathPoint[],
  cell: TaughtCell,
  assetId: string,
) {
  return {
    cell_profile_id: cell.id,
    cell_profile_revision: cell.revision,
    asset_id: assetId,
    z_mode: parameters.zMode,
    height_above_surface_m: metresFromMm(Number(parameters.heightMm)),
    approach_m: metresFromMm(Number(parameters.approachMm)),
    speed_mm_s: Number(parameters.speed),
    points: points.map((point) => ({
      pixel_px: [...point.pixel_px],
      surface_base_m: [...point.surface_base_m],
      process: point.process,
      depth_spread_m: point.depth_spread_m,
      // An invalid action is never sent; the page refuses the command first.
      actions: pointActionsBody(point.actions),
    })),
  };
}

/**
 * The refusal the server would give for a field the operator can see is wrong,
 * as a translation key; null when the form is within the published ranges.
 */
export function validatePathGeometry(
  parameters: PathParameters,
  points: PathPoint[],
): string | null {
  const height = Number(parameters.heightMm);
  if (
    !Number.isFinite(height) ||
    height < HEIGHT_MIN_MM ||
    height > HEIGHT_MAX_MM
  ) {
    return "pathHeightInvalid";
  }
  const approach = Number(parameters.approachMm);
  if (
    !Number.isFinite(approach) ||
    approach < APPROACH_MIN_MM ||
    approach > APPROACH_MAX_MM
  ) {
    return "pathApproachInvalid";
  }
  const speed = Number(parameters.speed);
  if (
    !Number.isInteger(speed) ||
    speed < SPEED_MIN_MM_S ||
    speed > SPEED_MAX_MM_S
  ) {
    return "pathSpeedInvalid";
  }
  if (points.length < POINTS_MIN || points.length > POINTS_MAX) {
    return "pathPointsCountInvalid";
  }
  return null;
}

/** The name rule of `paths.save`; null when the name can be saved. */
export function validatePathName(parameters: PathParameters): string | null {
  const name = parameters.name.trim();
  if (!name) return "pathNameRequired";
  if (name.length > NAME_MAX_LENGTH) return "pathNameTooLong";
  return null;
}

/** Reachable joint frames in path order, for the 3D preview. */
export function previewFrames(preview: PathPreview | null): number[][] {
  if (!preview || !Array.isArray(preview.points)) return [];
  return preview.points
    .filter(
      (point) =>
        point.reachable &&
        Array.isArray(point.joint_positions) &&
        point.joint_positions.length > 0,
    )
    .map((point) => (point.joint_positions as number[]).map(Number));
}

/**
 * The joint names the preview frames use. The server answers the model's own
 * names; a frame of another length falls back to generated names so the 3D
 * view still moves instead of silently doing nothing.
 */
export function previewJointNames(
  preview: PathPreview | null,
  frames: number[][],
  fallback: string[],
): string[] {
  const length = frames[0]?.length ?? 0;
  const names = Array.isArray(preview?.joint_names)
    ? preview.joint_names
    : fallback;
  if (names.length === length) return names;
  return Array.from({ length }, (_value, index) => `joint_${index + 1}`);
}

/** True when a job belongs to Path v1 (`mode` is "path" in its snapshot). */
export function isPathJob(job: any): boolean {
  return job?.snapshot?.mode === "path" || job?.mode === "path";
}

const TERMINAL_JOB_STATES = ["completed", "failed", "cancelled", "stopped"];

/** True while a job still moves or is about to; false for its final states. */
export function jobIsActive(job: any): boolean {
  return !!job && !TERMINAL_JOB_STATES.includes(String(job.state));
}

/** Metres as the millimetre text of the table; "—" when the server sent none. */
export function formatMillimetres(metres: number | null | undefined): string {
  if (typeof metres !== "number" || !Number.isFinite(metres)) return "—";
  return String(mmValue(metres));
}

/** Seconds as one decimal, or "—" when the server did not estimate them. */
export function formatSeconds(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "—";
  return seconds.toFixed(1);
}

/** The capture of a saved path, if it has one. */
export function assetFromProfile(profile: any): PathAsset | null {
  if (!profile?.asset_id) return null;
  return {
    assetId: String(profile.asset_id),
    url: `/api/v1/assets/${encodeURIComponent(String(profile.asset_id))}`,
    plateCorrection: profile.plate_correction ?? null,
  };
}
