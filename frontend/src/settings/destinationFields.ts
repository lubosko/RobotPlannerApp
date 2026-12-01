// Model behind the "Destination points" card of the Tasks page.
//
// The server keeps the destination in SI units: `release_height_m` and
// `approach_m` in metres and the grid in metres and radians
// (robot_planner/core.py, `_save_destination`; estun_platform/task_models.py,
// `PalletGrid`). The operator works in millimetres and degrees, so this module
// converts between the two. A field the operator did not edit is sent back as
// the exact number the server stored, so saving an untouched form cannot round
// it.
//
// Nothing here talks to the server, so the file can be read on its own.

import { mmText, metresFromMm, roundTo } from "../units";

export type DestinationMode = "fixed" | "grid" | "taught";

export type DestinationPoint = {
  id: string;
  label: string;
  // The point as `destination.point_from_pixel` answered it, in metres in the
  // robot base. A point added by a click keeps this array unchanged.
  position_base_m: number[];
  enabled: boolean;
  // The pixel and the asset of the image the point was clicked in, for the
  // marker on that image only.
  pixel_px?: number[] | null;
  asset_id?: string | null;
  // The direction of the part's long side at release, in degrees about the
  // robot base +Z. Empty text means no turn (`yaw_deg: null` on the server).
  yawDeg: string;
};

export type DestinationGridDraft = {
  rows: string;
  columns: string;
  spacingMm: [string, string];
  originMm: [string, string, string];
  yawDeg: string;
  // The part's direction for every place of the grid, in degrees; empty means
  // no turn. The server keeps it as `grid_yaw_deg`, apart from the grid's own
  // rotation above.
  partYawDeg: string;
};

export type DestinationDraft = {
  mode: DestinationMode;
  releaseHeightMm: string;
  approachMm: string;
  grid: DestinationGridDraft;
};

// Degrees from radians, as the form shows them; the millimetre helpers come
// from ../units, where every length conversion lives. The rounding is display
// only; the stored number is kept for the payload.
export const degText = (radians: number) =>
  String(roundTo((radians * 180) / Math.PI, 4));
export const radiansFromDeg = (degrees: number) => (degrees * Math.PI) / 180;

// A stored part direction as the form shows it: an empty field when no turn
// was set, the number otherwise.
function partYawText(value: any): string {
  return typeof value === "number" && Number.isFinite(value) ? String(value) : "";
}

// The part direction from the form text. `null` means no turn, `undefined`
// means the text is not a number in the range the server accepts.
function partYawFromText(text: string): number | null | undefined {
  const trimmed = text.trim();
  if (trimmed === "") return null;
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed) || parsed < -180 || parsed > 180) return undefined;
  return parsed;
}

// PalletGrid defaults (estun_platform/task_models.py), in the units of the
// form. They are used only when neither the destination nor the workstation
// carries a grid.
const fallbackGrid = {
  rows: 1,
  columns: 3,
  spacing_m: [0.1, 0.1],
  origin_m: [0.6, 0.0, 0.1],
  yaw_rad: 0.0,
};

const defaultReleaseHeightMm = 0.03;
const defaultApproachMm = 0.1;

// The form as the operator sees it. `simulationGrid` (the setting `pallet` of
// the workstation) seeds the grid of the destination until the destination has
// one of its own, so the fields do not start empty.
export function destinationDraftFromSetting(
  setting: any,
  simulationGrid: any,
): DestinationDraft {
  const grid = setting?.grid ?? simulationGrid ?? fallbackGrid;
  const spacing =
    Array.isArray(grid?.spacing_m) && grid.spacing_m.length === 2
      ? grid.spacing_m
      : fallbackGrid.spacing_m;
  const origin =
    Array.isArray(grid?.origin_m) && grid.origin_m.length === 3
      ? grid.origin_m
      : fallbackGrid.origin_m;
  return {
    mode:
      setting?.mode === "grid" || setting?.mode === "taught"
        ? setting.mode
        : "fixed",
    releaseHeightMm: mmText(
      typeof setting?.release_height_m === "number"
        ? setting.release_height_m
        : defaultReleaseHeightMm,
    ),
    approachMm: mmText(
      typeof setting?.approach_m === "number"
        ? setting.approach_m
        : defaultApproachMm,
    ),
    grid: {
      rows: String(Number.isInteger(grid?.rows) ? grid.rows : fallbackGrid.rows),
      columns: String(
        Number.isInteger(grid?.columns) ? grid.columns : fallbackGrid.columns,
      ),
      spacingMm: [mmText(spacing[0]), mmText(spacing[1])],
      originMm: [mmText(origin[0]), mmText(origin[1]), mmText(origin[2])],
      yawDeg: degText(typeof grid?.yaw_rad === "number" ? grid.yaw_rad : 0),
      partYawDeg: partYawText(setting?.grid_yaw_deg),
    },
  };
}

// One number of the form. While the text still reads as it was loaded, the
// stored number is used; otherwise the typed value is converted. `null` means
// the field does not hold a number.
function numberField(
  text: string,
  initial: string,
  stored: any,
  fallback: number,
  fromDisplay: (value: number) => number,
): number | null {
  if (text.trim() === initial && typeof stored === "number" && Number.isFinite(stored)) {
    return stored;
  }
  const trimmed = text.trim();
  if (trimmed === "") return null;
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed)) return null;
  return fromDisplay(parsed);
}

function integerField(
  text: string,
  initial: string,
  stored: any,
  fallback: number,
): number | null {
  if (text.trim() === initial && Number.isInteger(stored)) return stored;
  const trimmed = text.trim();
  if (trimmed === "") return null;
  const parsed = Number(trimmed);
  if (!Number.isInteger(parsed)) return null;
  return parsed;
}

function metresVector(
  texts: string[],
  initials: string[],
  stored: any,
  fallbacks: number[],
): number[] | null {
  const values: number[] = [];
  for (let index = 0; index < fallbacks.length; index += 1) {
    const value = numberField(
      texts[index],
      initials[index],
      Array.isArray(stored) ? stored[index] : undefined,
      fallbacks[index],
      metresFromMm,
    );
    if (value === null) return null;
    values.push(value);
  }
  return values;
}

export type DestinationBuild =
  | { ok: true; params: any }
  | { ok: false; error: string };

// The body of `destination.save`. Points and the grid are always sent, so
// switching the mode loses nothing, exactly as the server keeps them.
export function buildDestinationSave(
  setting: any,
  simulationGrid: any,
  draft: DestinationDraft,
  points: DestinationPoint[],
): DestinationBuild {
  const initial = destinationDraftFromSetting(setting, simulationGrid);
  const gridSource = setting?.grid ?? simulationGrid ?? null;

  const releaseHeight = numberField(
    draft.releaseHeightMm,
    initial.releaseHeightMm,
    setting?.release_height_m,
    defaultReleaseHeightMm,
    metresFromMm,
  );
  if (releaseHeight === null || releaseHeight < 0 || releaseHeight > 0.3) {
    return { ok: false, error: "destinationReleaseHeightInvalid" };
  }
  const approach = numberField(
    draft.approachMm,
    initial.approachMm,
    setting?.approach_m,
    defaultApproachMm,
    metresFromMm,
  );
  if (approach === null || approach < 0.02 || approach > 0.3) {
    return { ok: false, error: "destinationApproachInvalid" };
  }
  const rows = integerField(
    draft.grid.rows,
    initial.grid.rows,
    gridSource?.rows,
    fallbackGrid.rows,
  );
  const columns = integerField(
    draft.grid.columns,
    initial.grid.columns,
    gridSource?.columns,
    fallbackGrid.columns,
  );
  if (rows === null || columns === null || rows < 1 || columns < 1) {
    return { ok: false, error: "destinationGridInvalid" };
  }
  if (rows * columns > 100) {
    return { ok: false, error: "destinationGridTooLarge" };
  }
  const spacing = metresVector(
    draft.grid.spacingMm,
    initial.grid.spacingMm,
    gridSource?.spacing_m,
    fallbackGrid.spacing_m,
  );
  const origin = metresVector(
    draft.grid.originMm,
    initial.grid.originMm,
    gridSource?.origin_m,
    fallbackGrid.origin_m,
  );
  const yaw = numberField(
    draft.grid.yawDeg,
    initial.grid.yawDeg,
    gridSource?.yaw_rad,
    fallbackGrid.yaw_rad,
    radiansFromDeg,
  );
  if (
    spacing === null ||
    origin === null ||
    yaw === null ||
    spacing.some((value) => value <= 0)
  ) {
    return { ok: false, error: "destinationGridInvalid" };
  }
  // The part's direction is not converted: the server keeps degrees about the
  // robot base +Z. An empty field is sent as null, which leaves the part as it
  // was picked; an out-of-range number is refused here instead of by the
  // server's INVALID_NUMBER.
  const gridPartYaw = partYawFromText(draft.grid.partYawDeg);
  if (gridPartYaw === undefined) {
    return { ok: false, error: "destinationPartYawInvalid" };
  }
  const pointsPayload: any[] = [];
  for (const point of points) {
    const pointYaw = partYawFromText(point.yawDeg);
    if (pointYaw === undefined) {
      return { ok: false, error: "destinationPartYawInvalid" };
    }
    pointsPayload.push({
      id: point.id,
      label: point.label,
      position_base_m: point.position_base_m,
      enabled: point.enabled,
      pixel_px: point.pixel_px ?? null,
      asset_id: point.asset_id ?? null,
      yaw_deg: pointYaw,
    });
  }
  return {
    ok: true,
    params: {
      mode: draft.mode,
      release_height_m: releaseHeight,
      approach_m: approach,
      grid: {
        rows,
        columns,
        spacing_m: spacing,
        origin_m: origin,
        yaw_rad: yaw,
      },
      grid_yaw_deg: gridPartYaw,
      points: pointsPayload,
    },
  };
}

// The places a grid holds, or null while the rows and columns are not whole
// numbers. The server refuses more than a hundred.
export function gridCapacity(draft: DestinationDraft): number | null {
  const rows = Number(draft.grid.rows.trim());
  const columns = Number(draft.grid.columns.trim());
  if (!Number.isInteger(rows) || !Number.isInteger(columns) || rows < 1 || columns < 1) {
    return null;
  }
  return rows * columns;
}
