// The laser test (docs/LASER_CHECK.md, T-101/T-102).
//
// The types mirror the result keys of `robot_planner/laser_service.py`; the
// interface renders those values and never invents a missing one. The server is
// the only source of a measurement, so an unknown value is shown as a dash.
export type LaserObservation = {
  observation_id: string;
  asset_id: string;
  url: string;
  grid_found: boolean;
  grid_error?: string | null;
  reprojection_rms_px?: number | null;
  dots_px?: [number, number][];
  line_found: boolean;
  line_points_px?: [number, number][];
  second_line_fraction?: number;
  line_points_on_grid?: number;
  tcp_height_above_grid_mm?: number | null;
  tcp_controller_mm?: number[];
};

export type LaserAlignPlan = {
  steps_mm: number[];
  delta_mm: number;
  target_tcp_controller_mm: number[];
};

export type LaserCalibration = {
  plane_camera: number[];
  rms_mm: number;
  count: number;
  rejected: number;
  axis_offset_mm: number;
  sensitivity_mm_per_px: number;
  tilt_deg: number;
  verified: boolean;
  created_time_ns: number;
  approach_m?: number;
  calibration_profile_id?: string;
  calibration_profile_revision?: number;
  observations?: { asset_id: string; height_mm: number | null }[];
};

export type LaserLiveResult = {
  image_jpeg_base64: string;
  scale: number;
  line_found: boolean;
  line_points_px: [number, number][];
  axis_point_px: [number, number] | null;
  offset_mm: number | null;
  offset_direction_controller: number[] | null;
  height_above_grid_mm: number | null;
  approach_mm?: number;
  at_approach_height?: boolean;
  aligned: boolean;
};

// A number the server sent, with a fixed number of decimals; a dash otherwise.
export function laserNumber(value: unknown, digits: number): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";
}

// The calibration time is stored in nanoseconds since the epoch.
export function laserDate(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value)
    ? new Date(value / 1e6).toLocaleString()
    : "—";
}

// The laser check in the pick cycle (docs/LASER_PICK_GUARD.md, phase 2). The
// server keeps and enforces the same ranges in `robot_planner/laser_service.py`
// (`LASER_CHECK_DEFAULT`, `_laser_check_save`); the form mirrors them so that an
// out-of-range value disables Save instead of sending a request the server
// refuses with LASER_REQUEST_INVALID.
export type LaserCheckMode = "off" | "measure" | "guard";

export type LaserCheckDraft = {
  mode: LaserCheckMode;
  max_offset_mm: string;
  max_height_mm: string;
  // Kept as text: an empty field means "no relay", which the server stores as
  // null. The numeric limits are text too, so a half-typed value is not lost.
  output_port: string;
};

export const LASER_CHECK_LIMITS = {
  minMm: 0.5,
  maxMm: 10,
  portMin: 9,
  portMax: 64,
  // DO[10] is the vacuum cup of `estun-tool-2` (frontend/src/settings/
  // SettingsProvider.tsx, `control_output`), so the server refuses it here.
  reservedPort: 10,
} as const;

const laserCheckMode = (value: unknown): LaserCheckMode =>
  value === "measure" || value === "guard" ? value : "off";

const laserCheckNumberText = (value: unknown, fallback: number): string =>
  typeof value === "number" && Number.isFinite(value)
    ? String(value)
    : String(fallback);

/** The stored `state.laser.check` as the form shows it; an absent key is a dash-free default. */
export function laserCheckDraftFrom(value: any): LaserCheckDraft {
  const port = value?.output_port;
  return {
    mode: laserCheckMode(value?.mode),
    max_offset_mm: laserCheckNumberText(value?.max_offset_mm, 3),
    max_height_mm: laserCheckNumberText(value?.max_height_mm, 2),
    output_port:
      typeof port === "number" && Number.isFinite(port) ? String(port) : "",
  };
}

/** 0.5 to 10 mm, both ends included, as the server's `_number` reads a limit. */
export function laserCheckLimitValid(text: string): boolean {
  const trimmed = text.trim();
  if (trimmed === "") return false;
  const value = Number(trimmed);
  return (
    Number.isFinite(value) &&
    value >= LASER_CHECK_LIMITS.minMm &&
    value <= LASER_CHECK_LIMITS.maxMm
  );
}

/** Empty means "no relay"; otherwise a whole port 9 to 64 except 10. */
export function laserCheckPortValid(text: string): boolean {
  const trimmed = text.trim();
  if (trimmed === "") return true;
  const port = Number(trimmed);
  return (
    Number.isInteger(port) &&
    port >= LASER_CHECK_LIMITS.portMin &&
    port <= LASER_CHECK_LIMITS.portMax &&
    port !== LASER_CHECK_LIMITS.reservedPort
  );
}

export function laserCheckDraftValid(draft: LaserCheckDraft): boolean {
  return (
    laserCheckLimitValid(draft.max_offset_mm) &&
    laserCheckLimitValid(draft.max_height_mm) &&
    laserCheckPortValid(draft.output_port)
  );
}

/** The command's `output_port`: null for the empty field, the number otherwise. */
export function laserCheckPortValue(text: string): number | null {
  const trimmed = text.trim();
  return trimmed === "" ? null : Number(trimmed);
}

/** True when the form holds a value the stored settings do not have. Numbers are
 * compared by value, so "3.0" and the stored 3.0 are the same setting. */
export function laserCheckDraftChanged(
  draft: LaserCheckDraft,
  value: any,
): boolean {
  const saved = laserCheckDraftFrom(value);
  return (
    draft.mode !== saved.mode ||
    Number(draft.max_offset_mm) !== Number(saved.max_offset_mm) ||
    Number(draft.max_height_mm) !== Number(saved.max_height_mm) ||
    laserCheckPortValue(draft.output_port) !==
      laserCheckPortValue(saved.output_port)
  );
}

// A test offset in controller world, the server's limits of the laser look.
export function laserOffsetValid(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  const value = Number(trimmed);
  return Number.isFinite(value) && Math.abs(value) <= 10;
}

// The line as separate runs: the detector leaves gaps where the stripe is
// hidden (a black grid dot, a part edge), and one polyline through all points
// would draw a bridge that is not in the image (cell, 2026-11-26). A run
// breaks where neighbours are much farther apart than usual.
export function laserLineRuns(
  points: [number, number][],
): [number, number][][] {
  if (points.length < 2) return [];
  const steps = points
    .slice(1)
    .map(([x, y], index) =>
      Math.hypot(x - points[index][0], y - points[index][1]),
    )
    .sort((a, b) => a - b);
  const typical = steps[Math.floor(steps.length / 2)];
  const limit = Math.max(6, 3 * typical);
  const runs: [number, number][][] = [];
  let current: [number, number][] = [points[0]];
  for (let index = 1; index < points.length; index += 1) {
    const [x, y] = points[index];
    const [px, py] = points[index - 1];
    if (Math.hypot(x - px, y - py) > limit) {
      if (current.length > 1) runs.push(current);
      current = [];
    }
    current.push(points[index]);
  }
  if (current.length > 1) runs.push(current);
  return runs;
}
