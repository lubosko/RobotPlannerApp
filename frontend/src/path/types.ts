// Types of the Path v1 page. The server contract is docs/PATH_V1.md:
// the server keeps positions in metres in the robot base frame and the
// interface shows millimetres (frontend/src/units.ts).

/** One taught point of a path. */
export type PathPoint = {
  /** Local identity for React; the server knows points by their index. */
  key: string;
  /** Pixel of the capture the operator clicked, [u, v]. */
  pixel_px: [number, number];
  /** Surface point under that pixel, metres in the robot base frame. */
  surface_base_m: [number, number, number];
  /** Depth spread of the clicked pixel; null when the server did not report it. */
  depth_spread_m: number | null;
  /** Stored and sent for compatibility with Path v1; no longer shown. */
  process: boolean;
  /** Ordered actions the robot runs when it arrives at this point. */
  actions: PathAction[];
};

/** The action types a path point carries (docs/PATH_ACTIONS.md, Data). */
export type PathActionType = "set_do" | "wait_ms" | "wait_di";

/** `set_do`: switch a digital output on or off. */
export type SetDoAction = {
  /** Local identity for React; the server knows actions by their order. */
  key: string;
  type: "set_do";
  /** Port text while the operator edits it; the server gets an integer. */
  port: string;
  value: 0 | 1;
};

/** `wait_ms`: wait for a fixed time. */
export type WaitMsAction = {
  key: string;
  type: "wait_ms";
  /** Wait text while the operator edits it; the server gets an integer. */
  ms: string;
};

/** `wait_di`: wait for a digital input level with a timeout. */
export type WaitDiAction = {
  key: string;
  type: "wait_di";
  /** Port text while the operator edits it; the server gets an integer. */
  port: string;
  value: 0 | 1;
  /** Timeout text while the operator edits it; the server gets an integer. */
  timeout_ms: string;
};

export type PathAction = SetDoAction | WaitMsAction | WaitDiAction;

export type PathZMode = "plane" | "per_point";

/** The parameters of the path form, kept as text the operator types. */
export type PathParameters = {
  name: string;
  heightMm: string;
  approachMm: string;
  speed: string;
  zMode: PathZMode;
};

/** The capture a path is taught on. */
export type PathAsset = {
  assetId: string;
  url: string;
  /** Plate correction summary of the capture; shown as a chip when present. */
  plateCorrection: unknown;
};

/** The cell profile revision the path belongs to. */
export type TaughtCell = {
  id: string;
  revision: number | null;
};

/** One point of `paths.preview`'s answer. */
export type PreviewPoint = {
  index: number;
  position_base_m?: number[];
  controller_mm?: number[];
  surface_base_m?: number[];
  reachable: boolean;
  /** Radians, in the order of `joint_names`. */
  joint_positions?: number[] | null;
  code?: string | null;
};

/** The answer of `paths.preview` (docs/PATH_V1.md, Server commands). */
export type PathPreview = {
  points: PreviewPoint[];
  /** Reachability of the approach and retreat points (indices 0 and last + 1). */
  approach_checks?: PreviewPoint[];
  problems: string[];
  joint_names?: string[];
  length_m?: number | null;
  estimated_s?: number | null;
  override_percent?: number;
};
