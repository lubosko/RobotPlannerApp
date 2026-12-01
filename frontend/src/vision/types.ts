// Vision processes (T-081, stage 2 in T-083): the profile shape, the locator
// parameters, the child tools, the OK/NG judgment and the VisionResult.v1 answer
// of the vision service. The contract is docs/VISION_TOOLS.md; every number here
// is sent to and read back from that server unchanged, except the profile
// normalisation that fills a missing value with its documented default.

export type Point = [number, number];
/** Normalised [x, y, w, h] of the colour image, like `detection_region`. */
export type Rect = [number, number, number, number];
/** Stage 3 adds `reader`: a process without a locator (docs/VISION_TOOLS.md). */
export type LocatorType = "gpm" | "blob" | "reader";
/** Stage 4B: where a PLC-triggered check captures the scene. */
export type CaptureMode = "inspect_a" | "current";
export type ThresholdMode = "fixed" | "dual" | "auto";
export type Polarity = "white_on_black" | "black_on_white" | "both";
export type MorphologyOp = "none" | "erode" | "dilate" | "open" | "close";
export type AngleMethod = "inertia" | "min_rect";
export type FeatureRange = [number, number] | null;

export type GpmParams = {
  score_min: number;
  contrast_min: number;
  angle_deg: [number, number];
  scale_pct: [number, number];
  overlap_max: number;
  ignore_polarity: boolean;
  timeout_ms: number;
  max_parts: number;
};

export type BlobParams = {
  threshold_mode: ThresholdMode;
  threshold: number[];
  polarity: Polarity;
  morphology: { op: MorphologyOp; count: number };
  angle_method: AngleMethod;
  touching_window: boolean;
  area_px: FeatureRange;
  perimeter_px: FeatureRange;
  circularity: FeatureRange;
  semi_major_px: FeatureRange;
  semi_minor_px: FeatureRange;
  elongation: FeatureRange;
  max_parts: number;
};

export type LocatorParams = GpmParams | BlobParams | Record<string, never>;

// Stage 2 child tools (docs/VISION_TOOLS.md, "Child tools"). Each tool runs on
// every part the locator found; its window is stored in the reference image and
// moves with that part through `parent_ref`. Stage 3 adds barcode tools, whose
// `parent_ref` is null in a reader process.
export type ChildToolType =
  | "edge_pair"
  | "color_sort"
  | "barcode_1d"
  | "barcode_2d";
export type BarcodeToolType = "barcode_1d" | "barcode_2d";
export type BarcodeFormat =
  | "itf"
  | "code39"
  | "codabar"
  | "ean_upc"
  | "code128"
  | "data_matrix"
  | "qr";
export type EdgePairPolarity = "any" | "dark_light" | "light_dark";
export type ColorMatchAction = "none" | "invalidate" | "add_id";
export type ColorOtherwiseAction = "none" | "invalidate" | "add_value";

export type EdgePairParams = {
  contrast_min: number;
  length_px: [number, number];
  standard_px: number | null;
  polarity: EdgePairPolarity;
};

export type ColorSortParams = {
  hue_tol_deg: number;
  use_saturation: boolean;
  sat_tol_pct: number;
  min_saturation_pct: number;
  on_match: ColorMatchAction;
  otherwise: ColorOtherwiseAction;
  otherwise_value: number;
};

export type BarcodeParams = {
  formats: BarcodeFormat[];
  try_rotate: boolean;
  try_downscale: boolean;
};

export type ChildToolParams = EdgePairParams | ColorSortParams | BarcodeParams;

/** One taught color; the server owns the ID and measures the values. */
export type TrainedColor = {
  id: number;
  name: string;
  hue: number;
  saturation: number;
  intensity: number;
  hue_std: number;
  sat_std: number;
};

/** The pose of the found part the window was drawn on. */
export type ParentRef = {
  center_px: Point;
  angle_rad: number;
  scale: number;
};

export type ChildTool = {
  type: ChildToolType;
  name: string;
  window: ModelWindow;
  /** Null in a reader process: the window does not move with a part. */
  parent_ref: ParentRef | null;
  params: ChildToolParams;
  colors: TrainedColor[];
};

export type MeasurementRule = {
  tool: string;
  nominal_mm: number;
  minus_mm: number;
  plus_mm: number;
};

export type CodeMode = "any" | "exact" | "regex";

/** One text rule of a barcode tool (docs/VISION_TOOLS.md, "Judgment additions"). */
export type CodeRule = {
  tool: string;
  mode: CodeMode;
  value: string;
};

/** The optional OK/NG rules; `null` means "not checked". */
export type VisionJudgment = {
  count: [number, number] | null;
  measurements: MeasurementRule[];
  colors: number[] | null;
  codes: CodeRule[];
};

export type TrainedLocator = {
  asset_id?: string;
  file?: string;
  origin_px?: number[];
  size_px?: number[];
  points?: number;
  [key: string]: unknown;
};

export type VisionLocator = {
  type: LocatorType;
  model_id: number;
  search_window: Rect;
  runtime_mask: Rect[];
  params: LocatorParams;
  trained?: TrainedLocator | null;
  [key: string]: unknown;
};

export type VisionProcess = {
  id: string;
  name: string;
  revision: number;
  status?: string;
  archived?: boolean;
  locator: VisionLocator;
  object_id?: string | null;
  child_tools?: unknown;
  judgment?: unknown;
  scale_mm_per_px?: unknown;
  /** Stage 4B: the PLC selects the process by this number; null when unused. */
  program_number?: number | null;
  /** Stage 4B: `inspect_a` gives base coordinates, `current` does not. */
  capture?: CaptureMode;
  [key: string]: unknown;
};

/** One process as it is edited on this page. */
export type VisionDraft = {
  // Empty for a new process that has never been saved; Teach needs an id.
  id: string;
  revision: number;
  name: string;
  type: LocatorType;
  model_id: number;
  searchWindow: Rect;
  runtimeMask: Rect[];
  params: LocatorParams;
  objectId: string;
  trained: TrainedLocator | null;
  childTools: ChildTool[];
  judgment: VisionJudgment;
  scaleMmPerPx: number | null;
  // Stage 4B. The program number is kept as text so the field can be empty.
  programNumber: string;
  capture: CaptureMode;
  dirty: boolean;
};

/** A pixel-space rotated model window of the GPM locator. */
export type ModelWindow = {
  center_px: Point;
  size_px: [number, number];
  angle_rad: number;
};

export type EditMode =
  | "none"
  | "search"
  | "runtime"
  | "model"
  | "train"
  | "origin"
  | "blob"
  | "child"
  | "color";

/** One child tool run on a found part, as FIND returns it. */
export type ChildResult = {
  name?: string;
  type?: ChildToolType;
  window_px?: unknown;
  found?: boolean;
  length_px?: number | null;
  edge1_px?: number[];
  edge2_px?: number[];
  contrast1?: number;
  contrast2?: number;
  hue?: number;
  saturation?: number;
  intensity?: number;
  hue_std?: number;
  sat_std?: number;
  color_id?: number | null;
  hue_error?: number;
  sat_error?: number;
  // Stage 3 barcode output (docs/VISION_TOOLS.md, "Barcode tools").
  text?: string | null;
  format?: string | null;
  corners_px?: number[][];
  angle_rad?: number;
  count?: number;
  module_px?: number | null;
  error?: string | null;
  [key: string]: unknown;
};

export type PartCode = {
  text?: string | null;
  format?: string | null;
};

export type PartMeasurement = {
  length_px?: number | null;
  length_mm?: number | null;
};

export type PartJudgment = {
  ok?: boolean;
  reasons?: string[];
};

export type VisionPart = {
  center_px?: number[];
  angle_rad?: number;
  scale?: number;
  score?: number;
  model_id?: number;
  size_px?: number[];
  corners_px?: number[][];
  outline_px?: number[][];
  features?: Record<string, number>;
  children?: ChildResult[];
  invalidated?: boolean;
  measurements?: Record<string, PartMeasurement>;
  /** The text each barcode tool read, keyed by tool name (stage 3). */
  codes?: Record<string, PartCode>;
  /** True for the single part a reader process returns. */
  reader?: boolean;
  judgment?: PartJudgment;
};

export type VisionResult = {
  schema?: string;
  passed?: boolean;
  error?: string | null;
  time_ms?: number;
  timed_out?: boolean;
  image_size?: number[];
  parts?: VisionPart[];
  judgment?: { ok?: boolean; reasons?: string[]; count?: number };
};

export const DEFAULT_SEARCH_WINDOW: Rect = [0.1, 0.1, 0.8, 0.8];

export function defaultGpmParams(): GpmParams {
  return {
    score_min: 70,
    contrast_min: 30,
    angle_deg: [-180, 180],
    scale_pct: [100, 100],
    overlap_max: 75,
    ignore_polarity: false,
    timeout_ms: 2000,
    max_parts: 20,
  };
}

export function defaultBlobParams(): BlobParams {
  return {
    threshold_mode: "auto",
    threshold: [128],
    polarity: "white_on_black",
    morphology: { op: "none", count: 1 },
    angle_method: "inertia",
    touching_window: false,
    area_px: null,
    perimeter_px: null,
    circularity: null,
    semi_major_px: null,
    semi_minor_px: null,
    elongation: null,
    max_parts: 50,
  };
}

export function defaultParams(type: LocatorType): LocatorParams {
  if (type === "reader") return {};
  return type === "blob" ? defaultBlobParams() : defaultGpmParams();
}

export const BARCODE_FORMATS_1D: BarcodeFormat[] = [
  "itf",
  "code39",
  "codabar",
  "ean_upc",
  "code128",
];
export const BARCODE_FORMATS_2D: BarcodeFormat[] = ["data_matrix", "qr"];

/** The formats the server accepts for a barcode tool type. */
export function barcodeFormats(type: BarcodeToolType): BarcodeFormat[] {
  return type === "barcode_1d" ? BARCODE_FORMATS_1D : BARCODE_FORMATS_2D;
}

export function isBarcodeType(type: unknown): type is BarcodeToolType {
  return type === "barcode_1d" || type === "barcode_2d";
}

export function defaultEdgePairParams(): EdgePairParams {
  return {
    contrast_min: 20,
    length_px: [20, 400],
    standard_px: null,
    polarity: "any",
  };
}

export function defaultColorSortParams(): ColorSortParams {
  return {
    hue_tol_deg: 15,
    use_saturation: false,
    sat_tol_pct: 20,
    min_saturation_pct: 10,
    on_match: "add_id",
    otherwise: "none",
    otherwise_value: 0,
  };
}

// A barcode tool needs at least one format. A new tool reads every format of
// its type, so a QR code is not silently skipped by a tool that only had
// Data Matrix ticked (orchestrator review of T-085); the operator narrows it.
export function defaultBarcodeParams(type: BarcodeToolType): BarcodeParams {
  return {
    formats: [...barcodeFormats(type)],
    try_rotate: true,
    try_downscale: true,
  };
}

export function defaultChildParams(type: ChildToolType): ChildToolParams {
  if (isBarcodeType(type)) return defaultBarcodeParams(type);
  return type === "color_sort"
    ? defaultColorSortParams()
    : defaultEdgePairParams();
}

export function emptyJudgment(): VisionJudgment {
  return { count: null, measurements: [], colors: null, codes: [] };
}

const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

const numberOr = (value: unknown, fallback: number): number =>
  finite(value) ? value : fallback;

const pairOr = (
  value: unknown,
  fallback: [number, number],
): [number, number] =>
  Array.isArray(value) &&
  value.length === 2 &&
  finite(value[0]) &&
  finite(value[1])
    ? [value[0], value[1]]
    : fallback;

const featureRange = (value: unknown): FeatureRange => {
  if (!Array.isArray(value) || value.length !== 2) return null;
  if (!finite(value[0]) || !finite(value[1])) return null;
  return [value[0], value[1]];
};

/** A rectangle the server would accept, or null. */
export function validRegion(value: unknown): Rect | null {
  if (!Array.isArray(value) || value.length !== 4) return null;
  if (!value.every((entry) => finite(entry))) return null;
  const [x, y, width, height] = value as number[];
  if (x < 0 || y < 0 || width <= 0 || height <= 0) return null;
  if (x + width > 1.000001 || y + height > 1.000001) return null;
  return [x, y, width, height];
}

export function gpmParamsFrom(value: any): GpmParams {
  const defaults = defaultGpmParams();
  return {
    score_min: numberOr(value?.score_min, defaults.score_min),
    contrast_min: numberOr(value?.contrast_min, defaults.contrast_min),
    angle_deg: pairOr(value?.angle_deg, defaults.angle_deg),
    scale_pct: pairOr(value?.scale_pct, defaults.scale_pct),
    overlap_max: numberOr(value?.overlap_max, defaults.overlap_max),
    ignore_polarity:
      typeof value?.ignore_polarity === "boolean"
        ? value.ignore_polarity
        : defaults.ignore_polarity,
    timeout_ms: numberOr(value?.timeout_ms, defaults.timeout_ms),
    max_parts: numberOr(value?.max_parts, defaults.max_parts),
  };
}

const POLARITIES: Polarity[] = [
  "white_on_black",
  "black_on_white",
  "both",
];
const ANGLE_METHODS: AngleMethod[] = ["inertia", "min_rect"];
const MORPHOLOGY: MorphologyOp[] = ["none", "erode", "dilate", "open", "close"];

export function blobParamsFrom(value: any): BlobParams {
  const defaults = defaultBlobParams();
  const threshold = Array.isArray(value?.threshold)
    ? (value.threshold as unknown[]).filter(finite)
    : defaults.threshold;
  const thresholdMode: ThresholdMode =
    value?.threshold_mode === "fixed" || value?.threshold_mode === "dual"
      ? value.threshold_mode
      : "auto";
  const polarity: Polarity = POLARITIES.includes(value?.polarity)
    ? value.polarity
    : defaults.polarity;
  const op: MorphologyOp = MORPHOLOGY.includes(value?.morphology?.op)
    ? value.morphology.op
    : defaults.morphology.op;
  const angleMethod: AngleMethod = ANGLE_METHODS.includes(value?.angle_method)
    ? value.angle_method
    : defaults.angle_method;
  return {
    threshold_mode: thresholdMode,
    threshold,
    polarity,
    morphology: {
      op,
      count: numberOr(value?.morphology?.count, defaults.morphology.count),
    },
    angle_method: angleMethod,
    touching_window:
      typeof value?.touching_window === "boolean"
        ? value.touching_window
        : defaults.touching_window,
    area_px: featureRange(value?.area_px),
    perimeter_px: featureRange(value?.perimeter_px),
    circularity: featureRange(value?.circularity),
    semi_major_px: featureRange(value?.semi_major_px),
    semi_minor_px: featureRange(value?.semi_minor_px),
    elongation: featureRange(value?.elongation),
    max_parts: numberOr(value?.max_parts, defaults.max_parts),
  };
}

export function paramsFrom(
  type: LocatorType,
  value: unknown,
): LocatorParams {
  if (type === "reader") return {};
  return type === "blob" ? blobParamsFrom(value) : gpmParamsFrom(value);
}

const EDGE_POLARITIES: EdgePairPolarity[] = ["any", "dark_light", "light_dark"];
const MATCH_ACTIONS: ColorMatchAction[] = ["none", "invalidate", "add_id"];
const OTHERWISE_ACTIONS: ColorOtherwiseAction[] = [
  "none",
  "invalidate",
  "add_value",
];

/** A rotated pixel window, or the fallback when the value is incomplete. */
export function modelWindowFrom(
  value: unknown,
  fallback: ModelWindow,
): ModelWindow {
  const raw = value as any;
  const center = pairOr(raw?.center_px, fallback.center_px);
  const size = pairOr(raw?.size_px, fallback.size_px);
  return {
    center_px: center,
    size_px: [Math.max(0.1, size[0]), Math.max(0.1, size[1])],
    angle_rad: numberOr(raw?.angle_rad, fallback.angle_rad),
  };
}

/** The stored parent pose, or null when the tool has none (reader process). */
function parentRefFrom(value: unknown): ParentRef | null {
  const raw = value as any;
  if (!raw || typeof raw !== "object") return null;
  if (
    !Array.isArray(raw.center_px) ||
    raw.center_px.length !== 2 ||
    !finite(raw.center_px[0]) ||
    !finite(raw.center_px[1])
  ) {
    return null;
  }
  return {
    center_px: [raw.center_px[0], raw.center_px[1]],
    angle_rad: numberOr(raw.angle_rad, 0),
    scale: Math.abs(numberOr(raw.scale, 1)) || 1,
  };
}

function edgePairParamsFrom(value: unknown): EdgePairParams {
  const raw = value as any;
  return {
    contrast_min: numberOr(raw?.contrast_min, 20),
    length_px: pairOr(raw?.length_px, [20, 400]),
    // A standard length of 0 or less is not a length; the tool then has none.
    standard_px:
      finite(raw?.standard_px) && raw.standard_px > 0 ? raw.standard_px : null,
    polarity: EDGE_POLARITIES.includes(raw?.polarity)
      ? raw.polarity
      : "any",
  };
}

function colorSortParamsFrom(value: unknown): ColorSortParams {
  const raw = value as any;
  return {
    hue_tol_deg: numberOr(raw?.hue_tol_deg, 15),
    use_saturation:
      typeof raw?.use_saturation === "boolean" ? raw.use_saturation : false,
    sat_tol_pct: numberOr(raw?.sat_tol_pct, 20),
    min_saturation_pct: numberOr(raw?.min_saturation_pct, 10),
    on_match: MATCH_ACTIONS.includes(raw?.on_match)
      ? raw.on_match
      : "add_id",
    otherwise: OTHERWISE_ACTIONS.includes(raw?.otherwise)
      ? raw.otherwise
      : "none",
    otherwise_value: numberOr(raw?.otherwise_value, 0),
  };
}

function barcodeParamsFrom(
  type: BarcodeToolType,
  value: unknown,
): BarcodeParams {
  const raw = value as any;
  const allowed = barcodeFormats(type);
  const formats = Array.isArray(raw?.formats)
    ? (raw.formats as unknown[]).filter(
        (entry): entry is BarcodeFormat =>
          typeof entry === "string" &&
          allowed.includes(entry as BarcodeFormat),
      )
    : [];
  return {
    // A stored list without a known format keeps the default, so the fields and
    // the validation agree instead of showing an empty format list.
    formats: formats.length ? Array.from(new Set(formats)) : defaultBarcodeParams(type).formats,
    try_rotate:
      typeof raw?.try_rotate === "boolean" ? raw.try_rotate : true,
    try_downscale:
      typeof raw?.try_downscale === "boolean" ? raw.try_downscale : true,
  };
}

function trainedColorFrom(value: unknown): TrainedColor | null {
  const raw = value as any;
  if (!finite(raw?.id) || !Number.isInteger(raw.id)) return null;
  if (raw.id < 1 || raw.id > 99) return null;
  const name = typeof raw?.name === "string" ? raw.name.trim() : "";
  if (!name || name.length > 40) return null;
  if (
    !finite(raw.hue) ||
    !finite(raw.saturation) ||
    !finite(raw.intensity)
  ) {
    return null;
  }
  return {
    id: raw.id,
    name,
    hue: raw.hue,
    saturation: raw.saturation,
    intensity: raw.intensity,
    hue_std: numberOr(raw.hue_std, 0),
    sat_std: numberOr(raw.sat_std, 0),
  };
}

/** One stored child tool, or null when it cannot be shown or saved back. */
export function childToolFrom(value: unknown): ChildTool | null {
  const raw = value as any;
  const type: ChildToolType | null =
    raw?.type === "edge_pair"
      ? "edge_pair"
      : raw?.type === "color_sort"
        ? "color_sort"
        : raw?.type === "barcode_1d"
          ? "barcode_1d"
          : raw?.type === "barcode_2d"
            ? "barcode_2d"
            : null;
  if (!type) return null;
  const name = typeof raw?.name === "string" ? raw.name : "";
  if (!name.trim() || name.trim().length > 40) return null;
  const parent = parentRefFrom(raw?.parent_ref);
  const fallbackSize: [number, number] =
    type === "edge_pair"
      ? [100, 24]
      : type === "color_sort"
        ? [40, 40]
        : type === "barcode_1d"
          ? [400, 160]
          : [240, 240];
  const fallback: ModelWindow = {
    center_px: parent?.center_px ?? [0, 0],
    size_px: fallbackSize,
    angle_rad: parent?.angle_rad ?? 0,
  };
  const colors: TrainedColor[] = [];
  if (type === "color_sort" && Array.isArray(raw?.colors)) {
    for (const entry of raw.colors) {
      const color = trainedColorFrom(entry);
      // A repeated ID would make the color list ambiguous.
      if (color && !colors.some((item) => item.id === color.id)) {
        colors.push(color);
      }
    }
  }
  return {
    type,
    name: name.trim(),
    window: modelWindowFrom(raw?.window, fallback),
    parent_ref: parent,
    params: isBarcodeType(type)
      ? barcodeParamsFrom(type, raw?.params)
      : type === "color_sort"
        ? colorSortParamsFrom(raw?.params)
        : edgePairParamsFrom(raw?.params),
    colors,
  };
}

/** The documented `child_tools` entry; the page never sends its own state. */
export function childToolPayload(tool: ChildTool): Record<string, unknown> {
  const value: Record<string, unknown> = {
    type: tool.type,
    name: tool.name.trim(),
    window: {
      center_px: tool.window.center_px,
      size_px: tool.window.size_px,
      angle_rad: tool.window.angle_rad,
    },
    parent_ref: tool.parent_ref
      ? {
          center_px: tool.parent_ref.center_px,
          angle_rad: tool.parent_ref.angle_rad,
          scale: tool.parent_ref.scale,
        }
      : null,
    params: tool.params,
  };
  if (tool.type === "color_sort") {
    value.colors = tool.colors.map((color) => ({
      id: color.id,
      name: color.name.trim(),
      hue: color.hue,
      saturation: color.saturation,
      intensity: color.intensity,
      hue_std: color.hue_std,
      sat_std: color.sat_std,
    }));
  }
  return value;
}

function measurementRuleFrom(value: unknown): MeasurementRule | null {
  const raw = value as any;
  if (typeof raw?.tool !== "string" || !raw.tool.trim()) return null;
  if (!finite(raw.nominal_mm) || !finite(raw.minus_mm) || !finite(raw.plus_mm)) {
    return null;
  }
  if (raw.minus_mm < 0 || raw.plus_mm < 0) return null;
  return {
    tool: raw.tool,
    nominal_mm: raw.nominal_mm,
    minus_mm: raw.minus_mm,
    plus_mm: raw.plus_mm,
  };
}

const CODE_MODES: CodeMode[] = ["any", "exact", "regex"];

function codeRuleFrom(value: unknown): CodeRule | null {
  const raw = value as any;
  if (typeof raw?.tool !== "string" || !raw.tool.trim()) return null;
  const mode: CodeMode = CODE_MODES.includes(raw?.mode) ? raw.mode : "any";
  if (mode === "any") {
    return { tool: raw.tool, mode, value: "" };
  }
  if (typeof raw?.value !== "string" || raw.value.length > 200) return null;
  return { tool: raw.tool, mode, value: raw.value };
}

export function judgmentFrom(value: unknown): VisionJudgment {
  const raw = value as any;
  const count =
    Array.isArray(raw?.count) &&
    raw.count.length === 2 &&
    finite(raw.count[0]) &&
    finite(raw.count[1])
      ? ([raw.count[0], raw.count[1]] as [number, number])
      : null;
  const measurements: MeasurementRule[] = [];
  if (Array.isArray(raw?.measurements)) {
    for (const entry of raw.measurements) {
      const rule = measurementRuleFrom(entry);
      if (rule && !measurements.some((item) => item.tool === rule.tool)) {
        measurements.push(rule);
      }
    }
  }
  const codes: CodeRule[] = [];
  if (Array.isArray(raw?.codes)) {
    for (const entry of raw.codes) {
      const rule = codeRuleFrom(entry);
      if (rule && !codes.some((item) => item.tool === rule.tool)) {
        codes.push(rule);
      }
    }
  }
  const colors =
    Array.isArray(raw?.colors) && raw.colors.every((entry: unknown) => finite(entry))
      ? Array.from(
          new Set(
            (raw.colors as number[]).filter(
              (entry) => Number.isInteger(entry) && entry >= 1 && entry <= 99,
            ),
          ),
        )
      : null;
  return { count, measurements, colors, codes };
}

export function judgmentEmpty(judgment: VisionJudgment): boolean {
  return (
    judgment.count === null &&
    judgment.measurements.length === 0 &&
    judgment.colors === null &&
    judgment.codes.length === 0
  );
}

/** The `judgment` value of `vision.save`; null when no rule is set. */
export function judgmentPayload(
  judgment: VisionJudgment,
): Record<string, unknown> | null {
  if (judgmentEmpty(judgment)) return null;
  return {
    count: judgment.count,
    measurements: judgment.measurements.map((rule) => ({
      tool: rule.tool,
      nominal_mm: rule.nominal_mm,
      minus_mm: rule.minus_mm,
      plus_mm: rule.plus_mm,
    })),
    colors: judgment.colors,
    // The server ignores the value of mode "any" and stores null there.
    codes: judgment.codes.map((rule) => ({
      tool: rule.tool,
      mode: rule.mode,
      value: rule.mode === "any" ? "" : rule.value,
    })),
  };
}

/** The pose of a found part, used as `parent_ref` of a drawn child window. */
export function partPose(part: VisionPart | undefined): ParentRef | null {
  const center = part?.center_px;
  if (
    !Array.isArray(center) ||
    center.length < 2 ||
    !finite(center[0]) ||
    !finite(center[1])
  ) {
    return null;
  }
  return {
    center_px: [center[0], center[1]],
    angle_rad: finite(part?.angle_rad) ? part.angle_rad : 0,
    scale: finite(part?.scale) && part.scale > 0 ? part.scale : 1,
  };
}

/** A window with the 0.1 px and 0.1 degree resolution the fields show. */
export function roundWindow(window: ModelWindow): ModelWindow {
  const round1 = (value: number) => Math.round(value * 10) / 10;
  return {
    center_px: [round1(window.center_px[0]), round1(window.center_px[1])],
    size_px: [
      Math.max(0.1, round1(window.size_px[0])),
      Math.max(0.1, round1(window.size_px[1])),
    ],
    angle_rad: (round1((window.angle_rad * 180) / Math.PI) * Math.PI) / 180,
  };
}

/** A profile loaded into the editor, with every documented default filled in. */
export function draftFromProcess(process: VisionProcess): VisionDraft {
  const locator = process?.locator ?? ({} as VisionLocator);
  const type: LocatorType =
    locator.type === "blob"
      ? "blob"
      : locator.type === "reader"
        ? "reader"
        : "gpm";
  const childTools: ChildTool[] = [];
  if (Array.isArray(process?.child_tools)) {
    for (const entry of process.child_tools.slice(0, 8)) {
      const tool = childToolFrom(entry);
      if (tool && !childTools.some((item) => item.name === tool.name)) {
        childTools.push(tool);
      }
    }
  }
  const judgment = judgmentFrom(process?.judgment);
  return {
    id: String(process?.id ?? ""),
    revision: numberOr(process?.revision, 0),
    name: String(process?.name ?? ""),
    type,
    model_id: numberOr(locator.model_id, 1),
    searchWindow: validRegion(locator.search_window) ?? DEFAULT_SEARCH_WINDOW,
    runtimeMask: Array.isArray(locator.runtime_mask)
      ? locator.runtime_mask
          .map(validRegion)
          .filter((entry): entry is Rect => entry !== null)
      : [],
    params: paramsFrom(type, locator.params),
    objectId:
      type === "reader"
        ? ""
        : typeof process?.object_id === "string"
          ? process.object_id
          : "",
    trained:
      type !== "reader" &&
      locator.trained &&
      typeof locator.trained === "object"
        ? (locator.trained as TrainedLocator)
        : null,
    childTools,
    // A reader process has exactly one part; the server ignores the count.
    judgment: type === "reader" ? { ...judgment, count: null } : judgment,
    scaleMmPerPx:
      finite(process?.scale_mm_per_px) && process.scale_mm_per_px > 0
        ? process.scale_mm_per_px
        : null,
    programNumber:
      finite(process?.program_number) &&
      Number.isInteger(process.program_number) &&
      process.program_number >= 1 &&
      process.program_number <= 99
        ? String(process.program_number)
        : "",
    capture: process?.capture === "current" ? "current" : "inspect_a",
    dirty: false,
  };
}

export function emptyDraft(): VisionDraft {
  return {
    id: "",
    revision: 0,
    name: "",
    type: "gpm",
    model_id: 1,
    searchWindow: DEFAULT_SEARCH_WINDOW,
    runtimeMask: [],
    params: defaultGpmParams(),
    objectId: "",
    trained: null,
    childTools: [],
    judgment: emptyJudgment(),
    scaleMmPerPx: null,
    programNumber: "",
    capture: "inspect_a",
    dirty: false,
  };
}

/** A saved process counts as trained when the server stored a model for it. */
export function isTrained(process: VisionProcess | null | undefined): boolean {
  return !!process?.locator?.trained;
}

export function degrees(rad: number): number {
  return (rad * 180) / Math.PI;
}

export function radians(deg: number): number {
  return (deg * Math.PI) / 180;
}
