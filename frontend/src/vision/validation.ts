// The limits docs/VISION_TOOLS.md gives for each locator parameter. The fields
// use the same functions, so the red border and the disabled Save button agree.

import type {
  BarcodeFormat,
  BarcodeParams,
  BarcodeToolType,
  BlobParams,
  ChildTool,
  ChildToolParams,
  CodeRule,
  ColorSortParams,
  EdgePairParams,
  FeatureRange,
  GpmParams,
  MeasurementRule,
  ModelWindow,
  ParentRef,
  VisionDraft,
  VisionJudgment,
} from "./types";
import { barcodeFormats, isBarcodeType } from "./types";

export const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

export const within = (value: unknown, min: number, max: number): boolean =>
  finite(value) && value >= min && value <= max;

export const rangeWithin = (
  value: [number, number],
  min: number,
  max: number,
): boolean =>
  within(value[0], min, max) && within(value[1], min, max) && value[0] <= value[1];

/** GPM ranges and defaults (docs/VISION_TOOLS.md, "GPM locator"). */
export const GPM_LIMITS = {
  score_min: [10, 100],
  contrast_min: [1, 255],
  angle_deg: [-180, 180],
  scale_pct: [50, 200],
  overlap_max: [0, 100],
  timeout_ms: [100, 10000],
  max_parts: [1, 100],
} as const;

export const BLOB_LIMITS = {
  threshold: [0, 255],
  morph_count: [1, 10],
  max_parts: [1, 100],
  area_px: [0, 1_000_000],
  perimeter_px: [0, 1_000_000],
  circularity: [0, 1],
  semi_major_px: [0, 100_000],
  semi_minor_px: [0, 100_000],
  elongation: [1, 10_000],
} as const;

// The vision service accepts a model id from 1 to 255 (vision_service.py,
// validate_locator).
export const MODEL_ID_MAX = 255;

// Stage 4B: the PLC selects a process by a whole number from 1 to 99; an empty
// field means the process has no program number.
export const PROGRAM_NUMBER_LIMITS = { min: 1, max: 99 } as const;

export function programNumberValid(text: string): boolean {
  const value = text.trim();
  if (value === "") return true;
  if (!/^[0-9]{1,2}$/.test(value)) return false;
  const number = Number(value);
  return (
    number >= PROGRAM_NUMBER_LIMITS.min && number <= PROGRAM_NUMBER_LIMITS.max
  );
}

export function modelIdValid(value: unknown): boolean {
  return (
    finite(value) &&
    Number.isInteger(value) &&
    value >= 1 &&
    value <= MODEL_ID_MAX
  );
}

export function gpmParamsValid(params: GpmParams): boolean {
  return (
    within(params.score_min, ...GPM_LIMITS.score_min) &&
    within(params.contrast_min, ...GPM_LIMITS.contrast_min) &&
    Number.isInteger(params.contrast_min) &&
    rangeWithin(params.angle_deg, ...GPM_LIMITS.angle_deg) &&
    rangeWithin(params.scale_pct, ...GPM_LIMITS.scale_pct) &&
    within(params.overlap_max, ...GPM_LIMITS.overlap_max) &&
    within(params.timeout_ms, ...GPM_LIMITS.timeout_ms) &&
    Number.isInteger(params.timeout_ms) &&
    within(params.max_parts, ...GPM_LIMITS.max_parts) &&
    Number.isInteger(params.max_parts) &&
    typeof params.ignore_polarity === "boolean"
  );
}

function featureRangeValid(
  range: FeatureRange,
  min: number,
  max: number,
): boolean {
  return range === null || rangeWithin(range, min, max);
}

export function blobParamsValid(params: BlobParams): boolean {
  const thresholdOk =
    params.threshold.every((value) => Number.isInteger(value)) &&
    (params.threshold_mode === "auto"
      ? params.threshold.every((value) => within(value, 0, 255))
      : params.threshold_mode === "fixed"
        ? params.threshold.length === 1 &&
          within(params.threshold[0], 0, 255)
        : params.threshold.length === 2 &&
          params.threshold.every((value) => within(value, 0, 255)));
  return (
    thresholdOk &&
    ["white_on_black", "black_on_white", "both"].includes(params.polarity) &&
    ["none", "erode", "dilate", "open", "close"].includes(
      params.morphology.op,
    ) &&
    within(params.morphology.count, ...BLOB_LIMITS.morph_count) &&
    Number.isInteger(params.morphology.count) &&
    ["inertia", "min_rect"].includes(params.angle_method) &&
    typeof params.touching_window === "boolean" &&
    featureRangeValid(params.area_px, ...BLOB_LIMITS.area_px) &&
    featureRangeValid(params.perimeter_px, ...BLOB_LIMITS.perimeter_px) &&
    featureRangeValid(params.circularity, ...BLOB_LIMITS.circularity) &&
    featureRangeValid(params.semi_major_px, ...BLOB_LIMITS.semi_major_px) &&
    featureRangeValid(params.semi_minor_px, ...BLOB_LIMITS.semi_minor_px) &&
    featureRangeValid(params.elongation, ...BLOB_LIMITS.elongation) &&
    within(params.max_parts, ...BLOB_LIMITS.max_parts) &&
    Number.isInteger(params.max_parts)
  );
}

export function draftParamsValid(draft: VisionDraft): boolean {
  if (draft.type === "reader") return true;
  return draft.type === "gpm"
    ? gpmParamsValid(draft.params as GpmParams)
    : blobParamsValid(draft.params as BlobParams);
}

// Stage 2 limits (docs/VISION_TOOLS.md, "Child tools", "Edge pair",
// "Color sorting" and "Judgment"; the server validates the same ranges).
export const CHILD_LIMITS = {
  max_tools: 8,
  name: 40,
  contrast_min: [1, 255],
  length_px: [0, 5000],
  standard_px: [0.1, 5000],
  hue_tol_deg: [1, 180],
  sat_tol_pct: [1, 100],
  min_saturation_pct: [0, 100],
  otherwise_value: [0, 255],
  hue: [0, 360],
  saturation: [0, 100],
  intensity: [0, 255],
  color_id: [1, 99],
  count: [0, 1000],
  nominal_mm: [0, 10_000],
  tolerance_mm: [0, 1000],
  scale_mm_per_px: [0.001, 10],
  angle_rad: [-7, 7],
  code_value: 200,
} as const;

export function childToolNameValid(name: string): boolean {
  const trimmed = name.trim();
  return trimmed.length >= 1 && trimmed.length <= CHILD_LIMITS.name;
}

function windowValid(window: ModelWindow): boolean {
  return (
    finite(window.center_px[0]) &&
    finite(window.center_px[1]) &&
    window.center_px[0] >= 0 &&
    window.center_px[1] >= 0 &&
    finite(window.size_px[0]) &&
    finite(window.size_px[1]) &&
    window.size_px[0] >= 2 &&
    window.size_px[1] >= 2 &&
    within(window.angle_rad, ...CHILD_LIMITS.angle_rad)
  );
}

function parentRefValid(parent: ParentRef): boolean {
  return (
    finite(parent.center_px[0]) &&
    finite(parent.center_px[1]) &&
    parent.center_px[0] >= 0 &&
    parent.center_px[1] >= 0 &&
    within(parent.angle_rad, ...CHILD_LIMITS.angle_rad) &&
    within(parent.scale, 0.1, 10)
  );
}

function edgePairParamsValid(params: EdgePairParams): boolean {
  return (
    within(params.contrast_min, ...CHILD_LIMITS.contrast_min) &&
    Number.isInteger(params.contrast_min) &&
    rangeWithin(params.length_px, ...CHILD_LIMITS.length_px) &&
    (params.standard_px === null ||
      within(params.standard_px, ...CHILD_LIMITS.standard_px)) &&
    ["any", "dark_light", "light_dark"].includes(params.polarity)
  );
}

function colorSortParamsValid(params: ColorSortParams): boolean {
  return (
    within(params.hue_tol_deg, ...CHILD_LIMITS.hue_tol_deg) &&
    typeof params.use_saturation === "boolean" &&
    within(params.sat_tol_pct, ...CHILD_LIMITS.sat_tol_pct) &&
    within(params.min_saturation_pct, ...CHILD_LIMITS.min_saturation_pct) &&
    ["none", "invalidate", "add_id"].includes(params.on_match) &&
    ["none", "invalidate", "add_value"].includes(params.otherwise) &&
    within(params.otherwise_value, ...CHILD_LIMITS.otherwise_value) &&
    Number.isInteger(params.otherwise_value)
  );
}

function barcodeParamsValid(tool: ChildTool): boolean {
  if (!isBarcodeType(tool.type)) return false;
  const params = tool.params as BarcodeParams;
  const allowed: BarcodeFormat[] = barcodeFormats(tool.type as BarcodeToolType);
  if (!Array.isArray(params.formats) || !params.formats.length) return false;
  if (new Set(params.formats).size !== params.formats.length) return false;
  if (!params.formats.every((format) => allowed.includes(format))) return false;
  return (
    typeof params.try_rotate === "boolean" &&
    typeof params.try_downscale === "boolean"
  );
}

export function childParamsValid(tool: ChildTool): boolean {
  if (isBarcodeType(tool.type)) return barcodeParamsValid(tool);
  const params = tool.params as ChildToolParams;
  return tool.type === "color_sort"
    ? colorSortParamsValid(params as ColorSortParams)
    : edgePairParamsValid(params as EdgePairParams);
}

export function childToolValid(
  tool: ChildTool,
  requireParent = true,
): boolean {
  const parentOk =
    tool.parent_ref === null
      ? !requireParent
      : parentRefValid(tool.parent_ref);
  return (
    childToolNameValid(tool.name) &&
    windowValid(tool.window) &&
    parentOk &&
    childParamsValid(tool) &&
    (tool.type !== "color_sort" || colorsValid(tool.colors))
  );
}

function colorsValid(colors: ChildTool["colors"]): boolean {
  const ids = new Set<number>();
  for (const color of colors) {
    if (!Number.isInteger(color.id)) return false;
    if (!within(color.id, ...CHILD_LIMITS.color_id)) return false;
    if (ids.has(color.id)) return false;
    ids.add(color.id);
    if (!childToolNameValid(color.name)) return false;
    if (!within(color.hue, ...CHILD_LIMITS.hue)) return false;
    if (!within(color.saturation, ...CHILD_LIMITS.saturation)) return false;
    if (!within(color.intensity, ...CHILD_LIMITS.intensity)) return false;
    if (!finite(color.hue_std) || !finite(color.sat_std)) return false;
  }
  return true;
}

export function childToolsValid(
  tools: ChildTool[],
  requireParent = true,
): boolean {
  if (tools.length > CHILD_LIMITS.max_tools) return false;
  const names = new Set<string>();
  for (const tool of tools) {
    const name = tool.name.trim();
    if (names.has(name)) return false;
    names.add(name);
    if (!childToolValid(tool, requireParent)) return false;
  }
  return true;
}

/** The page checks a regex with JavaScript; the server checks it with Python. */
export function regexValid(value: string): boolean {
  try {
    // The page and the server both use the whole text, so no flags are needed.
    new RegExp(value);
    return true;
  } catch {
    return false;
  }
}

function codeRuleValid(rule: CodeRule, codeNames: Set<string>): boolean {
  if (!codeNames.has(rule.tool)) return false;
  if (rule.mode !== "any" && rule.mode !== "exact" && rule.mode !== "regex") {
    return false;
  }
  if (rule.value.length > CHILD_LIMITS.code_value) return false;
  if (rule.mode === "any") return true;
  if (!rule.value) return false;
  return rule.mode === "regex" ? regexValid(rule.value) : true;
}

function measurementRuleValid(
  rule: MeasurementRule,
  edgeNames: Set<string>,
): boolean {
  return (
    edgeNames.has(rule.tool) &&
    within(rule.nominal_mm, ...CHILD_LIMITS.nominal_mm) &&
    within(rule.minus_mm, ...CHILD_LIMITS.tolerance_mm) &&
    within(rule.plus_mm, ...CHILD_LIMITS.tolerance_mm)
  );
}

export function judgmentValid(draft: VisionDraft): boolean {
  const judgment: VisionJudgment = draft.judgment;
  if (judgment.count !== null) {
    if (
      !within(judgment.count[0], ...CHILD_LIMITS.count) ||
      !within(judgment.count[1], ...CHILD_LIMITS.count) ||
      !Number.isInteger(judgment.count[0]) ||
      !Number.isInteger(judgment.count[1]) ||
      judgment.count[0] > judgment.count[1]
    ) {
      return false;
    }
  }
  const edgeNames = new Set(
    draft.childTools
      .filter((tool) => tool.type === "edge_pair")
      .map((tool) => tool.name.trim()),
  );
  const judged = new Set<string>();
  for (const rule of judgment.measurements) {
    if (!measurementRuleValid(rule, edgeNames)) return false;
    if (judged.has(rule.tool)) return false;
    judged.add(rule.tool);
  }
  if (judgment.colors !== null) {
    const taught = new Set(
      draft.childTools
        .filter((tool) => tool.type === "color_sort")
        .flatMap((tool) => tool.colors.map((color) => color.id)),
    );
    if (!judgment.colors.every((id) => taught.has(id))) return false;
  }
  const codeNames = new Set(
    draft.childTools
      .filter((tool) => isBarcodeType(tool.type))
      .map((tool) => tool.name.trim()),
  );
  const judgedCodes = new Set<string>();
  for (const rule of judgment.codes) {
    if (!codeRuleValid(rule, codeNames)) return false;
    if (judgedCodes.has(rule.tool)) return false;
    judgedCodes.add(rule.tool);
  }
  if (draft.scaleMmPerPx !== null) {
    if (!within(draft.scaleMmPerPx, ...CHILD_LIMITS.scale_mm_per_px)) {
      return false;
    }
  }
  return true;
}

export function draftValid(draft: VisionDraft): boolean {
  return (
    !!draft.name.trim() &&
    draft.name.trim().length <= 120 &&
    modelIdValid(draft.model_id) &&
    draftParamsValid(draft) &&
    childToolsValid(draft.childTools, draft.type !== "reader") &&
    judgmentValid(draft) &&
    programNumberValid(draft.programNumber)
  );
}
