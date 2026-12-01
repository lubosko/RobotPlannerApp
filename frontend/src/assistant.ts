// Display helpers for the MCP assistant (T-072). The server (T-070) sends one
// `assistant` key in `/state`: a binding of the control holder's token and the
// proposals awaiting a person's decision. Every string shown to the operator
// comes from a translation key, so the same helpers serve the chip, the
// approval dialog and the token card.

import { mmValue } from "./units";

export type AssistantProposal = {
  id: string;
  kind: string;
  status: string;
  created_ns: number;
  expires_ns: number;
  remaining_s: number;
  params: any;
  summary: any;
  image_asset_id: string | null;
  proposed_by: {
    user_id?: string;
    username: string;
    token_id?: string;
    token_name: string;
  };
  decided_by: { username: string } | null;
  decided_ns: number | null;
  result: any;
};

// A `t` from react-i18next; the exact type differs between versions, and every
// helper below only needs this call shape.
type Translate = (key: string, options?: any) => string;

export const assistantMotionKinds = ["move_to_pose", "pick_one", "move_all"];

export const isMotionKind = (kind: string) =>
  assistantMotionKinds.includes(kind);

export const assetUrl = (assetId: string) =>
  `/api/v1/assets/${encodeURIComponent(assetId)}`;

export function assistantKindText(t: Translate, kind?: string | null): string {
  if (!kind) return t("assistantUnknown");
  return t(`assistantKind_${kind}`, { defaultValue: kind });
}

export function assistantStatusText(
  t: Translate,
  status?: string | null,
): string {
  if (!status) return "";
  return t(`assistantStatus_${status}`, { defaultValue: status });
}

export type AssistantChipColor =
  | "default"
  | "primary"
  | "secondary"
  | "error"
  | "info"
  | "success"
  | "warning";

export function assistantStatusColor(status?: string | null): AssistantChipColor {
  switch (status) {
    case "pending":
      return "warning";
    case "deciding":
      return "info";
    case "approved":
      return "success";
    case "failed":
      return "error";
    default:
      return "default";
  }
}

// The cell pose names come from the skill list already used by the cell-poses
// settings (`skillLabel_inspect_a`, `skillLabel_safe_home`).
export function assistantPoseText(
  t: Translate,
  pose?: string | null,
): string {
  if (!pose) return t("assistantUnknown");
  return t(`skillLabel_${pose}`, { defaultValue: pose });
}

export function assistantMethodText(
  t: Translate,
  method?: string | null,
): string {
  switch (method) {
    case "part":
      return t("runMethodPart");
    case "classic":
      return t("runMethodClassic");
    case "ai_vision":
      return t("runMethodAi");
    default:
      return method || t("assistantUnknown");
  }
}

export function assistantDestinationModeText(
  t: Translate,
  mode?: string | null,
): string {
  switch (mode) {
    case "fixed":
      return t("destinationModeFixed");
    case "grid":
      return t("destinationModeGrid");
    case "taught":
      return t("destinationModeTaught");
    default:
      return mode || t("assistantUnknown");
  }
}

// `motion_speeds` is stored as `{joint_percent, linear_mm_s, override_percent}`
// (robot_planner/core.py, MOTION_SPEED_LIMITS); the dotted names are accepted
// too so an older record still shows its numbers.
export function assistantSpeedsText(t: Translate, speeds: any): string {
  if (!speeds || typeof speeds !== "object") return t("assistantDefault");
  const joint = speeds.joint_percent ?? speeds.jointPercent;
  const linear = speeds.linear_mm_s ?? speeds.linearMmS;
  const override = speeds.override_percent ?? speeds.overridePercent;
  if (joint == null && linear == null && override == null) {
    return t("assistantDefault");
  }
  return t("assistantSpeeds", {
    joint: joint ?? "-",
    linear: linear ?? "-",
    override: override ?? "-",
  });
}

export function assistantMmText(
  values: any,
  digits = 1,
): string {
  if (!Array.isArray(values)) return "-";
  return values
    .map((value) =>
      typeof value === "number" && Number.isFinite(value)
        ? value.toFixed(digits)
        : "-",
    )
    .join(" / ");
}

// A destination point keeps metres in the robot base; the operator reads
// millimetres, through `units.ts` like every other length.
export function assistantDropPointText(t: Translate, point: any): string {
  if (!point || typeof point !== "object") return "-";
  const label = point.label || t("assistantUnknown");
  if (!Array.isArray(point.position_base_m)) return label;
  const position = assistantMmText(point.position_base_m.map(mmValue));
  return `${label} (${position} mm)`;
}

export function assistantTimeText(ns?: number | null): string {
  if (!ns || !Number.isFinite(ns)) return "";
  return new Date(ns / 1_000_000).toLocaleString();
}

export function assistantResultText(t: Translate, result: any): string {
  if (result == null) return "";
  if (typeof result === "string") return result;
  if (typeof result !== "object") return String(result);
  if (result.job_id) return t("assistantResultJob", { id: String(result.job_id) });
  if (result.error) {
    return t(String(result.error), { defaultValue: String(result.error) });
  }
  if (result.skill) {
    return t("assistantResultSkill", {
      skill: assistantPoseText(t, result.skill),
      state: result.state == null ? "-" : String(result.state),
    });
  }
  if (result.revision != null) {
    return t("assistantResultVerified", {
      revision: result.revision,
      score: result.score ?? "-",
    });
  }
  return JSON.stringify(result);
}
