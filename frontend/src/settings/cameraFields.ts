// Model behind the "Camera and light" tab.
//
// The server accepts a subset of the camera settings; every key is optional
// and a missing key leaves that camera property untouched. The form therefore
// keeps a third choice, "keep", beside automatic and manual, and an empty
// manual field means the key is not sent at all.
//
// The shapes here mirror robot_planner/core.py (CAMERA_SETTING_KEYS),
// robot_planner/camera_worker.py (CAMERA_SETTINGS_SCHEMA) and
// robot_planner/lighting.py (DEFAULT_TOLERANCE). Nothing in this file talks to
// the server, so it can be read and tested on its own.

import {
  vendorSettingValue,
  type VendorValueType,
} from "./vendorFields";

export type CameraChoice = "keep" | "auto" | "manual";
export type CameraSwitchChoice = "keep" | "on" | "off";

export type CameraSwitchField = {
  key: string;
  labelKey: string;
  // True for an automatic/manual choice, false for a plain on/off switch.
  auto: boolean;
};

export type CameraNumberField = {
  key: string;
  labelKey: string;
  // The switch that owns this value; the field is disabled while it is "auto".
  autoKey: string;
};

export type CameraChannel = {
  channel: "color" | "depth";
  labelKey: string;
  switches: CameraSwitchField[];
  numbers: CameraNumberField[];
};

export const CAMERA_CHANNELS: CameraChannel[] = [
  {
    channel: "color",
    labelKey: "cameraColorChannel",
    switches: [
      { key: "auto_exposure", labelKey: "cameraAutoExposure", auto: true },
      {
        key: "auto_white_balance",
        labelKey: "cameraAutoWhiteBalance",
        auto: true,
      },
    ],
    numbers: [
      { key: "exposure", labelKey: "cameraExposure", autoKey: "auto_exposure" },
      { key: "gain", labelKey: "cameraGain", autoKey: "auto_exposure" },
      {
        key: "white_balance",
        labelKey: "cameraWhiteBalance",
        autoKey: "auto_white_balance",
      },
    ],
  },
  {
    channel: "depth",
    labelKey: "cameraDepthChannel",
    switches: [
      { key: "auto_exposure", labelKey: "cameraAutoExposure", auto: true },
      { key: "laser", labelKey: "cameraLaser", auto: false },
    ],
    numbers: [
      { key: "exposure", labelKey: "cameraExposure", autoKey: "auto_exposure" },
      { key: "gain", labelKey: "cameraGain", autoKey: "auto_exposure" },
    ],
  },
];

// The choices a switch offers, with the label key of each choice.
export function cameraSwitchOptions(auto: boolean): [string, string][] {
  return auto
    ? [
        ["keep", "cameraKeep"],
        ["auto", "cameraAuto"],
        ["manual", "cameraManual"],
      ]
    : [
        ["keep", "cameraKeep"],
        ["on", "cameraOn"],
        ["off", "cameraOff"],
      ];
}


export const cameraFieldKey = (channel: string, key: string) =>
  `${channel}.${key}`;

// The order compare() reports measures in; the tab shows them in this order.
export type LightMeasure = {
  key: string;
  labelKey: string;
  // "level" is an 8-bit luminance level, "fraction" an image fraction (0-1).
  kind: "level" | "fraction";
};

export const LIGHT_MEASURES: LightMeasure[] = [
  { key: "mean_luminance", labelKey: "lightMeanLuminance", kind: "level" },
  { key: "median_luminance", labelKey: "lightMedianLuminance", kind: "level" },
  { key: "contrast", labelKey: "lightContrast", kind: "level" },
  {
    key: "overexposed_fraction",
    labelKey: "lightOverexposedFraction",
    kind: "fraction",
  },
  {
    key: "underexposed_fraction",
    labelKey: "lightUnderexposedFraction",
    kind: "fraction",
  },
  {
    key: "depth_valid_fraction",
    labelKey: "lightDepthValidFraction",
    kind: "fraction",
  },
];

export const lightMeasureKind = (key: string) =>
  LIGHT_MEASURES.find((measure) => measure.key === key)?.kind ?? "level";

export const lightMeasureLabelKey = (key: string) =>
  LIGHT_MEASURES.find((measure) => measure.key === key)?.labelKey ?? key;

// "color.exposure" -> "cameraExposure", so a report that names a property by
// its path can be shown with the same label as the form field.
export function cameraFieldLabelKey(path: string) {
  const [channel, key] = path.split(".");
  const found = CAMERA_CHANNELS.find((entry) => entry.channel === channel);
  const field = found
    ? [...found.switches, ...found.numbers].find((entry) => entry.key === key)
    : undefined;
  return field?.labelKey ?? key;
}

// Mirrors lighting.DEFAULT_TOLERANCE. An empty field means "do not send this
// measure", and the server then applies its own default, which is this value.
export const DEFAULT_LIGHT_TOLERANCE: Record<string, number> = {
  mean_luminance: 12,
  median_luminance: 12,
  contrast: 15,
  overexposed_fraction: 0.05,
  underexposed_fraction: 0.05,
  depth_valid_fraction: 0.1,
};

export type CameraDraft = {
  name: string;
  // "color.auto_exposure" -> CameraChoice / CameraSwitchChoice
  choices: Record<string, string>;
  // "color.exposure" -> text; empty means the key is not sent
  values: Record<string, string>;
  // measure -> text; empty means the server default
  tolerance: Record<string, string>;
  // Driver-specific (`vendor`) settings: key -> the text of the field. A
  // boolean is "true", "false", or "" when the operator has not touched it.
  vendor: Record<string, string>;
  // How each vendor value is typed, taken from the driver schema or from the
  // saved profile. A value without a kind is not sent.
  vendorKinds: Record<string, VendorValueType>;
  stopCycleOnLightChange: boolean;
  // The last capture the operator asked to store as the light reference.
  referenceAssetId: string | null;
  // Set by "Remove reference"; sent as clear_light_reference on the next save.
  clearReference: boolean;
};

export function emptyCameraDraft(name = ""): CameraDraft {
  const choices: Record<string, string> = {};
  const values: Record<string, string> = {};
  for (const channel of CAMERA_CHANNELS) {
    for (const field of channel.switches) {
      choices[cameraFieldKey(channel.channel, field.key)] = "keep";
    }
    for (const field of channel.numbers) {
      values[cameraFieldKey(channel.channel, field.key)] = "";
    }
  }
  const tolerance: Record<string, string> = {};
  for (const [key, value] of Object.entries(DEFAULT_LIGHT_TOLERANCE)) {
    tolerance[key] = String(value);
  }
  return {
    name,
    choices,
    values,
    tolerance,
    vendor: {},
    vendorKinds: {},
    stopCycleOnLightChange: true,
    referenceAssetId: null,
    clearReference: false,
  };
}

// A camera profile carries the vendor settings as plain JSON values, so the
// saved type is taken from the value itself. The driver schema fills the type
// when the operator edits a field the profile does not carry yet.
export type CameraSettingValue = boolean | number | string;
export type CameraSettings = Record<string, Record<string, CameraSettingValue>>;

export type CameraSettingsResult =
  | { settings: CameraSettings }
  | { settings: null; error: string };

// Build the `settings` object of profiles.save / camera/test-capture. Nothing
// is invented: a choice of "keep" and an empty field are both left out, so the
// server leaves that property as it is.
export function cameraSettingsFromDraft(draft: CameraDraft): CameraSettingsResult {
  const settings: CameraSettings = {};
  const put = (channel: string, key: string, value: boolean | number) => {
    if (!settings[channel]) settings[channel] = {};
    settings[channel][key] = value;
  };
  for (const channel of CAMERA_CHANNELS) {
    for (const field of channel.switches) {
      const choice =
        draft.choices[cameraFieldKey(channel.channel, field.key)] ?? "keep";
      if (choice === "keep") continue;
      put(channel.channel, field.key, choice === "auto" || choice === "on");
    }
    for (const field of channel.numbers) {
      // A manual value does nothing while its automatic mode is on and the
      // form disables the field then, so it is not sent either.
      const autoChoice =
        draft.choices[cameraFieldKey(channel.channel, field.autoKey)];
      if (autoChoice === "auto") continue;
      const text = (
        draft.values[cameraFieldKey(channel.channel, field.key)] ?? ""
      ).trim();
      if (text === "") continue;
      const parsed = Number(text);
      if (!Number.isInteger(parsed)) {
        return { settings: null, error: "cameraIntegerRequired" };
      }
      put(channel.channel, field.key, parsed);
    }
  }
  // Driver-specific settings are sent as the `vendor` channel. The driver
  // checks them against its own schema.
  const vendor: Record<string, CameraSettingValue> = {};
  for (const [key, text] of Object.entries(draft.vendor ?? {})) {
    const built = vendorSettingValue(draft.vendorKinds?.[key], text);
    if (!built) continue;
    if ("error" in built) return { settings: null, error: built.error };
    vendor[key] = built.value;
  }
  if (Object.keys(vendor).length) settings.vendor = vendor;
  return { settings };
}

// Load a saved profile into the form. A property the profile does not carry
// keeps the "keep" choice, which is what the profile means.
export function cameraDraftFromProfile(
  profile: any,
  fallbackName = "",
): CameraDraft {
  const draft = emptyCameraDraft(profile?.name || fallbackName);
  if (!profile) return draft;
  const settings = profile.settings ?? {};
  for (const channel of CAMERA_CHANNELS) {
    for (const field of channel.switches) {
      const value = settings[channel.channel]?.[field.key];
      if (typeof value !== "boolean") continue;
      const key = cameraFieldKey(channel.channel, field.key);
      draft.choices[key] = field.auto
        ? value
          ? "auto"
          : "manual"
        : value
          ? "on"
          : "off";
    }
    for (const field of channel.numbers) {
      const value = settings[channel.channel]?.[field.key];
      if (typeof value !== "number") continue;
      draft.values[cameraFieldKey(channel.channel, field.key)] = String(value);
    }
  }
  const tolerance = profile.light_tolerance ?? {};
  for (const key of Object.keys(draft.tolerance)) {
    if (typeof tolerance[key] === "number") {
      draft.tolerance[key] = String(tolerance[key]);
    }
  }
  const vendor = settings.vendor;
  if (vendor && typeof vendor === "object" && !Array.isArray(vendor)) {
    for (const [key, value] of Object.entries(vendor)) {
      if (typeof value === "boolean") {
        draft.vendor[key] = value ? "true" : "false";
        draft.vendorKinds[key] = "boolean";
      } else if (typeof value === "number" && Number.isFinite(value)) {
        draft.vendor[key] = String(value);
        draft.vendorKinds[key] = Number.isInteger(value) ? "integer" : "number";
      } else if (typeof value === "string") {
        draft.vendor[key] = value;
        draft.vendorKinds[key] = "string";
      }
    }
  }
  draft.stopCycleOnLightChange = profile.stop_cycle_on_light_change !== false;
  return draft;
}

// Parse the tolerance fields. An empty field is not sent, so the server uses
// its own default for that measure.
export function lightToleranceFromDraft(
  draft: CameraDraft,
): { tolerance: Record<string, number> } | { tolerance: null; error: string } {
  const tolerance: Record<string, number> = {};
  for (const [key, text] of Object.entries(draft.tolerance)) {
    const trimmed = text.trim();
    if (trimmed === "") continue;
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed) || parsed < 0 || parsed > 255) {
      return { tolerance: null, error: "cameraToleranceNumberRequired" };
    }
    tolerance[key] = parsed;
  }
  return { tolerance };
}
