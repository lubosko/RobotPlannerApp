// Driver-specific camera settings (the `vendor` channel of
// docs/CAMERA_CONTRACT.md, sections 5.1 and 5.2).
//
// The host stores them in a camera profile under `settings.vendor`. The shape
// of each field comes from `describe.settings_schema.vendor`, and the driver
// checks the values against it; a value that does not fit is answered with
// CAMERA_SETTINGS_INVALID. Nothing in this file talks to the server, so it can
// be read and tested on its own.

export type VendorValueType = "boolean" | "integer" | "number" | "string";

export type VendorFieldSchema = {
  type?: string;
  enum?: Array<string | number>;
  minimum?: number;
  maximum?: number;
  step?: number;
  unit?: string;
  // Texts by language, "en" being the fallback.
  title?: Record<string, string>;
  description?: Record<string, string>;
};

export type VendorSettingsSchema = Record<string, VendorFieldSchema>;

// The type the form renders, or null for a rule this client does not know.
export function vendorValueType(
  field: VendorFieldSchema | undefined,
): VendorValueType | null {
  switch (field?.type) {
    case "boolean":
      return "boolean";
    case "integer":
      return "integer";
    case "number":
      return "number";
    case "string":
      return "string";
    default:
      return null;
  }
}

const languageText = (
  texts: Record<string, string> | undefined,
  language: string,
): string | null => {
  if (!texts) return null;
  const base = (language || "en").split("-")[0];
  for (const candidate of [texts[base], texts.en]) {
    if (typeof candidate === "string" && candidate.trim() !== "") {
      return candidate;
    }
  }
  return null;
};

// The field title in the interface language, then English, then the key.
export function vendorLabel(
  key: string,
  field: VendorFieldSchema,
  language: string,
): string {
  return languageText(field?.title, language) ?? key;
}

export function vendorDescription(
  field: VendorFieldSchema,
  language: string,
): string | null {
  return languageText(field?.description, language);
}

export type VendorSetting =
  | { value: boolean | number | string }
  | { error: string }
  | null;

// The value to send for one field, or null when the operator left the field
// empty ("keep the camera's value") or a boolean was never touched.
export function vendorSettingValue(
  kind: VendorValueType | undefined,
  text: string,
): VendorSetting {
  if (kind === "boolean") {
    // Any other text means the switch was never touched.
    if (text === "true") return { value: true };
    if (text === "false") return { value: false };
    return null;
  }
  const trimmed = text.trim();
  if (trimmed === "") return null;
  if (kind === "integer") {
    const value = Number(trimmed);
    return Number.isInteger(value)
      ? { value }
      : { error: "cameraVendorIntegerRequired" };
  }
  if (kind === "number") {
    const value = Number(trimmed);
    return Number.isFinite(value)
      ? { value }
      : { error: "cameraVendorNumberRequired" };
  }
  return { value: text };
}
