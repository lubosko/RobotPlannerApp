import { Stack, TextField, Typography } from "@mui/material";
import { useTranslation } from "react-i18next";

// Bin picking run method (T-113). The four numbers are the vacuum-cup check of
// the detector (robot_planner/bin_picking.py); the server receives them as
// `bin_params` with every request that carries `method`.

export type BinParams = {
  max_tilt_deg: number;
  inner_rise_min_mm: number;
  inner_rise_max_mm: number;
  outer_margin_mm: number;
};

export type BinFieldKey = keyof BinParams;

// The text of the four fields while it is being typed. It is the state in
// App.tsx so the payload and the persisted values come from one place.
export type BinFieldText = Record<BinFieldKey, string>;

export const BIN_STORAGE_KEY = "rp-bin-params";

export const DEFAULT_BIN_PARAMS: BinParams = {
  max_tilt_deg: 10,
  inner_rise_min_mm: 0,
  inner_rise_max_mm: 2,
  outer_margin_mm: 5,
};

type BinFieldSpec = {
  key: BinFieldKey;
  min: number;
  max: number;
  label: string;
  help: string;
};

// Contract of T-113: defaults and ranges of the four fields. The labels and
// the help texts live in the locale files, not here.
export const BIN_FIELDS: BinFieldSpec[] = [
  {
    key: "max_tilt_deg",
    min: 0,
    max: 30,
    label: "binMaxTilt",
    help: "binMaxTiltHelp",
  },
  {
    key: "inner_rise_min_mm",
    min: 0,
    max: 40,
    label: "binInnerRiseMin",
    help: "binInnerRiseMinHelp",
  },
  {
    key: "inner_rise_max_mm",
    min: 0,
    max: 40,
    label: "binInnerRiseMax",
    help: "binInnerRiseMaxHelp",
  },
  {
    key: "outer_margin_mm",
    min: 0,
    max: 30,
    label: "binOuterMargin",
    help: "binOuterMarginHelp",
  },
];

// A reason key of a field error; the component translates it.
export type BinFieldError =
  | "binFieldRangeInvalid"
  | "binInnerRiseOrderInvalid";

export type ParsedBinFields = {
  // Always complete numbers, so a payload can be built without casts. The
  // start and preview gates refuse an invalid field, so these values never
  // leave the PC while `valid` is false.
  params: BinParams;
  invalid: Partial<Record<BinFieldKey, BinFieldError>>;
  valid: boolean;
};

export function defaultBinText(): BinFieldText {
  return {
    max_tilt_deg: String(DEFAULT_BIN_PARAMS.max_tilt_deg),
    inner_rise_min_mm: String(DEFAULT_BIN_PARAMS.inner_rise_min_mm),
    inner_rise_max_mm: String(DEFAULT_BIN_PARAMS.inner_rise_max_mm),
    outer_margin_mm: String(DEFAULT_BIN_PARAMS.outer_margin_mm),
  };
}

// A complete number only: a decimal comma or point is accepted, but "1.2.3",
// "1e3" and a lone "-" stay invalid. An empty field is invalid too, so a
// cleared field cannot be sent as 0.
function parseFieldText(text: string): number | null {
  const normalized = text.trim().replace(",", ".");
  if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/.test(normalized)) return null;
  const value = Number(normalized);
  return Number.isFinite(value) ? value : null;
}

export function parseBinFields(text: BinFieldText): ParsedBinFields {
  const params = { ...DEFAULT_BIN_PARAMS };
  const invalid: Partial<Record<BinFieldKey, BinFieldError>> = {};
  for (const field of BIN_FIELDS) {
    const value = parseFieldText(text[field.key]);
    if (value === null || value < field.min || value > field.max) {
      invalid[field.key] = "binFieldRangeInvalid";
      continue;
    }
    params[field.key] = value;
  }
  // The cup cannot have a maximum rise below its minimum. Both fields show the
  // error, because either one may be the one that was changed last.
  if (
    !invalid.inner_rise_min_mm &&
    !invalid.inner_rise_max_mm &&
    params.inner_rise_max_mm < params.inner_rise_min_mm
  ) {
    invalid.inner_rise_min_mm = "binInnerRiseOrderInvalid";
    invalid.inner_rise_max_mm = "binInnerRiseOrderInvalid";
  }
  return {
    params,
    invalid,
    valid: Object.keys(invalid).length === 0,
  };
}

// The last values are remembered in localStorage under `rp-bin-params`, as the
// numbers that were valid. A broken or out-of-range stored value falls back to
// the default of that field instead of breaking the form.
export function loadBinFields(): BinFieldText {
  const text = defaultBinText();
  let stored: any;
  try {
    const raw = localStorage.getItem(BIN_STORAGE_KEY);
    if (!raw) return text;
    stored = JSON.parse(raw);
  } catch {
    return text;
  }
  if (!stored || typeof stored !== "object") return text;
  for (const field of BIN_FIELDS) {
    const value = stored[field.key];
    if (
      typeof value === "number" &&
      Number.isFinite(value) &&
      value >= field.min &&
      value <= field.max
    ) {
      text[field.key] = String(value);
    }
  }
  return text;
}

export function saveBinParams(params: BinParams) {
  try {
    localStorage.setItem(BIN_STORAGE_KEY, JSON.stringify(params));
  } catch {
    // Storage can be full or disabled; the form still works for this session.
  }
}

export function BinPickingFields({
  text,
  invalid,
  onChange,
}: {
  text: BinFieldText;
  invalid: Partial<Record<BinFieldKey, BinFieldError>>;
  onChange: (key: BinFieldKey, text: string) => void;
}) {
  const { t } = useTranslation();
  return (
    <Stack gap={1.5}>
      {BIN_FIELDS.map((field) => {
        const error = invalid[field.key];
        return (
          <TextField
            key={field.key}
            // Text, not number: the browser clears a number input on a decimal
            // comma before this component can keep it.
            type="text"
            label={t(field.label)}
            value={text[field.key]}
            error={!!error}
            helperText={
              error
                ? t(error, { min: field.min, max: field.max })
                : t(field.help)
            }
            onChange={(event) => onChange(field.key, event.target.value)}
            slotProps={{ htmlInput: { inputMode: "decimal" } }}
          />
        );
      })}
      <Typography variant="caption" color="text.secondary">
        {t("runMethodBinPickingNote")}
      </Typography>
    </Stack>
  );
}
