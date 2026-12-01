// Small number and range fields of the Vision page. Every field shows the same
// limit the validation module checks, so a red field and a disabled Save button
// never disagree.

import {
  Checkbox,
  FormControlLabel,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { within } from "./validation";

export function NumberInput({
  label,
  value,
  min,
  max,
  step = 1,
  integer = false,
  disabled,
  helperText,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  integer?: boolean;
  disabled?: boolean;
  helperText?: string;
  onChange: (value: number) => void;
}) {
  const { t } = useTranslation();
  const outOfRange = !within(value, min, max);
  const notInteger = integer && !Number.isInteger(value);
  const invalid = outOfRange || notInteger;
  return (
    <TextField
      type="number"
      size="small"
      label={label}
      value={Number.isFinite(value) ? value : ""}
      disabled={disabled}
      error={invalid}
      helperText={
        invalid
          ? notInteger && !outOfRange
            ? t("visionIntegerInvalid")
            : t("visionRangeInvalid", { min, max })
          : helperText
      }
      onChange={(event) => onChange(Number(event.target.value))}
      slotProps={{ htmlInput: { min, max, step } }}
    />
  );
}

export function RangeInput({
  label,
  value,
  min,
  max,
  step = 1,
  integer = false,
  disabled,
  onChange,
}: {
  label?: string;
  value: [number, number];
  min: number;
  max: number;
  step?: number;
  integer?: boolean;
  disabled?: boolean;
  onChange: (value: [number, number]) => void;
}) {
  const { t } = useTranslation();
  return (
    <Stack gap={0.5}>
      {label && (
        <Typography variant="caption" color="text.secondary">
          {label}
        </Typography>
      )}
      <div className="vision-range-inputs">
        <NumberInput
          label={t("visionMin")}
          value={value[0]}
          min={min}
          max={max}
          step={step}
          integer={integer}
          disabled={disabled}
          onChange={(next) => onChange([next, value[1]])}
        />
        <NumberInput
          label={t("visionMax")}
          value={value[1]}
          min={min}
          max={max}
          step={step}
          integer={integer}
          disabled={disabled}
          onChange={(next) => onChange([value[0], next])}
        />
      </div>
      {value[0] > value[1] && (
        <Typography variant="caption" color="error">
          {t("visionMinMaxInvalid")}
        </Typography>
      )}
    </Stack>
  );
}

export function OptionalNumberInput({
  label,
  value,
  defaults,
  min,
  max,
  step = 1,
  integer = false,
  disabled,
  onChange,
}: {
  label: string;
  value: number | null;
  defaults: number;
  min: number;
  max: number;
  step?: number;
  integer?: boolean;
  disabled?: boolean;
  onChange: (value: number | null) => void;
}) {
  const { t } = useTranslation();
  return (
    <Stack gap={0.5}>
      <FormControlLabel
        control={
          <Checkbox
            size="small"
            checked={value !== null}
            disabled={disabled}
            onChange={(event) =>
              onChange(event.target.checked ? defaults : null)
            }
          />
        }
        label={label}
      />
      {value !== null ? (
        <NumberInput
          label={label}
          value={value}
          min={min}
          max={max}
          step={step}
          integer={integer}
          disabled={disabled}
          onChange={onChange}
        />
      ) : (
        <Typography variant="caption" color="text.secondary">
          {t("visionFeatureOff")}
        </Typography>
      )}
    </Stack>
  );
}

export function OptionalRangeInput({
  label,
  value,
  defaults,
  min,
  max,
  step = 1,
  disabled,
  onChange,
}: {
  label: string;
  value: [number, number] | null;
  defaults: [number, number];
  min: number;
  max: number;
  step?: number;
  disabled?: boolean;
  onChange: (value: [number, number] | null) => void;
}) {
  const { t } = useTranslation();
  return (
    <div className="vision-feature">
      <FormControlLabel
        control={
          <Checkbox
            size="small"
            checked={value !== null}
            disabled={disabled}
            onChange={(event) =>
              onChange(event.target.checked ? defaults : null)
            }
          />
        }
        label={label}
      />
      {value !== null ? (
        <RangeInput
          value={value}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          onChange={onChange}
        />
      ) : (
        <Typography variant="caption" color="text.secondary">
          {t("visionFeatureOff")}
        </Typography>
      )}
    </div>
  );
}
