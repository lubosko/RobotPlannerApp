import {
  Button,
  FormControlLabel,
  MenuItem,
  Stack,
  Switch,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import type { CameraDraft } from "./cameraFields";
import {
  vendorDescription,
  vendorLabel,
  vendorValueType,
  type VendorFieldSchema,
  type VendorSettingsSchema,
  type VendorValueType,
} from "./vendorFields";

// The fields of `describe.settings_schema.vendor`, rendered under the common
// camera fields with the same save flow. A driver without vendor settings
// renders nothing.
export function CameraVendorFields({
  schema,
  draft,
  onChange,
}: {
  schema: VendorSettingsSchema | null | undefined;
  draft: CameraDraft;
  onChange: (value: CameraDraft) => void;
}) {
  const { t, i18n } = useTranslation();
  const language = i18n.language || "en";
  const entries = Object.entries(schema ?? {}).filter(
    ([, field]) => vendorValueType(field) !== null,
  );
  if (!entries.length) return null;

  // The text is kept in the draft with its type, so the profile save can send
  // a boolean or a number without asking the driver again.
  const set = (key: string, text: string, kind: VendorValueType) =>
    onChange({
      ...draft,
      vendor: { ...draft.vendor, [key]: text },
      vendorKinds: { ...draft.vendorKinds, [key]: kind },
    });

  const note = (key: string, field: VendorFieldSchema) => {
    const parts: string[] = [];
    const description = vendorDescription(field, language);
    if (description) parts.push(description);
    if (typeof field.unit === "string" && field.unit !== "") {
      parts.push(`${t("cameraUnit")}: ${field.unit}`);
    }
    if (
      typeof field.minimum === "number" ||
      typeof field.maximum === "number"
    ) {
      const minimum = typeof field.minimum === "number" ? field.minimum : "—";
      const maximum = typeof field.maximum === "number" ? field.maximum : "—";
      parts.push(`${t("cameraRange")}: ${minimum}–${maximum}`);
    }
    if (field.step !== undefined) {
      parts.push(`${t("cameraStep")}: ${field.step}`);
    }
    if (draft.vendor[key] === undefined || draft.vendor[key] === "") {
      parts.push(t("cameraVendorKeep"));
    }
    return parts.join(" · ") || undefined;
  };

  return (
    <div>
      <Typography variant="subtitle1" sx={{ mb: 0.5 }}>
        {t("cameraVendorSettings")}
      </Typography>
      <Typography
        variant="caption"
        color="text.secondary"
        sx={{ display: "block", mb: 1.5 }}
      >
        {t("cameraVendorNote")}
      </Typography>
      <Stack gap={1.5}>
        {entries.map(([key, field]) => {
          const kind = vendorValueType(field) as VendorValueType;
          // The driver schema decides how the value is rendered and sent. A
          // value loaded from a profile is kept as the text the profile holds.
          const text = draft.vendor[key] ?? "";
          const label = vendorLabel(key, field, language);
          if (kind === "boolean") {
            return (
              <Stack key={key} gap={0.25}>
                <FormControlLabel
                  control={
                    <Switch
                      checked={text === "true"}
                      onChange={(event) =>
                        set(key, event.target.checked ? "true" : "false", kind)
                      }
                    />
                  }
                  label={label}
                />
                <Stack
                  direction="row"
                  gap={1}
                  alignItems="center"
                  sx={{ ml: 1 }}
                >
                  <Typography
                    variant="caption"
                    color="text.secondary"
                    sx={{ flex: 1 }}
                  >
                    {note(key, field)}
                  </Typography>
                  {text !== "" && (
                    <Button size="small" onClick={() => set(key, "", kind)}>
                      {t("cameraVendorClear")}
                    </Button>
                  )}
                </Stack>
              </Stack>
            );
          }
          if (kind === "integer" || kind === "number") {
            return (
              <TextField
                key={key}
                type="number"
                label={label}
                value={text}
                helperText={note(key, field)}
                onChange={(event) => set(key, event.target.value, kind)}
                slotProps={{
                  htmlInput: {
                    min: field.minimum,
                    max: field.maximum,
                    step:
                      field.step !== undefined
                        ? field.step
                        : kind === "integer"
                          ? 1
                          : "any",
                  },
                }}
              />
            );
          }
          if (Array.isArray(field.enum) && field.enum.length) {
            return (
              <TextField
                key={key}
                select
                label={label}
                value={text}
                helperText={note(key, field)}
                onChange={(event) => set(key, event.target.value, kind)}
              >
                <MenuItem value="">{t("cameraKeep")}</MenuItem>
                {text !== "" &&
                  !field.enum.some((option) => String(option) === text) && (
                    // Keep a stored value the current schema no longer lists.
                    <MenuItem value={text}>{text}</MenuItem>
                  )}
                {field.enum.map((option) => (
                  <MenuItem key={String(option)} value={String(option)}>
                    {String(option)}
                  </MenuItem>
                ))}
              </TextField>
            );
          }
          return (
            <TextField
              key={key}
              label={label}
              value={text}
              helperText={note(key, field)}
              onChange={(event) => set(key, event.target.value, kind)}
              // robot_planner/core.py limits a vendor string to 200 characters.
              slotProps={{ htmlInput: { maxLength: 200 } }}
            />
          );
        })}
      </Stack>
    </div>
  );
}
