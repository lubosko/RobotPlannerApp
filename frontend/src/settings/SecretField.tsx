// A password field with a show toggle, used by the OPC UA login (T-087).
// The value is kept as the operator typed it.
import { useState, type ReactNode } from "react";
import { IconButton, InputAdornment, TextField } from "@mui/material";
import { Visibility, VisibilityOff } from "@mui/icons-material";
import { useTranslation } from "react-i18next";

export function SecretField({
  label,
  value,
  onChange,
  helperText,
  error,
  disabled,
  autoComplete,
  fullWidth,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  helperText?: ReactNode;
  error?: boolean;
  disabled?: boolean;
  autoComplete?: string;
  fullWidth?: boolean;
}) {
  const { t } = useTranslation();
  const [show, setShow] = useState(false);
  return (
    <TextField
      size="small"
      fullWidth={fullWidth}
      label={label}
      type={show ? "text" : "password"}
      value={value}
      error={error}
      helperText={helperText}
      disabled={disabled}
      autoComplete={autoComplete}
      onChange={(event) => onChange(event.target.value)}
      slotProps={{
        input: {
          endAdornment: (
            <InputAdornment position="end">
              <IconButton
                size="small"
                edge="end"
                aria-label={t(show ? "hideSecret" : "showSecret")}
                title={t(show ? "hideSecret" : "showSecret")}
                disabled={disabled}
                onClick={() => setShow((current) => !current)}
              >
                {show ? (
                  <VisibilityOff fontSize="small" />
                ) : (
                  <Visibility fontSize="small" />
                )}
              </IconButton>
            </InputAdornment>
          ),
        },
      }}
    />
  );
}
