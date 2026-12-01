// The OK/NG rules of a vision process (docs/VISION_TOOLS.md, "Judgment" and
// "Stage 3 / Judgment additions").
//
// Every rule is optional: a count range, a length limit for each edge pair, the
// allowed colors of the color tools and a text rule for each barcode tool.
// Without a rule every found part is OK, as in stage 1. A reader process has
// exactly one part, so its count is neither shown nor judged. The page checks a
// regex with JavaScript before saving; the server checks it again with Python.

import {
  Alert,
  Checkbox,
  FormControlLabel,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { NumberInput, OptionalNumberInput, RangeInput } from "./fields";
import { CHILD_LIMITS, regexValid } from "./validation";
import type {
  ChildTool,
  CodeMode,
  CodeRule,
  MeasurementRule,
  VisionDraft,
  VisionJudgment,
} from "./types";
import { isBarcodeType } from "./types";

const colorToolNames = (tools: ChildTool[]) =>
  tools.filter((tool) => tool.type === "color_sort");

export function JudgmentEditor({
  draft,
  disabled,
  onChange,
}: {
  draft: VisionDraft;
  disabled: boolean;
  onChange: (patch: Partial<VisionDraft>) => void;
}) {
  const { t } = useTranslation();
  const judgment = draft.judgment;
  const setJudgment = (next: VisionJudgment) => onChange({ judgment: next });
  const edgeTools = draft.childTools.filter(
    (tool) => tool.type === "edge_pair",
  );
  const colorTools = colorToolNames(draft.childTools);
  const barcodeTools = draft.childTools.filter((tool) =>
    isBarcodeType(tool.type),
  );
  const reader = draft.type === "reader";

  const ruleFor = (name: string): MeasurementRule | undefined =>
    judgment.measurements.find((rule) => rule.tool === name);

  const toggleRule = (tool: string, checked: boolean) => {
    if (!checked) {
      setJudgment({
        ...judgment,
        measurements: judgment.measurements.filter(
          (rule) => rule.tool !== tool,
        ),
      });
      return;
    }
    if (judgment.measurements.some((rule) => rule.tool === tool)) return;
    setJudgment({
      ...judgment,
      measurements: [
        ...judgment.measurements,
        { tool, nominal_mm: 20, minus_mm: 0.3, plus_mm: 0.3 },
      ],
    });
  };

  const patchRule = (tool: string, patch: Partial<MeasurementRule>) => {
    setJudgment({
      ...judgment,
      measurements: judgment.measurements.map((rule) =>
        rule.tool === tool ? { ...rule, ...patch } : rule,
      ),
    });
  };

  const toggleColor = (colorId: number, checked: boolean) => {
    const current = judgment.colors ?? [];
    setJudgment({
      ...judgment,
      colors: checked
        ? [...current, colorId].filter(
            (id, position, all) => all.indexOf(id) === position,
          )
        : current.filter((id) => id !== colorId),
    });
  };

  const codeFor = (name: string): CodeRule | undefined =>
    judgment.codes.find((rule) => rule.tool === name);

  const toggleCode = (tool: string, checked: boolean) => {
    if (!checked) {
      setJudgment({
        ...judgment,
        codes: judgment.codes.filter((rule) => rule.tool !== tool),
      });
      return;
    }
    if (judgment.codes.some((rule) => rule.tool === tool)) return;
    setJudgment({
      ...judgment,
      codes: [...judgment.codes, { tool, mode: "any", value: "" }],
    });
  };

  const patchCode = (tool: string, patch: Partial<CodeRule>) => {
    setJudgment({
      ...judgment,
      codes: judgment.codes.map((rule) =>
        rule.tool === tool ? { ...rule, ...patch } : rule,
      ),
    });
  };

  const codeValueError = (rule: CodeRule): string | undefined => {
    if (rule.mode === "any") return undefined;
    if (rule.value.length > CHILD_LIMITS.code_value) {
      return t("visionJudgmentCodeTooLong");
    }
    if (!rule.value) return t("visionJudgmentCodeValueRequired");
    if (rule.mode === "regex" && !regexValid(rule.value)) {
      return t("visionJudgmentCodeRegexInvalid");
    }
    return undefined;
  };

  return (
    <Stack gap={2}>
      <Typography variant="caption" color="text.secondary">
        {t("visionJudgmentHint")}
      </Typography>

      {reader ? (
        <Typography variant="caption" color="text.secondary">
          {t("visionJudgmentReaderCount")}
        </Typography>
      ) : (
        <div className="vision-feature">
          <FormControlLabel
            control={
              <Checkbox
                size="small"
                checked={judgment.count !== null}
                disabled={disabled}
                onChange={(event) =>
                  setJudgment({
                    ...judgment,
                    count: event.target.checked ? [1, 1] : null,
                  })
                }
              />
            }
            label={t("visionJudgmentCount")}
          />
          {judgment.count !== null ? (
            <RangeInput
              label={t("visionJudgmentCountRange")}
              value={judgment.count}
              min={CHILD_LIMITS.count[0]}
              max={CHILD_LIMITS.count[1]}
              step={1}
              integer
              disabled={disabled}
              onChange={(value) =>
                setJudgment({ ...judgment, count: value })
              }
            />
          ) : (
            <Typography variant="caption" color="text.secondary">
              {t("visionFeatureOff")}
            </Typography>
          )}
        </div>
      )}

      <Typography variant="subtitle2">
        {t("visionJudgmentMeasurements")}
      </Typography>
      {!edgeTools.length ? (
        <Typography variant="caption" color="text.secondary">
          {t("visionJudgmentNoEdgeTools")}
        </Typography>
      ) : (
        edgeTools.map((tool) => {
          const rule = ruleFor(tool.name);
          return (
            <div className="vision-feature" key={tool.name}>
              <FormControlLabel
                control={
                  <Checkbox
                    size="small"
                    checked={!!rule}
                    disabled={disabled}
                    onChange={(event) =>
                      toggleRule(tool.name, event.target.checked)
                    }
                  />
                }
                label={t("visionJudgmentEnableTool", { name: tool.name })}
              />
              {rule ? (
                <div className="vision-fields">
                  <NumberInput
                    label={t("visionJudgmentNominal")}
                    value={rule.nominal_mm}
                    min={CHILD_LIMITS.nominal_mm[0]}
                    max={CHILD_LIMITS.nominal_mm[1]}
                    step={0.01}
                    disabled={disabled}
                    onChange={(value) =>
                      patchRule(tool.name, { nominal_mm: value })
                    }
                  />
                  <NumberInput
                    label={t("visionJudgmentMinus")}
                    value={rule.minus_mm}
                    min={CHILD_LIMITS.tolerance_mm[0]}
                    max={CHILD_LIMITS.tolerance_mm[1]}
                    step={0.01}
                    disabled={disabled}
                    onChange={(value) =>
                      patchRule(tool.name, { minus_mm: value })
                    }
                  />
                  <NumberInput
                    label={t("visionJudgmentPlus")}
                    value={rule.plus_mm}
                    min={CHILD_LIMITS.tolerance_mm[0]}
                    max={CHILD_LIMITS.tolerance_mm[1]}
                    step={0.01}
                    disabled={disabled}
                    onChange={(value) =>
                      patchRule(tool.name, { plus_mm: value })
                    }
                  />
                </div>
              ) : (
                <Typography variant="caption" color="text.secondary">
                  {t("visionFeatureOff")}
                </Typography>
              )}
            </div>
          );
        })
      )}

      <div className="vision-feature">
        <FormControlLabel
          control={
            <Checkbox
              size="small"
              checked={judgment.colors !== null}
              disabled={disabled}
              onChange={(event) =>
                setJudgment({
                  ...judgment,
                  colors: event.target.checked ? [] : null,
                })
              }
            />
          }
          label={t("visionJudgmentColors")}
        />
        {judgment.colors !== null && (
          <>
            {!colorTools.length ? (
              <Typography variant="caption" color="text.secondary">
                {t("visionJudgmentNoColorTools")}
              </Typography>
            ) : (
              colorTools.map((tool) => (
                <div key={tool.name} className="vision-color-choices">
                  <Typography variant="caption" color="text.secondary">
                    {tool.name}
                  </Typography>
                  <Stack direction="row" flexWrap="wrap">
                    {tool.colors.map((color) => (
                      <FormControlLabel
                        key={`${tool.name}-${color.id}`}
                        control={
                          <Checkbox
                            size="small"
                            checked={judgment.colors!.includes(color.id)}
                            disabled={disabled}
                            onChange={(event) =>
                              toggleColor(color.id, event.target.checked)
                            }
                          />
                        }
                        label={`${color.name} (ID ${color.id})`}
                      />
                    ))}
                  </Stack>
                </div>
              ))
            )}
            {judgment.colors !== null && !judgment.colors.length && (
              <Alert severity="warning">
                {t("visionJudgmentNoColorsSelected")}
              </Alert>
            )}
          </>
        )}
      </div>

      <Typography variant="subtitle2">
        {t("visionJudgmentCodes")}
      </Typography>
      {!barcodeTools.length ? (
        <Typography variant="caption" color="text.secondary">
          {t("visionJudgmentNoBarcodeTools")}
        </Typography>
      ) : (
        barcodeTools.map((tool) => {
          const rule = codeFor(tool.name);
          const valueError = rule ? codeValueError(rule) : undefined;
          return (
            <div className="vision-feature" key={tool.name}>
              <FormControlLabel
                control={
                  <Checkbox
                    size="small"
                    checked={!!rule}
                    disabled={disabled}
                    onChange={(event) =>
                      toggleCode(tool.name, event.target.checked)
                    }
                  />
                }
                label={t("visionJudgmentEnableCode", { name: tool.name })}
              />
              {rule ? (
                <Stack gap={1}>
                  <TextField
                    select
                    size="small"
                    label={t("visionJudgmentCodeMode")}
                    value={rule.mode}
                    disabled={disabled}
                    onChange={(event) =>
                      patchCode(tool.name, {
                        mode: event.target.value as CodeMode,
                      })
                    }
                  >
                    <MenuItem value="any">
                      {t("visionJudgmentCodeAny")}
                    </MenuItem>
                    <MenuItem value="exact">
                      {t("visionJudgmentCodeExact")}
                    </MenuItem>
                    <MenuItem value="regex">
                      {t("visionJudgmentCodeRegex")}
                    </MenuItem>
                  </TextField>
                  {rule.mode !== "any" && (
                    <TextField
                      size="small"
                      label={t("visionJudgmentCodeValue")}
                      value={rule.value}
                      error={!!valueError}
                      helperText={valueError}
                      disabled={disabled}
                      slotProps={{
                        htmlInput: {
                          maxLength: CHILD_LIMITS.code_value,
                        },
                      }}
                      onChange={(event) =>
                        patchCode(tool.name, { value: event.target.value })
                      }
                    />
                  )}
                </Stack>
              ) : (
                <Typography variant="caption" color="text.secondary">
                  {t("visionFeatureOff")}
                </Typography>
              )}
            </div>
          );
        })
      )}

      <div className="vision-feature">
        <OptionalNumberInput
          label={t("visionJudgmentScale")}
          value={draft.scaleMmPerPx}
          defaults={0.1}
          min={CHILD_LIMITS.scale_mm_per_px[0]}
          max={CHILD_LIMITS.scale_mm_per_px[1]}
          step={0.001}
          disabled={disabled}
          onChange={(value) => onChange({ scaleMmPerPx: value })}
        />
        <Typography variant="caption" color="text.secondary">
          {t("visionJudgmentScaleHint")}
        </Typography>
      </div>
    </Stack>
  );
}
