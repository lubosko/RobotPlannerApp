// The locator settings of a vision process: type, model id, optional part
// profile and the parameters of docs/VISION_TOOLS.md. The server stores one
// locator of the chosen type; switching the type starts that type's documented
// defaults, because a GPM score threshold has no meaning in a blob locator.
// Stage 3 adds the reader type, which has no locator and no parameters at all.

import {
  Checkbox,
  FormControlLabel,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import type {
  AngleMethod,
  BlobParams,
  GpmParams,
  LocatorType,
  MorphologyOp,
  Polarity,
  ThresholdMode,
  VisionDraft,
} from "./types";
import { BLOB_LIMITS, GPM_LIMITS, MODEL_ID_MAX, modelIdValid } from "./validation";
import { NumberInput, OptionalRangeInput, RangeInput } from "./fields";

export function LocatorParameters({
  draft,
  objects,
  disabled,
  onChange,
  onTypeChange,
}: {
  draft: VisionDraft;
  objects: any[];
  disabled: boolean;
  onChange: (patch: Partial<VisionDraft>) => void;
  onTypeChange: (type: LocatorType) => void;
}) {
  const { t } = useTranslation();
  const reader = draft.type === "reader";
  return (
    <Stack gap={2}>
      <div className="vision-fields">
        <TextField
          select
          size="small"
          label={t("visionLocatorType")}
          value={draft.type}
          disabled={disabled}
          onChange={(event) => onTypeChange(event.target.value as LocatorType)}
        >
          <MenuItem value="gpm">{t("visionTypeGpm")}</MenuItem>
          <MenuItem value="blob">{t("visionTypeBlob")}</MenuItem>
          <MenuItem value="reader">{t("visionTypeReader")}</MenuItem>
        </TextField>
        <NumberInput
          label={t("visionModelId")}
          value={draft.model_id}
          min={1}
          max={MODEL_ID_MAX}
          step={1}
          disabled={disabled}
          helperText={
            modelIdValid(draft.model_id) ? undefined : t("visionModelIdInvalid")
          }
          onChange={(value) => onChange({ model_id: value })}
        />
        {!reader && (
          <TextField
            select
            size="small"
            label={t("object")}
            value={draft.objectId}
            disabled={disabled}
            onChange={(event) => onChange({ objectId: event.target.value })}
          >
            <MenuItem value="">{t("visionObjectNone")}</MenuItem>
            {objects.map((value: any) => (
              <MenuItem key={value.id} value={value.id}>
                {value.name} · r{value.revision}
              </MenuItem>
            ))}
          </TextField>
        )}
      </div>
      {reader ? (
        <Typography variant="caption" color="text.secondary">
          {t("visionReaderHint")}
        </Typography>
      ) : draft.type === "gpm" ? (
        <GpmFields
          params={draft.params as GpmParams}
          disabled={disabled}
          onChange={(params) => onChange({ params })}
        />
      ) : (
        <BlobFields
          params={draft.params as BlobParams}
          disabled={disabled}
          onChange={(params) => onChange({ params })}
        />
      )}
    </Stack>
  );
}

function GpmFields({
  params,
  disabled,
  onChange,
}: {
  params: GpmParams;
  disabled: boolean;
  onChange: (params: GpmParams) => void;
}) {
  const { t } = useTranslation();
  const patch = (value: Partial<GpmParams>) =>
    onChange({ ...params, ...value });
  return (
    <Stack gap={2}>
      <Typography variant="subtitle2">{t("visionGpmParams")}</Typography>
      <div className="vision-fields">
        <NumberInput
          label={t("visionScoreMin")}
          value={params.score_min}
          min={GPM_LIMITS.score_min[0]}
          max={GPM_LIMITS.score_min[1]}
          step={1}
          disabled={disabled}
          onChange={(value) => patch({ score_min: value })}
        />
        <NumberInput
          label={t("visionContrastMin")}
          value={params.contrast_min}
          min={GPM_LIMITS.contrast_min[0]}
          max={GPM_LIMITS.contrast_min[1]}
          step={1}
          integer
          disabled={disabled}
          onChange={(value) => patch({ contrast_min: value })}
        />
        <NumberInput
          label={t("visionTimeoutMs")}
          value={params.timeout_ms}
          min={GPM_LIMITS.timeout_ms[0]}
          max={GPM_LIMITS.timeout_ms[1]}
          step={100}
          integer
          disabled={disabled}
          onChange={(value) => patch({ timeout_ms: value })}
        />
        <NumberInput
          label={t("visionMaxParts")}
          value={params.max_parts}
          min={GPM_LIMITS.max_parts[0]}
          max={GPM_LIMITS.max_parts[1]}
          step={1}
          integer
          disabled={disabled}
          onChange={(value) => patch({ max_parts: value })}
        />
        <RangeInput
          label={t("visionAngleRange")}
          value={params.angle_deg}
          min={GPM_LIMITS.angle_deg[0]}
          max={GPM_LIMITS.angle_deg[1]}
          step={1}
          disabled={disabled}
          onChange={(value) => patch({ angle_deg: value })}
        />
        <RangeInput
          label={t("visionScaleRange")}
          value={params.scale_pct}
          min={GPM_LIMITS.scale_pct[0]}
          max={GPM_LIMITS.scale_pct[1]}
          step={1}
          disabled={disabled}
          onChange={(value) => patch({ scale_pct: value })}
        />
        <NumberInput
          label={t("visionOverlapMax")}
          value={params.overlap_max}
          min={GPM_LIMITS.overlap_max[0]}
          max={GPM_LIMITS.overlap_max[1]}
          step={1}
          disabled={disabled}
          onChange={(value) => patch({ overlap_max: value })}
        />
      </div>
      <FormControlLabel
        control={
          <Checkbox
            size="small"
            checked={params.ignore_polarity}
            disabled={disabled}
            onChange={(event) =>
              patch({ ignore_polarity: event.target.checked })
            }
          />
        }
        label={t("visionIgnorePolarity")}
      />
    </Stack>
  );
}

function BlobFields({
  params,
  disabled,
  onChange,
}: {
  params: BlobParams;
  disabled: boolean;
  onChange: (params: BlobParams) => void;
}) {
  const { t } = useTranslation();
  const patch = (value: Partial<BlobParams>) =>
    onChange({ ...params, ...value });
  const threshold = Array.isArray(params.threshold) ? params.threshold : [];
  const setThreshold = (index: number, value: number) => {
    const next = [...threshold];
    next[index] = value;
    patch({ threshold: next });
  };
  const setThresholdMode = (mode: ThresholdMode) => {
    if (mode === "fixed") {
      patch({ threshold_mode: mode, threshold: [threshold[0] ?? 128] });
      return;
    }
    if (mode === "dual") {
      patch({
        threshold_mode: mode,
        threshold: [threshold[0] ?? 100, threshold[1] ?? 160],
      });
      return;
    }
    patch({ threshold_mode: mode });
  };
  return (
    <Stack gap={2}>
      <Typography variant="subtitle2">{t("visionBlobParams")}</Typography>
      <div className="vision-fields">
        <TextField
          select
          size="small"
          label={t("visionThresholdMode")}
          value={params.threshold_mode}
          disabled={disabled}
          onChange={(event) =>
            setThresholdMode(event.target.value as ThresholdMode)
          }
        >
          <MenuItem value="auto">{t("visionThresholdAuto")}</MenuItem>
          <MenuItem value="fixed">{t("visionThresholdFixed")}</MenuItem>
          <MenuItem value="dual">{t("visionThresholdDual")}</MenuItem>
        </TextField>
        {params.threshold_mode !== "auto" && (
          <NumberInput
            label={
              params.threshold_mode === "dual"
                ? t("visionThresholdLow")
                : t("visionThreshold")
            }
            value={threshold[0] ?? 0}
            min={BLOB_LIMITS.threshold[0]}
            max={BLOB_LIMITS.threshold[1]}
            step={1}
            integer
            disabled={disabled}
            onChange={(value) => setThreshold(0, value)}
          />
        )}
        {params.threshold_mode === "dual" && (
          <NumberInput
            label={t("visionThresholdHigh")}
            value={threshold[1] ?? 0}
            min={BLOB_LIMITS.threshold[0]}
            max={BLOB_LIMITS.threshold[1]}
            step={1}
            integer
            disabled={disabled}
            onChange={(value) => setThreshold(1, value)}
          />
        )}
        <TextField
          select
          size="small"
          label={t("visionPolarity")}
          value={params.polarity}
          disabled={disabled}
          onChange={(event) =>
            patch({ polarity: event.target.value as Polarity })
          }
        >
          <MenuItem value="white_on_black">
            {t("visionPolarityWhite")}
          </MenuItem>
          <MenuItem value="black_on_white">
            {t("visionPolarityBlack")}
          </MenuItem>
          <MenuItem value="both">{t("visionPolarityBoth")}</MenuItem>
        </TextField>
        <TextField
          select
          size="small"
          label={t("visionMorphology")}
          value={params.morphology.op}
          disabled={disabled}
          onChange={(event) =>
            patch({
              morphology: {
                ...params.morphology,
                op: event.target.value as MorphologyOp,
              },
            })
          }
        >
          <MenuItem value="none">{t("visionMorphNone")}</MenuItem>
          <MenuItem value="erode">{t("visionMorphErode")}</MenuItem>
          <MenuItem value="dilate">{t("visionMorphDilate")}</MenuItem>
          <MenuItem value="open">{t("visionMorphOpen")}</MenuItem>
          <MenuItem value="close">{t("visionMorphClose")}</MenuItem>
        </TextField>
        <NumberInput
          label={t("visionMorphCount")}
          value={params.morphology.count}
          min={BLOB_LIMITS.morph_count[0]}
          max={BLOB_LIMITS.morph_count[1]}
          step={1}
          integer
          disabled={disabled || params.morphology.op === "none"}
          onChange={(value) =>
            patch({
              morphology: { ...params.morphology, count: value },
            })
          }
        />
        <TextField
          select
          size="small"
          label={t("visionAngleMethod")}
          value={params.angle_method}
          disabled={disabled}
          onChange={(event) =>
            patch({ angle_method: event.target.value as AngleMethod })
          }
        >
          <MenuItem value="inertia">{t("visionAngleInertia")}</MenuItem>
          <MenuItem value="min_rect">{t("visionAngleMinRect")}</MenuItem>
        </TextField>
        <NumberInput
          label={t("visionMaxParts")}
          value={params.max_parts}
          min={BLOB_LIMITS.max_parts[0]}
          max={BLOB_LIMITS.max_parts[1]}
          step={1}
          integer
          disabled={disabled}
          onChange={(value) => patch({ max_parts: value })}
        />
      </div>
      <FormControlLabel
        control={
          <Checkbox
            size="small"
            checked={params.touching_window}
            disabled={disabled}
            onChange={(event) =>
              patch({ touching_window: event.target.checked })
            }
          />
        }
        label={t("visionTouchingWindow")}
      />
      <Typography variant="subtitle2">{t("visionBlobFeatures")}</Typography>
      <div className="vision-features">
        <OptionalRangeInput
          label={t("visionAreaPx")}
          value={params.area_px}
          defaults={[0, 100_000]}
          min={BLOB_LIMITS.area_px[0]}
          max={BLOB_LIMITS.area_px[1]}
          disabled={disabled}
          onChange={(value) => patch({ area_px: value })}
        />
        <OptionalRangeInput
          label={t("visionPerimeterPx")}
          value={params.perimeter_px}
          defaults={[0, 100_000]}
          min={BLOB_LIMITS.perimeter_px[0]}
          max={BLOB_LIMITS.perimeter_px[1]}
          disabled={disabled}
          onChange={(value) => patch({ perimeter_px: value })}
        />
        <OptionalRangeInput
          label={t("visionCircularity")}
          value={params.circularity}
          defaults={[0, 1]}
          min={BLOB_LIMITS.circularity[0]}
          max={BLOB_LIMITS.circularity[1]}
          step={0.01}
          disabled={disabled}
          onChange={(value) => patch({ circularity: value })}
        />
        <OptionalRangeInput
          label={t("visionSemiMajorPx")}
          value={params.semi_major_px}
          defaults={[0, 1_000]}
          min={BLOB_LIMITS.semi_major_px[0]}
          max={BLOB_LIMITS.semi_major_px[1]}
          disabled={disabled}
          onChange={(value) => patch({ semi_major_px: value })}
        />
        <OptionalRangeInput
          label={t("visionSemiMinorPx")}
          value={params.semi_minor_px}
          defaults={[0, 1_000]}
          min={BLOB_LIMITS.semi_minor_px[0]}
          max={BLOB_LIMITS.semi_minor_px[1]}
          disabled={disabled}
          onChange={(value) => patch({ semi_minor_px: value })}
        />
        <OptionalRangeInput
          label={t("visionElongation")}
          value={params.elongation}
          defaults={[1, 10]}
          min={BLOB_LIMITS.elongation[0]}
          max={BLOB_LIMITS.elongation[1]}
          step={0.1}
          disabled={disabled}
          onChange={(value) => patch({ elongation: value })}
        />
      </div>
      <Typography variant="caption" color="text.secondary">
        {t("visionBlobTeachHint")}
      </Typography>
    </Stack>
  );
}
