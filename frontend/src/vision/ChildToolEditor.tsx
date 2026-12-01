// The editor of one child tool (docs/VISION_TOOLS.md, "Child tools").
//
// An edge pair measures a length in pixels along the long side of its window;
// a color sorting tool measures HSI in its window and matches the taught colors;
// a barcode tool reads 1-D or 2-D codes in its window. The window belongs to the
// reference image and moves with the part named by `parent_ref`; in a reader
// process it is fixed and `parent_ref` is null.

import {
  Alert,
  Button,
  Checkbox,
  FormControlLabel,
  IconButton,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { Delete, Gesture } from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { NumberInput, OptionalNumberInput, RangeInput } from "./fields";
import {
  CHILD_LIMITS,
  childToolNameValid,
} from "./validation";
import type {
  BarcodeFormat,
  BarcodeParams,
  BarcodeToolType,
  ChildTool,
  ColorSortParams,
  EdgePairParams,
  ModelWindow,
  TrainedColor,
} from "./types";
import { barcodeFormats, isBarcodeType } from "./types";

/** The locale key of each format label; the code itself is not translated. */
const FORMAT_KEYS: Record<BarcodeFormat, string> = {
  itf: "visionBarcodeFormatItf",
  code39: "visionBarcodeFormatCode39",
  codabar: "visionBarcodeFormatCodabar",
  ean_upc: "visionBarcodeFormatEanUpc",
  code128: "visionBarcodeFormatCode128",
  data_matrix: "visionBarcodeFormatDataMatrix",
  qr: "visionBarcodeFormatQr",
};

const swatch = (color: TrainedColor) => {
  // Intensity is 0..255, so it maps directly to the lightness of the swatch.
  const lightness = Math.max(8, Math.min(92, (color.intensity / 255) * 100));
  return {
    background: `hsl(${color.hue}, ${Math.max(0, Math.min(100, color.saturation))}%, ${lightness}%)`,
  };
};

export type ChildToolEditorProps = {
  tool: ChildTool;
  tools: ChildTool[];
  disabled: boolean;
  busy: boolean;
  hasPart: boolean;
  /** A reader process has fixed windows and no parent part. */
  readerProcess: boolean;
  partText: string | null;
  teachArea: ModelWindow | null;
  retrainColor: number | null;
  newColorName: string;
  onPatch: (patch: Partial<ChildTool>) => void;
  onDelete: () => void;
  onDrawWindow: () => void;
  onTeachColor: () => void;
  onRetrainColor: (colorId: number) => void;
  onDeleteColor: (colorId: number) => void;
  onNewColorName: (name: string) => void;
};

export function ChildToolEditor({
  tool,
  tools,
  disabled,
  busy,
  hasPart,
  readerProcess,
  partText,
  teachArea,
  retrainColor,
  newColorName,
  onPatch,
  onDelete,
  onDrawWindow,
  onTeachColor,
  onRetrainColor,
  onDeleteColor,
  onNewColorName,
}: ChildToolEditorProps) {
  const { t } = useTranslation();
  const name = tool.name.trim();
  const duplicate = tools.some(
    (other) => other !== tool && other.name.trim() === name,
  );
  const nameInvalid = !childToolNameValid(tool.name);
  const nameError = nameInvalid
    ? t("visionChildNameInvalid")
    : duplicate
      ? t("visionChildNameDuplicate")
      : undefined;
  // A GPM or blob child window is anchored to a found part; a reader window is
  // fixed on the reference image and can be drawn at any time.
  const needsPart = !readerProcess && !hasPart;

  return (
    <Stack gap={2}>
      <div className="vision-image-head">
        <Typography variant="subtitle1">
          {t(
            tool.type === "color_sort"
              ? "visionChildColorSort"
              : tool.type === "barcode_1d"
                ? "visionChildBarcode1d"
                : tool.type === "barcode_2d"
                  ? "visionChildBarcode2d"
                  : "visionChildEdgePair",
          )}
        </Typography>
        <Button
          size="small"
          color="error"
          startIcon={<Delete />}
          disabled={disabled || busy}
          onClick={onDelete}
        >
          {t("visionChildDelete")}
        </Button>
      </div>

      <div className="vision-fields">
        <TextField
          size="small"
          label={t("visionChildName")}
          value={tool.name}
          error={!!nameError}
          helperText={nameError}
          disabled={disabled || busy}
          onChange={(event) => onPatch({ name: event.target.value })}
        />
      </div>

      {needsPart && (
        <Alert severity="warning">{t("visionChildNeedsPart")}</Alert>
      )}

      <Stack gap={1}>
        <Typography variant="subtitle2">{t("visionChildWindow")}</Typography>
        <Typography variant="caption" color="text.secondary">
          {readerProcess
            ? t("visionParentReaderWindow")
            : `${t("visionParentPart")}: ${partText ?? t("visionParentRefMissing")}`}
        </Typography>
        <div className="vision-model-fields">
          <NumberInput
            label={t("visionCenterX")}
            value={tool.window.center_px[0]}
            min={0}
            max={20000}
            step={0.1}
            disabled={disabled || busy}
            onChange={(value) =>
              onPatch({
                window: {
                  ...tool.window,
                  center_px: [value, tool.window.center_px[1]],
                },
              })
            }
          />
          <NumberInput
            label={t("visionCenterY")}
            value={tool.window.center_px[1]}
            min={0}
            max={20000}
            step={0.1}
            disabled={disabled || busy}
            onChange={(value) =>
              onPatch({
                window: {
                  ...tool.window,
                  center_px: [tool.window.center_px[0], value],
                },
              })
            }
          />
          <NumberInput
            label={t("visionChildLength")}
            value={tool.window.size_px[0]}
            min={2}
            max={CHILD_LIMITS.length_px[1]}
            step={0.1}
            disabled={disabled || busy}
            onChange={(value) =>
              onPatch({
                window: {
                  ...tool.window,
                  size_px: [value, tool.window.size_px[1]],
                },
              })
            }
          />
          <NumberInput
            label={t("visionChildWidth")}
            value={tool.window.size_px[1]}
            min={2}
            max={CHILD_LIMITS.length_px[1]}
            step={0.1}
            disabled={disabled || busy}
            onChange={(value) =>
              onPatch({
                window: {
                  ...tool.window,
                  size_px: [tool.window.size_px[0], value],
                },
              })
            }
          />
          <NumberInput
            label={t("visionChildAngle")}
            value={Math.round(((tool.window.angle_rad * 180) / Math.PI) * 10) / 10}
            min={-180}
            max={180}
            step={0.1}
            disabled={disabled || busy}
            onChange={(value) =>
              onPatch({
                window: {
                  ...tool.window,
                  angle_rad: (value * Math.PI) / 180,
                },
              })
            }
          />
        </div>
        <Stack direction="row" gap={1} flexWrap="wrap">
          <Button
            size="small"
            variant="outlined"
            startIcon={<Gesture />}
            disabled={disabled || busy || needsPart}
            onClick={onDrawWindow}
          >
            {t("visionModeChild")}
          </Button>
          <Button
            size="small"
            disabled={disabled || busy}
            onClick={() => {
              let angle = (tool.window.angle_rad * 180) / Math.PI - 5;
              while (angle <= -180) angle += 360;
              onPatch({
                window: {
                  ...tool.window,
                  angle_rad: (angle * Math.PI) / 180,
                },
              });
            }}
          >
            {t("visionRotateMinus")}
          </Button>
          <Button
            size="small"
            disabled={disabled || busy}
            onClick={() => {
              let angle = (tool.window.angle_rad * 180) / Math.PI + 5;
              while (angle > 180) angle -= 360;
              onPatch({
                window: {
                  ...tool.window,
                  angle_rad: (angle * Math.PI) / 180,
                },
              });
            }}
          >
            {t("visionRotatePlus")}
          </Button>
        </Stack>
      </Stack>

      {tool.type === "edge_pair" ? (
        <EdgePairFields
          params={tool.params as EdgePairParams}
          disabled={disabled || busy}
          onChange={(params) => onPatch({ params })}
        />
      ) : tool.type === "color_sort" ? (
        <ColorFields
          tool={tool}
          disabled={disabled || busy}
          busy={busy}
          teachArea={teachArea}
          retrainColor={retrainColor}
          newColorName={newColorName}
          onPatch={onPatch}
          onTeachColor={onTeachColor}
          onRetrainColor={onRetrainColor}
          onDeleteColor={onDeleteColor}
          onNewColorName={onNewColorName}
        />
      ) : (
        <BarcodeFields
          type={tool.type}
          params={tool.params as BarcodeParams}
          disabled={disabled || busy}
          onChange={(params) => onPatch({ params })}
        />
      )}
    </Stack>
  );
}

function BarcodeFields({
  type,
  params,
  disabled,
  onChange,
}: {
  type: BarcodeToolType;
  params: BarcodeParams;
  disabled: boolean;
  onChange: (params: BarcodeParams) => void;
}) {
  const { t } = useTranslation();
  const allowed = isBarcodeType(type) ? barcodeFormats(type) : [];
  const patch = (value: Partial<BarcodeParams>) =>
    onChange({ ...params, ...value });
  const toggleFormat = (format: BarcodeFormat, checked: boolean) => {
    const formats = checked
      ? [...params.formats, format]
      : params.formats.filter((entry) => entry !== format);
    // The server refuses an empty format list, so the page does too.
    patch({ formats });
  };
  return (
    <Stack gap={2}>
      <Typography variant="subtitle2">{t("visionBarcodeParams")}</Typography>
      <Typography variant="caption" color="text.secondary">
        {t("visionBarcodeHint")}
      </Typography>
      <Typography variant="body2">{t("visionBarcodeFormats")}</Typography>
      <Stack direction="row" flexWrap="wrap">
        {allowed.map((format) => (
          <FormControlLabel
            key={format}
            control={
              <Checkbox
                size="small"
                checked={params.formats.includes(format)}
                disabled={disabled}
                onChange={(event) =>
                  toggleFormat(format, event.target.checked)
                }
              />
            }
            label={t(FORMAT_KEYS[format])}
          />
        ))}
      </Stack>
      {!params.formats.length && (
        <Alert severity="warning">
          {t("visionBarcodeFormatsRequired")}
        </Alert>
      )}
      <Stack direction="row" flexWrap="wrap">
        <FormControlLabel
          control={
            <Checkbox
              size="small"
              checked={params.try_rotate}
              disabled={disabled}
              onChange={(event) =>
                patch({ try_rotate: event.target.checked })
              }
            />
          }
          label={t("visionBarcodeTryRotate")}
        />
        <FormControlLabel
          control={
            <Checkbox
              size="small"
              checked={params.try_downscale}
              disabled={disabled}
              onChange={(event) =>
                patch({ try_downscale: event.target.checked })
              }
            />
          }
          label={t("visionBarcodeTryDownscale")}
        />
      </Stack>
    </Stack>
  );
}

function EdgePairFields({
  params,
  disabled,
  onChange,
}: {
  params: EdgePairParams;
  disabled: boolean;
  onChange: (params: EdgePairParams) => void;
}) {
  const { t } = useTranslation();
  const patch = (value: Partial<EdgePairParams>) =>
    onChange({ ...params, ...value });
  return (
    <Stack gap={2}>
      <Typography variant="subtitle2">{t("visionEdgeParams")}</Typography>
      <Typography variant="caption" color="text.secondary">
        {t("visionEdgeSearchDirection")}
      </Typography>
      <div className="vision-fields">
        <NumberInput
          label={t("visionContrastMin")}
          value={params.contrast_min}
          min={CHILD_LIMITS.contrast_min[0]}
          max={CHILD_LIMITS.contrast_min[1]}
          step={1}
          integer
          disabled={disabled}
          onChange={(value) => patch({ contrast_min: value })}
        />
        <RangeInput
          label={t("visionEdgeLengthRange")}
          value={params.length_px}
          min={CHILD_LIMITS.length_px[0]}
          max={CHILD_LIMITS.length_px[1]}
          step={1}
          disabled={disabled}
          onChange={(value) => patch({ length_px: value })}
        />
        <OptionalNumberInput
          label={t("visionEdgeStandard")}
          value={params.standard_px}
          defaults={100}
          min={CHILD_LIMITS.standard_px[0]}
          max={CHILD_LIMITS.standard_px[1]}
          step={0.1}
          disabled={disabled}
          onChange={(value) => patch({ standard_px: value })}
        />
        <TextField
          select
          size="small"
          label={t("visionEdgePolarity")}
          value={params.polarity}
          disabled={disabled}
          onChange={(event) =>
            patch({
              polarity: event.target.value as EdgePairParams["polarity"],
            })
          }
        >
          <MenuItem value="any">{t("visionEdgePolarityAny")}</MenuItem>
          <MenuItem value="dark_light">
            {t("visionEdgePolarityDarkLight")}
          </MenuItem>
          <MenuItem value="light_dark">
            {t("visionEdgePolarityLightDark")}
          </MenuItem>
        </TextField>
      </div>
    </Stack>
  );
}

function ColorFields({
  tool,
  disabled,
  busy,
  teachArea,
  retrainColor,
  newColorName,
  onPatch,
  onTeachColor,
  onRetrainColor,
  onDeleteColor,
  onNewColorName,
}: {
  tool: ChildTool;
  disabled: boolean;
  busy: boolean;
  teachArea: ModelWindow | null;
  retrainColor: number | null;
  newColorName: string;
  onPatch: (patch: Partial<ChildTool>) => void;
  onTeachColor: () => void;
  onRetrainColor: (colorId: number) => void;
  onDeleteColor: (colorId: number) => void;
  onNewColorName: (name: string) => void;
}) {
  const { t } = useTranslation();
  const params = tool.params as ColorSortParams;
  const patch = (value: Partial<ColorSortParams>) =>
    onPatch({ params: { ...params, ...value } });
  const renameColor = (colorId: number, name: string) =>
    onPatch({
      colors: tool.colors.map((color) =>
        color.id === colorId ? { ...color, name } : color,
      ),
    });
  const teaching = retrainColor !== null;
  return (
    <Stack gap={2}>
      <Typography variant="subtitle2">{t("visionColorList")}</Typography>
      {!tool.colors.length ? (
        <Typography variant="body2" color="text.secondary">
          {t("visionColorNone")}
        </Typography>
      ) : (
        <div className="vision-color-list">
          {tool.colors.map((color) => (
            <div className="vision-color-row" key={color.id}>
              <span
                className="vision-color-swatch"
                style={swatch(color)}
                title={`${color.hue.toFixed(1)}Â° / ${color.saturation.toFixed(1)} % / ${color.intensity.toFixed(0)}`}
              />
              <TextField
                size="small"
                className="vision-color-name"
                label={t("name")}
                value={color.name}
                disabled={disabled}
                onChange={(event) => renameColor(color.id, event.target.value)}
              />
              <span className="vision-color-meta">
                ID {color.id} Â· H {color.hue.toFixed(1)}Â° Â· S{" "}
                {color.saturation.toFixed(1)} % Â· I{" "}
                {color.intensity.toFixed(0)}
              </span>
              <Button
                size="small"
                disabled={disabled || busy}
                onClick={() => onRetrainColor(color.id)}
              >
                {t("visionColorRetrain")}
              </Button>
              <IconButton
                size="small"
                disabled={disabled || busy}
                title={t("visionColorDelete")}
                onClick={() => onDeleteColor(color.id)}
              >
                <Delete fontSize="small" />
              </IconButton>
            </div>
          ))}
        </div>
      )}

      <div className="vision-color-teach">
        <TextField
          size="small"
          label={t("visionColorNewName")}
          value={newColorName}
          disabled={disabled || busy}
          onChange={(event) => onNewColorName(event.target.value)}
          sx={{ maxWidth: 320 }}
        />
        <Button
          size="small"
          variant="outlined"
          disabled={disabled || busy}
          onClick={onTeachColor}
        >
          {teaching ? t("visionColorTeachArea") : t("visionColorTeach")}
        </Button>
      </div>
      <Typography variant="caption" color="text.secondary">
        {teachArea ? t("visionColorAreaDrawn") : t("visionColorDrawArea")}
      </Typography>

      <Typography variant="subtitle2">{t("visionColorParams")}</Typography>
      <div className="vision-fields">
        <NumberInput
          label={t("visionColorHueTolerance")}
          value={params.hue_tol_deg}
          min={CHILD_LIMITS.hue_tol_deg[0]}
          max={CHILD_LIMITS.hue_tol_deg[1]}
          step={0.1}
          disabled={disabled}
          onChange={(value) => patch({ hue_tol_deg: value })}
        />
        <NumberInput
          label={t("visionColorSatTolerance")}
          value={params.sat_tol_pct}
          min={CHILD_LIMITS.sat_tol_pct[0]}
          max={CHILD_LIMITS.sat_tol_pct[1]}
          step={0.1}
          disabled={disabled || !params.use_saturation}
          onChange={(value) => patch({ sat_tol_pct: value })}
        />
        <NumberInput
          label={t("visionColorMinSaturation")}
          value={params.min_saturation_pct}
          min={CHILD_LIMITS.min_saturation_pct[0]}
          max={CHILD_LIMITS.min_saturation_pct[1]}
          step={0.1}
          disabled={disabled}
          onChange={(value) => patch({ min_saturation_pct: value })}
        />
        <TextField
          select
          size="small"
          label={t("visionColorOnMatch")}
          value={params.on_match}
          disabled={disabled}
          onChange={(event) =>
            patch({
              on_match: event.target
                .value as ColorSortParams["on_match"],
            })
          }
        >
          <MenuItem value="none">{t("visionColorActionNone")}</MenuItem>
          <MenuItem value="invalidate">
            {t("visionColorActionInvalidate")}
          </MenuItem>
          <MenuItem value="add_id">
            {t("visionColorActionAddId")}
          </MenuItem>
        </TextField>
        <TextField
          select
          size="small"
          label={t("visionColorOtherwise")}
          value={params.otherwise}
          disabled={disabled}
          onChange={(event) =>
            patch({
              otherwise: event.target
                .value as ColorSortParams["otherwise"],
            })
          }
        >
          <MenuItem value="none">{t("visionColorActionNone")}</MenuItem>
          <MenuItem value="invalidate">
            {t("visionColorActionInvalidate")}
          </MenuItem>
          <MenuItem value="add_value">
            {t("visionColorActionAddValue")}
          </MenuItem>
        </TextField>
        <NumberInput
          label={t("visionColorOtherwiseValue")}
          value={params.otherwise_value}
          min={CHILD_LIMITS.otherwise_value[0]}
          max={CHILD_LIMITS.otherwise_value[1]}
          step={1}
          integer
          disabled={disabled || params.otherwise !== "add_value"}
          onChange={(value) => patch({ otherwise_value: value })}
        />
      </div>
      <FormControlLabel
        control={
          <Checkbox
            size="small"
            checked={params.use_saturation}
            disabled={disabled}
            onChange={(event) =>
              patch({ use_saturation: event.target.checked })
            }
          />
        }
        label={t("visionColorUseSaturation")}
      />
    </Stack>
  );
}
