// The result of one FIND (T-081; stage 2 in T-083, barcodes in T-085).
//
// VisionResult.v1 parts are in the same order as `base_positions`; a part whose
// depth could not be matched keeps a dash in the base columns instead of an
// invented position. Stage 2 adds the OK/NG banner, the per-part judgment with
// its reasons, one column per edge pair measurement (px and mm) and the color
// that the color tool matched. Stage 3 adds one column per barcode tool: the
// read text, the format and the module size, with a warning below 3 px per
// module, or the "not read" text and the decoder's error. Selecting a row
// selects that part, so a child window can be drawn on it.

import {
  Alert,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Tooltip,
  Typography,
} from "@mui/material";
import { WarningAmber } from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import type {
  ChildResult,
  ChildTool,
  PartMeasurement,
  TrainedColor,
  VisionPart,
  VisionResult,
} from "./types";
import { degrees, isBarcodeType } from "./types";

const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

function numberText(
  value: unknown,
  digits: number,
  factor = 1,
): string {
  return finite(value) ? (value * factor).toFixed(digits) : "—";
}

function pairText(value: unknown): string {
  if (!Array.isArray(value) || value.length < 2) return "—";
  return `${numberText(value[0], 1)} / ${numberText(value[1], 1)}`;
}

function angleText(value: unknown): string {
  return finite(value) ? degrees(value).toFixed(1) : "—";
}

function scoreText(value: unknown): string {
  return finite(value) ? value.toFixed(1) : "—";
}

function baseText(value: unknown): string {
  if (!Array.isArray(value) || value.length < 3) return "—";
  return value
    .slice(0, 3)
    .map((entry) => numberText(entry, 1, 1000))
    .join(" / ");
}

function measurementText(value: PartMeasurement | undefined): string {
  if (!value) return "—";
  return `${numberText(value.length_px, 2)} px / ${numberText(value.length_mm, 2)} mm`;
}

function errorText(t: any, result: VisionResult): string {
  const code = result.error || "VISION_RUNTIME_FAILED";
  return t(code, { defaultValue: code });
}

const reasonText = (t: any, reasons: string[]): string =>
  reasons.length
    ? reasons.map((code) => t(code, { defaultValue: code })).join(" · ")
    : "—";

const swatchStyle = (color: TrainedColor) => {
  const lightness = Math.max(8, Math.min(92, (color.intensity / 255) * 100));
  return {
    background: `hsl(${color.hue}, ${Math.max(0, Math.min(100, color.saturation))}%, ${lightness}%)`,
  };
};

type ColorCell = { child: ChildResult; color?: TrainedColor };

function colorCells(part: VisionPart, tools: ChildTool[]): ColorCell[] {
  return (part.children ?? [])
    .filter((child) => child.type === "color_sort")
    .map((child) => {
      const tool = tools.find(
        (entry) =>
          entry.type === "color_sort" &&
          (!child.name || entry.name === child.name),
      );
      const color =
        tool && child.color_id !== null && child.color_id !== undefined
          ? tool.colors.find((entry) => entry.id === child.color_id)
          : undefined;
      return { child, color };
    });
}

/** One barcode tool's answer for one part (stage 3). */
function CodeCell({ part, name }: { part: VisionPart; name: string }) {
  const { t } = useTranslation();
  const child = (part.children ?? []).find(
    (entry) => entry.name === name && isBarcodeType(entry.type),
  );
  const code = part.codes?.[name];
  const text = code?.text ?? (child?.found ? child.text ?? null : null);
  const format = code?.format ?? child?.format ?? null;
  if (!child && !code) {
    // The tool was added after this FIND, so the result carries no answer for
    // it; that is not the same as a failed read.
    return <span className="vision-code-meta">—</span>;
  }
  if (text === null || text === undefined) {
    const error = typeof child?.error === "string" ? child.error : "";
    return (
      <div className="vision-code-cell">
        <span className="vision-code-missing">{t("visionCodeNotRead")}</span>
        {error && (
          <span className="vision-code-error">
            {t(error, { defaultValue: error })}
          </span>
        )}
      </div>
    );
  }
  const modulePx =
    child && finite(child.module_px) ? child.module_px : null;
  const count = child && finite(child.count) ? child.count : null;
  return (
    <div className="vision-code-cell">
      <span className="vision-code-text">{text}</span>
      <span className="vision-code-meta">
        {format ?? "—"}
        {modulePx !== null && (
          <>
            {" · "}
            {t("visionCodeModule", { px: modulePx.toFixed(2) })}
            {modulePx < 3 && (
              <Tooltip title={t("visionCodeModuleSmall")}>
                <WarningAmber
                  fontSize="inherit"
                  className="vision-code-warning"
                />
              </Tooltip>
            )}
          </>
        )}
      </span>
      {count !== null && count > 1 && (
        <span className="vision-code-meta">
          {t("visionCodeCount", { count })}
        </span>
      )}
    </div>
  );
}

export function VisionResults({
  result,
  basePositions,
  childTools,
  selectedPart,
  onSelectPart,
}: {
  result: VisionResult | null;
  basePositions: unknown;
  childTools: ChildTool[];
  selectedPart: number | null;
  onSelectPart: (index: number) => void;
}) {
  const { t } = useTranslation();
  if (!result) {
    return (
      <Typography variant="caption" color="text.secondary">
        {t("visionNoResult")}
      </Typography>
    );
  }
  const parts = Array.isArray(result.parts) ? result.parts : [];
  const positions = Array.isArray(basePositions) ? basePositions : [];
  const time = numberText(result.time_ms, 1);
  const failed = result.passed === false || !!result.error;
  const summary = failed
    ? errorText(t, result)
    : t("visionFound", {
        parts: parts.length,
        time,
        timedOut: result.timed_out ? ` · ${t("visionTimedOut")}` : "",
      });
  const judgment = result.judgment;
  const processOk = judgment?.ok === true;
  const processReasons = Array.isArray(judgment?.reasons)
    ? judgment.reasons
    : [];

  // One column per edge pair: the configured tools first, then any measurement
  // the server reported for a tool that is no longer in the profile.
  const measurementNames: string[] = [];
  for (const tool of childTools) {
    if (tool.type === "edge_pair" && !measurementNames.includes(tool.name)) {
      measurementNames.push(tool.name);
    }
  }
  for (const part of parts) {
    for (const name of Object.keys(part.measurements ?? {})) {
      if (!measurementNames.includes(name)) measurementNames.push(name);
    }
  }

  // One column per barcode tool, then any code a stored result carries for a
  // tool that is no longer in the profile.
  const codeNames: string[] = [];
  for (const tool of childTools) {
    if (isBarcodeType(tool.type) && !codeNames.includes(tool.name)) {
      codeNames.push(tool.name);
    }
  }
  for (const part of parts) {
    for (const name of Object.keys(part.codes ?? {})) {
      if (!codeNames.includes(name)) codeNames.push(name);
    }
  }

  return (
    <Stack gap={1.5}>
      <Alert severity={failed ? "error" : result.timed_out ? "warning" : "success"}>
        {summary}
      </Alert>
      {judgment && !failed && (
        <div
          className={`vision-judgment ${processOk ? "ok" : "ng"}`}
          role="status"
        >
          <span className="vision-judgment-state">
            {processOk ? t("visionJudgmentOk") : t("visionJudgmentNg")}
          </span>
          <div className="vision-judgment-body">
            <Typography variant="body2">
              {t("visionJudgmentCountValue", {
                count: numberText(judgment.count, 0),
              })}
            </Typography>
            <Typography variant="body2">
              {processReasons.length
                ? t("visionJudgmentReasons", {
                    reasons: reasonText(t, processReasons),
                  })
                : t("visionJudgmentOkExplain")}
            </Typography>
          </div>
        </div>
      )}
      {!parts.length ? (
        <Typography variant="body2" color="text.secondary">
          {t("visionNoParts")}
        </Typography>
      ) : (
        <div className="vision-result-scroll">
          <Table size="small" className="vision-result-table">
            <TableHead>
              <TableRow>
                <TableCell>{t("visionColumnNo")}</TableCell>
                <TableCell>{t("visionColumnModel")}</TableCell>
                <TableCell>{t("visionColumnXY")}</TableCell>
                <TableCell>{t("visionColumnAngle")}</TableCell>
                <TableCell>{t("visionColumnScale")}</TableCell>
                <TableCell>{t("visionColumnScore")}</TableCell>
                <TableCell>{t("visionColumnJudgment")}</TableCell>
                <TableCell>{t("visionColumnReasons")}</TableCell>
                {measurementNames.map((name) => (
                  <TableCell key={`measurement-${name}`}>
                    {t("visionColumnMeasurement", { name })}
                  </TableCell>
                ))}
                {codeNames.map((name) => (
                  <TableCell key={`code-${name}`}>
                    {t("visionColumnCode", { name })}
                  </TableCell>
                ))}
                <TableCell>{t("visionColumnColor")}</TableCell>
                <TableCell>{t("visionColumnBase")}</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {parts.map((part: VisionPart, index: number) => {
                const partOk = part.judgment?.ok;
                const invalidated = !!part.invalidated;
                const colors = colorCells(part, childTools);
                return (
                  <TableRow
                    key={index}
                    hover
                    selected={selectedPart === index}
                    className={
                      invalidated ? "vision-result-invalidated" : undefined
                    }
                    onClick={() => onSelectPart(index)}
                  >
                    <TableCell>{index + 1}</TableCell>
                    <TableCell>
                      {numberText(part.model_id, 0)}
                      {invalidated && (
                        <span className="vision-invalidated-tag">
                          {t("visionInvalidated")}
                        </span>
                      )}
                    </TableCell>
                    <TableCell>{pairText(part.center_px)}</TableCell>
                    <TableCell>{angleText(part.angle_rad)}</TableCell>
                    <TableCell>{numberText(part.scale, 1, 100)}</TableCell>
                    <TableCell>{scoreText(part.score)}</TableCell>
                    <TableCell>
                      <span
                        className={
                          partOk === undefined
                            ? ""
                            : partOk
                              ? "vision-ok"
                              : "vision-ng"
                        }
                      >
                        {partOk === undefined
                          ? "—"
                          : partOk
                            ? t("visionJudgmentOk")
                            : t("visionJudgmentNg")}
                      </span>
                    </TableCell>
                    <TableCell className="vision-result-reasons">
                      {reasonText(t, part.judgment?.reasons ?? [])}
                    </TableCell>
                    {measurementNames.map((name) => (
                      <TableCell key={`${index}-${name}`}>
                        {measurementText(part.measurements?.[name])}
                      </TableCell>
                    ))}
                    {codeNames.map((name) => (
                      <TableCell key={`${index}-code-${name}`}>
                        <CodeCell part={part} name={name} />
                      </TableCell>
                    ))}
                    <TableCell>
                      {!colors.length
                        ? "—"
                        : colors.map(({ child, color }, position) => (
                            <div
                              className="vision-result-color"
                              key={`${index}-color-${position}`}
                            >
                              <span
                                className="vision-color-swatch"
                                style={
                                  color
                                    ? swatchStyle(color)
                                    : { background: "#dce4e6" }
                                }
                              />
                              <span>
                                {color
                                  ? color.name
                                  : child.color_id !== null &&
                                      child.color_id !== undefined
                                    ? t("visionColorIdText", {
                                        id: child.color_id,
                                      })
                                    : t("visionColorUnmatched")}
                              </span>
                              {finite(child.hue_error) && (
                                <span className="vision-color-meta">
                                  {t("visionHueError", {
                                    error: child.hue_error.toFixed(1),
                                  })}
                                </span>
                              )}
                            </div>
                          ))}
                    </TableCell>
                    <TableCell>{baseText(positions[index])}</TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </div>
      )}
      <Typography variant="caption" color="text.secondary">
        {t("visionResultTime", { time })}
      </Typography>
      {judgment && (
        <Typography variant="caption" color="text.secondary">
          {t("visionSelectPartHint")}
        </Typography>
      )}
    </Stack>
  );
}
