import { useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Chip,
  MenuItem,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { Card } from "../App";
import { detectionCorners, polygonPoints } from "./obb";
import { refusalText, type AiModel, type RunCommand } from "./types";

// One colour per verdict, so the picture and the table read the same way.
const VERDICT_COLORS: Record<string, string> = {
  match: "#00c48c",
  low_score: "#edac67",
  no_depth_object: "#e0725f",
  duplicate: "#8a97a0",
  clipped: "#b07de0",
};
const VERDICT_KEYS: Record<string, string> = {
  match: "aiVerdictMatch",
  low_score: "aiVerdictLowScore",
  no_depth_object: "aiVerdictNoDepth",
  duplicate: "aiVerdictDuplicate",
  clipped: "aiVerdictClipped",
};
const OTHER_COLOR = "#8a97a0";

function verdictColor(verdict: any): string {
  return VERDICT_COLORS[verdict] || OTHER_COLOR;
}

function verdictText(t: any, verdict: any): string {
  if (!verdict) return "—";
  const key = VERDICT_KEYS[verdict];
  return key ? t(key) : t(verdict, { defaultValue: verdict });
}

function scoreText(value: any): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(2)
    : "—";
}

/** Robot base position from the answer, in millimetres. */
function positions(values: any): string {
  if (!Array.isArray(values) || values.length < 3) return "—";
  return values
    .slice(0, 3)
    .map((value: number) => (Number(value) * 1000).toFixed(1))
    .join(", ");
}

/** Distance between the pick point and the depth object's own position, mm. */
function distanceMm(a: any, b: any): string {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length < 3 || b.length < 3) {
    return "—";
  }
  const distance = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * 1000;
  return distance.toFixed(1);
}

/**
 * One capture at `inspect_a`, classified by the model and checked against the
 * depth segmentation. The pixels of the answer are full-image pixels, so the
 * overlay uses the picture's own size.
 */
export function AiTestSection({
  objectId,
  cellId,
  enabled,
  runCommand,
  models,
  active,
}: {
  objectId: string;
  cellId: string;
  enabled: boolean;
  runCommand: RunCommand;
  models: AiModel[];
  active: Record<string, string>;
}) {
  const { t } = useTranslation();
  const [modelId, setModelId] = useState("");
  const [result, setResult] = useState<any>(null);
  const [size, setSize] = useState<[number, number] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const image = useRef<HTMLImageElement | null>(null);
  const partModels = models.filter((model) => model.object_id === objectId);

  useEffect(() => {
    setModelId(active?.[objectId] || "");
  }, [objectId, active]);
  useEffect(() => {
    setResult(null);
    setSize(null);
  }, [objectId]);
  // A picture from the cache can be complete before the handler is attached.
  useEffect(() => {
    const element = image.current;
    if (element?.complete && element.naturalWidth) {
      setSize([element.naturalWidth, element.naturalHeight]);
    }
  }, [result]);

  const test = async () => {
    if (busy || !enabled || !objectId || !cellId) return;
    setBusy(true);
    setError("");
    setResult(null);
    setSize(null);
    try {
      setResult(
        await runCommand("ai.test", {
          object_id: objectId,
          cell_profile_id: cellId,
          ...(modelId ? { model_id: modelId } : {}),
        }),
      );
    } catch (failure) {
      setError(refusalText(t, failure));
    } finally {
      setBusy(false);
    }
  };

  const detections: any[] = result?.detections ?? [];
  const depthOnly: any[] = (result?.candidates ?? []).filter(
    (candidate: any) => candidate?.verdict !== "match",
  );
  const region: number[] | null =
    Array.isArray(result?.region) && result.region.length === 4 ? result.region : null;
  const missingBox = detections.some(
    (detection) =>
      !detectionCorners(detection) &&
      Array.isArray(detection?.center_px) &&
      detection.center_px.length === 2,
  );
  const markerRadius = size ? Math.max(4, size[0] * 0.008) : 8;
  const matched = detections.filter((detection) => detection.verdict === "match").length;

  return (
    <Card
      title={t("aiTest")}
      action={
        <Stack direction="row" gap={1} alignItems="center">
          <TextField
            select
            size="small"
            label={t("aiTestModel")}
            value={modelId}
            sx={{ minWidth: 220 }}
            disabled={!partModels.length}
            onChange={(event) => setModelId(event.target.value)}
          >
            {partModels.map((model) => (
              <MenuItem key={model.id} value={model.id}>
                {model.name}
              </MenuItem>
            ))}
          </TextField>
          <Button
            variant="contained"
            disabled={!enabled || busy || !objectId || !cellId || !partModels.length}
            onClick={() => void test()}
          >
            {t(busy ? "aiTesting" : "aiCaptureAndTest")}
          </Button>
        </Stack>
      }
    >
      <Stack gap={1.5}>
        <Alert severity="info">{t("aiTestHint")}</Alert>
        {!partModels.length && (
          <Typography color="text.secondary">{t("aiTestNoModel")}</Typography>
        )}
        {error && (
          <Alert severity="error" onClose={() => setError("")}>
            {error}
          </Alert>
        )}
        {result && (
          <>
            <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">
              {typeof result.inference_ms === "number" && (
                <Chip
                  size="small"
                  variant="outlined"
                  label={t("aiInferenceMs", { ms: Number(result.inference_ms).toFixed(0) })}
                />
              )}
              <Chip
                size="small"
                variant="outlined"
                label={t("aiMatchCount", {
                  matches: matched,
                  unmatched: depthOnly.length,
                })}
              />
              {[
                ["aiVerdictMatch", "match"],
                ["aiVerdictLowScore", "low_score"],
                ["aiVerdictNoDepth", "no_depth_object"],
                ["aiVerdictDuplicate", "duplicate"],
                ["aiVerdictClipped", "clipped"],
              ].map(([key, verdict]) => (
                <Chip
                  key={verdict}
                  size="small"
                  label={t(key)}
                  sx={{
                    borderColor: verdictColor(verdict),
                    color: verdictColor(verdict),
                  }}
                  variant="outlined"
                />
              ))}
              <Chip size="small" variant="outlined" label={t("aiDepthNoDetection")} />
            </Stack>
            {missingBox && <Alert severity="warning">{t("aiDetectionBoxMissing")}</Alert>}
            <div className="ai-test-image">
              <img
                ref={image}
                src={`/api/v1/assets/${encodeURIComponent(result.asset_id)}`}
                alt={t("aiTest")}
                onLoad={(event) =>
                  setSize([
                    event.currentTarget.naturalWidth,
                    event.currentTarget.naturalHeight,
                  ])
                }
              />
              {size && (
                <svg viewBox={`0 0 ${size[0]} ${size[1]}`} preserveAspectRatio="none" aria-hidden>
                  {region && (
                    <rect
                      x={region[0] * size[0]}
                      y={region[1] * size[1]}
                      width={region[2] * size[0]}
                      height={region[3] * size[1]}
                      className="ai-region"
                    />
                  )}
                  {depthOnly.map((candidate: any, index: number) =>
                    Array.isArray(candidate?.bbox_px) && candidate.bbox_px.length === 4 ? (
                      <rect
                        key={`depth-${index}`}
                        x={candidate.bbox_px[0]}
                        y={candidate.bbox_px[1]}
                        width={candidate.bbox_px[2]}
                        height={candidate.bbox_px[3]}
                        className="ai-depth-object"
                      />
                    ) : null,
                  )}
                  {detections.map((detection, index) => {
                    const color = verdictColor(detection.verdict);
                    const corners = detectionCorners(detection);
                    if (corners) {
                      return (
                        <polygon
                          key={`detection-${index}`}
                          points={polygonPoints(corners)}
                          fillOpacity={0.18}
                          stroke={color}
                          fill={color}
                          className="ai-detection"
                        />
                      );
                    }
                    if (
                      Array.isArray(detection.center_px) &&
                      detection.center_px.length === 2
                    ) {
                      const [cx, cy] = detection.center_px;
                      const angle =
                        typeof detection.angle_rad === "number" &&
                        Number.isFinite(detection.angle_rad)
                          ? detection.angle_rad
                          : null;
                      const reach = markerRadius * 1.6;
                      return (
                        <g key={`detection-${index}`}>
                          <circle
                            cx={cx}
                            cy={cy}
                            r={markerRadius}
                            fill="none"
                            stroke={color}
                            className="ai-detection"
                          />
                          {angle !== null && (
                            <line
                              x1={cx - reach * Math.cos(angle)}
                              y1={cy - reach * Math.sin(angle)}
                              x2={cx + reach * Math.cos(angle)}
                              y2={cy + reach * Math.sin(angle)}
                              stroke={color}
                              className="ai-detection"
                            />
                          )}
                        </g>
                      );
                    }
                    return null;
                  })}
                </svg>
              )}
              {size &&
                detections.map((detection, index) =>
                  Array.isArray(detection.center_px) &&
                  detection.center_px.length === 2 ? (
                    <span
                      key={`score-${index}`}
                      className="ai-score"
                      style={{
                        left: `${(100 * detection.center_px[0]) / size[0]}%`,
                        top: `${(100 * detection.center_px[1]) / size[1]}%`,
                        color: verdictColor(detection.verdict),
                      }}
                    >
                      {scoreText(detection.score)}
                    </span>
                  ) : null,
                )}
            </div>
            {!detections.length && (
              <Typography color="text.secondary">{t("aiNoDetections")}</Typography>
            )}
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell>{t("aiColumnScore")}</TableCell>
                  <TableCell>{t("aiColumnVerdict")}</TableCell>
                  <TableCell>{t("aiColumnCenter")}</TableCell>
                  <TableCell>{t("aiColumnPosition")}</TableCell>
                  <TableCell>{t("aiColumnDepthPosition")}</TableCell>
                  <TableCell align="right">{t("aiColumnDifference")}</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {detections.map((detection, index) => (
                  <TableRow key={`row-${index}`}>
                    <TableCell>{scoreText(detection.score)}</TableCell>
                    <TableCell>{verdictText(t, detection.verdict)}</TableCell>
                    <TableCell>
                      {Array.isArray(detection.center_px)
                        ? detection.center_px
                            .map((value: number) => Number(value).toFixed(0))
                            .join(", ")
                        : "—"}
                    </TableCell>
                    <TableCell>{positions(detection.position_base_m)}</TableCell>
                    <TableCell>{positions(detection.depth_position_base_m)}</TableCell>
                    <TableCell align="right">
                      {distanceMm(detection.position_base_m, detection.depth_position_base_m)}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <Typography variant="caption" color="text.secondary">
              {t("aiTestUnits")}
            </Typography>
          </>
        )}
      </Stack>
    </Card>
  );
}
