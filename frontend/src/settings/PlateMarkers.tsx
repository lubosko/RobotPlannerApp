// Reference markers on the plate (T-058, plan point 6).
//
// Four ArUco markers (DICT_6X6_250, ids 0 to 3, 25 mm) are glued to the plate.
// The operator teaches each centre by touching it with the tool tip; the
// server stores the touched positions in the base frame and fits a rigid
// correction in the plate plane from every capture at Inspect A. The section
// below only talks to the server code committed in 5674917
// (`robot_planner/core.py`, `_fiducials_command` and `fiducials.py`):
//   fiducials.capture {cell_profile_id} -> {asset_id, url, markers}
//   fiducials.touch   {id, pin}         -> {touches, difference_mm, ...}
//   fiducials.save    {}                -> {fiducials, correction}
//   fiducials.check   {cell_profile_id} -> {asset_id, url, markers, correction}
//   fiducials.enable  {enabled}
//   fiducials.clear   {}
//
// The commands go through the same `/commands` endpoint as `ctx.command`, but
// the refusal code is caught here so it is shown inside this card instead of
// only in the global banner (the pattern of ReferenceMeasurement.tsx).

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControlLabel,
  MenuItem,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "../api";
import { Card, type Context } from "../App";
import { InfographicHelp } from "../infographics/Infographic";

// The markers the server looks for (`Core.FIDUCIAL_SPEC`).
const MARKER_IDS = [0, 1, 2, 3];
// The server's residual tolerance and limits, used only to colour the result;
// the taught profile carries its own tolerance.
const DEFAULT_TOLERANCE_M = 0.002;

type Severity = "success" | "error" | "info" | "warning";
type Busy = "" | "capture" | "touch" | "save" | "check" | "enable" | "clear" | "freeze";

// `state.plate_correction_fixed`: the remembered correction (plan of 2026-10-30).
type Fixed = {
  frozen_ns?: number;
  frozen_by?: string;
  captures?: number;
  spread_m?: number;
  fit?: { rotation_deg?: number; translation_m?: number[]; z_offset_m?: number };
};

type PlateMode = "markers" | "fixed" | "off";

// How the check compares with the remembered correction.
type FixedDifference = { max_m?: number; rotation_deg?: number; pose_matches?: boolean };

// One marker the detector found in a capture.
type SeenMarker = {
  id: number;
  centre_px?: number[] | null;
  corners_px?: number[][] | null;
  reference_px?: number[] | null;
  side_px?: number | null;
  camera_m?: number[] | null;
  camera_controller_mm?: number[] | null;
};

// The answer of `fiducials.capture` and the capture part of `fiducials.check`.
type Capture = {
  asset_id?: string;
  url?: string;
  markers?: SeenMarker[];
};

// The rigid plate correction of `fiducials.save` and `fiducials.check`;
// `fiducials.save` answers null when the fit could not be computed.
type Correction = {
  ids?: number[];
  rotation_deg?: number;
  translation_m?: number[];
  z_offset_m?: number;
  residuals_m?: Record<string, number[]>;
  before_m?: Record<string, number[]>;
  max_residual_m?: number;
  centre_m?: number[];
};

// The answer of `fiducials.touch`.
type TouchResult = {
  id: number;
  touch_m?: number[];
  touch_controller_mm?: number[];
  camera_m?: number[] | null;
  difference_mm?: number[] | null;
  touches?: number;
  pin?: boolean;
};

// `state.plate_fiducials`: what the server has taught.
type TaughtMarker = {
  base_m?: number[];
  touches?: number;
  spread_mm?: number;
};

type Taught = {
  dictionary?: string;
  ids?: number[];
  markers?: Record<string, TaughtMarker>;
  enabled?: boolean;
  tolerance_m?: number;
  taught_ns?: number;
  taught_by?: string;
  cell_profile_id?: string;
  asset_id?: string;
};

// The lengths are metres on the wire and millimetres on the screen.
const lengthMm = (value: unknown): number | null => {
  if (
    !Array.isArray(value) ||
    value.length !== 3 ||
    !value.every((entry) => typeof entry === "number" && Number.isFinite(entry))
  ) {
    return null;
  }
  const [x, y, z] = value as number[];
  return Math.hypot(x, y, z) * 1000;
};

const number = (value: unknown, digits = 1): string =>
  typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";

const triple = (value: unknown, digits = 1): string =>
  Array.isArray(value) && value.length === 3
    ? value.map((entry) => number(entry, digits)).join(" / ")
    : "—";

// One metre value from the wire as millimetres on the screen.
const millimetres = (value: unknown, digits = 2): string =>
  typeof value === "number" && Number.isFinite(value)
    ? (value * 1000).toFixed(digits)
    : "—";

// `taught_ns` is a nanosecond timestamp; the browser shows it in local time.
const taughtWhen = (value: unknown): string => {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    return "—";
  }
  return new Date(value / 1e6).toLocaleString();
};

// The capture with each found marker boxed from `centre_px` and `side_px` and
// labelled with its id. The SVG view box is the natural size of the picture,
// so the boxes stay on the markers whatever the picture's size on screen.
// The server's touch summary `{id: {touches}}` as the table's records.
const touchesFrom = (
  value: Record<string, { touches?: number }> | undefined,
): Record<number, TouchResult> =>
  Object.fromEntries(
    Object.entries(value ?? {}).map(([id, entry]) => [
      Number(id),
      { id: Number(id), touches: entry?.touches ?? 0 },
    ]),
  );

function MarkerView({
  source,
  alt,
  markers,
}: {
  source: string;
  alt: string;
  markers: SeenMarker[];
}) {
  const [size, setSize] = useState<[number, number] | null>(null);
  useEffect(() => {
    setSize(null);
  }, [source]);

  const readSize = (event: React.SyntheticEvent<HTMLImageElement>) => {
    const element = event.currentTarget;
    if (!element.naturalWidth || !element.naturalHeight) return;
    setSize([element.naturalWidth, element.naturalHeight]);
  };

  return (
    <div className="plate-markers-image">
      <img src={source} alt={alt} draggable={false} onLoad={readSize} />
      {size && (
        <svg
          viewBox={`0 0 ${size[0]} ${size[1]}`}
          preserveAspectRatio="none"
          aria-hidden
        >
          {markers.map((marker) => {
            const centre = marker.centre_px;
            const side = marker.side_px;
            if (
              !Array.isArray(centre) ||
              centre.length !== 2 ||
              !centre.every((entry) => Number.isFinite(Number(entry))) ||
              typeof side !== "number" ||
              !Number.isFinite(side)
            ) {
              return null;
            }
            const cx = Number(centre[0]);
            const cy = Number(centre[1]);
            // The true outline from the four detected corners, and a red dot
            // on corner 0: the point the pin touches (the server's reference).
            const corners = Array.isArray(marker.corners_px) && marker.corners_px.length === 4
              ? marker.corners_px
              : null;
            const reference = Array.isArray(marker.reference_px) && marker.reference_px.length === 2
              ? marker.reference_px
              : corners
                ? corners[0]
                : null;
            return (
              <g key={marker.id}>
                {corners ? (
                  <polygon
                    points={corners.map((corner) => `${corner[0]},${corner[1]}`).join(" ")}
                    className="plate-marker"
                  />
                ) : (
                  <rect
                    x={cx - side / 2}
                    y={cy - side / 2}
                    width={side}
                    height={side}
                    className="plate-marker"
                  />
                )}
                {reference && (
                  <circle
                    cx={reference[0]}
                    cy={reference[1]}
                    r={Math.max(4, side / 12)}
                    className="plate-marker-reference"
                  />
                )}
                <text
                  x={cx}
                  y={cy - side / 2 - 8}
                  textAnchor="middle"
                  className="plate-marker-label"
                >
                  ID {marker.id}
                </text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

// Rotation, shift and residuals in the units of the workshop: degrees and
// millimetres. The largest residual turns red above the taught tolerance.
function CorrectionSummary({
  correction,
  tolerance,
}: {
  correction: Correction | null;
  tolerance: number;
}) {
  const { t } = useTranslation();
  if (!correction) {
    return <Alert severity="warning">{t("plateMarkersCorrectionMissing")}</Alert>;
  }
  const translation = Array.isArray(correction.translation_m)
    ? correction.translation_m
    : [];
  const shiftMm =
    typeof translation[0] === "number" && typeof translation[1] === "number"
      ? Math.hypot(translation[0], translation[1]) * 1000
      : null;
  const zMm =
    typeof correction.z_offset_m === "number"
      ? correction.z_offset_m * 1000
      : null;
  const maxMm =
    typeof correction.max_residual_m === "number"
      ? correction.max_residual_m * 1000
      : null;
  const toleranceMm = tolerance * 1000;
  const overLimit = maxMm !== null && maxMm > toleranceMm;
  const ids =
    Array.isArray(correction.ids) && correction.ids.length
      ? [...correction.ids].sort((a, b) => a - b)
      : Object.keys(correction.residuals_m ?? {})
          .map(Number)
          .sort((a, b) => a - b);

  return (
    <Stack gap={1}>
      <Typography variant="body2">
        {t("plateMarkersRotationValue", {
          degrees: number(correction.rotation_deg, 3),
        })}
      </Typography>
      <Typography variant="body2">
        {t("plateMarkersShiftValue", { mm: number(shiftMm, 2) })}
      </Typography>
      <Typography variant="body2">
        {t("plateMarkersZOffsetValue", { mm: number(zMm, 2) })}
      </Typography>
      <Typography variant="body2" color={overLimit ? "error" : "text.primary"}>
        {t("plateMarkersMaxResidualValue", { mm: number(maxMm, 2) })}
      </Typography>
      {ids.length > 0 && (
        <Table size="small">
          <TableHead>
            <TableRow>
              <TableCell>{t("plateMarkersTableId")}</TableCell>
              <TableCell align="right">X</TableCell>
              <TableCell align="right">Y</TableCell>
              <TableCell align="right">Z</TableCell>
              <TableCell align="right">
                {t("plateMarkersResidualLength")}
              </TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {ids.map((id) => {
              const residual = correction.residuals_m?.[String(id)];
              const residualMm = lengthMm(residual);
              return (
                <TableRow key={id}>
                  <TableCell>{id}</TableCell>
                  <TableCell align="right">
                    {millimetres(residual?.[0])}
                  </TableCell>
                  <TableCell align="right">
                    {millimetres(residual?.[1])}
                  </TableCell>
                  <TableCell align="right">
                    {millimetres(residual?.[2])}
                  </TableCell>
                  <TableCell
                    align="right"
                    sx={{
                      color:
                        residualMm !== null && residualMm > toleranceMm
                          ? "error.main"
                          : undefined,
                    }}
                  >
                    {number(residualMm, 2)}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}
      <Typography variant="caption" color="text.secondary">
        {t("plateMarkersResidualLimit", { limit: number(toleranceMm, 1) })}
      </Typography>
    </Stack>
  );
}

export function PlateMarkers({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const enabled =
    ctx.online && !!ctx.state.control?.owned && ctx.user.role === "technician";
  const telemetryAvailable = !!ctx.state.controller?.telemetry_available;
  const taught = (ctx.state.plate_fiducials ?? null) as Taught | null;
  const taughtMarkers = taught?.markers ?? {};
  const taughtIds = Object.keys(taughtMarkers)
    .map(Number)
    .sort((a, b) => a - b);
  const tolerance =
    typeof taught?.tolerance_m === "number"
      ? taught.tolerance_m
      : DEFAULT_TOLERANCE_M;

  const [cells, setCells] = useState<any[]>([]);
  const [cellsLoaded, setCellsLoaded] = useState(false);
  const [cellId, setCellId] = useState("");
  const [capture, setCapture] = useState<Capture | null>(null);
  const [touches, setTouches] = useState<Record<number, TouchResult>>({});
  const [savedResult, setSavedResult] = useState<{
    correction: Correction | null;
  } | null>(null);
  const [checkResult, setCheckResult] = useState<{
    url: string;
    markers: SeenMarker[];
    correction: Correction | null;
    fixedDifference?: FixedDifference | null;
  } | null>(null);
  const [busy, setBusy] = useState<Busy>("");
  const [touchId, setTouchId] = useState<number | null>(null);
  const [message, setMessage] = useState<{
    text: string;
    severity: Severity;
  } | null>(null);
  const [clearOpen, setClearOpen] = useState(false);
  const fixed = (ctx.state.plate_correction_fixed ?? null) as Fixed | null;
  const mode: PlateMode =
    (taught as any)?.mode === "fixed" || (taught as any)?.mode === "off" || (taught as any)?.mode === "markers"
      ? (taught as any).mode
      : taught?.enabled
        ? "markers"
        : "off";

  // Touches in progress live on the server (`state.plate_fiducials_pending`)
  // and survive a restart or a page reload; they are shown again here.
  const pending = (ctx.state.plate_fiducials_pending ?? null) as
    | (Capture & { cell_profile_id?: string; touches?: Record<string, { touches?: number }> })
    | null;
  const restored = useRef(false);
  useEffect(() => {
    if (restored.current || capture || !pending?.url) return;
    restored.current = true;
    if (pending.cell_profile_id) setCellId(pending.cell_profile_id);
    setCapture({ asset_id: pending.asset_id, url: pending.url, markers: pending.markers ?? [] });
    const values = touchesFrom(pending.touches);
    setTouches(values);
    if (Object.keys(values).length)
      setMessage({ text: t("plateMarkersRestored", { count: Object.keys(values).length }), severity: "info" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pending?.url]);
  // The revision the commands carry; read back after every one, so two actions
  // in a row do not fail as STALE_STATE.
  const revisionRef = useRef(ctx.state?.revision ?? 0);

  useEffect(() => {
    revisionRef.current = ctx.state?.revision ?? revisionRef.current;
  }, [ctx.state?.revision]);

  const errorText = (code: string) => t(code, { defaultValue: code });
  const reportError = (error: unknown) =>
    setMessage({ text: errorText((error as Error).message), severity: "error" });

  const run = useCallback(
    async (action: string, params: any) => {
      try {
        const response = await api("/commands", {
          request_id: uuid(),
          expected_revision: revisionRef.current,
          action,
          params,
        });
        revisionRef.current = response?.state_revision ?? revisionRef.current;
        await ctx.reload().catch(() => {});
        return response;
      } catch (error) {
        try {
          const state = await api("/state");
          revisionRef.current = state?.revision ?? revisionRef.current;
        } catch {
          // Keep the last known revision; the next command reports STALE_STATE.
        }
        throw error;
      }
    },
    [ctx],
  );

  useEffect(() => {
    let cancelled = false;
    void api("/profiles/cells")
      .then((values: any[]) => {
        if (cancelled) return;
        setCells(
          (values || []).filter((value: any) => value.status === "verified"),
        );
        setCellsLoaded(true);
      })
      .catch(reportError);
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // The workstation's verified cell is preselected; a single verified cell is
  // taken when the workstation's profile is not in the list. The preselection
  // runs once, so clearing the field is not undone by the next render.
  const preselected = useRef(false);
  useEffect(() => {
    if (preselected.current || !cellsLoaded || !cells.length) return;
    preselected.current = true;
    const attached = cells.find(
      (value: any) => value.id === ctx.state.workstation?.cell_profile_id,
    );
    const selected = attached ?? (cells.length === 1 ? cells[0] : null);
    if (selected) setCellId(selected.id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cellsLoaded, cells]);

  // A capture and the touches below it belong to one cell, so a different cell
  // starts with no capture instead of showing the previous cell's one.
  const chooseCell = (value: string) => {
    setCellId(value);
    setCapture(null);
    setTouches({});
    setSavedResult(null);
    setCheckResult(null);
    setMessage(null);
  };

  const captureMarkers = async () => {
    if (!enabled || !cellId || busy) return;
    setBusy("capture");
    setMessage(null);
    setSavedResult(null);
    setCheckResult(null);
    try {
      const response: Capture & { touches?: Record<string, { touches?: number }> } =
        await run("fiducials.capture", {
          cell_profile_id: cellId,
        });
      setCapture(response);
      // The server keeps the touches of the same cell across captures.
      setTouches(touchesFrom(response.touches));
      setMessage({ text: t("plateMarkersCaptured"), severity: "success" });
    } catch (error) {
      setCapture(null);
      setTouches({});
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const recordTouch = async (id: number) => {
    if (!enabled || !capture || busy) return;
    setBusy("touch");
    setTouchId(id);
    setMessage(null);
    try {
      const response: TouchResult = await run("fiducials.touch", {
        id,
        pin: true,
      });
      setTouches((previous) => ({ ...previous, [id]: response }));
      setMessage({
        text: t("plateMarkersTouchDone", {
          id,
          dx: number(response?.difference_mm?.[0]),
          dy: number(response?.difference_mm?.[1]),
          dz: number(response?.difference_mm?.[2]),
        }),
        severity: "success",
      });
    } catch (error) {
      reportError(error);
    } finally {
      setTouchId(null);
      setBusy("");
    }
  };

  const saveMarkers = async () => {
    if (!enabled || !capture || busy) return;
    setBusy("save");
    setMessage(null);
    setCheckResult(null);
    try {
      const response: { fiducials?: Taught; correction?: Correction | null } =
        await run("fiducials.save", {});
      const correction = response?.correction ?? null;
      setSavedResult({ correction });
      // The save ends the teaching session on the server, so the next touch
      // would be refused; the capture and its touches are cleared with it.
      setCapture(null);
      setTouches({});
      setMessage({
        text: t(
          correction
            ? "plateMarkersSaved"
            : "plateMarkersSavedNoCorrection",
        ),
        severity: correction ? "success" : "warning",
      });
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const checkMarkers = async () => {
    if (!enabled || !cellId || busy) return;
    setBusy("check");
    setMessage(null);
    try {
      const response: Capture & {
        correction?: Correction | null;
        fixed_difference?: FixedDifference | null;
      } = await run("fiducials.check", { cell_profile_id: cellId });
      setCheckResult({
        url: response?.url || "",
        markers: response?.markers ?? [],
        correction: response?.correction ?? null,
        fixedDifference: response?.fixed_difference ?? null,
      });
      setMessage({ text: t("plateMarkersChecked"), severity: "info" });
    } catch (error) {
      setCheckResult(null);
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const setMode = async (value: PlateMode) => {
    if (!enabled || busy) return;
    setBusy("enable");
    setMessage(null);
    try {
      await run("fiducials.mode", { mode: value });
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const freezeCorrection = async () => {
    if (!enabled || !cellId || busy) return;
    setBusy("freeze");
    setMessage(null);
    try {
      const response: Fixed & { spread_m?: number } = await run("fiducials.freeze", {
        cell_profile_id: cellId,
      });
      setMessage({
        text: t("plateFrozen", {
          count: response?.captures ?? 0,
          spread: millimetres(response?.spread_m),
        }),
        severity: "success",
      });
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const discardTouches = async () => {
    if (!enabled || busy) return;
    setBusy("clear");
    setMessage(null);
    try {
      await run("fiducials.discard", {});
      setCapture(null);
      setTouches({});
      setMessage({ text: t("plateMarkersDiscarded"), severity: "success" });
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const clearMarkers = async () => {
    setClearOpen(false);
    if (!enabled || busy) return;
    setBusy("clear");
    setMessage(null);
    try {
      await run("fiducials.clear", {});
      setCapture(null);
      setTouches({});
      setSavedResult(null);
      setCheckResult(null);
      setMessage({ text: t("plateMarkersCleared"), severity: "success" });
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const foundIds = new Set((capture?.markers ?? []).map((marker) => marker.id));
  const touchCount = Object.values(touches).filter(
    (entry) => (entry.touches ?? 0) > 0,
  ).length;
  const foundCount = foundIds.size;
  // Saving keeps the markers taught before unless they are touched again.
  const totalCount = new Set([
    ...Object.keys(touches).filter((id) => (touches[Number(id)]?.touches ?? 0) > 0),
    ...(taught?.cell_profile_id === cellId ? Object.keys(taughtMarkers) : []),
  ]).size;

  const accessNotice = !enabled && (
    <Alert
      severity="warning"
      action={
        ctx.online &&
        ctx.user.role === "technician" &&
        !ctx.state.control && (
          <Button onClick={() => void ctx.command("control.acquire")}>
            {t("takeControl")}
          </Button>
        )
      }
    >
      {t(
        !ctx.online
          ? "offline"
          : ctx.user.role !== "technician"
            ? "techRequired"
            : "controlRequired",
      )}
    </Alert>
  );

  return (
    <Card
      title={t("plateMarkersTitle")}
      action={<InfographicHelp names={["settings-calibration"]} />}
    >
      <Stack gap={2}>
        {accessNotice}

        {taughtIds.length > 0 ? (
          <Stack gap={0.5}>
            <Typography variant="body2">
              {t("plateMarkersTaught", {
                when: taughtWhen(taught?.taught_ns),
                by: taught?.taught_by || "—",
              })}
            </Typography>
            <Typography
              variant="body2"
              color={mode === "off" ? "warning.main" : "success.main"}
            >
              {t(
                mode === "fixed"
                  ? "plateModeFixedOn"
                  : mode === "markers"
                    ? "plateMarkersEnabled"
                    : "plateMarkersDisabled",
              )}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              {taughtIds
                .map((id) =>
                  t("plateMarkersMarkerStatus", {
                    id,
                    touches: Number(taughtMarkers[String(id)]?.touches) || 0,
                    spread: number(taughtMarkers[String(id)]?.spread_mm, 2),
                  }),
                )
                .join(" · ")}
            </Typography>
          </Stack>
        ) : (
          <Typography variant="body2" color="warning.main">
            {t("plateMarkersNotTaught")}
          </Typography>
        )}

        <Alert severity="info">{t("plateMarkersNote")}</Alert>

        {message && (
          <Alert
            severity={message.severity}
            onClose={() => setMessage(null)}
          >
            {message.text}
          </Alert>
        )}

        {cellsLoaded &&
          (cells.length === 0 ? (
            <Alert severity="warning">{t("plateMarkersNoCells")}</Alert>
          ) : (
            <Stack
              direction={{ xs: "column", md: "row" }}
              gap={2}
              alignItems={{ md: "center" }}
            >
              <TextField
                select
                label={t("plateMarkersCell")}
                value={cellId}
                disabled={!!busy || !enabled}
                onChange={(event) => chooseCell(event.target.value)}
                sx={{ minWidth: 260 }}
              >
                <MenuItem value="">{t("choose")}</MenuItem>
                {cells.map((cell) => (
                  <MenuItem key={cell.id} value={cell.id}>
                    {cell.name} · r{cell.revision}
                  </MenuItem>
                ))}
              </TextField>
              <Button
                variant="contained"
                disabled={!enabled || !cellId || !!busy}
                onClick={() => void captureMarkers()}
              >
                {busy === "capture"
                  ? t("plateMarkersCapturing")
                  : t("plateMarkersCapture")}
              </Button>
            </Stack>
          ))}

        {enabled && !telemetryAvailable && (
          <Alert severity="warning">{t("plateMarkersNoTelemetry")}</Alert>
        )}

        {capture?.url ? (
          <Stack gap={1}>
            <MarkerView
              source={capture.url}
              alt={t("plateMarkersCapture")}
              markers={capture.markers ?? []}
            />
            <Typography variant="caption" color="text.secondary">
              {t("plateMarkersImageHint")}
            </Typography>
            <Typography
              variant="caption"
              color={foundCount < 3 ? "warning.main" : "text.secondary"}
            >
              {t("plateMarkersFoundCount", {
                count: foundCount,
                total: MARKER_IDS.length,
              })}
            </Typography>

            <Button
              variant="contained"
              disabled={!enabled || !!busy || touchCount < 1 || totalCount < 3}
              onClick={() => void saveMarkers()}
              sx={{ alignSelf: "flex-start" }}
            >
              {busy === "save"
                ? t("plateMarkersSaving")
                : t("plateMarkersSave")}
            </Button>
            <Typography variant="caption" color="text.secondary">
              {t("plateMarkersTouchCount", { count: touchCount, total: totalCount })}
            </Typography>
            <Button
              size="small"
              color="warning"
              disabled={!enabled || !!busy || touchCount < 1}
              onClick={() => void discardTouches()}
              sx={{ alignSelf: "flex-start" }}
            >
              {t("plateMarkersDiscard")}
            </Button>
          </Stack>
        ) : (
          <Typography variant="caption" color="text.secondary">
            {t("plateMarkersNoCapture")}
          </Typography>
        )}

        {capture && (
          <>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell>{t("plateMarkersTableId")}</TableCell>
                  <TableCell>{t("plateMarkersTableFound")}</TableCell>
                  <TableCell align="right">
                    {t("plateMarkersTableTouches")}
                  </TableCell>
                  <TableCell align="right">
                    {t("plateMarkersTableDifference")}
                  </TableCell>
                  <TableCell />
                </TableRow>
              </TableHead>
              <TableBody>
                {MARKER_IDS.map((id) => {
                  const record = touches[id];
                  const found = foundIds.has(id);
                  return (
                    <TableRow key={id}>
                      <TableCell>{id}</TableCell>
                      <TableCell>
                        <Typography
                          variant="body2"
                          color={found ? "success.main" : "warning.main"}
                        >
                          {t(
                            found
                              ? "plateMarkersFound"
                              : "plateMarkersNotFound",
                          )}
                        </Typography>
                      </TableCell>
                      <TableCell align="right">
                        {record?.touches ?? 0}
                      </TableCell>
                      <TableCell align="right">
                        {triple(record?.difference_mm)}
                      </TableCell>
                      <TableCell align="right">
                        <Button
                          size="small"
                          disabled={!enabled || !found || !!busy}
                          onClick={() => void recordTouch(id)}
                        >
                          {busy === "touch" && touchId === id
                            ? t("plateMarkersTouching")
                            : t("plateMarkersTouch")}
                        </Button>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>

            <Typography variant="body2">{t("plateMarkersPin")}</Typography>
            <Typography variant="caption" color="text.secondary">
              {t("plateMarkersHint")}
            </Typography>
          </>
        )}

        {savedResult && (
          <Stack gap={1}>
            <Typography variant="subtitle2">
              {t("plateMarkersCorrectionFromSave")}
            </Typography>
            <CorrectionSummary
              correction={savedResult.correction}
              tolerance={tolerance}
            />
          </Stack>
        )}

        <Stack
          direction={{ xs: "column", md: "row" }}
          gap={2}
          alignItems={{ md: "center" }}
        >
          <Button
            variant="outlined"
            disabled={!enabled || !cellId || !!busy || taughtIds.length < 3}
            onClick={() => void checkMarkers()}
          >
            {busy === "check"
              ? t("plateMarkersChecking")
              : t("plateMarkersCheck")}
          </Button>
          <Button
            variant="outlined"
            disabled={!enabled || !cellId || !!busy || taughtIds.length < 3}
            onClick={() => void freezeCorrection()}
          >
            {busy === "freeze" ? t("plateFreezing") : t("plateFreeze")}
          </Button>
          <TextField
            select
            size="small"
            label={t("plateModeLabel")}
            value={mode}
            disabled={!enabled || !!busy}
            onChange={(event) => void setMode(event.target.value as PlateMode)}
            sx={{ minWidth: 260 }}
          >
            <MenuItem value="markers" disabled={taughtIds.length < 3}>
              {t("plateModeMarkers")}
            </MenuItem>
            <MenuItem value="fixed" disabled={!fixed}>
              {t("plateModeFixed")}
            </MenuItem>
            <MenuItem value="off">{t("plateModeOff")}</MenuItem>
          </TextField>
        </Stack>
        <Typography variant="caption" color="text.secondary">
          {t("plateFreezeHint", { count: 5 })}
        </Typography>
        <Typography variant="body2" color={fixed ? "text.primary" : "text.secondary"}>
          {fixed
            ? t("plateFixedSummary", {
                when: taughtWhen(fixed.frozen_ns),
                by: fixed.frozen_by || "—",
                rotation: number(fixed.fit?.rotation_deg, 2),
                shift: millimetres(
                  Math.hypot(fixed.fit?.translation_m?.[0] ?? 0, fixed.fit?.translation_m?.[1] ?? 0),
                ),
                height: millimetres(fixed.fit?.z_offset_m),
                spread: millimetres(fixed.spread_m),
              })
            : t("plateFixedNone")}
        </Typography>

        {checkResult && (
          <Stack gap={1}>
            <Typography variant="subtitle2">
              {t("plateMarkersCorrectionFromCheck")}
            </Typography>
            {checkResult.url && (
              <MarkerView
                source={checkResult.url}
                alt={t("plateMarkersCheckImage")}
                markers={checkResult.markers}
              />
            )}
            <CorrectionSummary
              correction={checkResult.correction}
              tolerance={tolerance}
            />
            {checkResult.fixedDifference && (
              <Typography
                variant="body2"
                color={
                  !checkResult.fixedDifference.pose_matches ||
                  (checkResult.fixedDifference.max_m ?? 0) > 0.001
                    ? "warning.main"
                    : "success.main"
                }
              >
                {!checkResult.fixedDifference.pose_matches
                  ? t("plateFixedPoseChanged")
                  : t(
                      (checkResult.fixedDifference.max_m ?? 0) > 0.001
                        ? "plateFixedDifferenceHigh"
                        : "plateFixedDifference",
                      {
                        gap: millimetres(checkResult.fixedDifference.max_m),
                        turn: number(checkResult.fixedDifference.rotation_deg, 2),
                      },
                    )}
              </Typography>
            )}
          </Stack>
        )}

        <Button
          color="error"
          disabled={!enabled || !!busy || taughtIds.length === 0}
          onClick={() => setClearOpen(true)}
          sx={{ alignSelf: "flex-start" }}
        >
          {t("plateMarkersClear")}
        </Button>
      </Stack>

      <Dialog
        open={clearOpen}
        onClose={() => setClearOpen(false)}
        fullWidth
        maxWidth="sm"
      >
        <DialogTitle>{t("plateMarkersClearConfirmTitle")}</DialogTitle>
        <DialogContent>
          <Typography variant="body2" sx={{ pt: 1 }}>
            {t("plateMarkersClearConfirmText")}
          </Typography>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setClearOpen(false)}>{t("cancel")}</Button>
          <Button
            variant="contained"
            color="error"
            onClick={() => void clearMarkers()}
          >
            {t("plateMarkersClearConfirm")}
          </Button>
        </DialogActions>
      </Dialog>
    </Card>
  );
}
