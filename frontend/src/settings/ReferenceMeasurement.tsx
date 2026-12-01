// Reference measurement (T-042).
//
// The grasp misses the centre of a part and the cause is not known, so the
// operator proves the whole chain with a matte reference part that carries a
// cross on top: the camera computes a point from a click on the cross at
// `inspect_a`, the operator steps the robot until the vacuum cup touches the
// cross, and the server compares the camera's point with the controller's own
// tool position. Five places on the plate, two camera heights.
//
// The server side is committed and is not changed here
// (`robot_planner/core.py`, `_reference_command`):
//   calibration.reference.capture {cell_profile_id} -> {asset_id, url}
//   calibration.reference.point   {asset_id, pixel} -> controller_mm, depth spread
//   calibration.reference.touch   {note}            -> the stored record
//   calibration.reference.clear   {}
//   GET /api/v1/calibration/reference               -> {measurements, pending}
//
// The click is converted with the natural size of the picture, not with the
// size it happens to have on screen, because `point_from_pixel` reads full
// image pixels.

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Checkbox,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControlLabel,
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
import { api, uuid } from "../api";
import { Card, type Context } from "../App";

// The cross must be hit within a pixel or two, so the area around the pointer
// is shown magnified while the image itself stays whole.
const MAGNIFIER_ZOOM = 4;
const MAGNIFIER_SIZE_PX = 168;
// The chosen cell profile outlives the page, as on the AI vision page.
const CELL_KEY = "rp-reference-cell";

type Severity = "success" | "error" | "info" | "warning";
type Busy =
  | ""
  | "capture"
  | "point"
  | "touch"
  | "clear"
  | "solve"
  | "save";

// What `calibration.reference.point` answers.
type CameraPoint = {
  pixel_px?: number[];
  model_m?: number[];
  controller_mm?: number[];
  depth_spread_m?: number;
};

// One stored record; the fields come from `_reference_command`.
type Measurement = {
  note?: string;
  pixel_px?: number[];
  camera_mm?: number[];
  touch_mm?: number[];
  difference_mm?: number[];
};

// What `calibration.reference.solve` answers (`_solve_from_touches`).
type SolveResult = {
  rms_before_mm?: number[];
  rms_after_mm?: number[];
  max_after_mm?: number;
  correction?: { rotation_deg?: number[]; translation_mm?: number[] };
  measurements?: { note?: string; before_mm?: number[]; after_mm?: number[] }[];
  pin_offset_mm?: number[] | null;
  start_calibration_id?: string;
  saved_profile_id?: string;
};

// A computed correction together with the length of what is left for each row
// of the table; null where the row took no part in the fit.
type Solved = {
  result: SolveResult;
  remaining: (number | null)[];
};

// The names the server treats specially: `pin-ref` only measures the pin's
// offset and is never part of the fit, `cup-ref` is the cup touch of that same
// mark and does enter it.
const PIN_REFERENCE = "pin-ref";
const CUP_REFERENCE = "cup-ref";

type Cursor = { u: number; v: number; x: number; y: number };

const number = (value: unknown, digits = 2): string =>
  typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";

const triple = (value: unknown, digits = 2): string =>
  Array.isArray(value) && value.length === 3
    ? value.map((entry) => number(entry, digits)).join(" / ")
    : "—";

// The length of the difference in the plane of the plate, so a height error
// does not hide a sideways miss.
const planeLength = (value: unknown): string =>
  Array.isArray(value) &&
  value.length === 3 &&
  typeof value[0] === "number" &&
  typeof value[1] === "number"
    ? Math.hypot(value[0], value[1]).toFixed(2)
    : "—";

// The length of a residual vector, which is what the solver's largest
// remaining error is measured with.
const length3 = (value: unknown): number | null => {
  if (
    !Array.isArray(value) ||
    value.length !== 3 ||
    !value.every((entry) => typeof entry === "number" && Number.isFinite(entry))
  ) {
    return null;
  }
  const [x, y, z] = value as number[];
  return Math.hypot(x, y, z);
};

// The sample standard deviation (n - 1); one value alone has none.
function statistics(values: number[]): { mean: number; deviation: number | null } {
  const usable = values.filter((value) => Number.isFinite(value));
  if (!usable.length) return { mean: Number.NaN, deviation: null };
  const mean = usable.reduce((sum, value) => sum + value, 0) / usable.length;
  if (usable.length < 2) return { mean, deviation: null };
  const variance =
    usable.reduce((sum, value) => sum + (value - mean) ** 2, 0) /
    (usable.length - 1);
  return { mean, deviation: Math.sqrt(variance) };
}

export function ReferenceMeasurement({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const enabled =
    ctx.online && !!ctx.state.control?.owned && ctx.user.role === "technician";
  const telemetryAvailable = !!ctx.state.controller?.telemetry_available;
  const [cells, setCells] = useState<any[]>([]);
  const [cellsLoaded, setCellsLoaded] = useState(false);
  const [cellId, setCellId] = useState(
    () => localStorage.getItem(CELL_KEY) || "",
  );
  const [cellPreselect, setCellPreselect] = useState(false);
  const [assetId, setAssetId] = useState("");
  const [url, setUrl] = useState("");
  const [point, setPoint] = useState<CameraPoint | null>(null);
  const [place, setPlace] = useState("");
  const [measurements, setMeasurements] = useState<Measurement[]>([]);
  const [busy, setBusy] = useState<Busy>("");
  const [message, setMessage] = useState<{
    text: string;
    severity: Severity;
  } | null>(null);
  const [clearOpen, setClearOpen] = useState(false);
  // The correction from the touches, the pin flag and the rows left out. A
  // row's checkbox is keyed by its Place name, because that is what the server
  // excludes by; an empty or repeated name therefore moves every row with it.
  const [pin, setPin] = useState(false);
  const [useByName, setUseByName] = useState<Record<string, boolean>>({});
  const [solution, setSolution] = useState<Solved | null>(null);
  const [savedId, setSavedId] = useState("");
  const [saveOpen, setSaveOpen] = useState(false);
  const [cursor, setCursor] = useState<Cursor | null>(null);
  // The size the browser reports is kept with the url it belongs to, so a click
  // is never converted with the size of the previous picture.
  const [loadedImage, setLoadedImage] = useState<{
    url: string;
    size: [number, number];
  } | null>(null);
  const restored = useRef(false);
  const imageRef = useRef<HTMLImageElement | null>(null);
  // The revision the commands carry; read back after every one, so two
  // actions in a row do not fail as STALE_STATE.
  const revisionRef = useRef(ctx.state?.revision ?? 0);
  const imageSize =
    loadedImage && loadedImage.url === url ? loadedImage.size : null;

  useEffect(() => {
    revisionRef.current = ctx.state?.revision ?? revisionRef.current;
  }, [ctx.state?.revision]);

  const errorText = (code: string) => t(code, { defaultValue: code });
  const reportError = (error: unknown) =>
    setMessage({ text: errorText((error as Error).message), severity: "error" });

  const readImage = () => {
    const element = imageRef.current;
    if (!element?.naturalWidth || !element?.naturalHeight || !url) return;
    setLoadedImage({
      url,
      size: [element.naturalWidth, element.naturalHeight],
    });
  };

  // The command path of the AI vision page: the refusal is caught here, so its
  // code can be shown translated in this section instead of the global banner.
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

  const loadReference = useCallback(async () => {
    try {
      const value = await api<{ measurements: Measurement[]; pending: any }>(
        "/calibration/reference",
      );
      setMeasurements(Array.isArray(value?.measurements) ? value.measurements : []);
      return value;
    } catch (error) {
      reportError(error);
      return null;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [t]);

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
  }, [t]);

  // A stored id is only a hint until the server lists the profiles.
  useEffect(() => {
    if (!cellsLoaded) return;
    if (cellId && !cells.some((value: any) => value.id === cellId)) {
      setCellId("");
      return;
    }
    if (!cellPreselect) {
      setCellPreselect(true);
      if (!cellId && cells.length === 1) setCellId(cells[0].id);
    }
  }, [cellsLoaded, cellId, cells, cellPreselect]);
  useEffect(() => {
    localStorage.setItem(CELL_KEY, cellId);
  }, [cellId]);

  // A capture survives a page reload on the server, so it is taken over once.
  useEffect(() => {
    if (restored.current) return;
    restored.current = true;
    void loadReference().then((value) => {
      const pending = value?.pending;
      if (!pending?.asset_id) return;
      setAssetId(pending.asset_id);
      setUrl(`/api/v1/assets/${encodeURIComponent(pending.asset_id)}`);
      if (pending.camera_point) setPoint(pending.camera_point);
    });
  }, [loadReference]);

  const capture = async () => {
    if (!enabled || !cellId || busy) return;
    setBusy("capture");
    setMessage(null);
    try {
      const response = await run("calibration.reference.capture", {
        cell_profile_id: cellId,
      });
      setAssetId(response?.asset_id || "");
      setUrl(response?.url || "");
      setPoint(null);
      setPlace("");
      setMessage({ text: t("referenceCaptured"), severity: "success" });
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const sendPoint = async (pixel: [number, number]) => {
    if (!enabled || !assetId || busy) return;
    setBusy("point");
    setMessage(null);
    try {
      const response = await run("calibration.reference.point", {
        asset_id: assetId,
        pixel,
      });
      setPoint(response);
      setMessage({ text: t("referencePointDone"), severity: "info" });
    } catch (error) {
      setPoint(null);
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const clickImage = (event: React.MouseEvent<HTMLDivElement>) => {
    if (!enabled || !assetId || busy || !imageSize) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const u = ((event.clientX - rect.left) / rect.width) * imageSize[0];
    const v = ((event.clientY - rect.top) / rect.height) * imageSize[1];
    void sendPoint([u, v]);
  };

  const hoverImage = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!imageSize) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    setCursor({
      u: ((event.clientX - rect.left) / rect.width) * imageSize[0],
      v: ((event.clientY - rect.top) / rect.height) * imageSize[1],
      x: event.clientX,
      y: event.clientY,
    });
  };

  const recordTouch = async () => {
    if (!enabled || !point || busy) return;
    setBusy("touch");
    setMessage(null);
    try {
      const record: Measurement = await run("calibration.reference.touch", {
        note: place.trim(),
      });
      setMessage({
        text: t("referenceTouchDone", {
          dx: number(record?.difference_mm?.[0]),
          dy: number(record?.difference_mm?.[1]),
          dz: number(record?.difference_mm?.[2]),
        }),
        severity: "success",
      });
      // The server drops its pending capture with the touch, so the next place
      // starts with a new capture.
      setPoint(null);
      setAssetId("");
      setUrl("");
      setPlace("");
      await loadReference();
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const clearAll = async () => {
    setClearOpen(false);
    setBusy("clear");
    setMessage(null);
    try {
      await run("calibration.reference.clear", {});
      setMeasurements([]);
      setMessage({ text: t("referenceCleared"), severity: "success" });
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const noteOf = (record: Measurement) => record.note ?? "";
  const isPinReference = (record: Measurement) =>
    noteOf(record) === PIN_REFERENCE;
  // `pin-ref` is never part of the fit, whatever its checkbox says; the server
  // drops it before solving, because it only carries the pin's offset.
  const usesRow = (record: Measurement) =>
    !isPinReference(record) && useByName[noteOf(record)] !== false;

  const excludedNames = () =>
    Array.from(
      new Set(
        measurements
          .filter(
            (record) =>
              !isPinReference(record) &&
              useByName[noteOf(record)] === false,
          )
          .map(noteOf),
      ),
    );

  // The order the server fits in: the pin group in stored order, then the cup
  // group. It matches each answer to the row it belongs to, even when two rows
  // share a Place name.
  const fitRows = () => {
    const used = measurements.filter(usesRow);
    return [
      ...used.filter((record) => noteOf(record) !== CUP_REFERENCE),
      ...used.filter((record) => noteOf(record) === CUP_REFERENCE),
    ];
  };

  const remainingFor = (result: SolveResult, rows: Measurement[]) => {
    const values: (number | null)[] = measurements.map(() => null);
    const answered = Array.isArray(result.measurements)
      ? result.measurements
      : [];
    if (answered.length !== rows.length) return values;
    rows.forEach((record, position) => {
      if ((answered[position]?.note ?? "") !== noteOf(record)) return;
      const length = length3(answered[position]?.after_mm);
      if (length === null) return;
      const index = measurements.indexOf(record);
      if (index >= 0) values[index] = length;
    });
    return values;
  };

  // Any change to what would be fitted makes an earlier correction stale, so
  // the save button cannot act on a result the operator has just invalidated.
  useEffect(() => {
    setSolution(null);
    setSavedId("");
  }, [measurements, pin, useByName]);

  const computeCorrection = async () => {
    if (!enabled || busy || !measurements.length) return;
    setBusy("solve");
    setMessage(null);
    setSolution(null);
    setSavedId("");
    try {
      const response: SolveResult = await run("calibration.reference.solve", {
        pin,
        exclude: excludedNames(),
        save: false,
      });
      setSolution({
        result: response,
        remaining: remainingFor(response, fitRows()),
      });
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  // `save: true` is sent only from here, which only the confirmation dialog
  // opens; the button above it cannot store a calibration on its own.
  const saveCorrection = async () => {
    setSaveOpen(false);
    if (!enabled || busy) return;
    setBusy("save");
    setMessage(null);
    try {
      const response: SolveResult = await run("calibration.reference.solve", {
        pin,
        exclude: excludedNames(),
        save: true,
      });
      setSavedId(response?.saved_profile_id || "saved");
      setMessage({ text: t("referenceSavedNote"), severity: "success" });
    } catch (error) {
      reportError(error);
    } finally {
      setBusy("");
    }
  };

  const afterRms = solution?.result.rms_after_mm;
  const hasAfterRms =
    Array.isArray(afterRms) &&
    afterRms.length === 3 &&
    afterRms.every(
      (value) => typeof value === "number" && Number.isFinite(value),
    );

  const axes = [0, 1, 2].map((axis) =>
    statistics(
      measurements
        .map((record) => record.difference_mm?.[axis])
        .filter((value): value is number => typeof value === "number"),
    ),
  );

  // The point the server confirmed, as the two full-image pixels it answers.
  const marker =
    point && Array.isArray(point.pixel_px) && point.pixel_px.length === 2
      ? point.pixel_px
      : null;

  const loupe = (() => {
    if (!cursor || !imageSize || !url) return null;
    const offset = 20;
    const left =
      cursor.x + offset + MAGNIFIER_SIZE_PX > window.innerWidth
        ? cursor.x - offset - MAGNIFIER_SIZE_PX
        : cursor.x + offset;
    const top =
      cursor.y + offset + MAGNIFIER_SIZE_PX > window.innerHeight
        ? cursor.y - offset - MAGNIFIER_SIZE_PX
        : cursor.y + offset;
    return (
      <div
        className="reference-loupe"
        aria-hidden
        style={{
          left: Math.max(4, left),
          top: Math.max(4, top),
          width: MAGNIFIER_SIZE_PX,
          height: MAGNIFIER_SIZE_PX,
          backgroundImage: `url(${url})`,
          backgroundSize: `${imageSize[0] * MAGNIFIER_ZOOM}px ${imageSize[1] * MAGNIFIER_ZOOM}px`,
          backgroundPosition: `${-(cursor.u * MAGNIFIER_ZOOM - MAGNIFIER_SIZE_PX / 2)}px ${-(cursor.v * MAGNIFIER_ZOOM - MAGNIFIER_SIZE_PX / 2)}px`,
        }}
      >
        <span className="reference-loupe-label">{MAGNIFIER_ZOOM}×</span>
      </div>
    );
  })();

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
    <Card title={t("referenceMeasurementTitle")}>
      <Stack gap={2}>
        {accessNotice}
        <Alert severity="info">{t("referenceMeasurementNote")}</Alert>
        <ol className="reference-steps">
          <li>{t("referenceStepCapture")}</li>
          <li>{t("referenceStepClick")}</li>
          <li>{t("referenceStepTouch")}</li>
        </ol>

        <Stack
          direction={{ xs: "column", md: "row" }}
          gap={2}
          alignItems={{ md: "center" }}
        >
          <TextField
            select
            label={t("referenceCell")}
            value={cellId}
            disabled={!!busy || !enabled}
            onChange={(event) => {
              setCellId(event.target.value);
              setMessage(null);
            }}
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
            onClick={() => void capture()}
          >
            {busy === "capture" ? t("referenceCapturing") : t("referenceCapture")}
          </Button>
        </Stack>

        {url ? (
          <Stack gap={1}>
            <div
              className="reference-image"
              style={{ touchAction: "none" }}
              onClick={clickImage}
              onPointerMove={hoverImage}
              onPointerLeave={() => setCursor(null)}
            >
              <img
                ref={imageRef}
                src={url}
                alt={t("referenceCaptureImage")}
                draggable={false}
                onLoad={readImage}
              />
              {imageSize && (
                <svg
                  viewBox={`0 0 ${imageSize[0]} ${imageSize[1]}`}
                  preserveAspectRatio="none"
                  aria-hidden
                >
                  {marker && (
                    <>
                      <line
                        x1={marker[0] - 14}
                        y1={marker[1]}
                        x2={marker[0] + 14}
                        y2={marker[1]}
                        className="reference-cross"
                      />
                      <line
                        x1={marker[0]}
                        y1={marker[1] - 14}
                        x2={marker[0]}
                        y2={marker[1] + 14}
                        className="reference-cross"
                      />
                      <circle
                        cx={marker[0]}
                        cy={marker[1]}
                        r={3}
                        className="reference-dot"
                      />
                    </>
                  )}
                </svg>
              )}
            </div>
            <Typography variant="caption" color="text.secondary">
              {t("referenceImageHint")}
            </Typography>
          </Stack>
        ) : (
          <Typography variant="caption" color="text.secondary">
            {t("referenceNoCapture")}
          </Typography>
        )}

        {!telemetryAvailable && (
          <Alert severity="warning">{t("referenceNoTelemetry")}</Alert>
        )}

        {point && (
          <Alert severity="info">
            {t("referencePointResult", {
              x: number(point.controller_mm?.[0]),
              y: number(point.controller_mm?.[1]),
              z: number(point.controller_mm?.[2]),
              u: number(point.pixel_px?.[0], 0),
              v: number(point.pixel_px?.[1], 0),
              spread:
                typeof point.depth_spread_m === "number"
                  ? (point.depth_spread_m * 1000).toFixed(1)
                  : "—",
            })}
          </Alert>
        )}

        <Stack
          direction={{ xs: "column", md: "row" }}
          gap={2}
          alignItems={{ md: "center" }}
        >
          <TextField
            label={t("referencePlace")}
            placeholder={t("referencePlaceHint")}
            value={place}
            disabled={!!busy || !enabled}
            onChange={(event) => setPlace(event.target.value)}
            sx={{ minWidth: 260 }}
          />
          <Button
            variant="contained"
            disabled={!enabled || !point || !!busy}
            onClick={() => void recordTouch()}
          >
            {busy === "touch" ? t("referenceRecording") : t("referenceRecordTouch")}
          </Button>
        </Stack>

        {measurements.length > 0 ? (
          <>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell padding="checkbox">{t("referenceUse")}</TableCell>
                  <TableCell>{t("referenceTableNumber")}</TableCell>
                  <TableCell>{t("referenceTablePlace")}</TableCell>
                  <TableCell align="right">{t("referenceTableCamera")}</TableCell>
                  <TableCell align="right">{t("referenceTableTouch")}</TableCell>
                  <TableCell align="right">
                    {t("referenceTableDifference")}
                  </TableCell>
                  <TableCell align="right">{t("referenceTablePlane")}</TableCell>
                  <TableCell align="right">
                    {t("referenceTableRemaining")}
                  </TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {measurements.map((record, index) => {
                  const remaining = solution?.remaining[index];
                  return (
                    <TableRow key={index}>
                      <TableCell padding="checkbox">
                        <Checkbox
                          size="small"
                          checked={usesRow(record)}
                          disabled={
                            !enabled || !!busy || isPinReference(record)
                          }
                          onChange={(event) =>
                            setUseByName((previous) => ({
                              ...previous,
                              [noteOf(record)]: event.target.checked,
                            }))
                          }
                          inputProps={{
                            "aria-label": `${t("referenceUse")} ${record.note || index + 1}`,
                          }}
                        />
                      </TableCell>
                      <TableCell>{index + 1}</TableCell>
                      <TableCell>{record.note || "—"}</TableCell>
                      <TableCell align="right">{triple(record.camera_mm)}</TableCell>
                      <TableCell align="right">{triple(record.touch_mm)}</TableCell>
                      <TableCell align="right">
                        {triple(record.difference_mm)}
                      </TableCell>
                      <TableCell align="right">
                        {planeLength(record.difference_mm)}
                      </TableCell>
                      <TableCell align="right">
                        {typeof remaining === "number"
                          ? remaining.toFixed(2)
                          : "—"}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell>{t("referenceStatistics")}</TableCell>
                  <TableCell align="right">dX</TableCell>
                  <TableCell align="right">dY</TableCell>
                  <TableCell align="right">dZ</TableCell>
                  <TableCell />
                </TableRow>
              </TableHead>
              <TableBody>
                <TableRow>
                  <TableCell>{t("referenceMean")}</TableCell>
                  {axes.map((entry, index) => (
                    <TableCell align="right" key={index}>
                      {number(entry.mean)}
                    </TableCell>
                  ))}
                  <TableCell />
                </TableRow>
                <TableRow>
                  <TableCell>{t("referenceStdDev")}</TableCell>
                  {axes.map((entry, index) => (
                    <TableCell align="right" key={index}>
                      {entry.deviation === null
                        ? "—"
                        : entry.deviation.toFixed(2)}
                    </TableCell>
                  ))}
                  <TableCell />
                </TableRow>
              </TableBody>
            </Table>
          </>
        ) : (
          <Typography variant="caption" color="text.secondary">
            {t("referenceTableEmpty")}
          </Typography>
        )}

        <Stack gap={1.5}>
          <Typography variant="body2">{t("referenceSolveNote")}</Typography>
          <FormControlLabel
            control={
              <Checkbox
                checked={pin}
                disabled={!enabled || !!busy}
                onChange={(event) => setPin(event.target.checked)}
              />
            }
            label={t("referencePin")}
          />
          <Typography variant="caption" color="text.secondary">
            {t("referencePinHint")}
          </Typography>
          <Typography variant="caption" color="text.secondary">
            {t("referenceUseNote")}
          </Typography>
          <Button
            variant="contained"
            disabled={!enabled || !measurements.length || !!busy}
            onClick={() => void computeCorrection()}
            sx={{ alignSelf: "flex-start" }}
          >
            {busy === "solve" ? t("referenceSolving") : t("referenceSolve")}
          </Button>
        </Stack>

        {solution && (
          <Stack gap={1}>
            <Typography variant="subtitle2">
              {t("referenceSolveResult")}
            </Typography>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell />
                  <TableCell align="right">X</TableCell>
                  <TableCell align="right">Y</TableCell>
                  <TableCell align="right">Z</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                <TableRow>
                  <TableCell>{t("referenceRmsBefore")}</TableCell>
                  {[0, 1, 2].map((axis) => (
                    <TableCell align="right" key={axis}>
                      {number(solution.result.rms_before_mm?.[axis])}
                    </TableCell>
                  ))}
                </TableRow>
                <TableRow>
                  <TableCell>{t("referenceRmsAfter")}</TableCell>
                  {[0, 1, 2].map((axis) => (
                    <TableCell align="right" key={axis}>
                      {number(solution.result.rms_after_mm?.[axis])}
                    </TableCell>
                  ))}
                </TableRow>
                <TableRow>
                  <TableCell>{t("referenceMaxAfter")}</TableCell>
                  <TableCell align="right" colSpan={3}>
                    {number(solution.result.max_after_mm)}
                  </TableCell>
                </TableRow>
              </TableBody>
            </Table>
            <Typography variant="body2">
              {t("referenceCorrection", {
                rx: number(solution.result.correction?.rotation_deg?.[0], 3),
                ry: number(solution.result.correction?.rotation_deg?.[1], 3),
                rz: number(solution.result.correction?.rotation_deg?.[2], 3),
                tx: number(solution.result.correction?.translation_mm?.[0]),
                ty: number(solution.result.correction?.translation_mm?.[1]),
                tz: number(solution.result.correction?.translation_mm?.[2]),
              })}
            </Typography>
            {solution.result.pin_offset_mm && (
              <Typography variant="body2">
                {t("referencePinOffset", {
                  x: number(solution.result.pin_offset_mm?.[0]),
                  y: number(solution.result.pin_offset_mm?.[1]),
                  z: number(solution.result.pin_offset_mm?.[2]),
                })}
              </Typography>
            )}
            <Typography variant="caption" color="text.secondary">
              {t("referenceResidualNote")}
            </Typography>
          </Stack>
        )}

        <Button
          variant="contained"
          disabled={
            !enabled || !solution || !hasAfterRms || !!savedId || !!busy
          }
          onClick={() => setSaveOpen(true)}
          sx={{ alignSelf: "flex-start" }}
        >
          {busy === "save" ? t("referenceSaving") : t("referenceSave")}
        </Button>

        {message && <Alert severity={message.severity}>{message.text}</Alert>}

        <Button
          color="error"
          disabled={!enabled || !measurements.length || !!busy}
          onClick={() => setClearOpen(true)}
          sx={{ alignSelf: "flex-start" }}
        >
          {t("referenceClearAll")}
        </Button>
      </Stack>

      {loupe}

      <Dialog
        open={clearOpen}
        onClose={() => setClearOpen(false)}
        fullWidth
        maxWidth="sm"
      >
        <DialogTitle>{t("referenceClearConfirmTitle")}</DialogTitle>
        <DialogContent>
          <Typography variant="body2" sx={{ pt: 1 }}>
            {t("referenceClearConfirmText", { total: measurements.length })}
          </Typography>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setClearOpen(false)}>{t("cancel")}</Button>
          <Button
            variant="contained"
            color="error"
            onClick={() => void clearAll()}
          >
            {t("referenceClearConfirm")}
          </Button>
        </DialogActions>
      </Dialog>

      <Dialog
        open={saveOpen}
        onClose={() => setSaveOpen(false)}
        fullWidth
        maxWidth="sm"
      >
        <DialogTitle>{t("referenceSaveConfirmTitle")}</DialogTitle>
        <DialogContent>
          <Typography variant="body2" sx={{ pt: 1 }}>
            {t("referenceSaveConfirmText")}
          </Typography>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setSaveOpen(false)}>{t("cancel")}</Button>
          <Button variant="contained" onClick={() => void saveCorrection()}>
            {t("referenceSaveConfirm")}
          </Button>
        </DialogActions>
      </Dialog>
    </Card>
  );
}
