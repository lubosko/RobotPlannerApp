// The "Destination points" card of the Tasks page.
//
// Where a run lets the part go: the spot taught on the controller, a grid, or
// points clicked into an image taken at the inspection pose above the
// destination. The server side is `destination.save` and
// `destination.point_from_pixel` in robot_planner/core.py; this card only
// builds their bodies and shows what came back.
//
// Units: the operator types millimetres and degrees, the server keeps metres
// and radians (see ./destinationFields.ts). The simulation grid of the
// workstation stays in its own collapsed section, because the simulated MoveAll
// reads the setting `pallet` and knows nothing about the destination.

import { useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Checkbox,
  Chip,
  FormControlLabel,
  IconButton,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import {
  ArrowDownward,
  ArrowUpward,
  Delete,
  PhotoCamera,
  PlayArrow,
} from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "../api";
import { Card, type Context } from "../App";
import { metresFromMm, mmText } from "../units";
import {
  buildDestinationSave,
  destinationDraftFromSetting,
  gridCapacity,
  type DestinationDraft,
  type DestinationPoint,
} from "./destinationFields";

type Message = { text: string; severity: "info" | "success" | "warning" | "error" };

// The same layout as VectorFields (App.tsx), which is typed for numbers. The
// grid of the destination is kept as text in millimetres, so a stored value the
// operator did not edit is sent back unchanged.
function textVector(
  label: string,
  value: string[],
  onChange: (value: string[]) => void,
) {
  return (
    <div>
      <Typography variant="caption" color="text.secondary">
        {label}
      </Typography>
      <div className="vector-fields">
        {value.map((v, i) => (
          <TextField
            key={i}
            type="number"
            value={v}
            slotProps={{
              htmlInput: { step: "any", "aria-label": `${label} ${i + 1}` },
            }}
            onChange={(e) =>
              onChange(value.map((x, j) => (i === j ? e.target.value : x)))
            }
          />
        ))}
      </div>
    </div>
  );
}

const normalizePoint = (point: any, index: number): DestinationPoint => ({
  id: String(point?.id || uuid()),
  label: String(point?.label ?? index + 1),
  position_base_m: Array.isArray(point?.position_base_m)
    ? [...point.position_base_m]
    : [0, 0, 0],
  enabled: point?.enabled !== false,
  pixel_px: Array.isArray(point?.pixel_px) ? [...point.pixel_px] : null,
  asset_id: point?.asset_id ?? null,
  yawDeg:
    typeof point?.yaw_deg === "number" && Number.isFinite(point.yaw_deg)
      ? String(point.yaw_deg)
      : "",
});

// The simulation grid of the workstation as the form shows it: the lengths are
// text in millimetres and the rotation stays in the radians the server keeps.
// `pallet.save` reads metres, so the payload is converted when it is sent.
type SimulationGridDraft = {
  rows: string;
  columns: string;
  spacingMm: [string, string];
  originMm: [string, string, string];
  yawRad: string;
};

// PalletGrid defaults (estun_platform/task_models.py), used only while the
// state has not supplied a grid yet.
const fallbackSimulationGrid = {
  rows: 1,
  columns: 3,
  spacing_m: [0.1, 0.1],
  origin_m: [0.6, 0.0, 0.1],
  yaw_rad: 0.0,
};

function simulationGridDraft(grid: any): SimulationGridDraft {
  const value = grid ?? fallbackSimulationGrid;
  const spacing =
    Array.isArray(value.spacing_m) && value.spacing_m.length === 2
      ? value.spacing_m
      : fallbackSimulationGrid.spacing_m;
  const origin =
    Array.isArray(value.origin_m) && value.origin_m.length === 3
      ? value.origin_m
      : fallbackSimulationGrid.origin_m;
  return {
    rows: String(Number.isInteger(value.rows) ? value.rows : fallbackSimulationGrid.rows),
    columns: String(
      Number.isInteger(value.columns) ? value.columns : fallbackSimulationGrid.columns,
    ),
    spacingMm: [mmText(spacing[0]), mmText(spacing[1])],
    originMm: [mmText(origin[0]), mmText(origin[1]), mmText(origin[2])],
    yawRad: String(
      typeof value.yaw_rad === "number" ? value.yaw_rad : fallbackSimulationGrid.yaw_rad,
    ),
  };
}

export function DestinationPointsCard({
  ctx,
  cellProfileId,
}: {
  ctx: Context;
  // The cell profile the physical run uses; the click is projected with its
  // inspect_b camera pose.
  cellProfileId: string;
}) {
  const { t } = useTranslation();
  const [draft, setDraft] = useState<DestinationDraft>(() =>
    destinationDraftFromSetting(ctx.state.destination_points, ctx.state.pallet),
  );
  const [points, setPoints] = useState<DestinationPoint[]>(() =>
    (ctx.state.destination_points?.points ?? []).map(normalizePoint),
  );
  const [simulationGrid, setSimulationGrid] = useState<SimulationGridDraft>(() =>
    simulationGridDraft(ctx.state.pallet),
  );
  const [asset, setAsset] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [message, setMessage] = useState<Message | null>(null);
  // The server's revision, kept here as well as in ctx.state, so a command
  // sent right after another one does not fail as STALE_STATE.
  const revisionRef = useRef(ctx.state.revision ?? 0);

  const settingKey = JSON.stringify(ctx.state.destination_points ?? null);
  useEffect(() => {
    const setting = ctx.state.destination_points;
    setDraft(destinationDraftFromSetting(setting, ctx.state.pallet));
    setPoints((setting?.points ?? []).map(normalizePoint));
    // Re-read the form only when the stored destination itself changed, so a
    // state push from an unrelated event cannot wipe an unsaved edit.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settingKey]);
  useEffect(() => {
    revisionRef.current = ctx.state.revision ?? 0;
  }, [ctx.state.revision]);

  // ctx.command reports a refusal only through the global message, which shows
  // the raw code for the destination codes. This card sends the command itself
  // and reads the translated code in its own area.
  const sendCommand = async (action: string, params: any) => {
    try {
      const response = await api("/commands", {
        request_id: uuid(),
        expected_revision: revisionRef.current,
        action,
        params,
      });
      const state = await api("/state");
      revisionRef.current = state?.revision ?? revisionRef.current;
      await ctx.reload();
      return response;
    } catch (error) {
      setMessage({
        text: t((error as Error).message, { defaultValue: (error as Error).message }),
        severity: "error",
      });
      try {
        const state = await api("/state");
        revisionRef.current = state?.revision ?? revisionRef.current;
      } catch {
        // Keep the last known revision; the next command reports STALE_STATE.
      }
      return null;
    }
  };

  const enabled = ctx.online && !!ctx.state.control?.owned;
  const canCommission = enabled && ctx.user.role === "technician" && !ctx.state.busy;
  const linkFeatures: string[] = ctx.state.link_features || [];
  const dropPointSupported = linkFeatures.includes("drop_point_v1");
  // The part's direction is applied only by a controller program that offers
  // drop_yaw_v1 (revision 16). Until then the setting is saved and ignored.
  const dropYawSupported = linkFeatures.includes("drop_yaw_v1");
  const commandConnected = !!ctx.state.controller?.channels?.command?.connected;
  const capacity = gridCapacity(draft);
  const imageWidth = asset?.capture?.color?.width;
  const imageHeight = asset?.capture?.color?.height;

  const updateGrid = (patch: Partial<DestinationDraft["grid"]>) =>
    setDraft((current) => ({ ...current, grid: { ...current.grid, ...patch } }));

  const capture = async () => {
    if (busy) return;
    setBusy(true);
    setCapturing(true);
    setMessage(null);
    try {
      setAsset(await api("/teaching/capture?source=camera", {}));
    } catch (error) {
      setMessage({
        text: t((error as Error).message, { defaultValue: (error as Error).message }),
        severity: "error",
      });
    } finally {
      setCapturing(false);
      setBusy(false);
    }
  };

  const moveThere = async () => {
    if (busy) return;
    if (!window.confirm(t("confirmSkillTest", { skill: "inspect_b" }))) return;
    setBusy(true);
    setMessage(null);
    try {
      if (
        await sendCommand("commissioning.skill.test", {
          skill: "inspect_b",
          params: {},
          confirmed: true,
          timeout_s: 120,
        })
      ) {
        setMessage({ text: t("destinationArrived"), severity: "success" });
      }
    } finally {
      setBusy(false);
    }
  };

  const addPoint = async (event: React.MouseEvent<HTMLImageElement>) => {
    if (!asset || busy) return;
    if (!cellProfileId) {
      setMessage({ text: t("destinationCellRequired"), severity: "error" });
      return;
    }
    const image = event.currentTarget;
    const width = imageWidth || image.naturalWidth;
    const height = imageHeight || image.naturalHeight;
    if (!width || !height) return;
    const rect = image.getBoundingClientRect();
    const pixel = [
      Math.min(
        width - 1,
        Math.max(0, Math.round(((event.clientX - rect.left) / rect.width) * width)),
      ),
      Math.min(
        height - 1,
        Math.max(0, Math.round(((event.clientY - rect.top) / rect.height) * height)),
      ),
    ];
    setBusy(true);
    setMessage(null);
    try {
      const answer = await sendCommand("destination.point_from_pixel", {
        asset_id: asset.asset_id,
        pixel,
        cell_profile_id: cellProfileId,
      });
      if (!answer) return;
      const point: DestinationPoint = {
        id: uuid(),
        label: String(points.length + 1),
        // Exactly as destination.point_from_pixel answered it.
        position_base_m: answer.position_base_m,
        enabled: true,
        pixel_px: answer.pixel_px,
        asset_id: asset.asset_id,
        yawDeg: "",
      };
      setPoints((current) => [...current, point]);
      const spreadMm = Number(answer.depth_spread_m ?? 0) * 1000;
      setMessage(
        spreadMm > 5
          ? {
              text: t("destinationDepthEdge", { spread: spreadMm.toFixed(1) }),
              severity: "warning",
            }
          : { text: t("destinationPointAdded"), severity: "success" },
      );
    } finally {
      setBusy(false);
    }
  };

  const updatePoint = (index: number, patch: Partial<DestinationPoint>) =>
    setPoints((current) =>
      current.map((point, i) => (i === index ? { ...point, ...patch } : point)),
    );

  const movePoint = (index: number, offset: number) =>
    setPoints((current) => {
      const target = index + offset;
      if (target < 0 || target >= current.length) return current;
      const next = [...current];
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });

  const removePoint = (index: number) =>
    setPoints((current) => current.filter((_point, i) => i !== index));

  const save = async () => {
    const built = buildDestinationSave(
      ctx.state.destination_points,
      ctx.state.pallet,
      draft,
      points,
    );
    if (!built.ok) {
      setMessage({ text: t(built.error), severity: "error" });
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const saved = await sendCommand("destination.save", built.params);
      if (!saved) return;
      setDraft(destinationDraftFromSetting(saved, ctx.state.pallet));
      setPoints((saved.points ?? []).map(normalizePoint));
      setMessage({ text: t("destinationSaved"), severity: "success" });
    } finally {
      setBusy(false);
    }
  };

  const saveSimulationGrid = async () => {
    // The form holds millimetres; `pallet.save` takes the metres and radians
    // of PalletGrid (estun_platform/task_models.py).
    const grid = {
      rows: Number(simulationGrid.rows),
      columns: Number(simulationGrid.columns),
      spacing_m: simulationGrid.spacingMm.map((value) => metresFromMm(Number(value))),
      origin_m: simulationGrid.originMm.map((value) => metresFromMm(Number(value))),
      yaw_rad: Number(simulationGrid.yawRad),
    };
    // pallet.save answers an empty object, so the saved grid is read back from
    // the state rather than from the answer.
    if (!(await ctx.command("pallet.save", grid))) return;
    const state = await api("/state");
    if (state?.pallet) setSimulationGrid(simulationGridDraft(state.pallet));
  };

  const saveButton = (
    <Button variant="contained" disabled={!canCommission || busy} onClick={() => void save()}>
      {t("destinationSave")}
    </Button>
  );

  return (
    <Card
      title={t("destinationPoints")}
      action={
        draft.mode !== "fixed" && !dropPointSupported ? (
          <Chip
            size="small"
            color="warning"
            label={t("destinationDropUnsupportedChip")}
          />
        ) : undefined
      }
    >
      <Stack gap={2}>
        {message && (
          <Alert severity={message.severity} onClose={() => setMessage(null)}>
            {message.text}
          </Alert>
        )}
        <Typography variant="caption" color="text.secondary">
          {t("destinationPointsHint")}
        </Typography>
        <TextField
          select
          label={t("destinationMode")}
          value={draft.mode}
          onChange={(event) =>
            setDraft({ ...draft, mode: event.target.value as DestinationDraft["mode"] })
          }
        >
          <MenuItem value="fixed">{t("destinationModeFixed")}</MenuItem>
          <MenuItem value="grid">{t("destinationModeGrid")}</MenuItem>
          <MenuItem value="taught">{t("destinationModeTaught")}</MenuItem>
        </TextField>
        <div className="two-fields">
          <TextField
            type="number"
            label={t("destinationReleaseHeightMm")}
            value={draft.releaseHeightMm}
            onChange={(event) =>
              setDraft({ ...draft, releaseHeightMm: event.target.value })
            }
            slotProps={{ htmlInput: { min: 0, max: 300, step: "any" } }}
          />
          <TextField
            type="number"
            label={t("destinationApproachMm")}
            value={draft.approachMm}
            onChange={(event) =>
              setDraft({ ...draft, approachMm: event.target.value })
            }
            slotProps={{ htmlInput: { min: 20, max: 300, step: "any" } }}
          />
        </div>
        {draft.mode !== "fixed" && !dropPointSupported && (
          <Alert severity="warning">
            {t(
              commandConnected
                ? "destinationDropUnsupported"
                : "destinationDropNotConnected",
            )}
          </Alert>
        )}
        {draft.mode !== "fixed" && !dropYawSupported && (
          <Alert severity="info">{t("destinationPartYawUnsupported")}</Alert>
        )}

        {draft.mode === "grid" && (
          <Stack gap={2}>
            <div className="two-fields">
              {(["rows", "columns"] as const).map((key) => (
                <TextField
                  key={key}
                  type="number"
                  label={t(key)}
                  value={draft.grid[key]}
                  onChange={(event) => updateGrid({ [key]: event.target.value })}
                  slotProps={{ htmlInput: { min: 1, step: 1 } }}
                />
              ))}
            </div>
            {textVector(
              t("destinationSpacingMm"),
              draft.grid.spacingMm,
              (spacingMm) =>
                updateGrid({ spacingMm: spacingMm as [string, string] }),
            )}
            {textVector(
              t("destinationOriginMm"),
              draft.grid.originMm,
              (originMm) =>
                updateGrid({ originMm: originMm as [string, string, string] }),
            )}
            <TextField
              type="number"
              label={t("destinationYawDeg")}
              value={draft.grid.yawDeg}
              onChange={(event) => updateGrid({ yawDeg: event.target.value })}
              slotProps={{ htmlInput: { step: "any" } }}
            />
            <TextField
              type="number"
              label={t("destinationPartYawDeg")}
              value={draft.grid.partYawDeg}
              placeholder="—"
              helperText={t("destinationPartYawHint")}
              onChange={(event) =>
                updateGrid({ partYawDeg: event.target.value })
              }
              slotProps={{ htmlInput: { min: -180, max: 180, step: "any" } }}
            />
            <Typography
              variant="caption"
              color={
                capacity === null || capacity > 100 ? "error" : "text.secondary"
              }
            >
              {capacity === null
                ? t("destinationGridInvalid")
                : capacity > 100
                  ? t("destinationGridTooLarge")
                  : t("destinationGridPlaces", { count: capacity })}
            </Typography>
          </Stack>
        )}

        {draft.mode === "taught" && (
          <Stack gap={2}>
            <Alert severity="info">{t("destinationInspectPoseNote")}</Alert>
            <Stack direction="row" gap={1} flexWrap="wrap">
              <Button
                variant="outlined"
                startIcon={<PhotoCamera />}
                disabled={!canCommission || busy}
                onClick={() => void capture()}
              >
                {t(capturing ? "destinationCapturing" : "destinationCapture")}
              </Button>
              <Button
                variant="outlined"
                startIcon={<PlayArrow />}
                disabled={!canCommission || busy || !commandConnected}
                onClick={() => void moveThere()}
              >
                {t("destinationMoveThere")}
              </Button>
            </Stack>
            {cellProfileId ? (
              <Typography variant="caption" color="text.secondary">
                {t("destinationCellUsed", { cell: cellProfileId })}
              </Typography>
            ) : (
              <Alert severity="warning">{t("destinationCellRequired")}</Alert>
            )}
            {asset && (
              <>
                <Typography variant="caption" color="text.secondary">
                  {asset.asset_id} · {t("destinationClickHint")}
                </Typography>
                <div className="point-image">
                  <img
                    src={asset.url}
                    alt={t("destinationCapture")}
                    draggable={false}
                    onClick={(event) => void addPoint(event)}
                  />
                  {imageWidth && imageHeight
                    ? points.map((point, index) => {
                        if (
                          point.asset_id !== asset.asset_id ||
                          !Array.isArray(point.pixel_px)
                        ) {
                          return null;
                        }
                        return (
                          <span
                            key={point.id}
                            className="point-marker"
                            style={{
                              left: `${(point.pixel_px[0] / imageWidth) * 100}%`,
                              top: `${(point.pixel_px[1] / imageHeight) * 100}%`,
                            }}
                          >
                            {index + 1}
                          </span>
                        );
                      })
                    : null}
                </div>
              </>
            )}
            {points.length === 0 ? (
              <Typography variant="caption" color="text.secondary">
                {t("destinationNoPoints")}
              </Typography>
            ) : (
              // The list folds away under a small arrow (user, 2026-11-26),
              // like the simulation grid below; the image markers stay.
              <details className="destination-simulation destination-points">
                <summary>
                  {t("destinationPointsList", { count: points.length })}
                </summary>
                <Stack gap={1} sx={{ mt: 1 }}>
                  {points.map((point, index) => (
                    <Stack
                      key={point.id}
                      className="point-row"
                      direction="row"
                      gap={1}
                      alignItems="center"
                      flexWrap="wrap"
                    >
                      <strong className="point-index">{index + 1}</strong>
                      <TextField
                        size="small"
                        label={t("destinationPointLabel")}
                        value={point.label}
                        onChange={(event) =>
                          updatePoint(index, { label: event.target.value })
                        }
                        sx={{ width: 150 }}
                      />
                      {["X", "Y", "Z"].map((axis, i) => (
                        <TextField
                          key={axis}
                          size="small"
                          label={`${axis} (mm)`}
                          value={(Number(point.position_base_m[i] ?? 0) * 1000).toFixed(2)}
                          slotProps={{ input: { readOnly: true } }}
                          sx={{ width: 110 }}
                        />
                      ))}
                      <TextField
                        size="small"
                        type="number"
                        label={t("destinationPartYawDeg")}
                        value={point.yawDeg}
                        placeholder="—"
                        onChange={(event) =>
                          updatePoint(index, { yawDeg: event.target.value })
                        }
                        slotProps={{ htmlInput: { min: -180, max: 180, step: "any" } }}
                        sx={{ width: 140 }}
                      />
                      <FormControlLabel
                        control={
                          <Checkbox
                            size="small"
                            checked={point.enabled}
                            onChange={(event) =>
                              updatePoint(index, { enabled: event.target.checked })
                            }
                          />
                        }
                        label={t("destinationPointUse")}
                      />
                      <IconButton
                        size="small"
                        title={t("destinationPointUp")}
                        disabled={index === 0}
                        onClick={() => movePoint(index, -1)}
                      >
                        <ArrowUpward fontSize="small" />
                      </IconButton>
                      <IconButton
                        size="small"
                        title={t("destinationPointDown")}
                        disabled={index === points.length - 1}
                        onClick={() => movePoint(index, 1)}
                      >
                        <ArrowDownward fontSize="small" />
                      </IconButton>
                      <IconButton
                        size="small"
                        title={t("delete")}
                        onClick={() => removePoint(index)}
                      >
                        <Delete fontSize="small" />
                      </IconButton>
                    </Stack>
                  ))}
                  <Typography variant="caption" color="text.secondary">
                    {t("destinationPartYawHint")}
                  </Typography>
                  {/* Inside the list with its points (user, 2026-11-26). */}
                  {saveButton}
                </Stack>
              </details>
            )}
          </Stack>
        )}

        {/* Shown here only when there is no point list to hold it: the grid
            mode, or taught points not yet clicked. */}
        {!(draft.mode === "taught" && points.length > 0) && saveButton}

        <details className="destination-simulation">
          <summary>{t("destinationGridSimulation")}</summary>
          <Stack gap={2} sx={{ mt: 2 }}>
            <Typography variant="caption" color="text.secondary">
              {t("destinationGridSimulationNote")}
            </Typography>
            <div className="two-fields">
              {(["rows", "columns"] as const).map((key) => (
                <TextField
                  key={key}
                  type="number"
                  label={t(key)}
                  value={simulationGrid[key]}
                  onChange={(event) =>
                    setSimulationGrid({
                      ...simulationGrid,
                      [key]: event.target.value,
                    })
                  }
                />
              ))}
            </div>
            {textVector(
              t("spacing"),
              simulationGrid.spacingMm,
              (spacingMm) =>
                setSimulationGrid({
                  ...simulationGrid,
                  spacingMm: spacingMm as [string, string],
                }),
            )}
            {textVector(
              t("origin"),
              simulationGrid.originMm,
              (originMm) =>
                setSimulationGrid({
                  ...simulationGrid,
                  originMm: originMm as [string, string, string],
                }),
            )}
            <TextField
              type="number"
              label={t("yaw")}
              value={simulationGrid.yawRad}
              onChange={(event) =>
                setSimulationGrid({
                  ...simulationGrid,
                  yawRad: event.target.value,
                })
              }
            />
            <Button
              variant="outlined"
              disabled={!canCommission}
              onClick={() => void saveSimulationGrid()}
            >
              {t("savePallet")}
            </Button>
          </Stack>
        </details>
      </Stack>
    </Card>
  );
}
