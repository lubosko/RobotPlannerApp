// Stepping the real robot from the interface (T-036).
//
// One click sends one bounded `jog.physical` step to the controller program
// (`robot_planner/core.py`, `_physical_jog_step`). The program keeps running
// and reports the axes, so the pose stays known between steps; jogging from
// the pendant stops it. The operator uses this to reach the poses for
// hand-eye calibration without stopping the program.
//
// Nothing is sent before the operator arms the component and confirms the
// safety statements: the command carries `confirmed: true` only while armed.
// There is no continuous motion over this link and none is imitated here: one
// click, one step. A second click while a step runs is dropped, keyboard
// auto-repeat is suppressed, and no timer or pointer hold repeats a step.

import { useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControlLabel,
  LinearProgress,
  Stack,
  Switch,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "./api";
import { Card, type Context } from "./App";

type Mode = "joint" | "world";
type Message = { text: string; severity: "success" | "error" };

const JOINTS = [1, 2, 3, 4, 5, 6];
const WORLD_AXES = ["X", "Y", "Z"];
// The controller program accepts at most 20 degrees on an axis and 50 mm in
// the world frame; the server rounds the step to hundredths and refuses zero.
const PRESETS: Record<Mode, number[]> = {
  joint: [1, 5, 10, 20],
  world: [1, 5, 10, 50],
};
const MAX_STEP: Record<Mode, number> = { joint: 20, world: 50 };

function formatAngle(value: number | null | undefined) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${value.toFixed(2)}°`
    : "—";
}

export function PhysicalJog({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const available = ((ctx.state.link_features as string[]) || []).includes(
    "jog_step_v1",
  );
  const telemetryAvailable = !!ctx.state.controller?.telemetry_available;
  const enabled =
    ctx.online && !!ctx.state.control?.owned && ctx.user.role === "technician";
  const [armed, setArmed] = useState(false);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [mode, setMode] = useState<Mode>("joint");
  const [step, setStep] = useState("5");
  const [busy, setBusy] = useState(false);
  const [running, setRunning] = useState("");
  const [message, setMessage] = useState<Message | null>(null);
  // The revision the command carries, kept here as well as in ctx.state, so a
  // step sent right after the previous one does not fail as STALE_STATE.
  const revisionRef = useRef(ctx.state.revision ?? 0);
  const busyRef = useRef(false);
  useEffect(() => {
    revisionRef.current = ctx.state.revision ?? 0;
  }, [ctx.state.revision]);

  const angles: (number | null)[] =
    ctx.state.controller_joint_state?.controller_positions_deg || [];
  const max = MAX_STEP[mode];
  const unit = mode === "joint" ? "°" : " mm";
  const axisLabel = (axis: number) =>
    mode === "joint" ? `J${axis}` : WORLD_AXES[axis - 1];
  const preset = PRESETS[mode].includes(Number(step))
    ? String(Number(step))
    : null;

  const chooseMode = (next: Mode | null) => {
    if (!next || next === mode || busy) return;
    setMode(next);
    setMessage(null);
    // A world step of 50 mm is too large for an axis; fall back to the default.
    if (Number(step) > MAX_STEP[next]) setStep("5");
  };

  // One click, one step. The guard drops a second click while the first step
  // runs; the step buttons suppress keyboard auto-repeat themselves.
  const sendStep = async (axis: number, direction: number) => {
    if (busyRef.current || !armed || !enabled) return;
    const value = Number(step);
    if (
      !Number.isFinite(value) ||
      value <= 0 ||
      Math.round(value * 100) === 0 ||
      value > max
    ) {
      setMessage({
        text: t("physicalJogInvalidStep", { max }),
        severity: "error",
      });
      return;
    }
    const signed = direction * value;
    const label = `${axisLabel(axis)} ${direction > 0 ? "+" : "−"}${value}${unit}`;
    busyRef.current = true;
    setBusy(true);
    setRunning(label);
    setMessage(null);
    try {
      const response = await api("/commands", {
        request_id: uuid(),
        expected_revision: revisionRef.current,
        action: "jog.physical",
        params: { mode, axis, step: signed, confirmed: true },
      });
      setMessage({
        text: t("physicalJogDone", {
          step: label,
          state: response?.state ?? "—",
        }),
        severity: "success",
      });
    } catch (error) {
      // The server's code is shown translated here; ctx.command would report
      // it only through the global message, with the raw code.
      setMessage({
        text: t((error as Error).message, {
          defaultValue: (error as Error).message,
        }),
        severity: "error",
      });
    } finally {
      try {
        const state = await api("/state");
        revisionRef.current = state?.revision ?? revisionRef.current;
      } catch {
        // Keep the last known revision; the next step reports STALE_STATE.
      }
      busyRef.current = false;
      setBusy(false);
      setRunning("");
    }
  };

  const stepButton = (axis: number, direction: number) => (
    <Button
      key={direction}
      variant="contained"
      disabled={!armed || !enabled || busy}
      aria-label={`${axisLabel(axis)} ${direction < 0 ? "minus" : "plus"}`}
      sx={{ minHeight: 64, minWidth: 82, fontSize: 22 }}
      // Holding a key must not repeat the step: the browser fires a click on
      // every repeat of Enter on a focused button.
      onKeyDown={(event) => {
        if (event.repeat) event.preventDefault();
      }}
      onClick={() => void sendStep(axis, direction)}
    >
      {direction < 0 ? "−" : "+"}
    </Button>
  );

  // One axis with its two step buttons. The cell is the same for both modes;
  // only the joint cells also carry the current angle.
  const axisRow = (axis: number) => (
    <Stack
      key={axis}
      direction="row"
      gap={2}
      alignItems="center"
      sx={{ p: 1.5, border: "1px solid #d9e2e4", borderRadius: 2 }}
    >
      <Stack sx={{ flex: 1, minWidth: 110 }}>
        <Typography fontWeight={700}>{axisLabel(axis)}</Typography>
        {mode === "joint" && (
          <Typography variant="caption">
            {t("physicalJogAxisAngle")}: {formatAngle(angles[axis - 1])}
          </Typography>
        )}
      </Stack>
      <Stack direction="row" gap={1}>
        {[-1, 1].map((direction) => stepButton(axis, direction))}
      </Stack>
    </Stack>
  );

  if (!available) {
    return (
      <Card title={t("physicalJogTitle")}>
        <Alert severity="warning">{t("physicalJogUnavailable")}</Alert>
      </Card>
    );
  }

  return (
    <Card title={t("physicalJogTitle")}>
      <Stack gap={2.5}>
        <Alert severity="warning">{t("physicalJogWarning")}</Alert>
        <Stack>
          <FormControlLabel
            control={
              <Switch
                checked={armed}
                disabled={!enabled || busy}
                onChange={(event) => {
                  if (event.target.checked) {
                    setConfirmOpen(true);
                  } else {
                    setArmed(false);
                    setMessage(null);
                  }
                }}
              />
            }
            label={t("physicalJogArm")}
          />
          <Typography variant="caption" color="text.secondary">
            {t("physicalJogArmHint")}
          </Typography>
        </Stack>
        {!enabled && (
          <Typography variant="caption" color="text.secondary">
            {t("physicalJogNotReady")}
          </Typography>
        )}
        {!telemetryAvailable && (
          <Alert severity="info">{t("physicalJogNoTelemetry")}</Alert>
        )}
        <Typography variant="h6">{t("physicalJogCurrentAngles")}</Typography>
        <div className="jog-display">
          {JOINTS.map((axis, index) => (
            <div className="joint-value" key={axis}>
              <small>J{axis}</small>
              <strong>{formatAngle(angles[index])}</strong>
            </div>
          ))}
        </div>
        <Stack
          direction={{ xs: "column", md: "row" }}
          gap={2}
          alignItems={{ md: "center" }}
        >
          <ToggleButtonGroup
            exclusive
            value={mode}
            onChange={(_, value) => chooseMode(value)}
          >
            <ToggleButton value="joint" disabled={busy}>
              {t("physicalJogModeJoint")}
            </ToggleButton>
            <ToggleButton value="world" disabled={busy}>
              {t("physicalJogModeWorld")}
            </ToggleButton>
          </ToggleButtonGroup>
          <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
            <Typography variant="caption">{t("physicalJogStepSize")}</Typography>
            <ToggleButtonGroup
              exclusive
              value={preset}
              onChange={(_, value) => {
                if (!value || busy) return;
                setStep(value);
                setMessage(null);
              }}
            >
              {PRESETS[mode].map((value) => (
                <ToggleButton key={value} value={String(value)} disabled={busy}>
                  {value}
                  {unit}
                </ToggleButton>
              ))}
            </ToggleButtonGroup>
            <TextField
              size="small"
              type="number"
              label={t("physicalJogFreeStep")}
              value={step}
              disabled={busy}
              onChange={(event) => {
                setStep(event.target.value);
                setMessage(null);
              }}
              slotProps={{ htmlInput: { min: 0.01, max, step: 0.01 } }}
              sx={{ width: 170 }}
            />
          </Stack>
        </Stack>
        <Stack gap={1}>
          {mode === "joint" ? (
            // Two columns: J1, J2 and J3 on the left, J4, J5 and J6 on the
            // right. The order fills the grid row by row.
            <div className="jog-axis-grid">
              {[1, 4, 2, 5, 3, 6].map(axisRow)}
            </div>
          ) : (
            <Stack gap={1}>{[1, 2, 3].map(axisRow)}</Stack>
          )}
        </Stack>
        {busy && (
          <Stack gap={1}>
            <LinearProgress />
            <Typography variant="caption">
              {t("physicalJogRunning", { step: running })}
            </Typography>
          </Stack>
        )}
        {message && <Alert severity={message.severity}>{message.text}</Alert>}
        <Typography variant="caption" color="text.secondary">
          {t("physicalJogSpeedNote")}
        </Typography>
        <Typography variant="caption" color="text.secondary">
          {t("physicalJogSkillsNote")}
        </Typography>
      </Stack>
      <Dialog
        open={confirmOpen}
        onClose={() => setConfirmOpen(false)}
        fullWidth
        maxWidth="sm"
      >
        <DialogTitle>{t("physicalJogConfirmTitle")}</DialogTitle>
        <DialogContent>
          <Stack gap={1.5} sx={{ pt: 1 }}>
            <Typography variant="body2">
              {t("physicalJogConfirmMoves")}
            </Typography>
            <Typography variant="body2">
              {t("physicalJogConfirmOperator")}
            </Typography>
            <Typography variant="body2">
              {t("physicalJogConfirmPath")}
            </Typography>
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirmOpen(false)}>{t("cancel")}</Button>
          <Button
            variant="contained"
            color="error"
            onClick={() => {
              setArmed(true);
              setMessage(null);
              setConfirmOpen(false);
            }}
          >
            {t("physicalJogConfirmArm")}
          </Button>
        </DialogActions>
      </Dialog>
    </Card>
  );
}
