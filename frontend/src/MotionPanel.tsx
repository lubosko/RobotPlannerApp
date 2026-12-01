// The motion panel (T-053): manual jogging of the real robot and the four
// taught poses, reachable from the top bar on every page. The jog section is
// the existing PhysicalJog component, unchanged; the pose buttons send the same
// controller skill and ask for the same confirmation as Settings -> Cell poses.
//
// The panel sends its command itself instead of calling ctx.command, so that a
// refused command is shown with its translated code here rather than only in
// the global message. The websocket feeds ctx.state back into this component,
// so the arrival check (pose_check) appears as soon as the server has it.

import { useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Chip,
  CircularProgress,
  Drawer,
  IconButton,
  Stack,
  Typography,
  useMediaQuery,
} from "@mui/material";
import { Close } from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "./api";
import { CaptureIcon, HomeIcon, TransferIcon } from "./icons";
import { InfographicHelp } from "./infographics/Infographic";
import { PhysicalJog } from "./PhysicalJog";
import { MotionSpeeds } from "./MotionSpeeds";
import { SimulationJog } from "./SimulationJog";
import type { Context } from "./App";
import {
  cellPoseLabels,
  cellPoseSkills,
  type CellPoseKey,
} from "./settings/SettingsProvider";

const POSES: CellPoseKey[] = ["inspect_a", "inspect_b", "safe_home", "above_b"];
const JOINTS = [1, 2, 3, 4, 5, 6];

// The user's icon set on the taught-pose buttons (T-068). `above_b` is the
// profile's name for the controller's `move_above_b`.
function poseIcon(key: CellPoseKey) {
  switch (key) {
    case "inspect_a":
    case "inspect_b":
      return <CaptureIcon size={18} />;
    case "safe_home":
      return <HomeIcon size={18} />;
    case "above_b":
      return <TransferIcon size={18} />;
  }
}

// One axis angle for the compact overview; a missing value is an honest dash.
function formatAngle(value: number | null | undefined) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${value.toFixed(2)}°`
    : "—";
}

export function MotionPanel({
  ctx,
  open,
  onClose,
}: {
  ctx: Context;
  open: boolean;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  // Below the drawer breakpoint the panel is a modal overlay that covers the
  // page; above it, it is persistent and App reserves its width.
  const wide = useMediaQuery("(min-width:900px)");
  const [pending, setPending] = useState<CellPoseKey | null>(null);
  const [error, setError] = useState("");
  // Commands carry the revision they were prepared against. It is read back
  // after every request, so a second pose does not fail as STALE_STATE while
  // the websocket refreshes ctx.state.
  const revisionRef = useRef(ctx.state.revision ?? 0);
  useEffect(() => {
    revisionRef.current = ctx.state.revision ?? 0;
  }, [ctx.state.revision]);
  const refreshRevision = async () => {
    try {
      const state = await api("/state");
      revisionRef.current = state?.revision ?? revisionRef.current;
    } catch {
      // Keep the last known revision; the next command reports STALE_STATE.
    }
  };

  // A pose may move the real robot only for a technician who holds control,
  // over a connected command channel, while no task is running and no other
  // pose request from this panel is in flight.
  const enabled =
    ctx.online &&
    !!ctx.state.control?.owned &&
    ctx.user.role === "technician" &&
    !!ctx.state.controller?.channels?.command?.connected &&
    !ctx.state.busy &&
    !ctx.state.active &&
    pending === null;

  const move = async (key: CellPoseKey) => {
    if (!enabled) return;
    const skill = cellPoseSkills[key];
    if (!window.confirm(t("confirmSkillTest", { skill: t(cellPoseLabels[key]) }))) {
      return;
    }
    setPending(key);
    setError("");
    try {
      await api("/commands", {
        request_id: uuid(),
        expected_revision: revisionRef.current,
        action: "commissioning.skill.test",
        params: { skill, params: {}, confirmed: true, timeout_s: 120 },
      });
    } catch (e) {
      // The server refuses an unknown outcome itself; the panel only shows it
      // and never retries a motion.
      const code = (e as Error).message;
      setError(t(code, { defaultValue: code }));
    } finally {
      await refreshRevision();
      setPending(null);
    }
  };

  const check = ctx.state.pose_check;
  const arrivalKey = check
    ? POSES.find((key) => cellPoseSkills[key] === check.skill)
    : undefined;
  const arrivalPose = check
    ? arrivalKey
      ? t(cellPoseLabels[arrivalKey])
      : String(check.skill)
    : "";
  const deviation = Number(check?.max_deviation_deg);

  // The compact overview of all six axes. The controller reports the axis
  // angles in degrees (`controller_positions_deg`); while no controller does,
  // the simulation joints, kept in radians, are shown instead and the caption
  // says so.
  const controllerAngles: number[] | undefined =
    ctx.state.controller_joint_state?.controller_positions_deg;
  const fromController =
    Array.isArray(controllerAngles) && controllerAngles.length > 0;
  const angles: number[] = fromController
    ? (controllerAngles as number[])
    : (ctx.state.joints || []).map((value: number) => (value * 180) / Math.PI);

  return (
    <Drawer
      anchor="right"
      open={open}
      onClose={onClose}
      variant={wide ? "persistent" : "temporary"}
      className="motion-panel"
      slotProps={{
        paper: {
          className: "motion-panel-paper",
          "aria-labelledby": "motion-panel-title",
        },
      }}
    >
      <div className="motion-panel-body">
        <div className="motion-panel-head">
          <Typography variant="h6" id="motion-panel-title">
            {t("motionPanelTitle")}
          </Typography>
          <Stack direction="row" alignItems="center" gap={0.5}>
            <InfographicHelp names={["panel-motions"]} />
            <IconButton onClick={onClose} aria-label={t("close")} title={t("close")}>
              <Close />
            </IconButton>
          </Stack>
        </div>

        <section>
          <Typography variant="subtitle1" fontWeight={700} sx={{ mb: 1 }}>
            {t("motionPanelAngles")}
          </Typography>
          <div className="jog-display">
            {JOINTS.map((axis, index) => (
              <div className="joint-value" key={axis}>
                <small>J{axis}</small>
                <strong>{formatAngle(angles[index])}</strong>
              </div>
            ))}
          </div>
          <Typography variant="caption" color="text.secondary">
            {t(
              fromController
                ? "motionPanelAnglesController"
                : "motionPanelAnglesSimulation",
            )}
          </Typography>
        </section>

        <section>
          <Typography variant="subtitle1" fontWeight={700} sx={{ mb: 1 }}>
            {t("motionPanelManual")}
          </Typography>
          <div className="motion-panel-jog">
            <PhysicalJog ctx={ctx} />
          </div>
        </section>

        <section>
          <Typography variant="subtitle1" fontWeight={700} sx={{ mb: 1 }}>
            {t("motionPanelPoses")}
          </Typography>
          <Stack className="motion-panel-poses" gap={1}>
            {POSES.map((key) => (
              <Button
                key={key}
                variant="outlined"
                disabled={!enabled}
                startIcon={
                  pending === key ? (
                    <CircularProgress size={16} />
                  ) : (
                    poseIcon(key)
                  )
                }
                onClick={() => void move(key)}
              >
                {t(cellPoseLabels[key])}
              </Button>
            ))}
          </Stack>
          {!enabled && pending === null && (
            <Typography variant="caption" color="text.secondary">
              {t("motionPanelPosesBlocked")}
            </Typography>
          )}
          {error && (
            <Alert severity="error" sx={{ mt: 1 }}>
              {error}
            </Alert>
          )}
          <Typography
            variant="caption"
            color="text.secondary"
            sx={{ display: "block", mt: 2 }}
          >
            {t("motionPanelArrival")}
          </Typography>
          {check ? (
            <Stack gap={1} sx={{ mt: 0.5 }}>
              <Typography variant="body2">
                {t("motionPanelArrivalPose", {
                  pose: arrivalPose,
                  deviation: Number.isFinite(deviation)
                    ? deviation.toFixed(3)
                    : "—",
                })}
              </Typography>
              <Chip
                size="small"
                label={t(
                  check.within_tolerance
                    ? "motionPanelWithin"
                    : "motionPanelOutside",
                )}
                color={check.within_tolerance ? "success" : "warning"}
                variant="outlined"
              />
            </Stack>
          ) : (
            <Typography variant="caption" color="text.secondary">
              {t("motionPanelArrivalNone")}
            </Typography>
          )}
        </section>

        {/* The simulation jog and the speeds card close the panel. The jog is
            shown only when the active workstation moves the model. */}
        {ctx.state.workstation_adapter === "simulation" && (
          <section>
            <div className="motion-panel-card">
              <SimulationJog ctx={ctx} />
            </div>
          </section>
        )}

        <section>
          <div className="motion-panel-card">
            <MotionSpeeds ctx={ctx} />
          </div>
        </section>
      </div>
    </Drawer>
  );
}
