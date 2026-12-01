// The simulation jog of the whole robot (T-064). It moved here from the
// removed Manual control page, so the motion panel holds every manual control
// in one place. The panel shows it only when the active workstation is the
// simulation one. The commands, the units and the enabling rule are unchanged:
// `jog.step` or `jog.start` with the joint value in radians and the TCP value
// in metres, a heartbeat while a continuous jog is held, and `jog.stop` (or the
// release endpoint) as soon as the pointer, the key, the window or the page
// lets go.

import { useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Chip,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api, releaseJog } from "./api";
import { Card, type Context } from "./App";
import { metresFromMm, mmText } from "./units";

export function SimulationJog({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const [mode, setMode] = useState("step"),
    // The simulation jog keeps the units of each group: radians for the rotary
    // joints and millimetres for the TCP axes. The server takes metres, so the
    // linear value is converted when it is sent.
    [jointAmount, setJointAmount] = useState(0.01),
    [linearMm, setLinearMm] = useState(10);
  const held = useRef(false),
    pending = useRef(false),
    jog = useRef<string | null>(null);
  const enabled =
    ctx.online &&
    ctx.state.control?.owned &&
    ctx.user.role === "technician" &&
    !ctx.state.busy;
  const stop = () => {
    held.current = false;
    jog.current = null;
    void releaseJog();
  };
  useEffect(() => {
    const hide = () => {
      if (document.hidden) stop();
    };
    window.addEventListener("blur", stop);
    window.addEventListener("pagehide", stop);
    document.addEventListener("visibilitychange", hide);
    const timer = setInterval(() => {
      if (held.current && jog.current)
        api("/control/heartbeat", { jog_id: jog.current }).catch(stop);
    }, 150);
    return () => {
      clearInterval(timer);
      window.removeEventListener("blur", stop);
      window.removeEventListener("pagehide", stop);
      document.removeEventListener("visibilitychange", hide);
      stop();
    };
  }, []);
  useEffect(() => {
    if (!enabled) stop();
  }, [enabled]);
  const start = async (axis: string, direction: number, amount: number) => {
    if (!enabled || pending.current || held.current) return;
    held.current = true;
    pending.current = true;
    try {
      // A joint step or speed is already in radians; a TCP one is typed in
      // millimetres and the server reads metres.
      const value = axis.startsWith("J") ? amount : metresFromMm(amount);
      const result = await ctx.command(
        mode === "step" ? "jog.step" : "jog.start",
        { axis, direction, amount: value, speed: value },
      );
      if (mode === "continuous" && result?.jog_id) {
        if (held.current && !document.hidden) jog.current = result.jog_id;
        else await releaseJog();
      } else held.current = false;
    } finally {
      pending.current = false;
    }
  };
  const jointNames: string[] =
    ctx.state.joint_state?.names ||
    ctx.state.joints.map((_: number, index: number) => `joint_${index + 1}`);
  const actualPositions: number[] =
    ctx.state.joint_state?.positions || ctx.state.joints;
  const jointDefinitions: any[] = ctx.state.robot_model?.manifest?.joints || [];
  const formatJointPosition = (value: number, index: number) => {
    if (jointDefinitions[index]?.type === "prismatic")
      return `${mmText(value)} mm`;
    return `${((value * 180) / Math.PI).toFixed(2)}°`;
  };
  const jogButtons = (axis: string, amount: number) => (
    <Stack direction="row" gap={1}>
      {[-1, 1].map((direction) => (
        <Button
          key={direction}
          variant="contained"
          disabled={!enabled}
          sx={{ minHeight: 52, minWidth: 76, touchAction: "none", userSelect: "none", fontSize: 22 }}
          aria-label={`${axis} ${direction}`}
          onContextMenu={(event) => event.preventDefault()}
          onPointerDown={(event) => {
            event.preventDefault();
            event.currentTarget.setPointerCapture(event.pointerId);
            void start(axis, direction, amount);
          }}
          onPointerUp={stop}
          onPointerCancel={stop}
          onLostPointerCapture={stop}
          onKeyDown={(event) => {
            if (!event.repeat && (event.key === " " || event.key === "Enter")) {
              event.preventDefault();
              void start(axis, direction, amount);
            }
          }}
          onKeyUp={stop}
        >
          {direction < 0 ? "−" : "+"}
        </Button>
      ))}
    </Stack>
  );
  return (
    <Card title={t("simulationJog")}>
      <Stack gap={2}>
        <Alert severity="info">{t("simulationJogOnly")}</Alert>
        <ToggleButtonGroup
          exclusive
          size="small"
          value={mode}
          onChange={(_, value) => {
            if (value) {
              stop();
              setMode(value);
            }
          }}
        >
          <ToggleButton value="step">{t("step")}</ToggleButton>
          <ToggleButton value="continuous">{t("continuous")}</ToggleButton>
        </ToggleButtonGroup>
        <TextField
          size="small"
          type="number"
          label={t(mode === "step" ? "amount" : "speed")}
          value={jointAmount}
          onChange={(event) => {
            stop();
            setJointAmount(Number(event.target.value));
          }}
          slotProps={{ htmlInput: { min: 0.001, max: 0.1, step: 0.001 } }}
          sx={{ maxWidth: 260 }}
        />
        <Typography variant="caption">{t("jointInputUnits")}</Typography>
        <Stack gap={1}>
          {jointNames.map((name, index) => (
            <Stack
              key={name}
              gap={0.5}
              sx={{ p: 1, border: "1px solid #d9e2e4", borderRadius: 2 }}
            >
              <Typography fontWeight={700}>
                J{index + 1} · {name}
              </Typography>
              <Typography variant="caption">
                {t("actualPosition")}:{" "}
                {formatJointPosition(actualPositions[index] ?? 0, index)} ·{" "}
                {t("simulationPosition")}:{" "}
                {formatJointPosition(ctx.state.joints[index] ?? 0, index)}
              </Typography>
              <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
                <Chip
                  label={ctx.state.joint_state?.source || "simulation"}
                  size="small"
                />
                {jogButtons(`J${index + 1}`, jointAmount)}
              </Stack>
            </Stack>
          ))}
        </Stack>
        <Typography variant="subtitle2">{t("simulationTcp")}</Typography>
        <TextField
          size="small"
          type="number"
          label={t(mode === "step" ? "linearAmount" : "linearSpeed")}
          value={linearMm}
          onChange={(event) => {
            stop();
            setLinearMm(Number(event.target.value));
          }}
          // In millimetres and millimetres per second; the server reads the
          // metre equivalent. A step starts at 0.1 mm, a speed at 1 mm/s.
          slotProps={{
            htmlInput: {
              min: mode === "step" ? 0.1 : 1,
              max: 100,
              step: 0.1,
            },
          }}
          sx={{ maxWidth: 260 }}
        />
        <Stack gap={1}>
          {["X", "Y", "Z"].map((axis, index) => (
            <Stack
              key={axis}
              gap={0.5}
              sx={{ p: 1, border: "1px solid #d9e2e4", borderRadius: 2 }}
            >
              <Typography fontWeight={700}>
                {axis} · {mmText(ctx.state.tcp[index] ?? 0)} mm
              </Typography>
              {jogButtons(axis, linearMm)}
            </Stack>
          ))}
        </Stack>
        <Button
          color="error"
          variant="outlined"
          onClick={() => {
            stop();
            void ctx.command("jog.stop");
          }}
        >
          {t("stop")}
        </Button>
      </Stack>
    </Card>
  );
}
