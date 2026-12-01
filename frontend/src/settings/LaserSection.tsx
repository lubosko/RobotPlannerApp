// Settings -> Calibration -> Laser (T-102, docs/LASER_CHECK.md).
//
// The operator's whole laser procedure on one card: align the line to the cup
// axis with the FANUC dot grid and a live check, calibrate the laser plane from
// stepped captures, and read the stored result. The motions are the existing
// bounded `jog.physical` steps in controller world Z; the server plans them
// (`laser.align.plan`, `laser.calibration.plan`) and the page sends each step
// only after one confirmation of the whole sequence. A refused step stops the
// sequence and its code is shown translated here.
//
// The server keys this section reads are in `robot_planner/laser_service.py`:
// laser.observe, laser.align.plan, laser.calibration.plan,
// laser.calibration.solve, laser.check.save,
// state.laser.{calibration, align_target, check}.

import { useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Divider,
  FormControl,
  FormControlLabel,
  FormLabel,
  LinearProgress,
  Radio,
  RadioGroup,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "../api";
import { Card, type Context } from "../App";
import { LaserCaptureImage } from "./LaserCaptureImage";
import { LaserLiveView, type LaserLiveHandle } from "./LaserLiveView";
import {
  LASER_CHECK_LIMITS,
  laserCheckDraftChanged,
  laserCheckDraftFrom,
  laserCheckDraftValid,
  laserCheckLimitValid,
  laserCheckPortValid,
  laserCheckPortValue,
  laserDate,
  laserNumber,
  type LaserAlignPlan,
  type LaserCalibration,
  type LaserCheckDraft,
  type LaserCheckMode,
  type LaserObservation,
} from "./LaserTypes";

type Severity = "success" | "error" | "info" | "warning";
type Message = { text: string; severity: Severity };
type Busy = "" | "observe" | "plan" | "align" | "calibrate" | "solve";
type Confirmation =
  | { kind: "align"; steps: number[]; delta: number }
  | { kind: "calibrate"; steps: number[]; total: number };

// The command codes the global banner already translates under another key.
const ERROR_KEYS: Record<string, string> = {
  STALE_STATE: "stale",
  CONTROL_REQUIRED: "controlRequired",
  TECHNICIAN_REQUIRED: "techRequired",
};

export function LaserSection({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const enabled =
    ctx.online && !!ctx.state.control?.owned && ctx.user.role === "technician";
  const [observation, setObservation] = useState<LaserObservation | null>(null);
  const [plan, setPlan] = useState<LaserAlignPlan | null>(null);
  const [result, setResult] = useState<LaserCalibration | null>(null);
  const [solveError, setSolveError] = useState("");
  const [alignInterrupted, setAlignInterrupted] = useState(false);
  const [message, setMessage] = useState<Message | null>(null);
  const [busy, setBusy] = useState<Busy>("");
  const [confirmation, setConfirmation] = useState<Confirmation | null>(null);
  const [running, setRunning] = useState<"align" | "calibrate" | null>(null);
  const [progress, setProgress] = useState<{ step: number; total: number } | null>(
    null,
  );
  const [stopRequested, setStopRequested] = useState(false);
  const abortRef = useRef(false);
  const liveRef = useRef<LaserLiveHandle | null>(null);
  // The revision the commands carry; read back after every one, so two actions
  // in a row do not fail as STALE_STATE.
  const revisionRef = useRef(ctx.state?.revision ?? 0);

  useEffect(() => {
    revisionRef.current = ctx.state?.revision ?? revisionRef.current;
  }, [ctx.state?.revision]);

  // Step 4: the laser check of the pick cycle (docs/LASER_PICK_GUARD.md). The
  // stored setting lives in `state.laser.check`; the form is reset only when the
  // stored values change, so an unsaved edit survives another state refresh.
  const savedCheck = laserCheckDraftFrom(ctx.state?.laser?.check);
  const savedCheckKey = [
    savedCheck.mode,
    savedCheck.max_offset_mm,
    savedCheck.max_height_mm,
    savedCheck.output_port,
  ].join("|");
  const [check, setCheck] = useState<LaserCheckDraft>(savedCheck);
  const [checkBusy, setCheckBusy] = useState(false);
  const [checkMessage, setCheckMessage] = useState<Message | null>(null);
  useEffect(() => {
    setCheck(savedCheck);
  }, [savedCheckKey]);

  const errorText = (code: string) =>
    t(ERROR_KEYS[code] ?? code, { defaultValue: code });

  const send = async (action: string, params: Record<string, unknown> = {}) => {
    try {
      const response = await api("/commands", {
        request_id: uuid(),
        expected_revision: revisionRef.current,
        action,
        params,
      });
      revisionRef.current = response?.state_revision ?? revisionRef.current;
      await ctx.refreshState().catch(() => {});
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
  };

  const pauseLive = async () => {
    await liveRef.current?.pause();
  };
  const resumeLive = () => {
    liveRef.current?.resume();
  };

  const checkValid = laserCheckDraftValid(check);
  const checkChanged = laserCheckDraftChanged(check, ctx.state?.laser?.check);

  // The whole setting goes in one command, so the stored value and the form
  // cannot disagree about a field the operator did not touch.
  const saveCheck = async () => {
    if (!enabled || checkBusy || !checkValid || !checkChanged) return;
    setCheckBusy(true);
    setCheckMessage(null);
    try {
      const value = await send("laser.check.save", {
        mode: check.mode,
        max_offset_mm: Number(check.max_offset_mm),
        max_height_mm: Number(check.max_height_mm),
        output_port: laserCheckPortValue(check.output_port),
      });
      setCheck(laserCheckDraftFrom(value));
      setCheckMessage({ text: t("laserCheckSaved"), severity: "success" });
    } catch (error) {
      setCheckMessage({
        text: errorText((error as Error).message),
        severity: "error",
      });
    } finally {
      setCheckBusy(false);
    }
  };

  // Step 1: the capture for the grid and the planned Z move to the approach
  // height. A new align observation clears the server's alignment target, so a
  // previous plan is dropped here as well.
  const findGrid = async () => {
    if (!enabled || busy !== "") return;
    setMessage(null);
    setObservation(null);
    setPlan(null);
    setSolveError("");
    setAlignInterrupted(false);
    setBusy("observe");
    await pauseLive();
    try {
      const value: LaserObservation = await send("laser.observe", {
        purpose: "align",
      });
      setObservation(value);
      if (!value?.grid_found) {
        setMessage({
          text: errorText(value?.grid_error || "DOT_GRID_NOT_FOUND"),
          severity: "error",
        });
        return;
      }
      const next: LaserAlignPlan = await send("laser.align.plan", {});
      setPlan(next);
      if (!value.line_found) {
        setMessage({ text: t("laserLineNotFound"), severity: "warning" });
      } else {
        setMessage({
          text: t("laserGridFound", {
            dots: value.dots_px?.length ?? 0,
            rms: laserNumber(value.reprojection_rms_px, 3),
          }),
          severity: "success",
        });
      }
    } catch (error) {
      setMessage({
        text: errorText((error as Error).message),
        severity: "error",
      });
    } finally {
      setBusy("");
      resumeLive();
    }
  };

  const askAlign = () => {
    if (!plan || !plan.steps_mm?.length) {
      setMessage({ text: t("laserAlignPlanNone"), severity: "info" });
      return;
    }
    setMessage(null);
    setConfirmation({
      kind: "align",
      steps: plan.steps_mm,
      delta: plan.delta_mm,
    });
  };

  // One bounded world-Z step at a time; the robot stops at the first refusal.
  const runAlign = async (steps: number[]) => {
    setRunning("align");
    setBusy("align");
    setMessage(null);
    setStopRequested(false);
    abortRef.current = false;
    try {
      for (let index = 0; index < steps.length; index += 1) {
        if (abortRef.current) {
          setAlignInterrupted(true);
          setMessage({ text: t("laserStopped"), severity: "info" });
          return;
        }
        setProgress({ step: index + 1, total: steps.length });
        await send("jog.physical", {
          mode: "world",
          axis: 3,
          step: steps[index],
          confirmed: true,
        });
      }
      if (abortRef.current) {
        setAlignInterrupted(true);
        setMessage({ text: t("laserStopped"), severity: "info" });
        return;
      }
      setAlignInterrupted(false);
      setMessage({ text: t("laserAtApproach"), severity: "success" });
    } catch (error) {
      setAlignInterrupted(true);
      setMessage({
        text: errorText((error as Error).message),
        severity: "error",
      });
    } finally {
      setProgress(null);
      setRunning(null);
      setBusy("");
    }
  };

  // Step 2: the plan is asked for first, then one confirmation covers every
  // step of the sequence.
  const startCalibration = async () => {
    if (!enabled || busy !== "") return;
    setMessage(null);
    setSolveError("");
    setBusy("plan");
    try {
      const value = await send("laser.calibration.plan", {});
      const steps: number[] = Array.isArray(value?.steps_mm)
        ? value.steps_mm
        : [];
      if (!steps.length) throw new Error("LASER_CALIBRATION_INSUFFICIENT");
      const total = steps.reduce((sum, step) => sum + step, 0);
      setConfirmation({ kind: "calibrate", steps, total });
    } catch (error) {
      setMessage({
        text: errorText((error as Error).message),
        severity: "error",
      });
    } finally {
      setBusy("");
    }
  };

  const runCalibration = async (steps: number[]) => {
    setRunning("calibrate");
    setBusy("calibrate");
    setMessage(null);
    setSolveError("");
    setResult(null);
    setStopRequested(false);
    abortRef.current = false;
    await pauseLive();
    // How far the sequence has moved the robot, so that it can go back to the
    // approach height afterwards; a repeat then starts there again instead of
    // climbing higher each time (cell, 2026-11-26).
    let climbed = 0;
    try {
      for (let index = 0; index < steps.length; index += 1) {
        if (abortRef.current) {
          setMessage({ text: t("laserStopped"), severity: "info" });
          return;
        }
        setProgress({ step: index + 1, total: steps.length });
        if (steps[index] !== 0) {
          await send("jog.physical", {
            mode: "world",
            axis: 3,
            step: steps[index],
            confirmed: true,
          });
          climbed += steps[index];
        }
        const value: LaserObservation = await send("laser.observe", {
          purpose: "calibrate",
        });
        // A missing grid means this capture has no plane at all; the sequence
        // stops so the operator can lay the grid again. A missing line only
        // weakens the fit, and the solver reports that.
        if (!value?.grid_found) {
          throw new Error(value?.grid_error || "DOT_GRID_NOT_FOUND");
        }
      }
      // Back down to the approach height, part of the confirmed sequence; only
      // after all pictures, never after a stop or an error.
      let back = -Math.round(climbed * 100) / 100;
      while (Math.abs(back) > 0.005) {
        if (abortRef.current) {
          setMessage({ text: t("laserStopped"), severity: "info" });
          return;
        }
        const step = Math.max(-50, Math.min(50, back));
        await send("jog.physical", {
          mode: "world",
          axis: 3,
          step,
          confirmed: true,
        });
        back = Math.round((back - step) * 100) / 100;
      }
      setBusy("solve");
      const value: LaserCalibration = await send("laser.calibration.solve", {});
      setResult(value);
    } catch (error) {
      setSolveError(errorText((error as Error).message));
    } finally {
      setProgress(null);
      setRunning(null);
      setBusy("");
      resumeLive();
    }
  };

  const confirmSequence = () => {
    const value = confirmation;
    setConfirmation(null);
    if (!value) return;
    if (value.kind === "align") {
      // The plan is spent once the steps start. A stopped or failed sequence
      // leaves the robot between the poses, so pressing the same plan again
      // would move it twice as far; a new measurement is required instead.
      setPlan(null);
      void runAlign(value.steps);
    } else {
      void runCalibration(value.steps);
    }
  };

  const cancelConfirmation = () => setConfirmation(null);

  const stopSequence = () => {
    abortRef.current = true;
    setStopRequested(true);
    setMessage({ text: t("laserStopping"), severity: "info" });
  };

  const alignTarget = !!ctx.state?.laser?.align_target || plan !== null;
  const stored = (ctx.state?.laser?.calibration ?? null) as LaserCalibration | null;

  return (
    <Card title={t("laserTitle")}>
      <Stack gap={2.5}>
        <Typography variant="caption" color="text.secondary">
          {t("laserIntro")}
        </Typography>
        <Typography variant="caption" color="text.secondary">
          {t("laserLiveCameraNote")}
        </Typography>
        {message && <Alert severity={message.severity}>{message.text}</Alert>}

        <Stack gap={1.5}>
          <Typography variant="subtitle1">{t("laserStepAlign")}</Typography>
          <Typography variant="body2">{t("laserAlignText")}</Typography>
          <Alert severity="info">{t("laserSafetyNote")}</Alert>
          <Stack direction="row" gap={1} flexWrap="wrap">
            <Button
              variant="outlined"
              disabled={!enabled || busy !== ""}
              onClick={() => void findGrid()}
            >
              {busy === "observe" ? t("laserObserving") : t("laserFindGrid")}
            </Button>
          </Stack>
          {busy === "observe" && <LinearProgress />}
          {alignInterrupted && !plan && (
            <Alert severity="info">{t("laserAlignRemind")}</Alert>
          )}
          {observation && <LaserCaptureImage observation={observation} />}
          {observation && !observation.grid_found && (
            <Alert severity="error">
              {errorText(observation.grid_error || "DOT_GRID_NOT_FOUND")}
            </Alert>
          )}
          {observation && !observation.line_found && (
            <Alert severity="warning">{t("laserLineNotFound")}</Alert>
          )}
          {observation?.grid_found && (
            <Typography variant="caption" color="text.secondary">
              {t("laserGridFound", {
                dots: observation.dots_px?.length ?? 0,
                rms: laserNumber(observation.reprojection_rms_px, 3),
              })}
            </Typography>
          )}
          {plan && (
            <>
              <Alert severity={plan.delta_mm === 0 ? "info" : "warning"}>
                {plan.delta_mm === 0
                  ? t("laserAlignPlanNone")
                  : plan.delta_mm < 0
                    ? t("laserAlignPlanDown", {
                        distance: laserNumber(Math.abs(plan.delta_mm), 1),
                      })
                    : t("laserAlignPlanUp", {
                        distance: laserNumber(Math.abs(plan.delta_mm), 1),
                      })}
              </Alert>
              <Button
                variant="contained"
                color="warning"
                disabled={!enabled || busy !== ""}
                onClick={askAlign}
                sx={{ alignSelf: "flex-start" }}
              >
                {t("laserMoveToApproach")}
              </Button>
            </>
          )}
          {alignTarget && <LaserLiveView ref={liveRef} enabled={enabled} />}
          {!enabled && (
            <Typography variant="caption" color="text.secondary">
              {t("controlRequired")}
            </Typography>
          )}
        </Stack>

        <Divider />

        <Stack gap={1.5}>
          <Typography variant="subtitle1">{t("laserStepCalibrate")}</Typography>
          <Typography variant="body2">{t("laserCalibrateText")}</Typography>
          {!alignTarget && (
            <Typography variant="caption" color="warning.main">
              {t("laserAlignFirst")}
            </Typography>
          )}
          <Button
            variant="contained"
            disabled={!enabled || busy !== "" || !alignTarget}
            onClick={() => void startCalibration()}
            sx={{ alignSelf: "flex-start" }}
          >
            {busy === "plan"
              ? t("laserCalibrationPlanning")
              : t("laserCalibrate")}
          </Button>
          {result && <LaserCalibrationValues value={result} />}
          {result && (
            <Typography variant="caption" color="text.secondary">
              {t("laserCalibrationDoneNote")}
            </Typography>
          )}
          {solveError && (
            <Alert
              severity="error"
              action={
                <Button color="inherit" onClick={() => void startCalibration()}>
                  {t("laserRepeat")}
                </Button>
              }
            >
              {solveError}
            </Alert>
          )}
          {result && !result.verified && (
            <Button
              variant="outlined"
              disabled={!enabled || busy !== ""}
              onClick={() => void startCalibration()}
              sx={{ alignSelf: "flex-start" }}
            >
              {t("laserRepeat")}
            </Button>
          )}
        </Stack>

        <Divider />

        <Stack gap={1.5}>
          <Typography variant="subtitle1">{t("laserStepStored")}</Typography>
          {stored ? (
            <>
              <LaserCalibrationValues value={stored} />
              <Typography variant="caption" color="text.secondary">
                {t("laserStoredNote")}
              </Typography>
            </>
          ) : (
            <Typography color="text.secondary">
              {t("laserStoredNone")}
            </Typography>
          )}
        </Stack>

        <Divider />

        <Stack gap={1.5}>
          <Typography variant="subtitle1">{t("laserCheckStep")}</Typography>
          <Typography variant="body2">{t("laserCheckText")}</Typography>
          {checkMessage && (
            <Alert severity={checkMessage.severity}>{checkMessage.text}</Alert>
          )}
          <FormControl disabled={!enabled || checkBusy}>
            <FormLabel>{t("laserCheckMode")}</FormLabel>
            <RadioGroup
              value={check.mode}
              onChange={(event) =>
                setCheck({
                  ...check,
                  mode: event.target.value as LaserCheckMode,
                })
              }
            >
              <FormControlLabel
                value="off"
                control={<Radio size="small" />}
                label={t("laserCheckModeOff")}
              />
              <FormControlLabel
                value="measure"
                control={<Radio size="small" />}
                label={t("laserCheckModeMeasure")}
              />
              <FormControlLabel
                value="guard"
                control={<Radio size="small" />}
                label={t("laserCheckModeGuard")}
              />
            </RadioGroup>
          </FormControl>
          <Alert severity="info">{t("laserCheckRecommend")}</Alert>
          <div className="laser-check-fields">
            <TextField
              size="small"
              type="number"
              label={t("laserCheckMaxOffset")}
              value={check.max_offset_mm}
              disabled={!enabled || checkBusy}
              error={!laserCheckLimitValid(check.max_offset_mm)}
              helperText={
                laserCheckLimitValid(check.max_offset_mm)
                  ? t("laserCheckLimitHint")
                  : t("laserCheckLimitInvalid")
              }
              slotProps={{
                htmlInput: {
                  min: LASER_CHECK_LIMITS.minMm,
                  max: LASER_CHECK_LIMITS.maxMm,
                  step: 0.1,
                },
              }}
              onChange={(event) =>
                setCheck({ ...check, max_offset_mm: event.target.value })
              }
            />
            <TextField
              size="small"
              type="number"
              label={t("laserCheckMaxHeight")}
              value={check.max_height_mm}
              disabled={!enabled || checkBusy}
              error={!laserCheckLimitValid(check.max_height_mm)}
              helperText={
                laserCheckLimitValid(check.max_height_mm)
                  ? t("laserCheckLimitHint")
                  : t("laserCheckLimitInvalid")
              }
              slotProps={{
                htmlInput: {
                  min: LASER_CHECK_LIMITS.minMm,
                  max: LASER_CHECK_LIMITS.maxMm,
                  step: 0.1,
                },
              }}
              onChange={(event) =>
                setCheck({ ...check, max_height_mm: event.target.value })
              }
            />
            <TextField
              size="small"
              type="number"
              label={t("laserCheckOutputPort")}
              value={check.output_port}
              disabled={!enabled || checkBusy}
              error={!laserCheckPortValid(check.output_port)}
              helperText={
                laserCheckPortValid(check.output_port)
                  ? t("laserCheckPortHint")
                  : t("laserCheckPortInvalid")
              }
              slotProps={{
                htmlInput: {
                  min: LASER_CHECK_LIMITS.portMin,
                  max: LASER_CHECK_LIMITS.portMax,
                  step: 1,
                },
              }}
              onChange={(event) =>
                setCheck({ ...check, output_port: event.target.value })
              }
            />
          </div>
          <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
            <Button
              variant="contained"
              disabled={!enabled || checkBusy || !checkValid || !checkChanged}
              onClick={() => void saveCheck()}
            >
              {checkBusy ? t("laserCheckSaving") : t("laserCheckSave")}
            </Button>
            {!checkChanged && (
              <Typography variant="caption" color="text.secondary">
                {t("laserCheckNothingChanged")}
              </Typography>
            )}
          </Stack>
        </Stack>
      </Stack>

      <Dialog
        open={confirmation !== null}
        onClose={cancelConfirmation}
        fullWidth
        maxWidth="sm"
      >
        <DialogTitle>{t("laserConfirmTitle")}</DialogTitle>
        <DialogContent>
          <Stack gap={1.5} sx={{ pt: 1 }}>
            {confirmation?.kind === "align" && (
              <Typography variant="body2">
                {confirmation.delta < 0
                  ? t("laserStepsDown", {
                      steps: confirmation.steps.length,
                      distance: laserNumber(Math.abs(confirmation.delta), 1),
                    })
                  : t("laserStepsUp", {
                      steps: confirmation.steps.length,
                      distance: laserNumber(Math.abs(confirmation.delta), 1),
                    })}
              </Typography>
            )}
            {confirmation?.kind === "calibrate" && (
              <Typography variant="body2">
                {t("laserCalibrationConfirm", {
                  steps: confirmation.steps.length,
                  distance: laserNumber(Math.abs(confirmation.total), 1),
                })}
              </Typography>
            )}
            <Typography variant="body2">{t("physicalJogConfirmMoves")}</Typography>
            <Typography variant="body2">
              {t("physicalJogConfirmOperator")}
            </Typography>
            <Typography variant="body2">{t("physicalJogConfirmPath")}</Typography>
            <Alert severity="info">{t("laserSafetyNote")}</Alert>
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={cancelConfirmation}>{t("cancel")}</Button>
          <Button variant="contained" color="error" onClick={confirmSequence}>
            {t("laserConfirm")}
          </Button>
        </DialogActions>
      </Dialog>

      {/* The progress dialog cannot be dismissed, so the Stop button and the
          page stay reachable while the steps run. */}
      <Dialog
        open={running !== null}
        disableEscapeKeyDown
        onClose={() => undefined}
        fullWidth
        maxWidth="xs"
      >
        <DialogTitle>{t("laserSequenceTitle")}</DialogTitle>
        <DialogContent>
          <Stack gap={2} sx={{ pt: 1 }}>
            <LinearProgress />
            <Typography>
              {running === "calibrate"
                ? busy === "solve"
                  ? t("laserCalibrationSolving")
                  : t("laserCalibrationProgress", {
                      step: progress?.step ?? 0,
                      total: progress?.total ?? 0,
                    })
                : t("laserSequenceProgress", {
                    step: progress?.step ?? 0,
                    total: progress?.total ?? 0,
                  })}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              {t("physicalJogConfirmOperator")}
            </Typography>
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button
            variant="contained"
            color="error"
            disabled={stopRequested || busy === "solve"}
            onClick={stopSequence}
          >
            {t("laserStop")}
          </Button>
        </DialogActions>
      </Dialog>
    </Card>
  );
}

// The calibration figures the operator reads after a solve and again in the
// stored summary. No value is invented: a key the server did not send is a dash.
function LaserCalibrationValues({ value }: { value: LaserCalibration }) {
  const { t } = useTranslation();
  return (
    <Stack gap={1.5}>
      <Alert severity={value.verified ? "success" : "warning"}>
        {value.verified ? t("laserResultOk") : t("laserResultNotOk")}
      </Alert>
      <dl className="laser-values">
        <div>
          <dt>{t("laserResultRms")}</dt>
          <dd>{laserNumber(value.rms_mm, 3)}</dd>
        </div>
        <div>
          <dt>{t("laserResultSensitivity")}</dt>
          <dd>{laserNumber(value.sensitivity_mm_per_px, 3)}</dd>
        </div>
        <div>
          <dt>{t("laserResultAxisOffset")}</dt>
          <dd>{laserNumber(value.axis_offset_mm, 1)}</dd>
        </div>
        <div>
          <dt>{t("laserResultTilt")}</dt>
          <dd>{laserNumber(value.tilt_deg, 2)}</dd>
        </div>
        <div>
          <dt>{t("laserResultPoints")}</dt>
          <dd>{laserNumber(value.count, 0)}</dd>
        </div>
        <div>
          <dt>{t("laserResultDate")}</dt>
          <dd>{laserDate(value.created_time_ns)}</dd>
        </div>
      </dl>
    </Stack>
  );
}
