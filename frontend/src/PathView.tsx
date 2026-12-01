// The Path page (T-076): teach a robot path by clicking points on an Inspect A
// capture, preview it, save it and run it after the operator's four
// confirmations. The server contract and the refusal codes are in
// docs/PATH_V1.md; the page sends the commands and shows what came back.
//
// Path v1 is dry: the process flag is stored and shown, but no output is
// switched. The run moves along the straight segments, in chunks of up to ten
// points, so Stop takes effect between chunks (docs/PATH_V1.md).

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Alert,
  Button,
  Checkbox,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControlLabel,
  IconButton,
  MenuItem,
  Stack,
  TextField,
  Tooltip,
  Typography,
} from "@mui/material";
import {
  ArrowDownward,
  ArrowUpward,
  Delete,
  PhotoCamera,
  PlayArrow,
  PlaylistPlay,
  Stop,
  WarningAmber,
} from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "./api";
import { Card, PageTitle, type Context } from "./App";
import { MotionIcon } from "./icons";
import { RobotModelViewer } from "./RobotModelViewer";
import { actionsTotal, cloneActions, pathActionsError } from "./path/actions";
import { PathActionsEditor } from "./path/PathActionsEditor";
import { PathActionsSummary } from "./path/PathActionsSummary";
import {
  DEPTH_SPREAD_WARNING_M,
  assetFromProfile,
  buildPathBody,
  defaultPathParameters,
  formatMillimetres,
  formatSeconds,
  isPathJob,
  jobIsActive,
  pathFromProfile,
  pointFromPixelAnswer,
  previewFrames,
  previewJointNames,
  validatePathGeometry,
  validatePathName,
} from "./path/pathDraft";
import type {
  PathAction,
  PathAsset,
  PathParameters,
  PathPoint,
  PathPreview,
  PathZMode,
  TaughtCell,
} from "./path/types";

type Message = {
  text: string;
  severity: "info" | "success" | "warning" | "error";
};

type Pending = "point" | "capture" | "preview" | "save" | null;

export function PathView({
  ctx,
  onOpenMotions,
}: {
  ctx: Context;
  // The motion panel lives in App; the page only asks it to open.
  onOpenMotions: () => void;
}) {
  const { t } = useTranslation();
  // Profile lists arrive from the server; a failure is shown in the page, not
  // swallowed, but it does not stop the rest of the form.
  const [cells, setCells] = useState<any[]>([]);
  const [cellsError, setCellsError] = useState("");
  const [savedPaths, setSavedPaths] = useState<any[]>([]);
  const [savedError, setSavedError] = useState("");
  const [asset, setAsset] = useState<PathAsset | null>(null);
  const [imageSize, setImageSize] = useState<{ width: number; height: number } | null>(
    null,
  );
  const [parameters, setParameters] = useState<PathParameters>(
    defaultPathParameters,
  );
  const [points, setPoints] = useState<PathPoint[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [taughtCell, setTaughtCell] = useState<TaughtCell | null>(null);
  // The saved profile the form saves into; empty means a new profile.
  const [savedPathId, setSavedPathId] = useState("");
  const [savedRevision, setSavedRevision] = useState<number | null>(null);
  const [dirty, setDirty] = useState(false);
  const [preview, setPreview] = useState<PathPreview | null>(null);
  const [frames, setFrames] = useState<number[][]>([]);
  const [frameIndex, setFrameIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [pending, setPending] = useState<Pending>(null);
  const [stopping, setStopping] = useState(false);
  const [message, setMessage] = useState<Message | null>(null);
  const [runDialogOpen, setRunDialogOpen] = useState(false);
  const [runStarting, setRunStarting] = useState(false);
  const [runError, setRunError] = useState("");
  const [runJobId, setRunJobId] = useState("");
  // The point whose action editor is open; null keeps it closed.
  const [actionsPointIndex, setActionsPointIndex] = useState<number | null>(null);
  // The run dialog's dry run; checked by default when the path has actions.
  const [dryRun, setDryRun] = useState(false);
  // Commands carry the revision they were prepared against. It is read back
  // after every request, so a second command does not fail as STALE_STATE
  // while the websocket refreshes ctx.state.
  const revisionRef = useRef(ctx.state.revision ?? 0);

  useEffect(() => {
    revisionRef.current = ctx.state.revision ?? 0;
  }, [ctx.state.revision]);

  useEffect(() => {
    let cancelled = false;
    void api("/profiles/cells")
      .then((values: any[]) => {
        if (cancelled) return;
        setCells(Array.isArray(values) ? values : []);
        setCellsError("");
      })
      .catch((error: Error) => {
        if (!cancelled)
          setCellsError(t(error.message, { defaultValue: error.message }));
      });
    return () => {
      cancelled = true;
    };
  }, [t]);

  const loadSavedPaths = useCallback(async () => {
    try {
      const values = await api("/profiles/paths");
      setSavedPaths(Array.isArray(values) ? values : []);
      setSavedError("");
    } catch (error) {
      setSavedError(
        t((error as Error).message, { defaultValue: (error as Error).message }),
      );
    }
  }, [t]);

  useEffect(() => {
    void loadSavedPaths();
  }, [loadSavedPaths]);

  useEffect(() => {
    if (!playing || frames.length === 0) return;
    const id = window.setInterval(() => setFrameIndex((current) => current + 1), 800);
    return () => window.clearInterval(id);
  }, [playing, frames.length]);

  useEffect(() => {
    if (!playing) return;
    if (frames.length === 0) {
      setPlaying(false);
      return;
    }
    if (frameIndex >= frames.length) {
      setFrameIndex(frames.length - 1);
      setPlaying(false);
    }
  }, [playing, frameIndex, frames.length]);

  // The refusal of a command is shown in this page with its translated code,
  // never only through the global message.
  const sendCommand = async (action: string, params: any) => {
    try {
      const response = await api("/commands", {
        request_id: uuid(),
        expected_revision: revisionRef.current,
        action,
        params,
      });
      const revision = Number((response as any)?.state_revision);
      if (Number.isFinite(revision)) revisionRef.current = revision;
      try {
        const state = await api("/state");
        revisionRef.current = state?.revision ?? revisionRef.current;
      } catch {
        // Keep the last known revision; the next command reports STALE_STATE.
      }
      await ctx.reload().catch(() => {});
      return response;
    } catch (error) {
      const code = (error as Error).message;
      setMessage({ text: t(code, { defaultValue: code }), severity: "error" });
      try {
        const state = await api("/state");
        revisionRef.current = state?.revision ?? revisionRef.current;
      } catch {
        // Keep the last known revision; the next command reports STALE_STATE.
      }
      return null;
    }
  };

  const activeCellId = String(ctx.state.workstation?.cell_profile_id ?? "");
  const activeCell =
    cells.find((value: any) => value.id === activeCellId) ?? null;
  const cellLabel = activeCell
    ? `${activeCell.name ?? activeCell.id} · r${activeCell.revision ?? "—"}`
    : activeCellId || "—";
  // The cell of the capture or of the loaded path; a new capture supplies it.
  const bodyCell: TaughtCell | null =
    taughtCell ??
    (activeCellId
      ? {
          id: activeCellId,
          revision:
            typeof activeCell?.revision === "number" ? activeCell.revision : null,
        }
      : null);
  const cellMismatch =
    !!taughtCell?.id &&
    (taughtCell.id !== activeCellId ||
      (taughtCell.revision !== null &&
        typeof activeCell?.revision === "number" &&
        taughtCell.revision !== activeCell.revision));

  const pendingBusy = pending !== null;
  const canCommand =
    ctx.online && !!ctx.state.control?.owned && !pendingBusy;
  const canTeach = canCommand && ctx.user.role === "technician";

  const clearPreview = () => {
    setPreview(null);
    setFrames([]);
    setFrameIndex(0);
    setPlaying(false);
  };

  const applyParameters = (patch: Partial<PathParameters>) => {
    setParameters((current) => ({ ...current, ...patch }));
    setDirty(true);
    clearPreview();
  };

  const updatePoint = (index: number, patch: Partial<PathPoint>) => {
    setPoints((current) =>
      current.map((point, position) =>
        position === index ? { ...point, ...patch } : point,
      ),
    );
    setDirty(true);
  };

  // Actions change the preview estimate (their waits are part of it), so the
  // old preview no longer describes the path.
  const updatePointActions = (index: number, actions: PathAction[]) => {
    updatePoint(index, { actions });
    clearPreview();
  };

  const copyPointActions = (targetIndex: number) => {
    if (actionsPointIndex === null) return;
    const source = points[actionsPointIndex];
    const target = points[targetIndex];
    if (!source || !target) return;
    updatePointActions(targetIndex, cloneActions(source.actions));
    setActionsPointIndex(null);
    setMessage({
      text: t("pathActionsCopied", { index: targetIndex + 1 }),
      severity: "success",
    });
  };

  const movePoint = (index: number, offset: number) => {
    setPoints((current) => {
      const target = index + offset;
      if (target < 0 || target >= current.length) return current;
      const next = [...current];
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
    setSelectedIndex((current) => {
      if (current === null) return null;
      if (current === index) return index + offset;
      if (current === index + offset) return index;
      return current;
    });
    // The preview's reachability belongs to the old order.
    clearPreview();
    setDirty(true);
  };

  const removePoint = (index: number) => {
    setPoints((current) => current.filter((_point, position) => position !== index));
    setSelectedIndex((current) => {
      if (current === null) return null;
      if (current === index) return null;
      return current > index ? current - 1 : current;
    });
    clearPreview();
    setDirty(true);
  };

  const pixelFromEvent = (
    event: React.MouseEvent<HTMLImageElement>,
  ): [number, number] | null => {
    const image = event.currentTarget;
    const width = imageSize?.width || image.naturalWidth;
    const height = imageSize?.height || image.naturalHeight;
    if (!width || !height) return null;
    const rect = image.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return [
      Math.min(
        width - 1,
        Math.max(0, Math.round(((event.clientX - rect.left) / rect.width) * width)),
      ),
      Math.min(
        height - 1,
        Math.max(0, Math.round(((event.clientY - rect.top) / rect.height) * height)),
      ),
    ];
  };

  const addOrMovePoint = async (event: React.MouseEvent<HTMLImageElement>) => {
    if (!asset || pendingBusy || !canCommand) return;
    const pixel = pixelFromEvent(event);
    if (!pixel) return;
    const target =
      selectedIndex !== null && selectedIndex < points.length ? selectedIndex : null;
    setPending("point");
    setMessage(null);
    try {
      const answer = await sendCommand("paths.point_from_pixel", {
        asset_id: asset.assetId,
        pixel,
      });
      if (!answer) return;
      const next = pointFromPixelAnswer(answer, uuid());
      if (target !== null) {
        // A selected point is moved; its process flag stays the operator's.
        setPoints((current) =>
          current.map((point, position) =>
            position === target
              ? {
                  ...next,
                  key: point.key,
                  process: point.process,
                  actions: point.actions,
                }
              : point,
          ),
        );
        setSelectedIndex(null);
        setMessage({ text: t("pathPointMoved"), severity: "success" });
      } else {
        setPoints((current) => [...current, next]);
        setMessage({ text: t("pathPointAdded"), severity: "success" });
      }
      setDirty(true);
      clearPreview();
    } finally {
      setPending(null);
    }
  };

  const capture = async () => {
    if (!canTeach || !activeCellId) return;
    if (points.length && !window.confirm(t("pathCaptureReplacesPoints"))) return;
    setPending("capture");
    setMessage(null);
    try {
      const answer = await sendCommand("paths.capture", {
        cell_profile_id: activeCellId,
      });
      if (!answer) return;
      const revision =
        typeof answer.cell_profile_revision === "number"
          ? answer.cell_profile_revision
          : typeof activeCell?.revision === "number"
            ? activeCell.revision
            : null;
      setTaughtCell({
        id: String(answer.cell_profile_id || activeCellId),
        revision,
      });
      setAsset({
        assetId: String(answer.asset_id),
        url: String(answer.url || `/api/v1/assets/${answer.asset_id}`),
        plateCorrection: answer.plate_correction ?? null,
      });
      setImageSize(null);
      setPoints([]);
      setSelectedIndex(null);
      clearPreview();
      // A new capture is a new path; saving must not append it to the loaded
      // profile, whose points were taught on another image.
      setSavedPathId("");
      setSavedRevision(null);
      setDirty(false);
      setMessage({ text: t("pathCaptured"), severity: "success" });
    } finally {
      setPending(null);
    }
  };

  const previewPath = async () => {
    if (!asset || !bodyCell) {
      setMessage({ text: t("pathCaptureRequired"), severity: "error" });
      return;
    }
    if (!canCommand) return;
    const invalid = validatePathGeometry(parameters, points);
    if (invalid) {
      setMessage({ text: t(invalid), severity: "error" });
      return;
    }
    const invalidActions = pathActionsError(points);
    if (invalidActions) {
      setMessage({ text: t(invalidActions), severity: "error" });
      return;
    }
    setPending("preview");
    setMessage(null);
    try {
      const answer = (await sendCommand("paths.preview", {
        path: buildPathBody(parameters, points, bodyCell, asset.assetId),
      })) as PathPreview | null;
      if (!answer) return;
      setPreview(answer);
      const nextFrames = previewFrames(answer);
      setFrames(nextFrames);
      setFrameIndex(0);
      setPlaying(nextFrames.length > 0);
      setMessage(
        answer.problems?.length
          ? { text: t("pathPreviewProblems"), severity: "warning" }
          : { text: t("pathPreviewOk"), severity: "success" },
      );
    } finally {
      setPending(null);
    }
  };

  const savePath = async () => {
    if (!asset || !bodyCell) {
      setMessage({ text: t("pathCaptureRequired"), severity: "error" });
      return;
    }
    if (!canTeach) return;
    const invalidName = validatePathName(parameters);
    if (invalidName) {
      setMessage({ text: t(invalidName), severity: "error" });
      return;
    }
    const invalidGeometry = validatePathGeometry(parameters, points);
    if (invalidGeometry) {
      setMessage({ text: t(invalidGeometry), severity: "error" });
      return;
    }
    const invalidActions = pathActionsError(points);
    if (invalidActions) {
      setMessage({ text: t(invalidActions), severity: "error" });
      return;
    }
    const params: any = {
      ...buildPathBody(parameters, points, bodyCell, asset.assetId),
      name: parameters.name.trim(),
    };
    if (savedPathId) {
      params.id = savedPathId;
      if (savedRevision !== null) params.base_revision = savedRevision;
    }
    setPending("save");
    setMessage(null);
    try {
      const saved = await sendCommand("paths.save", params);
      if (!saved) return;
      if (saved.id) setSavedPathId(String(saved.id));
      if (typeof saved.revision === "number") setSavedRevision(saved.revision);
      setDirty(false);
      await loadSavedPaths();
      setMessage({
        text: t("pathSaved", { revision: saved.revision ?? "—" }),
        severity: "success",
      });
    } finally {
      setPending(null);
    }
  };

  const loadSavedPath = (id: string) => {
    if (!id) {
      // Keeping the taught points but forgetting the profile makes the next
      // Save create a new path instead of overwriting the loaded revision.
      setSavedPathId("");
      setSavedRevision(null);
      return;
    }
    const profile = savedPaths.find((value: any) => value.id === id);
    if (!profile) return;
    const loaded = pathFromProfile(profile);
    setParameters(loaded.parameters);
    setPoints(loaded.points);
    setTaughtCell(loaded.taughtCell.id ? loaded.taughtCell : null);
    setAsset(assetFromProfile(profile));
    setImageSize(null);
    setSelectedIndex(null);
    clearPreview();
    setSavedPathId(profile.id);
    setSavedRevision(
      typeof profile.revision === "number" ? profile.revision : null,
    );
    setDirty(false);
    setMessage(
      loaded.assetId
        ? {
            text: t("pathLoaded", { revision: profile.revision ?? "—" }),
            severity: "success",
          }
        : { text: t("pathSavedNoAsset"), severity: "warning" },
    );
  };

  const fallbackJointNames = useMemo(() => {
    const joints = ctx.state.robot_model?.manifest?.joints;
    return Array.isArray(joints)
      ? joints.map((joint: any) => String(joint.name))
      : [];
  }, [ctx.state.robot_model]);
  const jointNames = useMemo(
    () => previewJointNames(preview, frames, fallbackJointNames),
    [preview, frames, fallbackJointNames],
  );
  const currentFrame = frames.length
    ? frames[Math.min(frameIndex, frames.length - 1)]
    : null;
  const previewJointState = currentFrame
    ? {
        source: "replay" as const,
        sequence: frameIndex,
        stale: false,
        names: jointNames,
        positions: currentFrame,
      }
    : null;
  const startPlayback = () => {
    if (!frames.length) return;
    setFrameIndex(0);
    setPlaying(true);
  };

  const latestJob = ctx.state.latest_job ?? null;
  const trackedJob = useMemo(() => {
    if (runJobId) {
      if (latestJob?.id === runJobId) return latestJob;
      const fromList = ctx.jobs.find((job: any) => job.id === runJobId);
      if (fromList) return fromList;
    }
    // After a reload or a reconnect the saved id is gone; the newest path job
    // still names the run that is (or was) in progress.
    return latestJob && isPathJob(latestJob) ? latestJob : null;
  }, [runJobId, latestJob, ctx.jobs]);
  const pathJobActive = jobIsActive(trackedJob);
  const runEnabled =
    ctx.online &&
    !!ctx.state.control?.owned &&
    !pendingBusy &&
    !!savedPathId &&
    !dirty &&
    !pathActionsError(points) &&
    !runStarting &&
    !pathJobActive;

  useEffect(() => {
    if (stopping && !pathJobActive) setStopping(false);
  }, [stopping, pathJobActive]);

  const openRunDialog = () => {
    if (!runEnabled) return;
    // A path with actions runs them by default only when the dry run is off;
    // the safe default is the dry run.
    setDryRun(actionsTotal(points) > 0);
    setRunError("");
    setRunDialogOpen(true);
  };

  const startRun = async () => {
    if (runStarting || !savedPathId) return;
    setRunStarting(true);
    setRunError("");
    try {
      const response = await api("/commands", {
        request_id: uuid(),
        expected_revision: revisionRef.current,
        action: "paths.run",
        params: {
          path_id: savedPathId,
          dry_run: dryRun,
          operator_confirmation: {
            automatic_mode: true,
            no_alarm: true,
            tool_active: true,
            workspace_clear: true,
          },
        },
      });
      const revision = Number((response as any)?.state_revision);
      if (Number.isFinite(revision)) revisionRef.current = revision;
      const jobId = String((response as any)?.job_id || "");
      setRunJobId(jobId);
      setRunDialogOpen(false);
      setMessage({ text: t("pathRunStarted"), severity: "success" });
      try {
        const state = await api("/state");
        revisionRef.current = state?.revision ?? revisionRef.current;
      } catch {
        // The websocket brings the state; the next command checks the revision.
      }
      await ctx.reload().catch(() => {});
    } catch (error) {
      const code = (error as Error).message;
      // As in the MoveAll dialog, the refusal is read here so the dialog shows
      // the translated code instead of a raw one in the global message.
      setRunError(t(code, { defaultValue: code }));
      try {
        const state = await api("/state");
        revisionRef.current = state?.revision ?? revisionRef.current;
      } catch {
        // Keep the last known revision.
      }
    } finally {
      setRunStarting(false);
    }
  };

  const stopPath = async () => {
    if (!ctx.online || stopping) return;
    setStopping(true);
    setMessage(null);
    const answer = await sendCommand("paths.stop", {});
    if (answer) setMessage({ text: t("pathStopping"), severity: "info" });
    else setStopping(false);
  };

  return (
    <>
      <PageTitle title={t("path")} subtitle={t("pathSubtitle")} />
      {message && (
        <Alert
          severity={message.severity}
          onClose={() => setMessage(null)}
          sx={{ mb: 2 }}
        >
          {message.text}
        </Alert>
      )}
      <Card>
        <Stack gap={2}>
          <Stack
            className="path-header"
            direction="row"
            gap={1}
            alignItems="center"
            flexWrap="wrap"
          >
            <Chip
              size="small"
              color={activeCellId ? "default" : "warning"}
              label={
                activeCellId
                  ? t("pathCellProfile", { profile: cellLabel })
                  : t("pathNoCellProfile")
              }
            />
            <Typography variant="body2" color="text.secondary">
              {t("pathMoveToInspectA")}
            </Typography>
            <Button
              variant="outlined"
              startIcon={<MotionIcon size={18} />}
              onClick={onOpenMotions}
            >
              {t("pathOpenMotions")}
            </Button>
            <Button
              variant="contained"
              startIcon={
                pending === "capture" ? (
                  <CircularProgress size={16} />
                ) : (
                  <PhotoCamera />
                )
              }
              disabled={!canTeach || !activeCellId}
              onClick={() => void capture()}
            >
              {pending === "capture" ? t("pathCapturing") : t("pathCapture")}
            </Button>
          </Stack>
          {!activeCellId && (
            <Alert severity="warning">{t("pathNoCellProfile")}</Alert>
          )}
          {cellsError && <Alert severity="warning">{cellsError}</Alert>}
          {asset &&
            (asset.plateCorrection ? (
              <Chip
                size="small"
                color="success"
                label={t("pathPlateCorrection")}
                sx={{ alignSelf: "flex-start" }}
              />
            ) : (
              <Typography variant="caption" color="text.secondary">
                {t("pathNoPlateCorrection")}
              </Typography>
            ))}
          {cellMismatch && taughtCell && (
            <Alert severity="warning">
              {t("pathCellMismatch", {
                id: taughtCell.id,
                revision: taughtCell.revision ?? "—",
              })}
            </Alert>
          )}
          {!ctx.state.control?.owned && (
            <Typography variant="caption">{t("controlRequired")}</Typography>
          )}
          {ctx.state.control?.owned && ctx.user.role !== "technician" && (
            <Typography variant="caption" color="text.secondary">
              {t("pathTechnicianRequired")}
            </Typography>
          )}
        </Stack>
      </Card>

      <div className="path-layout">
        <Card title={t("pathPoints")}>
          <Stack gap={2}>
            {asset ? (
              <>
                <Typography variant="caption" color="text.secondary">
                  {t("pathClickHint")}
                </Typography>
                <div className="point-image path-image">
                  <img
                    key={asset.url}
                    src={asset.url}
                    alt={t("pathImageAlt")}
                    draggable={false}
                    onLoad={(event) =>
                      setImageSize({
                        width: event.currentTarget.naturalWidth,
                        height: event.currentTarget.naturalHeight,
                      })
                    }
                    onClick={(event) => void addOrMovePoint(event)}
                  />
                  {imageSize && (
                    <svg
                      className="path-overlay"
                      viewBox={`0 0 ${imageSize.width} ${imageSize.height}`}
                      preserveAspectRatio="none"
                      aria-hidden="true"
                    >
                      {points.slice(1).map((point, index) => {
                        const from = points[index];
                        return (
                          <line
                            key={`segment-${point.key}`}
                            x1={from.pixel_px[0]}
                            y1={from.pixel_px[1]}
                            x2={point.pixel_px[0]}
                            y2={point.pixel_px[1]}
                            className="path-segment"
                          />
                        );
                      })}
                    </svg>
                  )}
                  {imageSize &&
                    points.map((point, index) => (
                      <span
                        key={point.key}
                        className={`point-marker path-marker${point.actions.length ? " has-actions" : ""}${selectedIndex === index ? " selected" : ""}`}
                        title={
                          point.actions.length
                            ? t("pathActionsCount", {
                                count: point.actions.length,
                              })
                            : undefined
                        }
                        style={{
                          left: `${(point.pixel_px[0] / imageSize.width) * 100}%`,
                          top: `${(point.pixel_px[1] / imageSize.height) * 100}%`,
                        }}
                      >
                        {index + 1}
                        {point.actions.length > 0 && (
                          <span className="path-marker-actions">
                            {point.actions.length}
                          </span>
                        )}
                      </span>
                    ))}
                </div>
                {selectedIndex !== null && selectedIndex < points.length && (
                  <Typography variant="caption" color="primary">
                    {t("pathSelectedPoint", { index: selectedIndex + 1 })}
                  </Typography>
                )}
              </>
            ) : (
              <Alert severity="info">{t("pathCaptureRequired")}</Alert>
            )}
            {points.length === 0 ? (
              <Typography variant="caption" color="text.secondary">
                {t("pathNoPoints")}
              </Typography>
            ) : (
              <Stack gap={1}>
                {points.map((point, index) => {
                  const check = preview?.points?.find(
                    (value) => value.index === index + 1,
                  );
                  const spreadMm =
                    typeof point.depth_spread_m === "number"
                      ? point.depth_spread_m * 1000
                      : null;
                  return (
                    <div
                      className={`path-point-row${selectedIndex === index ? " selected" : ""}`}
                      key={point.key}
                    >
                      <button
                        type="button"
                        className="path-point-index"
                        title={t("pathSelectPoint")}
                        aria-pressed={selectedIndex === index}
                        onClick={() =>
                          setSelectedIndex(selectedIndex === index ? null : index)
                        }
                      >
                        {index + 1}
                      </button>
                      <span className="path-point-coordinates">
                        {["X", "Y", "Z"].map((axis, axisIndex) => (
                          <span key={axis}>
                            {axis} {formatMillimetres(point.surface_base_m[axisIndex])}
                          </span>
                        ))}
                      </span>
                      {spreadMm !== null &&
                        point.depth_spread_m !== null &&
                        point.depth_spread_m > DEPTH_SPREAD_WARNING_M && (
                          <Tooltip
                            title={t("pathDepthSpread", {
                              spread: spreadMm.toFixed(1),
                            })}
                          >
                            <WarningAmber fontSize="small" color="warning" />
                          </Tooltip>
                        )}
                      {check && (
                        <Tooltip
                          title={t(
                            check.code ||
                              (check.reachable
                                ? "pathReachable"
                                : "pathUnreachable"),
                            {
                              defaultValue: check.code || undefined,
                            },
                          )}
                        >
                          <Chip
                            size="small"
                            variant={check.reachable ? "outlined" : "filled"}
                            color={check.reachable ? "success" : "error"}
                            label={t(
                              check.reachable
                                ? "pathReachable"
                                : "pathUnreachable",
                            )}
                          />
                        </Tooltip>
                      )}
                      <Chip
                        size="small"
                        variant={point.actions.length ? "filled" : "outlined"}
                        color={point.actions.length ? "primary" : "default"}
                        label={
                          point.actions.length
                            ? t("pathActionsCount", {
                                count: point.actions.length,
                              })
                            : t("pathActionsNone")
                        }
                      />
                      <IconButton
                        size="small"
                        title={t("pathActionsEdit")}
                        onClick={() => setActionsPointIndex(index)}
                      >
                        <PlaylistPlay fontSize="small" />
                      </IconButton>
                      <IconButton
                        size="small"
                        title={t("pathMoveUp")}
                        disabled={index === 0}
                        onClick={() => movePoint(index, -1)}
                      >
                        <ArrowUpward fontSize="small" />
                      </IconButton>
                      <IconButton
                        size="small"
                        title={t("pathMoveDown")}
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
                    </div>
                  );
                })}
              </Stack>
            )}
          </Stack>
        </Card>

        <Card title={t("pathParameters")}>
          <Stack gap={2}>
            <TextField
              label={t("pathName")}
              value={parameters.name}
              onChange={(event) => applyParameters({ name: event.target.value })}
              slotProps={{ htmlInput: { maxLength: 120 } }}
            />
            <div className="two-fields">
              <TextField
                type="number"
                label={t("pathHeightMm")}
                value={parameters.heightMm}
                onChange={(event) =>
                  applyParameters({ heightMm: event.target.value })
                }
                slotProps={{ htmlInput: { min: 0, max: 200, step: "any" } }}
              />
              <TextField
                type="number"
                label={t("pathApproachMm")}
                value={parameters.approachMm}
                onChange={(event) =>
                  applyParameters({ approachMm: event.target.value })
                }
                slotProps={{ htmlInput: { min: 10, max: 300, step: "any" } }}
              />
            </div>
            <TextField
              type="number"
              label={t("pathSpeedMmS")}
              value={parameters.speed}
              onChange={(event) => applyParameters({ speed: event.target.value })}
              slotProps={{ htmlInput: { min: 5, max: 400, step: 1 } }}
            />
            <TextField
              select
              label={t("pathZMode")}
              value={parameters.zMode}
              onChange={(event) =>
                applyParameters({ zMode: event.target.value as PathZMode })
              }
              helperText={t(
                parameters.zMode === "plane"
                  ? "pathZModePlaneHint"
                  : "pathZModePerPointHint",
              )}
            >
              <MenuItem value="plane">{t("pathZModePlane")}</MenuItem>
              <MenuItem value="per_point">{t("pathZModePerPoint")}</MenuItem>
            </TextField>
            <Alert severity="info">{t("pathDryRunNote")}</Alert>
            <Stack direction="row" gap={1} flexWrap="wrap">
              <Button
                variant="outlined"
                startIcon={
                  pending === "preview" ? (
                    <CircularProgress size={16} />
                  ) : (
                    <PlayArrow />
                  )
                }
                disabled={!canCommand || !asset || points.length < 2}
                onClick={() => void previewPath()}
              >
                {pending === "preview" ? t("pathPreviewing") : t("pathPreview")}
              </Button>
              <Button
                variant="contained"
                disabled={!canTeach || !asset || points.length < 2}
                onClick={() => void savePath()}
              >
                {pending === "save" ? t("pathSaving") : t("pathSave")}
              </Button>
            </Stack>
            {savedRevision !== null && (
              <Chip
                size="small"
                variant="outlined"
                label={t("pathRevision", { revision: savedRevision })}
                sx={{ alignSelf: "flex-start" }}
              />
            )}
            <TextField
              select
              label={t("pathSavedPaths")}
              value={savedPathId}
              onChange={(event) => loadSavedPath(event.target.value)}
            >
              <MenuItem value="">{t("pathNewPath")}</MenuItem>
              {savedPaths.map((profile: any) => (
                <MenuItem key={profile.id} value={profile.id}>
                  {profile.name} · r{profile.revision}
                </MenuItem>
              ))}
            </TextField>
            {savedError && <Alert severity="warning">{savedError}</Alert>}
            {!savedPaths.length && !savedError && (
              <Typography variant="caption" color="text.secondary">
                {t("pathSavedListEmpty")}
              </Typography>
            )}
            {savedPathId && dirty && (
              <Typography variant="caption" color="warning.main">
                {t("pathUnsavedChanges")}
              </Typography>
            )}
          </Stack>
        </Card>
      </div>

      <Card title={t("pathPreview")}>
        <Stack gap={2}>
          {preview ? (
            <>
              <Stack direction="row" gap={1} flexWrap="wrap">
                <Chip
                  size="small"
                  label={`${t("pathLength")}: ${formatMillimetres(preview.length_m)} mm`}
                />
                <Chip
                  size="small"
                  label={`${t("pathEstimatedTime")}: ${t("pathEstimatedSeconds", {
                    seconds: formatSeconds(preview.estimated_s),
                  })}`}
                />
              </Stack>
              {preview.problems?.length ? (
                <Alert severity="warning">
                  <Typography variant="body2">
                    {t("pathPreviewProblems")}
                  </Typography>
                  <ul className="path-problems">
                    {preview.problems.map((code) => (
                      <li key={code}>{t(code, { defaultValue: code })}</li>
                    ))}
                  </ul>
                </Alert>
              ) : (
                <Alert severity="success">{t("pathPreviewOk")}</Alert>
              )}
            </>
          ) : (
            <Typography variant="caption" color="text.secondary">
              {t("pathPreviewEmpty")}
            </Typography>
          )}
          <PathActionsSummary points={points} />
          <div className="path-preview-viewer">
            <RobotModelViewer
              modelId={ctx.state.workstation?.robot_model_id}
              version={ctx.state.workstation?.robot_model_version}
              status={ctx.state.robot_model?.status}
              activeTool={ctx.state.active_tool_profile}
              jointState={previewJointState}
              plannedTrajectory={
                frames.length ? { joint_names: jointNames, frames } : null
              }
              playback={
                playing
                  ? {
                      state: "playing" as const,
                      frame_index: Math.min(frameIndex + 1, frames.length),
                      frame_count: frames.length,
                    }
                  : null
              }
              onReplay={startPlayback}
            />
          </div>
        </Stack>
      </Card>

      <Card title={t("pathRun")}>
        <Stack gap={2}>
          <Typography variant="caption" color="text.secondary">
            {t("pathRunDescription")}
          </Typography>
          {actionsTotal(points) > 0 && (
            <Alert severity="info">{t("pathRunDry")}</Alert>
          )}
          <PathActionsSummary points={points} hideWhenEmpty />
          {!savedPathId && (
            <Typography variant="caption" color="text.secondary">
              {t("pathSaveFirst")}
            </Typography>
          )}
          {savedPathId && dirty && (
            <Typography variant="caption" color="warning.main">
              {t("pathUnsavedChanges")}
            </Typography>
          )}
          <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">
            <Button
              variant="contained"
              color="error"
              startIcon={<PlayArrow />}
              disabled={!runEnabled}
              onClick={openRunDialog}
            >
              {t("pathRun")}
            </Button>
            {!ctx.online && (
              <Typography variant="caption">{t("offline")}</Typography>
            )}
          </Stack>
          {trackedJob && (
            <div className="run-status">
              <div className="run-status-head">
                <Typography variant="subtitle2">{t("pathRunActive")}</Typography>
                <Chip
                  size="small"
                  label={t(trackedJob.state, {
                    defaultValue: trackedJob.state,
                  })}
                  color={
                    trackedJob.state === "failed"
                      ? "error"
                      : trackedJob.state === "completed"
                        ? "success"
                        : "default"
                  }
                />
              </div>
              <Typography variant="body2">
                {t("pathRunJobState", {
                  state: t(trackedJob.state, {
                    defaultValue: trackedJob.state,
                  }),
                })}
              </Typography>
              {Array.isArray(trackedJob.snapshot?.points) && (
                <Typography variant="caption" color="text.secondary">
                  {t("pathRunPoints", {
                    count: trackedJob.snapshot.points.length,
                  })}
                </Typography>
              )}
              {trackedJob.reason && (
                <Typography variant="caption" color="error">
                  {t("reason")}:{" "}
                  {t(trackedJob.reason, {
                    defaultValue: trackedJob.reason,
                  })}
                </Typography>
              )}
              {pathJobActive && (
                <Button
                  variant="outlined"
                  color="error"
                  startIcon={<Stop />}
                  disabled={!ctx.online || stopping}
                  onClick={() => void stopPath()}
                >
                  {stopping ? t("pathStopping") : t("pathStop")}
                </Button>
              )}
            </div>
          )}
          <Typography variant="caption" color="text.secondary">
            {t("pathStopHint")}
          </Typography>
        </Stack>
      </Card>

      <Dialog
        open={runDialogOpen}
        onClose={() => setRunDialogOpen(false)}
        fullWidth
        maxWidth="sm"
      >
        <DialogTitle>{t("pathRunTitle")}</DialogTitle>
        <DialogContent>
          <Stack gap={2} sx={{ pt: 1 }}>
            <Typography variant="body2">
              {t("pathRunPath", { name: parameters.name || "—" })}
            </Typography>
            <Typography variant="body2">
              {t("pathRunPoints", { count: points.length })}
            </Typography>
            <Typography variant="body2">{t("pathRunDescription")}</Typography>
            <FormControlLabel
              control={
                <Checkbox
                  checked={dryRun}
                  onChange={(event) => setDryRun(event.target.checked)}
                />
              }
              label={t("pathActionsDryRun")}
            />
            {dryRun ? (
              <Alert severity="info">{t("pathActionsDryRunOn")}</Alert>
            ) : (
              <PathActionsSummary points={points} hideWhenEmpty />
            )}
            {/* One press of the start button is the operator's confirmation
                (user, 2026-11-26: the four tick boxes were dropped). */}
            <Alert severity="warning">
              {t("operatorConfirmByRun", { button: t("operatorRunStart") })}
            </Alert>
            <Alert severity="info">{t("operatorRunRecorded")}</Alert>
            {runError && <Alert severity="error">{runError}</Alert>}
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setRunDialogOpen(false)}>{t("cancel")}</Button>
          <Button
            variant="contained"
            color="error"
            disabled={runStarting}
            onClick={() => void startRun()}
          >
            {t("operatorRunStart")}
          </Button>
        </DialogActions>
      </Dialog>

      <PathActionsEditor
        open={actionsPointIndex !== null}
        pointIndex={actionsPointIndex}
        pointCount={points.length}
        actions={
          actionsPointIndex !== null
            ? (points[actionsPointIndex]?.actions ?? [])
            : []
        }
        totalActions={actionsTotal(points)}
        onChange={(actions) => {
          if (actionsPointIndex !== null) {
            updatePointActions(actionsPointIndex, actions);
          }
        }}
        onCopy={copyPointActions}
        onClose={() => setActionsPointIndex(null)}
      />
    </>
  );
}
