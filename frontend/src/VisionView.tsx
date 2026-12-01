// The Vision page (T-081; stage 2 in T-083, stage 3 in T-085): vision processes
// with a GPM or blob locator, or a reader process without a locator, child tools
// (edge pair, color sorting, 1-D and 2-D barcodes) and an optional OK/NG
// judgment.
//
// The operator creates a process, captures at Inspect A or loads a stored image,
// draws the search window, the ignore-at-FIND masks and (GPM) the model window
// and training masks, teaches the model and runs FIND to see the parts. A found
// part selected after FIND anchors a child window: the page sends that part's
// pose as `parent_ref`, so the server can move the window with every part at
// FIND. A reader process has no locator and no parent part; its barcode windows
// stay fixed on the reference image. The server contract and every refusal code
// are in docs/VISION_TOOLS.md; this page sends the commands and shows what came
// back. It never invents a result: a failed FIND keeps its error code, a part
// without depth keeps a dash in the base columns, an invalidated part is never
// shown as OK and a barcode that was not read is never shown as read.

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  IconButton,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";
import {
  Add,
  Delete,
  PhotoCamera,
  PlayArrow,
  Save,
  Search,
  UploadFile,
} from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "./api";
import { Card, PageTitle, type Context } from "./App";
import { NumberInput } from "./vision/fields";
import { ChildToolEditor } from "./vision/ChildToolEditor";
import { JudgmentEditor } from "./vision/JudgmentEditor";
import { LocatorParameters } from "./vision/Parameters";
import { ProcessList } from "./vision/ProcessList";
import { VisionResults } from "./vision/ResultsTable";
import { VisionImage } from "./vision/VisionImage";
import {
  coveragePercent,
  runtimeMaskCoverage,
  trainingMaskCoverage,
} from "./vision/maskCoverage";
import {
  childToolPayload,
  defaultChildParams,
  defaultGpmParams,
  defaultBlobParams,
  degrees,
  draftFromProcess,
  emptyDraft,
  isBarcodeType,
  judgmentPayload,
  partPose,
  radians,
  roundWindow,
  type ChildTool,
  type ChildToolType,
  type EditMode,
  type LocatorType,
  type ModelWindow,
  type ParentRef,
  type Point,
  type Rect,
  type TrainedLocator,
  type VisionDraft,
  type VisionProcess,
  type VisionResult,
} from "./vision/types";
import {
  childToolNameValid,
  draftParamsValid,
  draftValid,
  finite,
  modelIdValid,
  programNumberValid,
} from "./vision/validation";

type Message = {
  severity: "success" | "info" | "warning" | "error";
  text: string;
};

type Busy =
  | ""
  | "capture"
  | "upload"
  | "save"
  | "teach"
  | "test"
  | "archive"
  | "rename"
  | "color";

type VisionAsset = { assetId: string; url: string };

const MODE_HINTS: Record<EditMode, string> = {
  none: "visionModeNoneHint",
  search: "visionSearchHint",
  runtime: "visionRuntimeHint",
  model: "visionModelHint",
  train: "visionTrainHint",
  origin: "visionOriginHint",
  blob: "visionBlobHint",
  child: "visionChildHint",
  color: "visionColorAreaHint",
};

const MAX_CHILD_TOOLS = 8;

function sizePair(value: unknown): [number, number] | null {
  if (
    !Array.isArray(value) ||
    value.length !== 2 ||
    !finite(value[0]) ||
    !finite(value[1]) ||
    value[0] <= 0 ||
    value[1] <= 0
  ) {
    return null;
  }
  return [value[0], value[1]];
}

function pointPair(value: unknown): Point | null {
  if (!Array.isArray(value) || value.length !== 2) return null;
  return finite(value[0]) && finite(value[1])
    ? [value[0], value[1]]
    : null;
}

// The service stores the taught model window and masks beside the model, so a
// selected process shows the window it was taught with. An older server does
// not send these keys; the operator then draws the window again. The fields
// show 0.1 px and 0.1 degree, so the saved window is rounded the same way.
function savedModelWindow(trained: TrainedLocator | null): ModelWindow | null {
  const value = trained?.model_window as any;
  const center = pointPair(value?.center_px);
  const size = sizePair(value?.size_px);
  if (!center || !size || !finite(value?.angle_rad)) return null;
  return roundWindow({
    center_px: center,
    size_px: size,
    angle_rad: value.angle_rad,
  });
}

function savedTrainingMask(trained: TrainedLocator | null): Rect[] {
  const value = trained?.training_mask as any;
  if (!Array.isArray(value)) return [];
  return value
    .filter(
      (item: any): item is number[] =>
        Array.isArray(item) &&
        item.length === 4 &&
        item.every((entry: unknown) => finite(entry)),
    )
    .slice(0, 10)
    .map((item: number[]) => [item[0], item[1], item[2], item[3]]);
}

function uniqueChildName(base: string, tools: ChildTool[]): string {
  let index = 1;
  let name = `${base} ${index}`;
  while (tools.some((tool) => tool.name === name) && index < 100) {
    index += 1;
    name = `${base} ${index}`;
  }
  return name.slice(0, 40);
}

function childPose(parent: ParentRef): ParentRef {
  return {
    center_px: [parent.center_px[0], parent.center_px[1]],
    angle_rad: parent.angle_rad,
    scale: parent.scale,
  };
}

export function VisionView({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const [processes, setProcesses] = useState<VisionProcess[]>([]);
  const [listError, setListError] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [draft, setDraft] = useState<VisionDraft | null>(null);
  const [asset, setAsset] = useState<VisionAsset | null>(null);
  const [imageSize, setImageSize] = useState<[number, number] | null>(null);
  const [modelWindow, setModelWindow] = useState<ModelWindow | null>(null);
  const [trainingMask, setTrainingMask] = useState<Rect[]>([]);
  const [originPx, setOriginPx] = useState<Point | null>(null);
  const [seedPx, setSeedPx] = useState<Point | null>(null);
  const [selectedChild, setSelectedChild] = useState<number | null>(null);
  const [selectedPart, setSelectedPart] = useState<number | null>(null);
  const [teachArea, setTeachArea] = useState<ModelWindow | null>(null);
  const [retrainColor, setRetrainColor] = useState<number | null>(null);
  const [newColorName, setNewColorName] = useState("");
  const [editMode, setEditMode] = useState<EditMode>("none");
  const [result, setResult] = useState<VisionResult | null>(null);
  const [basePositions, setBasePositions] = useState<unknown>(null);
  const [message, setMessage] = useState<Message | null>(null);
  // Stage 4B: a program number the server refused because another process has
  // it is shown at the field, not only in the page message.
  const [programNumberError, setProgramNumberError] = useState("");
  const [busy, setBusy] = useState<Busy>("");
  const [renameTarget, setRenameTarget] = useState<VisionProcess | null>(null);
  const [renameName, setRenameName] = useState("");
  const revision = useRef<number>(ctx.state?.revision ?? 0);
  const fileInput = useRef<HTMLInputElement | null>(null);

  const enabled =
    ctx.online &&
    !!ctx.state.control?.owned &&
    ctx.user.role === "technician";

  const errorText = useCallback(
    (failure: unknown) => {
      const code = (failure as Error)?.message || "ERROR";
      return t(code, { defaultValue: code });
    },
    [t],
  );

  useEffect(() => {
    revision.current = ctx.state?.revision ?? revision.current;
  }, [ctx.state]);

  const loadProcesses = useCallback(async () => {
    try {
      const values = await api<VisionProcess[]>("/profiles/vision_processes");
      setProcesses(
        (Array.isArray(values) ? values : []).filter(
          (value) => !value.archived,
        ),
      );
      setListError("");
    } catch (failure) {
      setListError(errorText(failure));
    }
  }, [errorText]);

  useEffect(() => {
    void loadProcesses();
  }, [loadProcesses]);

  const runCommand = useCallback(async (action: string, params: any) => {
    try {
      const response = await api("/commands", {
        request_id: uuid(),
        expected_revision: revision.current,
        action,
        params,
      });
      const next = Number((response as any)?.state_revision);
      if (Number.isFinite(next)) revision.current = next;
      try {
        const state = await api("/state");
        revision.current = state?.revision ?? revision.current;
      } catch {
        // Keep the last known revision; the next command reports STALE_STATE.
      }
      return response;
    } catch (failure) {
      try {
        const state = await api("/state");
        revision.current = state?.revision ?? revision.current;
      } catch {
        // Keep the last known revision; the next command reports STALE_STATE.
      }
      throw failure;
    }
  }, []);

  const resetTeachState = () => {
    setModelWindow(null);
    setTrainingMask([]);
    setOriginPx(null);
    setSeedPx(null);
    setSelectedChild(null);
    setSelectedPart(null);
    setTeachArea(null);
    setRetrainColor(null);
    setNewColorName("");
    setResult(null);
    setBasePositions(null);
    setEditMode("none");
  };

  const resetImage = () => {
    setAsset(null);
    setImageSize(null);
    resetTeachState();
  };

  const patchDraft = (patch: Partial<VisionDraft>) => {
    setDraft((current) =>
      current ? { ...current, ...patch, dirty: true } : current,
    );
  };

  const selectProcess = (process: VisionProcess) => {
    if (busy) return;
    if (
      draft?.dirty &&
      !window.confirm(t("visionDiscardChanges"))
    ) {
      return;
    }
    const next = draftFromProcess(process);
    setSelectedId(process.id);
    setDraft(next);
    setSelectedChild(null);
    setMessage(null);
    setProgramNumberError("");
    setModelWindow(savedModelWindow(next.trained));
    setTrainingMask(savedTrainingMask(next.trained));
    setSeedPx(null);
    setResult(null);
    setBasePositions(null);
    setSelectedPart(null);
    setTeachArea(null);
    setRetrainColor(null);
    setNewColorName("");
    setEditMode("none");
    setOriginPx(pointPair(next.trained?.origin_px));
    const trainedAsset = next.trained?.asset_id;
    if (trainedAsset) {
      setAsset({
        assetId: String(trainedAsset),
        url: `/api/v1/assets/${encodeURIComponent(String(trainedAsset))}`,
      });
      setImageSize(null);
    } else {
      setAsset(null);
      setImageSize(null);
    }
  };

  const newProcess = () => {
    if (busy) return;
    if (
      draft?.dirty &&
      !window.confirm(t("visionDiscardChanges"))
    ) {
      return;
    }
    setSelectedId("");
    setDraft(emptyDraft());
    setSelectedChild(null);
    setMessage(null);
    setProgramNumberError("");
    resetImage();
  };

  const changeType = (type: LocatorType) => {
    setDraft((current) => {
      if (!current) return current;
      return {
        ...current,
        type,
        params:
          type === "reader"
            ? {}
            : type === "blob"
              ? defaultBlobParams()
              : defaultGpmParams(),
        // A reader process cannot be used for a pick, so it keeps no part
        // profile, and its single part is never judged by count.
        objectId: type === "reader" ? "" : current.objectId,
        judgment:
          type === "reader"
            ? { ...current.judgment, count: null }
            : current.judgment,
        // The server keeps the model only while the locator type stays the
        // same; a changed type therefore starts without a taught model.
        trained: type === current.type ? current.trained : null,
        dirty: true,
      };
    });
    // Pixel geometry belongs to one locator type; a new type starts without it.
    setEditMode("none");
    setModelWindow(null);
    setTrainingMask([]);
    setOriginPx(null);
    setSeedPx(null);
  };

  const updateModelWindow = (window: ModelWindow) => {
    setModelWindow(roundWindow(window));
  };

  const saveDraft = async () => {
    if (!draft || !enabled || busy) return;
    if (!draftValid(draft)) {
      setMessage({ severity: "error", text: t("visionDraftInvalid") });
      return;
    }
    setBusy("save");
    setMessage(null);
    const locator = {
      type: draft.type,
      model_id: draft.model_id,
      search_window: draft.searchWindow,
      runtime_mask: draft.runtimeMask,
      params: draft.params,
    };
    const params: any = {
      name: draft.name.trim(),
      locator,
      object_id: draft.objectId || null,
      child_tools: draft.childTools.map(childToolPayload),
      judgment: judgmentPayload(draft.judgment),
      scale_mm_per_px: draft.scaleMmPerPx,
      // Stage 4B: the PLC program number and where a triggered check captures.
      program_number:
        draft.programNumber.trim() === ""
          ? null
          : Number(draft.programNumber.trim()),
      capture: draft.capture,
    };
    if (draft.id) {
      params.id = draft.id;
      params.base_revision = draft.revision;
    }
    try {
      const answer = await runCommand("vision.save", params);
      const profile = (answer?.profile ?? answer) as VisionProcess;
      if (!profile?.id || !profile?.locator) {
        throw new Error("VISION_REQUEST_INVALID");
      }
      setDraft(draftFromProcess(profile));
      setSelectedId(profile.id);
      setMessage({ severity: "success", text: t("visionSaved") });
      setProgramNumberError("");
      await loadProcesses();
    } catch (failure) {
      const code = (failure as Error)?.message;
      setProgramNumberError(
        code === "VISION_PROGRAM_NUMBER_TAKEN" ? t(code) : "",
      );
      setMessage({ severity: "error", text: errorText(failure) });
    } finally {
      setBusy("");
    }
  };

  const capture = async () => {
    if (!enabled || busy) return;
    setBusy("capture");
    setMessage(null);
    try {
      const answer = await runCommand("vision.capture", {
        cell_profile_id: ctx.state.workstation?.cell_profile_id ?? undefined,
      });
      if (!answer?.asset_id) throw new Error("VISION_REQUEST_INVALID");
      setAsset({
        assetId: String(answer.asset_id),
        url: String(answer.url || `/api/v1/assets/${answer.asset_id}`),
      });
      setImageSize(sizePair(answer.image_size));
      resetTeachState();
      // A reader process has no search window to draw.
      setEditMode(draft?.type === "reader" ? "none" : "search");
      setMessage({ severity: "success", text: t("visionCaptured") });
    } catch (failure) {
      setMessage({ severity: "error", text: t("visionCaptureFailed", { error: errorText(failure) }) });
    } finally {
      setBusy("");
    }
  };

  const upload = async (file: File) => {
    if (!enabled || busy) return;
    setBusy("upload");
    setMessage(null);
    const form = new FormData();
    form.append("file", file);
    try {
      const answer = await api<any>("/teaching/upload", form);
      if (!answer?.asset_id) throw new Error("VISION_REQUEST_INVALID");
      setAsset({
        assetId: String(answer.asset_id),
        url: String(answer.url || `/api/v1/assets/${answer.asset_id}`),
      });
      setImageSize(null);
      resetTeachState();
      setEditMode(draft?.type === "reader" ? "none" : "search");
      setMessage({ severity: "success", text: t("visionImageLoaded") });
    } catch (failure) {
      setMessage({
        severity: "error",
        text: t("visionUploadFailed", { error: errorText(failure) }),
      });
    } finally {
      setBusy("");
    }
  };

  const confirmTrainingMask = (): boolean => {
    if (!draft || draft.type !== "gpm" || !modelWindow) return true;
    const coverage = trainingMaskCoverage(trainingMask, modelWindow);
    if (coverage <= 0.5) return true;
    return window.confirm(
      t("visionTrainingMaskWarning", {
        percent: coveragePercent(coverage),
      }),
    );
  };

  const confirmRuntimeMask = (): boolean => {
    // A reader process has no locator and runs no search, so its masks are
    // unused (docs/VISION_TOOLS.md, "Reader process").
    if (!draft || draft.type === "reader") return true;
    const coverage = runtimeMaskCoverage(
      draft.runtimeMask,
      draft.searchWindow,
    );
    if (coverage <= 0.5) return true;
    return window.confirm(
      t("visionRuntimeMaskWarning", {
        percent: coveragePercent(coverage),
      }),
    );
  };

  const teach = async () => {
    if (
      !enabled ||
      busy ||
      !draft ||
      !draft.id ||
      !asset ||
      draft.type === "reader"
    )
      return;
    if (draft.type === "gpm" && !modelWindow) {
      setMessage({ severity: "error", text: t("visionTeachNeedsWindow") });
      return;
    }
    if (draft.type === "blob" && !seedPx) {
      setMessage({ severity: "error", text: t("visionTeachNeedsSeed") });
      return;
    }
    if (!confirmTrainingMask()) return;
    setBusy("teach");
    setMessage(null);
    const params: any = {
      id: draft.id,
      base_revision: draft.revision,
      asset_id: asset.assetId,
    };
    if (draft.type === "gpm" && modelWindow) {
      params.model_window = {
        center_px: modelWindow.center_px,
        size_px: modelWindow.size_px,
        angle_rad: modelWindow.angle_rad,
      };
      params.training_mask = trainingMask;
      if (originPx) params.origin_px = originPx;
    }
    if (draft.type === "blob" && seedPx) {
      params.seed_px = seedPx;
    }
    try {
      const answer = await runCommand("vision.teach", params);
      const profile = (answer?.profile ?? answer) as VisionProcess;
      if (profile?.id) {
        setDraft(draftFromProcess(profile));
        setSelectedId(profile.id);
      }
      const taught = answer?.teach;
      const taughtOrigin = pointPair(taught?.origin_px);
      if (taughtOrigin) setOriginPx(taughtOrigin);
      const warning = taught?.warning;
      if (warning) {
        setMessage({
          severity: "warning",
          text: errorText(new Error(String(warning))),
        });
      } else {
        setMessage({
          severity: "success",
          text:
            draft.type === "gpm"
              ? t("visionTaught", { points: Number(taught?.points) || 0 })
              : t("visionTaughtBlob"),
        });
      }
      await loadProcesses();
    } catch (failure) {
      setMessage({
        severity: "error",
        text: t("visionTeachFailed", { error: errorText(failure) }),
      });
    } finally {
      setBusy("");
    }
  };

  const find = async () => {
    if (!draft?.id || !asset || busy) return;
    if (!confirmRuntimeMask()) return;
    setBusy("test");
    setMessage(null);
    const params: any = { id: draft.id, asset_id: asset.assetId };
    if (draft.revision > 0) params.revision = draft.revision;
    try {
      const answer = await runCommand("vision.test", params);
      const found = answer?.result as VisionResult;
      if (!found) throw new Error("VISION_RUNTIME_FAILED");
      setResult(found);
      setBasePositions(
        Array.isArray(answer?.base_positions) ? answer.base_positions : [],
      );
      // A found part is needed to draw a child window; the first one is a
      // visible default and the operator can select another row.
      setSelectedPart(
        Array.isArray(found.parts) && found.parts.length ? 0 : null,
      );
      const size = sizePair(found.image_size);
      if (size) setImageSize(size);
      if (found.error) {
        setMessage({
          severity: "error",
          text: errorText(new Error(String(found.error))),
        });
      } else if (found.timed_out) {
        setMessage({ severity: "warning", text: t("visionTimedOut") });
      }
    } catch (failure) {
      setResult(null);
      setBasePositions(null);
      setSelectedPart(null);
      setMessage({
        severity: "error",
        text: t("visionTestFailed", { error: errorText(failure) }),
      });
    } finally {
      setBusy("");
    }
  };

  const archive = async (process: VisionProcess) => {
    if (!enabled || busy) return;
    if (
      !window.confirm(
        t("visionArchiveConfirm", { name: process.name || process.id }),
      )
    ) {
      return;
    }
    setBusy("archive");
    setMessage(null);
    try {
      await runCommand("vision.archive", { id: process.id });
      await loadProcesses();
      if (process.id === selectedId) {
        setSelectedId("");
        setDraft(null);
        setSelectedChild(null);
        resetImage();
      }
      setMessage({ severity: "success", text: t("visionArchived") });
    } catch (failure) {
      setMessage({
        severity: "error",
        text: t("visionArchiveFailed", { error: errorText(failure) }),
      });
    } finally {
      setBusy("");
    }
  };

  const openRename = (process: VisionProcess) => {
    setRenameTarget(process);
    setRenameName(process.name || "");
  };

  const submitRename = async () => {
    if (!renameTarget || !enabled || busy || !renameName.trim()) return;
    setBusy("rename");
    setMessage(null);
    const locator = renameTarget.locator;
    const stored = draftFromProcess(renameTarget);
    try {
      const answer = await runCommand("vision.save", {
        id: renameTarget.id,
        base_revision: renameTarget.revision,
        name: renameName.trim(),
        object_id: renameTarget.object_id ?? null,
        locator: {
          type: locator.type,
          model_id: locator.model_id,
          search_window: locator.search_window,
          runtime_mask: locator.runtime_mask,
          params: locator.params,
        },
        // A rename must not drop the stage 2 data of the stored revision.
        child_tools: stored.childTools.map(childToolPayload),
        judgment: judgmentPayload(stored.judgment),
        scale_mm_per_px: stored.scaleMmPerPx,
        // Nor the stage 4B PLC selection of the stored revision.
        program_number:
          stored.programNumber.trim() === ""
            ? null
            : Number(stored.programNumber.trim()),
        capture: stored.capture,
      });
      const profile = (answer?.profile ?? answer) as VisionProcess;
      if (selectedId === renameTarget.id && profile?.id) {
        setDraft((current) =>
          current
            ? {
                ...current,
                name: profile.name ?? current.name,
                revision: profile.revision ?? current.revision,
                trained: profile.locator?.trained ?? current.trained,
              }
            : current,
        );
      }
      setRenameTarget(null);
      setMessage({ severity: "success", text: t("visionRenamed") });
      await loadProcesses();
    } catch (failure) {
      setMessage({
        severity: "error",
        text: t("visionRenameFailed", { error: errorText(failure) }),
      });
    } finally {
      setBusy("");
    }
  };

  const removeRuntimeMask = (index: number) => {
    setDraft((current) =>
      current
        ? {
            ...current,
            runtimeMask: current.runtimeMask.filter(
              (_mask, position) => position !== index,
            ),
            dirty: true,
          }
        : current,
    );
  };

  const removeTrainingMask = (index: number) => {
    setTrainingMask((current) =>
      current.filter((_mask, position) => position !== index),
    );
  };

  // Child tools -------------------------------------------------------------

  const selectedTool =
    draft && selectedChild !== null && selectedChild >= 0
      ? draft.childTools[selectedChild] ?? null
      : null;

  const selectLocator = () => {
    setSelectedChild(null);
    setTeachArea(null);
    setRetrainColor(null);
    setNewColorName("");
    setEditMode("none");
    setMessage(null);
  };

  const selectChild = (index: number) => {
    if (busy) return;
    setSelectedChild(index);
    setTeachArea(null);
    setRetrainColor(null);
    setNewColorName("");
    setMessage(null);
    // A reader tool has a fixed window, so it never needs a found part.
    setEditMode(draft?.type === "reader" || selectedPart !== null ? "child" : "none");
  };

  const selectPart = (index: number) => {
    setSelectedPart(index);
  };

  const addChild = (type: ChildToolType) => {
    if (!draft || !enabled || busy) return;
    if (draft.childTools.length >= MAX_CHILD_TOOLS) {
      setMessage({ severity: "warning", text: t("visionChildLimit") });
      return;
    }
    const reader = draft.type === "reader";
    // A GPM or blob child window is drawn on a found part; a reader window is
    // fixed on the image and has no parent (docs/VISION_TOOLS.md, stage 3).
    const pose = reader
      ? null
      : partPose(
          selectedPart !== null ? result?.parts?.[selectedPart] : undefined,
        );
    if (!reader && !pose) {
      setMessage({ severity: "warning", text: t("visionChildNeedsPart") });
      return;
    }
    const base =
      type === "edge_pair"
        ? t("visionChildEdgePair")
        : type === "color_sort"
          ? t("visionChildColorSort")
          : type === "barcode_1d"
            ? t("visionChildBarcode1d")
            : t("visionChildBarcode2d");
    const size: [number, number] =
      type === "edge_pair"
        ? [100, 24]
        : type === "color_sort"
          ? [40, 40]
          : type === "barcode_1d"
            ? [400, 160]
            : [240, 240];
    let window: ModelWindow;
    if (pose) {
      window = roundWindow({
        center_px: pose.center_px,
        size_px: size,
        angle_rad: pose.angle_rad,
      });
    } else {
      // Without an image size the server's default capture is a safe guess;
      // the operator moves the window right after it appears.
      const width = imageSize?.[0] ?? 1280;
      const height = imageSize?.[1] ?? 720;
      window = roundWindow({
        center_px: [width / 2, height / 2],
        size_px: [
          Math.min(size[0], Math.max(8, width * 0.9)),
          Math.min(size[1], Math.max(8, height * 0.9)),
        ],
        angle_rad: 0,
      });
    }
    const tool: ChildTool = {
      type,
      name: uniqueChildName(base, draft.childTools),
      window,
      parent_ref: pose ? childPose(pose) : null,
      params: defaultChildParams(type),
      colors: [],
    };
    patchDraft({ childTools: [...draft.childTools, tool] });
    setSelectedChild(draft.childTools.length);
    setEditMode("child");
    setMessage(null);
  };

  const patchChild = (index: number, patch: Partial<ChildTool>) => {
    // Editing the window re-anchors it to the selected found part, exactly as
    // dragging it does; without a part or in a reader process the stored
    // reference stays (a reader window is fixed).
    const pose =
      draft?.type === "reader"
        ? null
        : partPose(
            selectedPart !== null ? result?.parts?.[selectedPart] : undefined,
          );
    const effective: Partial<ChildTool> =
      pose && patch.window
        ? { ...patch, parent_ref: childPose(pose) }
        : patch;
    setDraft((current) => {
      if (!current || !current.childTools[index]) return current;
      const previousName = current.childTools[index].name;
      const tools = current.childTools.map((tool, position) =>
        position === index ? { ...tool, ...effective } : tool,
      );
      let judgment = current.judgment;
      // The judgment names an edge pair and a barcode tool by its tool name, so
      // a rename carries both rules to the new name instead of dropping them.
      const nextName = effective.name;
      if (typeof nextName === "string" && nextName !== previousName) {
        const isCode = isBarcodeType(current.childTools[index].type);
        judgment = {
          ...judgment,
          measurements: judgment.measurements.map((rule) =>
            rule.tool === previousName
              ? { ...rule, tool: nextName.trim() }
              : rule,
          ),
          codes: isCode
            ? judgment.codes.map((rule) =>
                rule.tool === previousName
                  ? { ...rule, tool: nextName.trim() }
                  : rule,
              )
            : judgment.codes,
        };
      }
      return {
        ...current,
        childTools: tools,
        judgment,
        dirty: true,
      };
    });
  };

  const updateChildWindow = (window: ModelWindow) => {
    if (selectedChild === null) return;
    patchChild(selectedChild, { window: roundWindow(window) });
  };

  const deleteChild = (index: number) => {
    if (!draft || !enabled || busy) return;
    const tool = draft.childTools[index];
    if (!tool) return;
    if (
      !window.confirm(
        t("visionChildDeleteConfirm", { name: tool.name || index + 1 }),
      )
    ) {
      return;
    }
    setDraft((current) => {
      if (!current) return current;
      const removed = current.childTools[index];
      const remaining = current.childTools.filter(
        (_entry, position) => position !== index,
      );
      const remainingIds = new Set(
        remaining
          .filter((entry) => entry.type === "color_sort")
          .flatMap((entry) => entry.colors.map((color) => color.id)),
      );
      const removedIds = new Set(
        removed && removed.type === "color_sort"
          ? removed.colors.map((color) => color.id)
          : [],
      );
      return {
        ...current,
        childTools: remaining,
        judgment: {
          ...current.judgment,
          measurements: current.judgment.measurements.filter(
            (rule) => rule.tool !== removed?.name,
          ),
          codes: current.judgment.codes.filter(
            (rule) => rule.tool !== removed?.name,
          ),
          colors:
            current.judgment.colors === null
              ? null
              : current.judgment.colors.filter(
                  (id) => !removedIds.has(id) || remainingIds.has(id),
                ),
        },
        dirty: true,
      };
    });
    setSelectedChild(null);
    setTeachArea(null);
    setRetrainColor(null);
    setNewColorName("");
    setEditMode("none");
  };

  const deleteColor = (index: number, colorId: number) => {
    const tool = draft?.childTools[index];
    if (!tool || !enabled || busy) return;
    const color = tool.colors.find((entry) => entry.id === colorId);
    if (
      !window.confirm(
        t("visionColorDeleteConfirm", {
          name: color?.name || colorId,
        }),
      )
    ) {
      return;
    }
    setDraft((current) => {
      if (!current) return current;
      const tools = current.childTools.map((entry, position) =>
        position === index
          ? {
              ...entry,
              colors: entry.colors.filter((item) => item.id !== colorId),
            }
          : entry,
      );
      const otherIds = new Set(
        tools
          .filter(
            (entry, position) =>
              position !== index && entry.type === "color_sort",
          )
          .flatMap((entry) => entry.colors.map((item) => item.id)),
      );
      return {
        ...current,
        childTools: tools,
        judgment: {
          ...current.judgment,
          colors:
            current.judgment.colors === null
              ? null
              : current.judgment.colors.filter(
                  (id) => id !== colorId || otherIds.has(id),
                ),
        },
        dirty: true,
      };
    });
    if (retrainColor === colorId) {
      setRetrainColor(null);
      setTeachArea(null);
      setEditMode("none");
    }
  };

  const startRetrainColor = (index: number, colorId: number) => {
    if (!draft || busy) return;
    setSelectedChild(index);
    setRetrainColor(colorId);
    setTeachArea(null);
    setEditMode("color");
    setMessage({ severity: "info", text: t("visionColorDrawArea") });
  };

  const teachColor = async () => {
    if (!enabled || busy || !draft) return;
    if (!draft.id) {
      setMessage({ severity: "warning", text: t("visionChildNeedsSave") });
      return;
    }
    if (!asset) {
      setMessage({ severity: "error", text: t("visionNoImage") });
      return;
    }
    if (selectedChild === null) return;
    const tool = draft.childTools[selectedChild];
    if (!tool || tool.type !== "color_sort") return;
    if (!teachArea) {
      // The first click switches to drawing; the area is taught by the next
      // click so that a drag never sends a half-drawn window.
      setEditMode("color");
      setMessage({ severity: "info", text: t("visionColorDrawArea") });
      return;
    }
    setBusy("color");
    setMessage(null);
    const params: any = {
      id: draft.id,
      base_revision: draft.revision,
      asset_id: asset.assetId,
      tool: tool.name.trim(),
      window: {
        center_px: teachArea.center_px,
        size_px: teachArea.size_px,
        angle_rad: teachArea.angle_rad,
      },
    };
    if (retrainColor !== null) params.color_id = retrainColor;
    else if (newColorName.trim()) params.name = newColorName.trim();
    try {
      const answer = await runCommand("vision.teach_color", params);
      const profile = (answer?.profile ?? answer) as VisionProcess;
      if (!profile?.id) throw new Error("VISION_REQUEST_INVALID");
      setDraft(draftFromProcess(profile));
      setSelectedId(profile.id);
      const color = answer?.color ?? {};
      setMessage({
        severity: "success",
        text: t(
          retrainColor !== null
            ? "visionColorRetrained"
            : "visionColorTaught",
          {
            hue: finite(color.hue) ? Number(color.hue).toFixed(1) : "—",
            sat: finite(color.saturation)
              ? Number(color.saturation).toFixed(1)
              : "—",
            intensity: finite(color.intensity)
              ? Number(color.intensity).toFixed(0)
              : "—",
          },
        ),
      });
      setTeachArea(null);
      setRetrainColor(null);
      setNewColorName("");
      setEditMode("none");
      await loadProcesses();
    } catch (failure) {
      setMessage({
        severity: "error",
        text: t("visionColorTeachFailed", { error: errorText(failure) }),
      });
    } finally {
      setBusy("");
    }
  };

  const imageReady = !!asset;
  const programNumberOk = programNumberValid(draft?.programNumber ?? "");
  const modelMaxX = imageSize?.[0] ?? 100_000;
  const modelMaxY = imageSize?.[1] ?? 100_000;
  const paramsValid = !!draft && draftParamsValid(draft);
  const canSave =
    enabled &&
    !busy &&
    !!draft &&
    draftValid(draft) &&
    modelIdValid(draft.model_id);
  const canTeach =
    enabled &&
    !busy &&
    !!draft &&
    draft.type !== "reader" &&
    !!draft.id &&
    !draft.dirty &&
    !!asset &&
    paramsValid &&
    modelIdValid(draft.model_id) &&
    (draft.type === "gpm" ? !!modelWindow : !!seedPx);
  const canFind =
    ctx.online &&
    !busy &&
    !!draft?.id &&
    !!asset &&
    // A GPM locator needs a taught model; a blob locator runs from its ranges
    // and a reader process needs no teaching at all.
    (draft?.type !== "gpm" || !!draft?.trained);

  // The angle field and the service keep the angle in -180..180 degrees; a
  // rotation past the end wraps instead of showing an invalid field.
  const rotateModel = (deltaDegrees: number) => {
    if (!modelWindow) return;
    let angle = degrees(modelWindow.angle_rad) + deltaDegrees;
    while (angle > 180) angle -= 360;
    while (angle < -180) angle += 360;
    setModelWindow({
      ...modelWindow,
      angle_rad: radians(Math.round(angle * 10) / 10),
    });
  };

  const reader = draft?.type === "reader";
  const selectedPose = partPose(
    selectedPart !== null ? result?.parts?.[selectedPart] : undefined,
  );
  const parentText = reader
    ? t("visionParentReaderWindow")
    : selectedPose
      ? t("visionParentPartValue", {
          part: (selectedPart ?? 0) + 1,
          x: selectedPose.center_px[0].toFixed(1),
          y: selectedPose.center_px[1].toFixed(1),
          angle: degrees(selectedPose.angle_rad).toFixed(1),
        })
      : selectedTool?.parent_ref
        ? t("visionParentPartSaved", {
            x: selectedTool.parent_ref.center_px[0].toFixed(1),
            y: selectedTool.parent_ref.center_px[1].toFixed(1),
            angle: degrees(selectedTool.parent_ref.angle_rad).toFixed(1),
          })
        : null;

  const accessNotice = !enabled && (
    <Alert severity="warning" sx={{ mb: 2 }}>
      {t(
        !ctx.online
          ? "offline"
          : ctx.user.role !== "technician"
            ? "visionReadOnly"
            : "controlRequired",
      )}
    </Alert>
  );

  return (
    <>
      <PageTitle title={t("vision")} subtitle={t("visionHint")} />
      <Alert severity="info" sx={{ mb: 2 }}>
        {t("visionStageNote")}
      </Alert>
      {accessNotice}
      {message && (
        <Alert
          severity={message.severity}
          sx={{ mb: 2 }}
          onClose={() => setMessage(null)}
        >
          {message.text}
        </Alert>
      )}
      <div className="vision-layout">
        <ProcessList
          processes={processes}
          selectedId={selectedId}
          error={listError}
          disabled={!enabled}
          busy={!!busy}
          onNew={newProcess}
          onSelect={selectProcess}
          onRename={openRename}
          onArchive={(process) => void archive(process)}
        />
        {!draft ? (
          <Card title={t("visionNewProcess")}>
            <Typography color="text.secondary">
              {t("visionSelectProcess")}
            </Typography>
          </Card>
        ) : (
          <Card
            title={draft.name || t("visionNewProcess")}
            action={
              <Stack direction="row" gap={1} alignItems="center">
                {draft.dirty && (
                  <Chip
                    size="small"
                    color="warning"
                    label={t("visionUnsaved")}
                  />
                )}
                {draft.id && <Chip size="small" label={`r${draft.revision}`} />}
                <Button
                  variant="contained"
                  startIcon={<Save />}
                  disabled={!canSave}
                  onClick={() => void saveDraft()}
                >
                  {busy === "save" ? t("visionSaving") : t("visionSave")}
                </Button>
              </Stack>
            }
          >
            <div className="vision-editor-grid">
              <aside className="vision-tool-tree">
                <Typography variant="subtitle2">
                  {t("visionToolTree")}
                </Typography>
                <div className="vision-tree">
                  <div className="vision-tree-root">
                    {draft.name || t("visionNewProcess")}
                  </div>
                  <button
                    type="button"
                    className={
                      selectedChild === null
                        ? "vision-tree-item selected"
                        : "vision-tree-item"
                    }
                    onClick={selectLocator}
                  >
                    {t(
                      draft.type === "reader"
                        ? "visionReaderLocator"
                        : draft.type === "blob"
                          ? "visionTypeBlob"
                          : "visionTypeGpm",
                    )}
                  </button>
                  {draft.childTools.map((tool, index) => (
                    <div
                      key={`child-tool-${index}`}
                      className={
                        selectedChild === index
                          ? "vision-tree-row selected"
                          : "vision-tree-row"
                      }
                    >
                      <button
                        type="button"
                        className="vision-tree-button"
                        onClick={() => selectChild(index)}
                        title={tool.name}
                      >
                        {tool.name}
                      </button>
                      <IconButton
                        size="small"
                        disabled={!enabled || !!busy}
                        title={t("visionChildDelete")}
                        onClick={() => deleteChild(index)}
                      >
                        <Delete fontSize="small" />
                      </IconButton>
                    </div>
                  ))}
                  <div className="vision-tree-add">
                    <Button
                      size="small"
                      startIcon={<Add />}
                      disabled={
                        !enabled ||
                        !!busy ||
                        draft.childTools.length >= MAX_CHILD_TOOLS ||
                        (!reader && selectedPart === null)
                      }
                      onClick={() => addChild("edge_pair")}
                    >
                      {t("visionAddEdgePair")}
                    </Button>
                    <Button
                      size="small"
                      startIcon={<Add />}
                      disabled={
                        !enabled ||
                        !!busy ||
                        draft.childTools.length >= MAX_CHILD_TOOLS ||
                        (!reader && selectedPart === null)
                      }
                      onClick={() => addChild("color_sort")}
                    >
                      {t("visionAddColorSort")}
                    </Button>
                    <Button
                      size="small"
                      startIcon={<Add />}
                      disabled={
                        !enabled ||
                        !!busy ||
                        draft.childTools.length >= MAX_CHILD_TOOLS ||
                        (!reader && selectedPart === null)
                      }
                      onClick={() => addChild("barcode_1d")}
                    >
                      {t("visionAddBarcode1d")}
                    </Button>
                    <Button
                      size="small"
                      startIcon={<Add />}
                      disabled={
                        !enabled ||
                        !!busy ||
                        draft.childTools.length >= MAX_CHILD_TOOLS ||
                        (!reader && selectedPart === null)
                      }
                      onClick={() => addChild("barcode_2d")}
                    >
                      {t("visionAddBarcode2d")}
                    </Button>
                  </div>
                  <Typography variant="caption" color="text.secondary">
                    {t("visionChildToolsFull")}
                  </Typography>
                </div>
              </aside>

              <Stack gap={3}>
                <section className="vision-section">
                  <Typography variant="subtitle1">
                    {t("visionParameters")}
                  </Typography>
                  <TextField
                    size="small"
                    label={t("name")}
                    value={draft.name}
                    error={
                      !draft.name.trim() || draft.name.trim().length > 120
                    }
                    helperText={
                      !draft.name.trim()
                        ? t("visionNameRequired")
                        : draft.name.trim().length > 120
                          ? t("INVALID_NAME")
                          : undefined
                    }
                    onChange={(event) =>
                      patchDraft({ name: event.target.value })
                    }
                    sx={{ maxWidth: 420 }}
                  />
                  {selectedTool && selectedChild !== null ? (
                    <ChildToolEditor
                      tool={selectedTool}
                      tools={draft.childTools}
                      disabled={!enabled}
                      busy={!!busy}
                      hasPart={!!selectedPose}
                      readerProcess={reader}
                      partText={parentText}
                      teachArea={teachArea}
                      retrainColor={retrainColor}
                      newColorName={newColorName}
                      onPatch={(patch) => patchChild(selectedChild, patch)}
                      onDelete={() => deleteChild(selectedChild)}
                      onDrawWindow={() => setEditMode("child")}
                      onTeachColor={() => void teachColor()}
                      onRetrainColor={(colorId) =>
                        startRetrainColor(selectedChild, colorId)
                      }
                      onDeleteColor={(colorId) =>
                        deleteColor(selectedChild, colorId)
                      }
                      onNewColorName={setNewColorName}
                    />
                  ) : (
                    <>
                      <LocatorParameters
                        draft={draft}
                        objects={ctx.objects}
                        disabled={!enabled || !!busy}
                        onChange={patchDraft}
                        onTypeChange={changeType}
                      />
                      {!paramsValid && (
                        <Alert severity="error">
                          {t("visionParamsInvalid")}
                        </Alert>
                      )}
                    </>
                  )}
                  {selectedTool &&
                    !childToolNameValid(selectedTool.name) && (
                      <Alert severity="error">
                        {t("visionChildNameInvalid")}
                      </Alert>
                    )}
                </section>

                <section className="vision-section">
                  <Typography variant="subtitle1">
                    {t("visionPlcTitle")}
                  </Typography>
                  <TextField
                    size="small"
                    type="number"
                    label={t("visionProgramNumber")}
                    value={draft.programNumber}
                    disabled={!enabled || !!busy}
                    error={!programNumberOk || !!programNumberError}
                    helperText={
                      programNumberError ||
                      (programNumberOk
                        ? t("visionProgramNumberHint")
                        : t("visionProgramNumberInvalid"))
                    }
                    slotProps={{ htmlInput: { min: 1, max: 99 } }}
                    onChange={(event) => {
                      setProgramNumberError("");
                      patchDraft({ programNumber: event.target.value });
                    }}
                    sx={{ maxWidth: 240 }}
                  />
                  <div>
                    <Typography variant="subtitle2">
                      {t("visionCaptureMode")}
                    </Typography>
                    <ToggleButtonGroup
                      size="small"
                      exclusive
                      value={draft.capture}
                      disabled={!enabled || !!busy}
                      onChange={(_event, value) => {
                        if (value === "inspect_a" || value === "current") {
                          patchDraft({ capture: value });
                        }
                      }}
                    >
                      <ToggleButton value="inspect_a">
                        {t("visionCaptureInspectA")}
                      </ToggleButton>
                      <ToggleButton value="current">
                        {t("visionCaptureCurrent")}
                      </ToggleButton>
                    </ToggleButtonGroup>
                    <Typography variant="caption" color="text.secondary">
                      {t(
                        draft.capture === "current"
                          ? "visionCaptureCurrentHint"
                          : "visionCaptureInspectAHint",
                      )}
                    </Typography>
                  </div>
                </section>

                <section className="vision-section">
                  <div className="vision-image-head">
                    <Typography variant="subtitle1">
                      {t("visionImage")}
                    </Typography>
                    <Stack direction="row" gap={1} flexWrap="wrap">
                      <Button
                        size="small"
                        variant="outlined"
                        startIcon={<PhotoCamera />}
                        disabled={!enabled || !!busy}
                        onClick={() => void capture()}
                      >
                        {busy === "capture"
                          ? t("visionCapturing")
                          : t("visionCapture")}
                      </Button>
                      <Button
                        size="small"
                        variant="outlined"
                        startIcon={<UploadFile />}
                        disabled={!enabled || !!busy}
                        onClick={() => fileInput.current?.click()}
                      >
                        {t("visionLoadImage")}
                      </Button>
                      <input
                        ref={fileInput}
                        type="file"
                        accept="image/png,image/jpeg"
                        style={{ display: "none" }}
                        onChange={(event) => {
                          const file = event.target.files?.[0];
                          event.target.value = "";
                          if (file) void upload(file);
                        }}
                      />
                    </Stack>
                  </div>

                  {!imageReady || !asset ? (
                    <Alert severity="info">{t("visionNoImage")}</Alert>
                  ) : (
                    <>
                      <ToggleButtonGroup
                        size="small"
                        exclusive
                        value={editMode}
                        onChange={(_event, value: EditMode | null) =>
                          setEditMode(value ?? "none")
                        }
                        className="vision-modes"
                      >
                        <ToggleButton value="none" disabled={!!busy}>
                          {t("visionModeNone")}
                        </ToggleButton>
                        {!reader && (
                          <>
                            <ToggleButton value="search" disabled={!!busy}>
                              {t("visionModeSearch")}
                            </ToggleButton>
                            <ToggleButton value="runtime" disabled={!!busy}>
                              {t("visionModeRuntime")}
                            </ToggleButton>
                          </>
                        )}
                        {draft.type === "gpm" ? (
                          <>
                            <ToggleButton value="model" disabled={!!busy}>
                              {t("visionModeModel")}
                            </ToggleButton>
                            <ToggleButton value="train" disabled={!!busy}>
                              {t("visionModeTrain")}
                            </ToggleButton>
                            <ToggleButton value="origin" disabled={!!busy}>
                              {t("visionModeOrigin")}
                            </ToggleButton>
                          </>
                        ) : draft.type === "blob" ? (
                          <ToggleButton value="blob" disabled={!!busy}>
                            {t("visionModeBlob")}
                          </ToggleButton>
                        ) : null}
                        {selectedTool && (
                          <ToggleButton
                            value="child"
                            disabled={
                              !!busy || (!reader && selectedPart === null)
                            }
                          >
                            {t("visionModeChild")}
                          </ToggleButton>
                        )}
                        {selectedTool?.type === "color_sort" && (
                          <ToggleButton value="color" disabled={!!busy}>
                            {t("visionModeColor")}
                          </ToggleButton>
                        )}
                      </ToggleButtonGroup>
                      <Typography variant="caption" color="text.secondary">
                        {t(
                          editMode === "child" &&
                            selectedTool &&
                            isBarcodeType(selectedTool.type)
                            ? "visionBarcodeWindowHint"
                            : MODE_HINTS[editMode],
                        )}
                      </Typography>

                      <VisionImage
                        src={asset.url}
                        imageSize={imageSize}
                        searchWindow={draft.searchWindow}
                        runtimeMasks={draft.runtimeMask}
                        trainingMask={trainingMask}
                        modelWindow={modelWindow}
                        childWindow={selectedTool?.window ?? null}
                        childType={selectedTool?.type ?? null}
                        colorArea={teachArea}
                        originPx={originPx}
                        seedPx={seedPx}
                        result={result}
                        selectedPart={selectedPart}
                        mode={editMode}
                        disabled={!enabled || !!busy}
                        onImageSize={(size) => setImageSize(size)}
                        onSearchWindow={(rect: Rect) =>
                          patchDraft({ searchWindow: rect })
                        }
                        onRuntimeMasks={(rects: Rect[]) =>
                          patchDraft({ runtimeMask: rects })
                        }
                        onTrainingMask={(rects: Rect[]) =>
                          setTrainingMask(rects)
                        }
                        onModelWindow={updateModelWindow}
                        onChildWindow={updateChildWindow}
                        onColorArea={(window) =>
                          setTeachArea(
                            window ? roundWindow(window) : null,
                          )
                        }
                        onOrigin={(point: Point | null) => setOriginPx(point)}
                        onSeed={(point: Point) => setSeedPx(point)}
                        onSelectPart={selectPart}
                      />

                      <div className="vision-legend">
                        {reader ? (
                          <span>
                            <span className="vision-swatch vision-swatch-child" />
                            {t("visionLegendChild")}
                          </span>
                        ) : (
                          <>
                            <span>
                              <span className="vision-swatch vision-swatch-window" />
                              {t("visionLegendWindow")}
                            </span>
                            <span>
                              <span className="vision-swatch vision-swatch-runtime" />
                              {t("visionLegendRuntime")}
                            </span>
                          </>
                        )}
                        {draft.type === "gpm" && (
                          <>
                            <span>
                              <span className="vision-swatch vision-swatch-model" />
                              {t("visionLegendModel")}
                            </span>
                            <span>
                              <span className="vision-swatch vision-swatch-train" />
                              {t("visionLegendTrain")}
                            </span>
                          </>
                        )}
                      </div>

                      {draft.type === "gpm" ? (
                        <Stack gap={1.5}>
                          <Typography variant="subtitle2">
                            {t("visionModelWindow")}
                          </Typography>
                          {draft.trained?.points && !modelWindow && (
                            <Typography
                              variant="caption"
                              color="text.secondary"
                            >
                              {t("visionRetrainHint", {
                                points: Number(draft.trained.points) || 0,
                              })}
                            </Typography>
                          )}
                          {modelWindow ? (
                            <div className="vision-model-fields">
                              <NumberInput
                                label={t("visionCenterX")}
                                value={modelWindow.center_px[0]}
                                min={0}
                                max={modelMaxX}
                                step={0.1}
                                disabled={!enabled || !!busy}
                                onChange={(value) =>
                                  updateModelWindow({
                                    ...modelWindow,
                                    center_px: [value, modelWindow.center_px[1]],
                                  })
                                }
                              />
                              <NumberInput
                                label={t("visionCenterY")}
                                value={modelWindow.center_px[1]}
                                min={0}
                                max={modelMaxY}
                                step={0.1}
                                disabled={!enabled || !!busy}
                                onChange={(value) =>
                                  updateModelWindow({
                                    ...modelWindow,
                                    center_px: [modelWindow.center_px[0], value],
                                  })
                                }
                              />
                              <NumberInput
                                label={t("visionModelWidth")}
                                value={modelWindow.size_px[0]}
                                min={1}
                                max={modelMaxX}
                                step={0.1}
                                disabled={!enabled || !!busy}
                                onChange={(value) =>
                                  updateModelWindow({
                                    ...modelWindow,
                                    size_px: [value, modelWindow.size_px[1]],
                                  })
                                }
                              />
                              <NumberInput
                                label={t("visionModelHeight")}
                                value={modelWindow.size_px[1]}
                                min={1}
                                max={modelMaxY}
                                step={0.1}
                                disabled={!enabled || !!busy}
                                onChange={(value) =>
                                  updateModelWindow({
                                    ...modelWindow,
                                    size_px: [modelWindow.size_px[0], value],
                                  })
                                }
                              />
                              <NumberInput
                                label={t("visionModelAngle")}
                                value={
                                  Math.round(
                                    degrees(modelWindow.angle_rad) * 10,
                                  ) / 10
                                }
                                min={-180}
                                max={180}
                                step={0.1}
                                disabled={!enabled || !!busy}
                                onChange={(value) =>
                                  updateModelWindow({
                                    ...modelWindow,
                                    angle_rad: radians(value),
                                  })
                                }
                              />
                              <Stack
                                direction="row"
                                gap={1}
                                flexWrap="wrap"
                                alignItems="center"
                              >
                                <Button
                                  size="small"
                                  disabled={!enabled || !!busy}
                                  onClick={() => rotateModel(-5)}
                                >
                                  {t("visionRotateMinus")}
                                </Button>
                                <Button
                                  size="small"
                                  disabled={!enabled || !!busy}
                                  onClick={() => rotateModel(5)}
                                >
                                  {t("visionRotatePlus")}
                                </Button>
                              </Stack>
                              <Typography variant="caption" color="text.secondary">
                                {t("visionOrigin")}:{" "}
                                {originPx
                                  ? `${originPx[0].toFixed(0)}, ${originPx[1].toFixed(0)} px`
                                  : t("visionOriginDefault")}
                              </Typography>
                              <Stack direction="row" gap={1} flexWrap="wrap">
                                <Button
                                  size="small"
                                  variant="outlined"
                                  disabled={!enabled || !!busy}
                                  onClick={() =>
                                    setOriginPx(modelWindow.center_px)
                                  }
                                >
                                  {t("visionOriginUseCenter")}
                                </Button>
                                <Button
                                  size="small"
                                  variant="outlined"
                                  disabled={!enabled || !!busy || !originPx}
                                  onClick={() => setOriginPx(null)}
                                >
                                  {t("visionOriginClear")}
                                </Button>
                              </Stack>
                            </div>
                          ) : (
                            <Alert severity="info">
                              {t("visionModelWindowEmpty")}
                            </Alert>
                          )}
                        </Stack>
                      ) : reader ? (
                        <Typography variant="caption" color="text.secondary">
                          {t("visionReaderWindowHint")}
                        </Typography>
                      ) : (
                        <Typography variant="caption" color="text.secondary">
                          {seedPx
                            ? t("visionSeedValue", {
                                x: seedPx[0].toFixed(0),
                                y: seedPx[1].toFixed(0),
                              })
                            : t("visionSeedEmpty")}
                        </Typography>
                      )}

                      {!reader && (
                        <div className="vision-mask-lists">
                          <div className="vision-mask-list">
                          <Typography variant="caption" color="text.secondary">
                            {t("visionRuntimeMasks")} (
                            {draft.runtimeMask.length})
                          </Typography>
                          <Typography
                            variant="caption"
                            color="text.secondary"
                          >
                            {t("visionRuntimeMaskExplain")}
                          </Typography>
                          {!draft.runtimeMask.length ? (
                            <Typography variant="caption" color="text.secondary">
                              {t("visionNoMasks")}
                            </Typography>
                          ) : (
                            draft.runtimeMask.map((mask, index) => (
                              <div
                                key={`runtime-mask-${index}`}
                                className="vision-mask-row"
                              >
                                <span>
                                  {mask.map((value) => value.toFixed(3)).join(", ")}
                                </span>
                                <IconButton
                                  size="small"
                                  disabled={!enabled || !!busy}
                                  title={t("visionDeleteMask")}
                                  onClick={() => removeRuntimeMask(index)}
                                >
                                  <Delete fontSize="small" />
                                </IconButton>
                              </div>
                            ))
                          )}
                        </div>
                        {draft.type === "gpm" && (
                          <div className="vision-mask-list">
                            <Typography
                              variant="caption"
                              color="text.secondary"
                            >
                              {t("visionTrainingMasks")} (
                              {trainingMask.length})
                            </Typography>
                            <Typography
                              variant="caption"
                              color="text.secondary"
                            >
                              {t("visionTrainingMaskExplain")}
                            </Typography>
                            {!trainingMask.length ? (
                              <Typography
                                variant="caption"
                                color="text.secondary"
                              >
                                {t("visionNoMasks")}
                              </Typography>
                            ) : (
                              trainingMask.map((mask, index) => (
                                <div
                                  key={`training-mask-${index}`}
                                  className="vision-mask-row"
                                >
                                  <span>
                                    {mask.map((value) => value.toFixed(0)).join(", ")}
                                  </span>
                                  <IconButton
                                    size="small"
                                    disabled={!enabled || !!busy}
                                    title={t("visionDeleteMask")}
                                    onClick={() => removeTrainingMask(index)}
                                  >
                                    <Delete fontSize="small" />
                                  </IconButton>
                                </div>
                              ))
                            )}
                          </div>
                        )}
                        </div>
                      )}

                      <Stack direction="row" gap={1} flexWrap="wrap">
                        {!reader && (
                          <Button
                            variant="contained"
                            startIcon={<PlayArrow />}
                            disabled={!canTeach}
                            onClick={() => void teach()}
                          >
                            {busy === "teach"
                              ? t("visionTeaching")
                              : t("visionTeach")}
                          </Button>
                        )}
                        <Button
                          variant="outlined"
                          startIcon={<Search />}
                          disabled={!canFind}
                          onClick={() => void find()}
                        >
                          {busy === "test"
                            ? t("visionFinding")
                            : t("visionFind")}
                        </Button>
                      </Stack>
                      {!draft.id && (
                        <Typography variant="caption" color="warning.main">
                          {t(
                            reader
                              ? "visionSaveBeforeFind"
                              : "visionTeachNeedsSave",
                          )}
                        </Typography>
                      )}
                      {draft.dirty && (
                        <Typography variant="caption" color="warning.main">
                          {t("visionSaveToApply")}
                        </Typography>
                      )}
                      {draft.type === "gpm" && !draft.trained && (
                        <Typography variant="caption" color="warning.main">
                          {t("VISION_PROCESS_NOT_TRAINED")}
                        </Typography>
                      )}
                      {selectedTool && !draft.id && (
                        <Typography variant="caption" color="warning.main">
                          {t("visionChildNeedsSave")}
                        </Typography>
                      )}
                      <Typography variant="caption" color="text.secondary">
                        {t(reader ? "visionReaderFindHint" : "visionTeachHint")}
                      </Typography>
                    </>
                  )}
                </section>

                <section className="vision-section">
                  <Typography variant="subtitle1">
                    {t("visionJudgment")}
                  </Typography>
                  <JudgmentEditor
                    draft={draft}
                    disabled={!enabled || !!busy}
                    onChange={patchDraft}
                  />
                </section>

                <section className="vision-section">
                  <Typography variant="subtitle1">
                    {t("visionResultTitle")}
                  </Typography>
                  <VisionResults
                    result={result}
                    basePositions={basePositions}
                    childTools={draft.childTools}
                    selectedPart={selectedPart}
                    onSelectPart={selectPart}
                  />
                </section>
              </Stack>
            </div>
          </Card>
        )}
      </div>

      <Dialog
        open={!!renameTarget}
        onClose={() => setRenameTarget(null)}
        fullWidth
        maxWidth="xs"
      >
        <DialogTitle>{t("visionRenameTitle")}</DialogTitle>
        <DialogContent>
          <TextField
            autoFocus
            fullWidth
            size="small"
            label={t("name")}
            value={renameName}
            onChange={(event) => setRenameName(event.target.value)}
            sx={{ mt: 1 }}
          />
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setRenameTarget(null)}>{t("cancel")}</Button>
          <Button
            variant="contained"
            disabled={!enabled || busy === "rename" || !renameName.trim()}
            onClick={() => void submitRename()}
          >
            {t("visionRenameSave")}
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
}
