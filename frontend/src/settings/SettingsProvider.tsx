import { createContext, useContext, useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  MenuItem,
  Stack,
  TextField,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "../api";
import type { Context } from "../App";
import { metresFromMm } from "../units";
import {
  cameraDraftFromProfile,
  cameraSettingsFromDraft,
  emptyCameraDraft,
  lightToleranceFromDraft,
  type CameraDraft,
} from "./cameraFields";
import {
  OPCUA_LIMITS,
  emptyOpcuaDraft,
  ipv4Valid,
  opcuaDraftFromSettings,
  opcuaPortValid,
  opcuaUsernameValid,
  type OpcuaDraft,
} from "./outputFields";

// The settings page is split into tabs. All state that the tabs share, and all
// actions they start, live in this provider so that switching tabs loses no
// unsaved input and one reload refreshes every tab.
export type SettingsTabId =
  | "workstation"
  | "tool"
  | "camera"
  | "calibration"
  | "cellPoses"
  | "tests"
  | "system"
  | "outputs";

export const settingsTabIds: SettingsTabId[] = [
  "workstation",
  "tool",
  "camera",
  "calibration",
  "cellPoses",
  "tests",
  "system",
  "outputs",
];

// Tabs that contain commissioning work and stay hidden from operators.
export const technicianSettingsTabs: SettingsTabId[] = [
  "tool",
  "calibration",
  "cellPoses",
  "tests",
];

export const settingsTabStorageKey = "rp-settings-tab";

export const commissioningSkills = [
  "inspect_a",
  "inspect_b",
  "approach_pick",
  "pick",
  "retreat",
  "move_above_b",
  "drop",
  "safe_home",
  "hold",
  "stop",
];

// The dictionaries OpenCV defines for ArUco markers
// (cv2.aruco.DICT_*; robot_planner/charuco_worker.py looks the name up with
// `getattr(cv2.aruco, dictionary_name)`). The board select offers these names,
// while a value loaded from elsewhere that is not in the list is kept and
// shown unchanged instead of being replaced.
export const charucoDictionaries = [
  "DICT_4X4_50",
  "DICT_4X4_100",
  "DICT_4X4_250",
  "DICT_4X4_1000",
  "DICT_5X5_50",
  "DICT_5X5_100",
  "DICT_5X5_250",
  "DICT_5X5_1000",
  "DICT_6X6_50",
  "DICT_6X6_100",
  "DICT_6X6_250",
  "DICT_6X6_1000",
  "DICT_7X7_50",
  "DICT_7X7_100",
  "DICT_7X7_250",
  "DICT_7X7_1000",
  "DICT_ARUCO_ORIGINAL",
  "DICT_APRILTAG_16h5",
  "DICT_APRILTAG_25h9",
  "DICT_APRILTAG_36h10",
  "DICT_APRILTAG_36h11",
];

// The pattern cell of the printed board is a 6x6 marker, so 250 markers is the
// dictionary the operator starts from.
export const defaultCharucoDictionary = "DICT_6X6_250";

// Cell pose form state. Detection-region values are kept as text so that a
// stored value the user did not edit is sent back byte for byte; joint
// positions are kept as the stored radians and only displayed in degrees.
export type CellDetectionRegion = [string, string, string, string];
export type CellPoseKey = "inspect_a" | "inspect_b" | "safe_home" | "above_b";
// The controller skill that moves the robot to each pose. `above_b` is the
// profile's name for the controller's `move_above_b`.
export const cellPoseSkills: Record<CellPoseKey, string> = {
  inspect_a: "inspect_a",
  inspect_b: "inspect_b",
  safe_home: "safe_home",
  above_b: "move_above_b",
};
export const cellPoseLabels: Record<CellPoseKey, string> = {
  inspect_a: "inspectA",
  inspect_b: "inspectB",
  safe_home: "safeHome",
  above_b: "aboveB",
};
export type CellPoseDraft = {
  joint_positions: number[];
  detection_region: CellDetectionRegion;
};
export type CellDraft = {
  id: string;
  base_revision: number | null;
  name: string;
  inspect_a: CellPoseDraft;
  inspect_b: CellPoseDraft;
  safe_home: number[];
  above_b: number[];
};

const regionDraft = (value: any): CellDetectionRegion => {
  const source = Array.isArray(value) ? value : [];
  return [0, 1, 2, 3].map((index) =>
    typeof source[index] === "number" ? String(source[index]) : "",
  ) as CellDetectionRegion;
};

export const emptyCellDraft = (jointCount = 6): CellDraft => {
  const zeros = () => Array.from({ length: jointCount }, () => 0);
  const defaultRegion = () => regionDraft([0.05, 0.05, 0.9, 0.9]);
  return {
    id: "",
    base_revision: null,
    name: "",
    inspect_a: { joint_positions: zeros(), detection_region: defaultRegion() },
    inspect_b: { joint_positions: zeros(), detection_region: defaultRegion() },
    safe_home: zeros(),
    above_b: zeros(),
  };
};

const cellDraftFromProfile = (profile: any): CellDraft => {
  const pose = (value: any): CellPoseDraft => ({
    joint_positions: Array.isArray(value?.joint_positions)
      ? [...value.joint_positions]
      : [],
    detection_region: regionDraft(value?.detection_region),
  });
  return {
    id: profile?.id ?? "",
    base_revision: typeof profile?.revision === "number" ? profile.revision : null,
    name: profile?.name ?? "",
    inspect_a: pose(profile?.inspect_a),
    inspect_b: pose(profile?.inspect_b),
    safe_home: Array.isArray(profile?.safe_home) ? [...profile.safe_home] : [],
    above_b: Array.isArray(profile?.above_b) ? [...profile.above_b] : [],
  };
};

type MessageSeverity = "info" | "success" | "error";
type SettingsMessage = { text: string; severity: MessageSeverity };
type SettingsMessages = Partial<Record<SettingsTabId, SettingsMessage>>;

// The ranges the server enforces in `motion.speeds.save`
// (robot_planner/core.py, MOTION_SPEED_LIMITS): travel speed and global speed
// are percentages, the vertical speed is mm/s, and all three are whole numbers.
export const motionSpeedLimits = {
  jointPercent: { min: 5, max: 100 },
  linearMmS: { min: 5, max: 400 },
  overridePercent: { min: 5, max: 100 },
} as const;

export type MotionSpeeds = {
  jointPercent: string;
  linearMmS: string;
  overridePercent: string;
};

// The field's number when it holds a whole number inside its range, else null.
export const motionSpeedValue = (
  key: keyof MotionSpeeds,
  text: string,
): number | null => {
  const value = Number(text.trim());
  const { min, max } = motionSpeedLimits[key];
  return Number.isInteger(value) && value >= min && value <= max ? value : null;
};

export const motionSpeedsValid = (speeds: MotionSpeeds): boolean =>
  (Object.keys(motionSpeedLimits) as (keyof MotionSpeeds)[]).every(
    (key) => motionSpeedValue(key, speeds[key]) !== null,
  );

// The shortest board that can be held in view while the robot carries the
// camera; the solver accepts between 5 and 100 observations.
export const CALIBRATION_MINIMUM_OBSERVATIONS = 5;

// What the detector saw in one calibration capture, for the picture in the
// calibration tab. This never becomes part of the observations the solver
// reads: the tab asks for the observation keys alone.
export type CharucoPreview = {
  asset_id: string;
  url: string;
  passed: boolean;
  error: string | null;
  corner_count: number | null;
  reprojection_rms_px: number | null;
  marker_count: number;
  corners_px: [number, number][];
  marker_corners_px: [number, number][][];
  image_size: [number, number] | null;
};

// One stored observation, shown as a row above the JSON field. Only the keys
// the solver reads are listed; the stored JSON may hold more.
export type CalibrationObservation = {
  corner_count?: number;
  reprojection_rms_px?: number;
  asset_id?: string | null;
};

export const assetImageUrl = (assetId: string) =>
  `/api/v1/assets/${encodeURIComponent(assetId)}`;

// The camera model of one capture, used in the calibration profile name. The
// server answers `camera.model`; for a capture from the older worker it fills
// the model from that worker's `device` field (api.py, capture_camera).
const captureCameraModel = (asset: any): string | null => {
  const model = asset?.camera?.model;
  if (typeof model !== "string") return null;
  const trimmed = model.trim();
  return trimmed ? trimmed : null;
};

// The calibration profile name when no capture reports its camera model.
const defaultCalibrationName = "Camera eye-in-hand";

type SettingsValue = {
  ctx: Context;
  tech: boolean;
  enabled: boolean;
  controller: any;
  // Stations and users dialogs.
  openStationForm: () => void;
  openUserForm: () => void;
  // Profiles loaded together and refreshed together.
  tools: any[];
  calibrations: any[];
  cells: any[];
  load: () => Promise<void>;
  // Per-tab messages: an action reports in the tab where it was started.
  messages: SettingsMessages;
  showMessage: (
    tab: SettingsTabId,
    text: string,
    severity?: MessageSeverity,
  ) => void;
  // Controller test readback.
  controllerResult: any;
  testController: () => Promise<void>;
  // Workstation profiles: archive, restore and permanent deletion. The server
  // refuses the active one (WORKSTATION_ACTIVE), and the tab shows that code.
  archiveStation: (id: string) => Promise<void>;
  restoreStation: (id: string) => Promise<void>;
  deleteStation: (id: string) => Promise<void>;
  // Tool profile.
  tool: any;
  setTool: (value: any) => void;
  // "" = not verified, "operator_confirmed" or "controller_readback".
  toolVerification: string;
  setToolVerification: (value: string) => void;
  pickDepthMm: string;
  setPickDepthMm: (value: string) => void;
  isVacuum: boolean;
  saveTool: () => Promise<void>;
  activateToolForSimulation: () => Promise<void>;
  // Camera profile and light reference.
  camera: CameraDraft;
  setCamera: (value: CameraDraft) => void;
  cameraProfiles: any[];
  cameraProfileId: string;
  selectCameraProfile: (id: string) => void;
  cameraSaved: any;
  cameraCapture: any;
  cameraBusy: boolean;
  testCameraCapture: () => Promise<void>;
  saveCameraProfile: () => Promise<void>;
  saveCameraReference: () => Promise<void>;
  removeCameraReference: () => Promise<void>;
  attachCameraProfile: () => Promise<void>;
  // Hand-eye calibration.
  board: any;
  setBoard: (value: any) => void;
  observations: string;
  setObservations: (value: string) => void;
  calibrationPreview: CharucoPreview | null;
  calibrationBusy: boolean;
  previewCalibrationCapture: () => Promise<void>;
  removeCalibrationObservation: (index: number) => void;
  translationLimitMm: string;
  setTranslationLimitMm: (value: string) => void;
  rotationLimitDeg: string;
  setRotationLimitDeg: (value: string) => void;
  captureCalibrationObservation: () => Promise<void>;
  solveCalibration: () => Promise<void>;
  // Cell poses and the controller binding.
  cell: CellDraft;
  setCell: (value: CellDraft) => void;
  cellProfileId: string;
  selectCellProfile: (id: string) => void;
  newCellProfile: () => void;
  cellUseCurrentPose: (key: CellPoseKey) => void;
  cellVerified: boolean;
  setCellVerified: (value: boolean) => void;
  poseEvidenceText: string;
  setPoseEvidenceText: (value: string) => void;
  bindingResult: any;
  captureReferencePose: () => Promise<void>;
  validateBinding: () => Promise<void>;
  saveCell: () => Promise<void>;
  attachProfiles: () => Promise<void>;
  // The arrival at a taught pose against the cell profile, and adopting it.
  poseCheck: any;
  moveToPose: (key: CellPoseKey) => Promise<void>;
  adoptPose: (key: CellPoseKey) => Promise<void>;
  // Skill acceptance. The commissioning checklist was removed from the
  // interface in T-064; the server command `commissioning.complete` stays.
  skillParamsText: string;
  setSkillParamsText: (value: string) => void;
  // The approach of `approach_pick`, shown in millimetres. An empty field
  // leaves `approach_m` as the JSON holds it.
  skillApproachMm: string;
  setSkillApproachMm: (value: string) => void;
  skillBusy: boolean;
  runSkill: (skill: string) => Promise<void>;
  // Robot models.
  modelBusy: boolean;
  importModel: (file?: File) => Promise<void>;
  useModelInSimulation: (record: any) => Promise<void>;
  validateModel: (record: any) => Promise<void>;
  // Stage 4 OPC UA outputs (docs/VISION_TOOLS.md, "B").
  opcua: OpcuaDraft;
  setOpcua: (value: OpcuaDraft) => void;
  opcuaBusy: boolean;
  saveOpcua: () => Promise<void>;
};

const SettingsContext = createContext<SettingsValue | null>(null);

export function useSettings(): SettingsValue {
  const value = useContext(SettingsContext);
  if (!value) throw new Error("useSettings must be used inside SettingsProvider");
  return value;
}

export function TabMessage({ tab }: { tab: SettingsTabId }) {
  const settings = useSettings();
  const message = settings.messages[tab];
  if (!message) return null;
  return (
    <Alert severity={message.severity} sx={{ mb: 2 }}>
      {message.text}
    </Alert>
  );
}

export function SettingsProvider({
  ctx,
  children,
}: {
  ctx: Context;
  children: any;
}) {
  const { t } = useTranslation();
  const [form, setForm] = useState<any>(null);
  const [messages, setMessages] = useState<SettingsMessages>({});
  const [tools, setTools] = useState<any[]>([]);
  const [calibrations, setCalibrations] = useState<any[]>([]);
  const [cells, setCells] = useState<any[]>([]);
  const [cameraProfiles, setCameraProfiles] = useState<any[]>([]);
  const [controllerResult, setControllerResult] = useState<any>(null);
  const [tool, setTool] = useState<any>({
    id: "estun-tool-2",
    name: "ESTUN Tool 2",
    controller_tool_id: 2,
    tcp_frame: "flange",
    gripper_control_mode: "single_output",
    open_output: "",
    close_output: "",
    control_output: 10,
    // DO[10] is active low, so the vacuum is ON at level 0 and OFF at level 1.
    open_level: 1,
    closed_level: 0,
    open_input: "",
    closed_input: "",
    settle_s: 0.3,
    timeout_s: 3,
    tcp_mm_deg: [5.924235, -45.478601, 162.041318, 0, 0, 0],
  });
  const [observations, setObservations] = useState("[]");
  const [calibrationPreview, setCalibrationPreview] =
    useState<CharucoPreview | null>(null);
  const [calibrationBusy, setCalibrationBusy] = useState(false);
  const calibrationRequestActive = useRef(false);
  // The camera model of the latest successful calibration capture, or null
  // when that capture did not say which model took it.
  const calibrationCameraModel = useRef<string | null>(null);
  const [translationLimitMm, setTranslationLimitMm] = useState("2");
  const [rotationLimitDeg, setRotationLimitDeg] = useState("0.5");
  // The board the operator typed last is remembered in this browser, so the
  // measured lengths need not be typed again after every page load
  // (2026-10-27).
  const [board, setBoardState] = useState<any>(() => {
    const empty = {
      squares_x: 5,
      squares_y: 7,
      // Kept as the text of the millimetre field; boardParams() converts the
      // measured lengths to the metres the detector expects.
      square_length_mm: "",
      marker_length_mm: "",
      dictionary: defaultCharucoDictionary,
    };
    try {
      const saved = JSON.parse(localStorage.getItem("rp-charuco-board") || "null");
      return saved && typeof saved === "object" ? { ...empty, ...saved } : empty;
    } catch {
      return empty;
    }
  });
  const setBoard = (value: any) => {
    setBoardState(value);
    try {
      localStorage.setItem("rp-charuco-board", JSON.stringify(value));
    } catch {
      // Only the remembered value is lost.
    }
  };
  const [cell, setCell] = useState<CellDraft>(() =>
    emptyCellDraft(
      ctx.state.robot_model?.manifest?.joints?.length ||
        ctx.state.joints?.length ||
        6,
    ),
  );
  const [cellProfileId, setCellProfileId] = useState("");
  const [poseEvidenceText, setPoseEvidenceText] = useState("[]");
  const [bindingResult, setBindingResult] = useState<any>(null);
  const [skillParamsText, setSkillParamsText] = useState("{}");
  const [skillApproachMm, setSkillApproachMm] = useState("");
  const [toolVerification, setToolVerification] = useState("");
  const [pickDepthMm, setPickDepthMm] = useState("3");
  const [camera, setCamera] = useState<CameraDraft>(() =>
    emptyCameraDraft(t("cameraProfileDefaultName")),
  );
  const [cameraProfileId, setCameraProfileId] = useState("");
  const [cameraSaved, setCameraSaved] = useState<any>(null);
  const [cameraCapture, setCameraCapture] = useState<any>(null);
  const [cameraBusy, setCameraBusy] = useState(false);
  const [cellVerified, setCellVerified] = useState(false);
  const skillRequestActive = useRef(false);
  // The revision the camera and tool tabs send with a command. ctx.command
  // keeps its own copy; these tabs send their command themselves so that a
  // refused command can be reported with its translated code in the tab.
  const revisionRef = useRef(0);
  const cameraInitialized = useRef(false);
  const cellInitialized = useRef(false);
  const [skillBusy, setSkillBusy] = useState(false);
  const [modelBusy, setModelBusy] = useState(false);
  // Stage 4 outputs. The saved OPC UA settings come from the state; the form is
  // reset only when the saved values change, so an unsaved edit survives a
  // state refresh. The password is never returned, so it starts empty.
  const [opcua, setOpcua] = useState<OpcuaDraft>(emptyOpcuaDraft);
  const [opcuaBusy, setOpcuaBusy] = useState(false);
  const opcuaSaved = ctx.state.opcua_settings;
  const opcuaSavedKey = opcuaSaved
    ? [
        opcuaSaved.enabled,
        opcuaSaved.host,
        opcuaSaved.port,
        opcuaSaved.username,
        opcuaSaved.password_set,
      ].join("|")
    : "";
  const isVacuum = tool.id === "estun-tool-2";
  const tech = ctx.user.role === "technician";
  const enabled = tech && ctx.online && ctx.state.control?.owned;
  const controller = ctx.state.controller || {};

  const showMessage = (
    tab: SettingsTabId,
    text: string,
    severity: MessageSeverity = "info",
  ) => {
    setMessages((current) => ({ ...current, [tab]: { text, severity } }));
  };
  const clearMessage = (tab: SettingsTabId) => {
    setMessages((current) => {
      const next = { ...current };
      delete next[tab];
      return next;
    });
  };

  const parseJson = (text: string, tab: SettingsTabId) => {
    try {
      return JSON.parse(text);
    } catch {
      showMessage(tab, t("invalidJson"));
      return null;
    }
  };

  // The shared codes the global message already maps, so a refused command
  // reads the same in the tab as it does at the top of the page. Every other
  // code is shown with its own translation, or as the raw code.
  const commandErrorText = (code: string) => {
    const shared: Record<string, string> = {
      WORKSTATION_BUSY: "busy",
      STALE_STATE: "stale",
      STALE_PROFILE: "stale",
      CONTROL_REQUIRED: "controlRequired",
      TECHNICIAN_CONTROL_REQUIRED: "techRequired",
    };
    return t(shared[code] ?? code, {
      defaultValue: `${t("error")} ${code}`,
    });
  };

  // ctx.command reports a refused command only through the global message,
  // which shows the raw code for the camera and tool codes. The camera and
  // tool tabs report the refusal in their own area with the translated code,
  // so they send the command here and read the revision back themselves.
  const commandInTab = async (
    tab: SettingsTabId,
    action: string,
    params: any,
  ) => {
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
      showMessage(tab, commandErrorText((error as Error).message), "error");
      try {
        const state = await api("/state");
        revisionRef.current = state?.revision ?? revisionRef.current;
      } catch {
        // Keep the last known revision; the next command reports STALE_STATE.
      }
      return null;
    }
  };

  const load = async () => {
    const [toolValues, calibrationValues, cellValues, cameraValues] =
      await Promise.all([
        api("/profiles/tools"),
        api("/profiles/calibrations"),
        api("/profiles/cells"),
        api("/profiles/cameras"),
      ]);
    setTools(toolValues);
    const toolTwo = toolValues.find((value: any) => value.id === "estun-tool-2");
    if (toolTwo) {
      // Values loaded from a saved profile are shown as saved.
      setTool({
        ...toolTwo,
        base_revision: toolTwo.revision,
        open_output: toolTwo.open_output ?? "",
        close_output: toolTwo.close_output ?? "",
        gripper_control_mode: toolTwo.gripper_control_mode ?? (toolTwo.open_output == null && toolTwo.close_output == null ? "single_output" : "dual_output"),
        control_output: toolTwo.control_output ?? 10,
        open_level: toolTwo.open_level ?? 0,
        closed_level: toolTwo.closed_level ?? 1,
        open_input: toolTwo.open_input ?? "",
        closed_input: toolTwo.closed_input ?? "",
      });
      setToolVerification(
        toolTwo.status === "verified"
          ? // A profile saved before the verification field existed was
            // verified from the controller readback.
            toolTwo.verification ?? "controller_readback"
          : "",
      );
      setPickDepthMm(String(toolTwo.pick_depth_mm ?? 3));
    }
    setCalibrations(calibrationValues);
    const latestCalibration = calibrationValues.at(-1);
    if (latestCalibration) {
      setTranslationLimitMm(String((latestCalibration.translation_limit_m ?? 0.002) * 1000));
      setRotationLimitDeg(String(latestCalibration.rotation_limit_deg ?? 0.5));
    }
    setCells(cellValues);
    setCameraProfiles(cameraValues);
  };
  useEffect(() => {
    // The camera tab is visible to operators too, so the profile lists are
    // loaded for everyone; the buttons that change something stay disabled.
    void load();
  }, []);
  useEffect(() => {
    revisionRef.current = ctx.state?.revision ?? 0;
  }, [ctx.state?.revision]);
  useEffect(() => {
    if (!opcuaSaved) return;
    setOpcua(opcuaDraftFromSettings(opcuaSaved));
  }, [opcuaSavedKey]);
  useEffect(() => {
    // Show the attached camera profile in the form once, so the operator does
    // not have to remember which revision the workstation uses.
    if (cameraInitialized.current || !cameraProfiles.length) return;
    const attached = cameraProfiles.find(
      (value: any) => value.id === ctx.state.workstation?.camera_profile_id,
    );
    const selected = attached ?? cameraProfiles.at(-1);
    if (!selected) return;
    cameraInitialized.current = true;
    setCameraProfileId(selected.id);
    setCameraSaved(selected);
    setCamera(cameraDraftFromProfile(selected, t("cameraProfileDefaultName")));
  }, [cameraProfiles]);
  // ---- Cell poses --------------------------------------------------------

  const currentJointPositions = (): number[] | null => {
    const positions =
      ctx.state.controller_joint_state?.positions || ctx.state.joints;
    return Array.isArray(positions) && positions.length ? [...positions] : null;
  };
  const jointCount = () =>
    ctx.state.robot_model?.manifest?.joints?.length ||
    ctx.state.joints?.length ||
    6;
  const newCellDraft = (): CellDraft => {
    const draft = emptyCellDraft(jointCount());
    const positions = currentJointPositions();
    if (!positions) return draft;
    return {
      ...draft,
      inspect_a: { ...draft.inspect_a, joint_positions: positions },
      inspect_b: { ...draft.inspect_b, joint_positions: positions },
      safe_home: positions,
      above_b: positions,
    };
  };
  const selectCellProfile = (id: string) => {
    if (id === "") {
      setCell(newCellDraft());
      setCellProfileId("");
      setCellVerified(false);
      return;
    }
    const profile = cells.find((value: any) => value.id === id);
    if (!profile) return;
    setCell(cellDraftFromProfile(profile));
    setCellProfileId(profile.id);
    // The form shows the stored status, so a save without touching the
    // checkbox keeps the profile as verified or as a draft.
    setCellVerified(profile.status === "verified");
  };
  const newCellProfile = () => {
    setCell(newCellDraft());
    setCellProfileId("");
    setCellVerified(false);
  };
  const cellUseCurrentPose = (key: CellPoseKey) => {
    const positions = currentJointPositions();
    if (!positions) return;
    setCell((current) => {
      if (key === "safe_home") return { ...current, safe_home: positions };
      if (key === "above_b") return { ...current, above_b: positions };
      if (key === "inspect_a") {
        return {
          ...current,
          inspect_a: { ...current.inspect_a, joint_positions: positions },
        };
      }
      return {
        ...current,
        inspect_b: { ...current.inspect_b, joint_positions: positions },
      };
    });
  };
  useEffect(() => {
    // Preselect the verified profile the workstation uses; otherwise the
    // verified profile with the highest revision. A profile carries no
    // creation time, so the revision is the closest thing to "newest".
    if (cellInitialized.current || !cells.length) return;
    cellInitialized.current = true;
    const verified = cells.filter((value: any) => value.status === "verified");
    const attached = verified.find(
      (value: any) => value.id === ctx.state.workstation?.cell_profile_id,
    );
    const pool = verified.length ? verified : cells;
    const selected =
      attached ??
      [...pool].sort(
        (a: any, b: any) => (b.revision ?? 0) - (a.revision ?? 0),
      )[0];
    if (selected) selectCellProfile(selected.id);
  }, [cells]);
  useEffect(() => {
    if (!tech) return;
    setPoseEvidenceText(
      JSON.stringify(ctx.state.commissioning_evidence?.poses || [], null, 2),
    );
    setBindingResult(ctx.state.commissioning_evidence?.binding || null);
  }, [
    ctx.state.workstation.id,
    ctx.state.commissioning_evidence?.poses?.length,
    ctx.state.commissioning_evidence?.binding?.status,
  ]);

  const openStationForm = () =>
    setForm({
      type: "station",
      name: "",
      adapter: "simulation",
      model: "synthetic-model-v1",
      robot_model_id: "",
      robot_model_version: "",
      controller_binding: "simulation",
      calibration: "synthetic-calibration-v1",
      tool: "synthetic-gripper",
      controller: {
        host: "192.168.6.63",
        socket_peer_ip: "192.168.6.68",
        command_port: 9100,
        telemetry_port: 9101,
        protocol: "RobotPlanner.Link.v2",
        robot_id: "ESTUN-ER7",
        listen_enabled: false,
      },
    });
  const openUserForm = () =>
    setForm({
      type: "user",
      username: "",
      password: "",
      role: "operator",
    });

  const testController = async () => {
    setControllerResult(await ctx.command("controller.test"));
  };

  const importModel = async (file?: File) => {
    if (!file) return;
    setModelBusy(true);
    clearMessage("system");
    try {
      const formData = new FormData();
      formData.append("file", file);
      await api("/robot-models/import", formData);
      await ctx.reload();
      showMessage("system", t("robotModelImported"), "success");
    } catch (error) {
      showMessage("system", (error as Error).message, "error");
    } finally {
      setModelBusy(false);
    }
  };
  const useModelInSimulation = async (record: any) => {
    setModelBusy(true);
    clearMessage("system");
    try {
      let station = ctx.stations.find(
        (candidate) =>
          candidate.adapter === "simulation" &&
          candidate.robot_model_id === record.model_id &&
          candidate.robot_model_version === record.version,
      );
      if (!station) {
        station = await ctx.command("profiles.save", {
          kind: "workstations",
          name: `${record.manifest.manufacturer} ${record.manifest.model} simulation`,
          adapter: "simulation",
          model: `${record.manifest.manufacturer} ${record.manifest.model}`,
          robot_model_id: record.model_id,
          robot_model_version: record.version,
          controller_binding: "simulation",
          calibration: "cad-zero-unverified",
          tool: ctx.state.workstation?.tool || "simulation-tool",
        });
      }
      if (!station) return;
      const activated = await ctx.command("workstations.activate", {
        id: station.id,
      });
      if (activated) {
        showMessage("system", t("robotModelActivated"), "success");
        ctx.navigate("workstation");
      }
    } catch (error) {
      showMessage("system", (error as Error).message, "error");
    } finally {
      setModelBusy(false);
    }
  };
  const validateModel = async (record: any) => {
    setModelBusy(true);
    clearMessage("system");
    try {
      await api(
        `/robot-models/${encodeURIComponent(record.model_id)}/${encodeURIComponent(record.version)}/validate`,
        {},
      );
      await ctx.reload();
    } catch (error) {
      showMessage("system", (error as Error).message, "error");
    } finally {
      setModelBusy(false);
    }
  };

  const saveTool = async () => {
    // An empty field means the profile default, not zero.
    const depth = pickDepthMm.trim() === "" ? 3 : Number(pickDepthMm);
    if (!Number.isFinite(depth) || depth < 0 || depth > 10) {
      showMessage("tool", t("toolPickDepthInvalid"), "error");
      return;
    }
    const value = await commandInTab("tool", "profiles.save", {
      kind: "tools",
      ...tool,
      open_output: isVacuum || tool.open_output === "" ? null : Number(tool.open_output),
      close_output: isVacuum || tool.close_output === "" ? null : Number(tool.close_output),
      gripper_control_mode: isVacuum ? "single_output" : tool.gripper_control_mode,
      control_output: isVacuum || tool.gripper_control_mode === "single_output" ? Number(tool.control_output) : null,
      open_level: (isVacuum || tool.gripper_control_mode === "single_output") && tool.open_level !== "" ? Number(tool.open_level) : null,
      closed_level: (isVacuum || tool.gripper_control_mode === "single_output") && tool.closed_level !== "" ? Number(tool.closed_level) : null,
      open_input: isVacuum || tool.open_input === "" ? null : Number(tool.open_input),
      closed_input: isVacuum || tool.closed_input === "" ? null : Number(tool.closed_input),
      pick_depth_mm: depth,
      verified: toolVerification !== "",
      // Only the operator's confirmation is sent; "controller_readback" means
      // a verified profile whose readback the server checks itself.
      verification:
        toolVerification === "operator_confirmed"
          ? "operator_confirmed"
          : undefined,
    });
    if (value) {
      showMessage("tool", t("toolProfileSaved"), "success");
      await load();
    }
  };
  const activateToolForSimulation = async () => {
    const selectedTool = tools.find((value) => value.id === "estun-tool-2");
    if (!selectedTool) return;
    const station = ctx.state.workstation;
    const saved = await ctx.command("profiles.save", {
      ...station,
      kind: "workstations",
      base_revision: station.revision,
      tool: selectedTool.name,
      tool_profile_id: selectedTool.id,
      tool_profile_revision: selectedTool.revision,
    });
    if (saved) {
      await ctx.command("workstations.activate", { id: saved.id });
      showMessage("tool", t("toolProfileActivated"));
    }
  };

  // ---- Camera profile and light reference --------------------------------

  const cameraDefaultName = () => t("cameraProfileDefaultName");

  // Params of a camera profile save. "set" stores the last test capture as the
  // light reference, "clear" removes it, "none" leaves the saved reference.
  const buildCameraSaveParams = (reference: "none" | "set" | "clear") => {
    const built = cameraSettingsFromDraft(camera);
    if (!built.settings) {
      showMessage("camera", t(built.error), "error");
      return null;
    }
    const tolerance = lightToleranceFromDraft(camera);
    if (!tolerance.tolerance) {
      showMessage("camera", t(tolerance.error), "error");
      return null;
    }
    const params: any = {
      kind: "cameras",
      name: camera.name.trim() || cameraDefaultName(),
      settings: built.settings,
      light_tolerance: tolerance.tolerance,
      stop_cycle_on_light_change: camera.stopCycleOnLightChange,
    };
    if (cameraSaved?.id) {
      params.id = cameraSaved.id;
      params.base_revision = cameraSaved.revision;
    }
    if (reference === "set") {
      if (!cameraCapture?.asset_id) {
        showMessage("camera", t("cameraReferenceNeedsCapture"), "error");
        return null;
      }
      params.light_reference_asset_id = cameraCapture.asset_id;
    } else if (reference === "clear") {
      params.clear_light_reference = true;
    } else if (camera.clearReference) {
      params.clear_light_reference = true;
    }
    return params;
  };

  const persistCameraProfile = async (reference: "none" | "set" | "clear") => {
    const params = buildCameraSaveParams(reference);
    if (!params) return null;
    const saved = await commandInTab("camera", "profiles.save", params);
    if (!saved) return null;
    setCameraSaved(saved);
    setCameraProfileId(saved.id);
    setCamera((current) => ({
      ...current,
      name: saved.name,
      referenceAssetId: null,
      clearReference: false,
    }));
    await load();
    return saved;
  };

  const attachCameraProfileTo = async (profile: any) => {
    const station = ctx.state.workstation;
    if (!station || !profile) return false;
    const saved = await commandInTab("camera", "profiles.save", {
      ...station,
      kind: "workstations",
      base_revision: station.revision,
      camera_profile_id: profile.id,
      camera_profile_revision: profile.revision,
    });
    if (!saved) return false;
    const activated = await commandInTab("camera", "workstations.activate", {
      id: saved.id,
    });
    return !!activated;
  };

  const selectCameraProfile = (id: string) => {
    setCameraProfileId(id);
    if (id === "") {
      setCameraSaved(null);
      setCamera(emptyCameraDraft(cameraDefaultName()));
      return;
    }
    const profile = cameraProfiles.find((value: any) => value.id === id);
    if (!profile) return;
    setCameraSaved(profile);
    setCamera(cameraDraftFromProfile(profile, cameraDefaultName()));
  };

  const testCameraCapture = async () => {
    const built = cameraSettingsFromDraft(camera);
    if (!built.settings) {
      showMessage("camera", t(built.error), "error");
      return;
    }
    setCameraBusy(true);
    clearMessage("camera");
    try {
      // An empty settings object leaves the camera exactly as it is, which is
      // how the operator captures a first reference point for the light.
      const capture = await api("/camera/test-capture", {
        settings: built.settings,
      });
      setCameraCapture(capture);
      showMessage("camera", t("cameraTestCaptureDone"), "success");
    } catch (error) {
      showMessage("camera", commandErrorText((error as Error).message), "error");
    } finally {
      setCameraBusy(false);
    }
  };

  const saveCameraProfile = async () => {
    const saved = await persistCameraProfile("none");
    if (saved) {
      showMessage(
        "camera",
        t("cameraProfileSaved", { revision: saved.revision }),
        "success",
      );
    }
  };

  const saveCameraReference = async () => {
    const saved = await persistCameraProfile("set");
    if (!saved) return;
    // The reference only has an effect in the attached profile, so the new
    // revision is attached at once.
    const attached = await attachCameraProfileTo(saved);
    showMessage(
      "camera",
      t(attached ? "cameraReferenceSavedAttached" : "cameraReferenceSaved", {
        revision: saved.revision,
      }),
      "success",
    );
  };

  const removeCameraReference = async () => {
    const saved = await persistCameraProfile("clear");
    if (!saved) return;
    const attached = await attachCameraProfileTo(saved);
    showMessage(
      "camera",
      t(attached ? "cameraReferenceRemovedAttached" : "cameraReferenceRemoved"),
      "success",
    );
  };

  const attachCameraProfile = async () => {
    if (!cameraSaved) {
      showMessage("camera", t("cameraProfileRequired"), "error");
      return;
    }
    const attached = await attachCameraProfileTo(cameraSaved);
    if (attached) {
      showMessage(
        "camera",
        t("cameraProfileAttached", { revision: cameraSaved.revision }),
        "success",
      );
    }
  };

  // ---- Hand-eye calibration ----------------------------------------------

  // A capture starts a worker process that reads the camera for about 1.5 s,
  // so the two buttons that start one are serialised. A second click while one
  // runs is dropped instead of starting a second capture.
  const runCalibrationCapture = async () => {
    if (calibrationRequestActive.current) return null;
    calibrationRequestActive.current = true;
    setCalibrationBusy(true);
    try {
      const asset = await api("/teaching/capture?source=camera", {});
      calibrationCameraModel.current = captureCameraModel(asset);
      return asset;
    } finally {
      calibrationRequestActive.current = false;
      setCalibrationBusy(false);
    }
  };

  const boardParams = () => ({
    squares_x: Number(board.squares_x),
    squares_y: Number(board.squares_y),
    dictionary: board.dictionary,
    // The ChArUco detector reads the board in metres even though the operator
    // measures and types it in millimetres.
    square_length_m: metresFromMm(Number(board.square_length_mm)),
    marker_length_m: metresFromMm(Number(board.marker_length_mm)),
  });

  const addCalibrationObservation = (observation: any) => {
    const current = parseJson(observations, "calibration");
    if (!current) return;
    setObservations(JSON.stringify([...current, observation], null, 2));
    showMessage("calibration", t("charucoObservationAdded"));
  };

  // One capture shown without an observation. The picture is the same one a
  // stored observation would use, so the operator can check the view before
  // teaching poses.
  const previewCalibrationCapture = async () => {
    if (calibrationRequestActive.current) return;
    clearMessage("calibration");
    let asset: any;
    try {
      asset = await runCalibrationCapture();
    } catch (error) {
      showMessage("calibration", commandErrorText((error as Error).message), "error");
      return;
    }
    if (!asset?.asset_id) {
      showMessage("calibration", t("calibrationCaptureFailed"), "error");
      return;
    }
    setCalibrationPreview({
      asset_id: asset.asset_id,
      url: asset.url || assetImageUrl(asset.asset_id),
      passed: false,
      error: null,
      corner_count: null,
      reprojection_rms_px: null,
      marker_count: 0,
      corners_px: [],
      marker_corners_px: [],
      image_size: null,
    });
  };

  const removeCalibrationObservation = (index: number) => {
    const current = parseJson(observations, "calibration");
    if (!current || !Array.isArray(current)) return;
    setObservations(JSON.stringify(current.filter((_: any, at: number) => at !== index), null, 2));
  };

  const captureCalibrationObservation = async () => {
    if (calibrationRequestActive.current) return;
    if (!(Number(board.square_length_mm) > Number(board.marker_length_mm)) || Number(board.marker_length_mm) <= 0) {
      showMessage("calibration", t("charucoBoardRequired"));
      return;
    }
    clearMessage("calibration");
    let asset: any;
    try {
      asset = await runCalibrationCapture();
    } catch (error) {
      showMessage("calibration", commandErrorText((error as Error).message), "error");
      return;
    }
    if (!asset?.asset_id) {
      showMessage("calibration", t("calibrationCaptureFailed"), "error");
      return;
    }
    // The image is shown whatever the detector finds, so a failure can be
    // judged from the picture instead of guessed at.
    const picture = { asset_id: asset.asset_id, url: asset.url || assetImageUrl(asset.asset_id) };
    let observation: any = null;
    let failure: string | null = null;
    try {
      observation = await api(`/calibration/charuco/${asset.asset_id}`, {
        board: boardParams(),
      });
    } catch (error) {
      failure = (error as Error).message;
    }
    // A board that was not found is answered with what the detector saw.
    const seen = observation?.passed === false ? observation.preview ?? {} : {};
    if (observation?.passed === false) failure = String(observation.error || "CHARUCO_DETECTION_FAILED");
    if (failure) {
      setCalibrationPreview({
        ...picture,
        passed: false,
        error: failure,
        corner_count: observation?.corner_count ?? null,
        reprojection_rms_px: null,
        marker_count: Array.isArray(seen.marker_corners_px)
          ? seen.marker_corners_px.length
          : Number(seen.marker_count) || 0,
        corners_px: Array.isArray(seen.corners_px) ? seen.corners_px : [],
        marker_corners_px: Array.isArray(seen.marker_corners_px) ? seen.marker_corners_px : [],
        image_size: Array.isArray(seen.image_size) ? seen.image_size : null,
      });
      showMessage("calibration", commandErrorText(failure), "error");
      return;
    }
    const preview = observation?.preview ?? {};
    setCalibrationPreview({
      ...picture,
      passed: true,
      error: null,
      corner_count: Number(observation?.corner_count) || 0,
      reprojection_rms_px: Number(observation?.reprojection_rms_px) || 0,
      marker_count: Array.isArray(preview.marker_corners_px)
        ? preview.marker_corners_px.length
        : Number(preview.marker_count) || 0,
      corners_px: Array.isArray(preview.corners_px) ? preview.corners_px : [],
      marker_corners_px: Array.isArray(preview.marker_corners_px)
        ? preview.marker_corners_px
        : [],
      image_size: Array.isArray(preview.image_size) ? preview.image_size : null,
    });
    // `preview` is a rendering aid; the solver reads the observation keys only.
    const stored = { ...(observation ?? {}) };
    delete stored.preview;
    addCalibrationObservation(stored);
  };

  const solveCalibration = async () => {
    const parsed = parseJson(observations, "calibration");
    if (!parsed) return;
    const cameraModel = calibrationCameraModel.current;
    const value = await ctx.command("calibration.solve", {
      name: cameraModel ? `${cameraModel} eye-in-hand` : defaultCalibrationName,
      observations: parsed,
      translation_limit_m: Number(translationLimitMm) / 1000,
      rotation_limit_deg: Number(rotationLimitDeg),
    });
    if (value) {
      showMessage("calibration", t("calibrationSolved"));
      await load();
    }
  };
  const saveCell = async () => {
    const name = cell.name.trim();
    if (!name) {
      showMessage("cellPoses", t("cellNameRequired"), "error");
      return;
    }
    const regions = [cell.inspect_a.detection_region, cell.inspect_b.detection_region];
    const invalidRegion = regions.some((values) =>
      values.some((value) => {
        const number = Number(value);
        return (
          String(value).trim() === "" ||
          !Number.isFinite(number) ||
          number < 0 ||
          number > 1
        );
      }),
    );
    if (invalidRegion) {
      showMessage("cellPoses", t("cellDetectionRegionInvalid"), "error");
      return;
    }
    const calibration = calibrations.filter((value) => value.status === "verified").at(-1);
    if (cellVerified && !calibration) {
      showMessage("cellPoses", t("verifiedCalibrationRequired"));
      return;
    }
    const params: any = {
      kind: "cells",
      name,
      // The stored joint positions are sent exactly as they are shown; only a
      // "use current pose" click changes them.
      inspect_a: {
        joint_positions: cell.inspect_a.joint_positions,
        detection_region: cell.inspect_a.detection_region.map(Number),
      },
      inspect_b: {
        joint_positions: cell.inspect_b.joint_positions,
        detection_region: cell.inspect_b.detection_region.map(Number),
      },
      safe_home: cell.safe_home,
      above_b: cell.above_b,
      verified: cellVerified,
      calibration_profile_id: calibration?.id,
      calibration_profile_revision: calibration?.revision,
    };
    if (cell.id) {
      // An existing profile becomes a new revision of the same id; the base
      // revision turns a concurrent change into a STALE_PROFILE refusal.
      params.id = cell.id;
      params.base_revision = cell.base_revision;
    }
    const value = await ctx.command("profiles.save", params);
    if (value) {
      showMessage("cellPoses", t("cellProfileSaved"));
      setCell(cellDraftFromProfile(value));
      setCellProfileId(value.id);
      await load();
    }
  };
  const captureReferencePose = async () => {
    const value = await ctx.command("commissioning.pose.capture", {
      label: `independent_pose_${Date.now()}`,
    });
    if (value) {
      setPoseEvidenceText(JSON.stringify(value.observations, null, 2));
      showMessage("cellPoses", t("referencePoseCaptured"));
    }
  };
  const validateBinding = async () => {
    const parsed = parseJson(poseEvidenceText, "cellPoses");
    if (!parsed) return;
    const value = await ctx.command("commissioning.binding.validate", {
      observations: parsed,
    });
    if (value) {
      setBindingResult(value);
      showMessage("cellPoses", t(value.status === "validated" ? "bindingValidated" : "bindingValidationFailed"));
    }
  };
  const attachProfiles = async () => {
    const selectedTool = tools.filter((value) => value.status === "verified").at(-1);
    const calibration = calibrations.filter((value) => value.status === "verified").at(-1);
    const cellProfile = cells.filter((value) => value.status === "verified").at(-1);
    if (!selectedTool || !calibration || !cellProfile) {
      showMessage("cellPoses", t("verifiedCommissioningProfilesRequired"));
      return;
    }
    const station = ctx.state.workstation;
    const saved = await ctx.command("profiles.save", {
      ...station,
      kind: "workstations",
      base_revision: station.revision,
      tool: selectedTool.name,
      calibration: calibration.name,
      tool_profile_id: selectedTool.id,
      tool_profile_revision: selectedTool.revision,
      calibration_profile_id: calibration.id,
      calibration_profile_revision: calibration.revision,
      cell_profile_id: cellProfile.id,
      cell_profile_revision: cellProfile.revision,
      controller: {
        ...station.controller,
        command_port: station.controller?.command_port || 9100,
        telemetry_port: station.controller?.telemetry_port || 9101,
        listen_enabled: true,
      },
    });
    if (saved) {
      await ctx.command("workstations.activate", { id: saved.id });
      showMessage("cellPoses", t("commissioningProfilesAttached"));
    }
  };

  const runSkill = async (skill: string) => {
    if (skillRequestActive.current) return;
    const params = parseJson(skillParamsText, "tests");
    if (!params) return;
    // The operator types the approach in millimetres; when the field is empty
    // the JSON keeps its own `approach_m`, which is already in metres. Only
    // `approach_pick` reads it: the taught poses are refused with any
    // parameter, and the pick skills take their points from the preview.
    let skillParams = params;
    const approachMm = skillApproachMm.trim();
    if (skill === "approach_pick" && approachMm !== "") {
      const approach = Number(approachMm);
      if (!Number.isFinite(approach) || approach <= 0) {
        showMessage("tests", t("skillApproachInvalid"), "error");
        return;
      }
      skillParams = { ...params, approach_m: metresFromMm(approach) };
    }
    const label = t(`skillLabel_${skill}`, { defaultValue: skill });
    if (!window.confirm(t("confirmSkillTest", { skill: label }))) return;
    skillRequestActive.current = true;
    setSkillBusy(true);
    try {
      const value = await ctx.command("commissioning.skill.test", {
        skill,
        params: skillParams,
        confirmed: true,
        timeout_s: 120,
      });
      if (value) showMessage("tests", t("skillAccepted", { skill: label }));
    } finally {
      skillRequestActive.current = false;
      setSkillBusy(false);
    }
  };

  // ---- Stage 4: OPC UA outputs -------------------------------------------

  const saveOpcua = async () => {
    if (!enabled) return;
    const host = opcua.host.trim();
    const username = opcua.username.trim();
    const password = opcua.password;
    const passwordSet = ctx.state.opcua_settings?.password_set === true;
    if (!ipv4Valid(host)) {
      showMessage("outputs", t("opcuaInvalidHost"), "error");
      return;
    }
    if (!opcuaPortValid(opcua.port)) {
      showMessage("outputs", t("opcuaInvalidPort"), "error");
      return;
    }
    if (!opcuaUsernameValid(username)) {
      showMessage("outputs", t("opcuaInvalidUsername"), "error");
      return;
    }
    if (
      password &&
      (password.length < OPCUA_LIMITS.passwordMin ||
        password.length > OPCUA_LIMITS.passwordMax)
    ) {
      showMessage("outputs", t("opcuaInvalidPassword"), "error");
      return;
    }
    if (username && !password && !passwordSet) {
      showMessage("outputs", t("opcuaPasswordRequired"), "error");
      return;
    }
    const params: any = {
      enabled: opcua.enabled,
      host,
      port: Number(opcua.port.trim()),
      // An empty field means anonymous access, which the server stores as null.
      username: username || null,
    };
    // The password is sent only when the operator typed a new one; clearing the
    // username removes the login together with the stored password.
    if (password && username) params.password = password;
    else if (!username) params.password = null;
    setOpcuaBusy(true);
    clearMessage("outputs");
    try {
      const value = await commandInTab("outputs", "outputs.opcua.save", params);
      if (!value) return;
      setOpcua((current) => ({ ...current, password: "" }));
      await ctx.refreshState();
      showMessage("outputs", t("opcuaSaved"), "success");
    } finally {
      setOpcuaBusy(false);
    }
  };

  // ---- Workstation profiles: archive, restore, delete ---------------------
  //
  // The server refuses to archive or delete the active workstation
  // (WORKSTATION_ACTIVE) and to activate an archived one (WORKSTATION_ARCHIVED);
  // deleting needs the profile archived first (PROFILE_NOT_ARCHIVED). The
  // errors are shown in the tab with their translated code.

  const stationCommand = async (
    action: string,
    id: string,
    message: string,
  ) => {
    const value = await commandInTab("workstation", action, {
      kind: "workstations",
      id,
    });
    if (value) showMessage("workstation", message, "success");
  };
  const archiveStation = async (id: string) =>
    stationCommand("profiles.archive", id, t("stationArchived"));
  const restoreStation = async (id: string) =>
    stationCommand("profiles.restore", id, t("stationRestored"));
  const deleteStation = async (id: string) =>
    stationCommand("profiles.delete_archived", id, t("stationDeleted"));

  // ---- Taught poses ------------------------------------------------------

  const moveToPose = async (key: CellPoseKey) => {
    if (skillRequestActive.current) return;
    const skill = cellPoseSkills[key];
    if (!window.confirm(t("confirmSkillTest", { skill }))) return;
    skillRequestActive.current = true;
    setSkillBusy(true);
    try {
      const value = await commandInTab("cellPoses", "commissioning.skill.test", {
        skill,
        params: {},
        confirmed: true,
        timeout_s: 120,
      });
      if (value) showMessage("cellPoses", t("skillAccepted", { skill }), "success");
    } finally {
      skillRequestActive.current = false;
      setSkillBusy(false);
    }
  };

  const adoptPose = async (key: CellPoseKey) => {
    if (skillRequestActive.current) return;
    const check = ctx.state.pose_check;
    const skill = cellPoseSkills[key];
    if (!check || check.skill !== skill) return;
    const deviation = Math.abs(Number(check.max_deviation_deg) || 0).toFixed(3);
    if (
      !window.confirm(
        t("confirmAdoptPose", {
          pose: t(cellPoseLabels[key]),
          deviation,
        }),
      )
    ) {
      return;
    }
    skillRequestActive.current = true;
    try {
      const saved = await commandInTab("cellPoses", "cells.adopt_pose", {
        cell_profile_id: check.cell_profile_id,
        pose: skill,
      });
      if (!saved) return;
      // The command answers the new revision of the profile; show it and
      // refresh the list so the adopted revision can be selected.
      await load();
      setCell(cellDraftFromProfile(saved));
      setCellProfileId(saved.id);
      setCellVerified(saved.status === "verified");
      showMessage(
        "cellPoses",
        t("poseAdopted", {
          pose: t(cellPoseLabels[key]),
          revision: saved.revision,
        }),
        "success",
      );
    } finally {
      skillRequestActive.current = false;
    }
  };

  const value: SettingsValue = {
    ctx,
    tech,
    enabled,
    controller,
    openStationForm,
    openUserForm,
    tools,
    calibrations,
    cells,
    load,
    messages,
    showMessage,
    controllerResult,
    testController,
    archiveStation,
    restoreStation,
    deleteStation,
    tool,
    setTool,
    toolVerification,
    setToolVerification,
    pickDepthMm,
    setPickDepthMm,
    isVacuum,
    saveTool,
    activateToolForSimulation,
    camera,
    setCamera,
    cameraProfiles,
    cameraProfileId,
    selectCameraProfile,
    cameraSaved,
    cameraCapture,
    cameraBusy,
    testCameraCapture,
    saveCameraProfile,
    saveCameraReference,
    removeCameraReference,
    attachCameraProfile,
    board,
    setBoard,
    observations,
    setObservations,
    calibrationPreview,
    calibrationBusy,
    previewCalibrationCapture,
    removeCalibrationObservation,
    translationLimitMm,
    setTranslationLimitMm,
    rotationLimitDeg,
    setRotationLimitDeg,
    captureCalibrationObservation,
    solveCalibration,
    cell,
    setCell,
    cellProfileId,
    selectCellProfile,
    newCellProfile,
    cellUseCurrentPose,
    cellVerified,
    setCellVerified,
    poseEvidenceText,
    setPoseEvidenceText,
    bindingResult,
    captureReferencePose,
    validateBinding,
    saveCell,
    attachProfiles,
    poseCheck: ctx.state.pose_check,
    moveToPose,
    adoptPose,
    skillParamsText,
    setSkillParamsText,
    skillApproachMm,
    setSkillApproachMm,
    skillBusy,
    runSkill,
    modelBusy,
    importModel,
    useModelInSimulation,
    validateModel,
    opcua,
    setOpcua,
    opcuaBusy,
    saveOpcua,
  };

  return (
    <SettingsContext.Provider value={value}>
      {children}
      <Dialog open={!!form} onClose={() => setForm(null)} fullWidth>
        <DialogTitle>
          {t(form?.type === "user" ? "addUser" : "newStation")}
        </DialogTitle>
        <DialogContent>
          <Stack gap={2} sx={{ pt: 1 }}>
            {form &&
              (form.type === "user" ? (
                <>
                  <TextField
                    label={t("username")}
                    value={form.username}
                    onChange={(e) =>
                      setForm({ ...form, username: e.target.value })
                    }
                  />
                  <TextField
                    type="password"
                    label={t("password")}
                    value={form.password}
                    onChange={(e) =>
                      setForm({ ...form, password: e.target.value })
                    }
                  />
                  <TextField
                    select
                    label={t("role")}
                    value={form.role}
                    onChange={(e) => setForm({ ...form, role: e.target.value })}
                  >
                    {["operator", "technician"].map((r) => (
                      <MenuItem key={r} value={r}>
                        {t(r)}
                      </MenuItem>
                    ))}
                  </TextField>
                </>
              ) : (
                <>
                  {["name", "calibration", "tool"].map((k) => (
                    <TextField
                      key={k}
                      label={t(k)}
                      value={form[k]}
                      onChange={(e) =>
                        setForm({ ...form, [k]: e.target.value })
                      }
                    />
                  ))}
                  <TextField
                    select
                    label={t("robotModel")}
                    value={
                      form.robot_model_id
                        ? `${form.robot_model_id}@${form.robot_model_version}`
                        : ""
                    }
                    onChange={(event) => {
                      const selected = ctx.robotModels.find(
                        (record) =>
                          `${record.model_id}@${record.version}` ===
                          event.target.value,
                      );
                      setForm({
                        ...form,
                        robot_model_id: selected?.model_id || "",
                        robot_model_version: selected?.version || "",
                        model: selected
                          ? `${selected.manifest.manufacturer} ${selected.manifest.model}`
                          : "synthetic-model-v1",
                      });
                    }}
                  >
                    <MenuItem value="">{t("syntheticModel")}</MenuItem>
                    {ctx.robotModels.map((record) => (
                      <MenuItem
                        key={`${record.model_id}-${record.version}`}
                        value={`${record.model_id}@${record.version}`}
                      >
                        {record.manifest.manufacturer} {record.manifest.model} ·{" "}
                        {record.version}
                      </MenuItem>
                    ))}
                  </TextField>
                  <TextField
                    select
                    label={t("adapter")}
                    value={form.adapter}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        adapter: e.target.value,
                        controller_binding:
                          e.target.value === "estun_socket" ? "" : "simulation",
                      })
                    }
                  >
                    <MenuItem value="simulation">Simulation</MenuItem>
                    <MenuItem value="estun_socket">ESTUN socket</MenuItem>
                  </TextField>
                  {form.adapter === "estun_socket" && (
                    <>
                      <TextField
                        label={t("controllerHost")}
                        value={form.controller?.host || ""}
                        onChange={(e) =>
                          setForm({
                            ...form,
                            controller: { ...form.controller, host: e.target.value },
                          })
                        }
                      />
                      <TextField
                        label={t("socketPeerIp")}
                        value={form.controller?.socket_peer_ip || ""}
                        onChange={(e) =>
                          setForm({
                            ...form,
                            controller: {
                              ...form.controller,
                              socket_peer_ip: e.target.value,
                            },
                          })
                        }
                      />
                      {(["command_port", "telemetry_port"] as const).map((key) => (
                        <TextField
                          key={key}
                          type="number"
                          label={t(key)}
                          value={form.controller?.[key] || ""}
                          slotProps={{ htmlInput: { min: 1, max: 65535 } }}
                          onChange={(e) =>
                            setForm({
                              ...form,
                              controller: { ...form.controller, [key]: Number(e.target.value) },
                            })
                          }
                        />
                      ))}
                      <TextField
                        label={t("controllerProtocol")}
                        value={form.controller?.protocol || ""}
                        onChange={(e) =>
                          setForm({
                            ...form,
                            controller: { ...form.controller, protocol: e.target.value },
                          })
                        }
                      />
                      <TextField
                        label={t("controllerBinding")}
                        value={form.controller_binding || ""}
                        onChange={(e) =>
                          setForm({ ...form, controller_binding: e.target.value })
                        }
                      />
                    </>
                  )}
                </>
              ))}
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setForm(null)}>{t("close")}</Button>
          <Button
            variant="contained"
            onClick={async () => {
              const result = await ctx.command(
                form.type === "user" ? "users.create" : "profiles.save",
                form.type === "user"
                  ? form
                  : {
                      ...form,
                      kind: "workstations",
                      controller:
                        form.adapter === "estun_socket"
                          ? {
                              ...form.controller,
                              command_port: Number(form.controller?.command_port || 9100),
                              telemetry_port: Number(form.controller?.telemetry_port || 9101),
                            }
                          : undefined,
                    },
              );
              if (result) setForm(null);
            }}
          >
            {t("save")}
          </Button>
        </DialogActions>
      </Dialog>
    </SettingsContext.Provider>
  );
}
