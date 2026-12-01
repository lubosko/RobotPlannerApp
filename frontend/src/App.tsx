import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Avatar,
  Box,
  Button,
  Checkbox,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Divider,
  FormControlLabel,
  IconButton,
  LinearProgress,
  MenuItem,
  Paper,
  Select,
  Snackbar,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import {
  HealingOutlined,
  Logout,
  Menu,
  PlayArrow,
  Pause,
  Stop,
  ArrowForward,
  CenterFocusStrong,
  PrecisionManufacturing,
  KeyboardArrowRight,
  OpenInNew,
  RouteOutlined,
} from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { api, clientId, setCsrf, uuid } from "./api";
import {
  HistoryIcon,
  MotionIcon,
  PartsIcon,
  SettingsIcon,
  VisionIcon,
  WorkstationIcon,
} from "./icons";
import { PartsView } from "./PartsView";
import { AiVisionView } from "./AiVisionView";
import { PathView } from "./PathView";
import { VisionView } from "./VisionView";
import { MotionPanel } from "./MotionPanel";
import { RobotModelViewer } from "./RobotModelViewer";
import { SettingsView } from "./settings/SettingsView";
import { laserOffsetValid } from "./settings/LaserTypes";
import { DestinationPointsCard } from "./settings/DestinationPointsCard";
import { UnknownOutcomeGate } from "./UnknownOutcomeGate";
import { AssistantChip } from "./AssistantChip";
import { AssistantApprovalDialog } from "./AssistantApprovalDialog";
import { InfographicHelp } from "./infographics/Infographic";
import {
  BinPickingFields,
  loadBinFields,
  parseBinFields,
  saveBinParams,
  type BinFieldKey,
  type BinFieldText,
} from "./BinPickingFields";
import { availableLanguages } from "./i18n";

// The recognition method of a run (T-113 adds bin picking).
type RunMethod = "part" | "classic" | "ai_vision" | "vision_process" | "bin_picking";

function foxgloveDesktopUrl(socket: string) {
  return `foxglove://open?ds=foxglove-websocket&ds.url=${encodeURIComponent(socket)}`;
}

export function openFoxgloveDesktop(socket: string) {
  window.location.href = foxgloveDesktopUrl(socket);
}

// A job reason code is shown with its own translation when one exists, and as
// the raw code otherwise.
function reasonText(t: any, code?: string | null) {
  if (!code) return "";
  return t(code, { defaultValue: code });
}

export type Context = {
  state: any;
  user: any;
  objects: any[];
  archivedObjects: any[];
  manipulations: any[];
  stations: any[];
  archivedStations: any[];
  robotModels: any[];
  users: any[];
  jobs: any[];
  online: boolean;
  command: (action: string, params?: any) => Promise<any>;
  refreshState: () => Promise<void>;
  reload: () => Promise<void>;
  navigate: (page: string) => void;
};
// "tasks" and "manual" were pages until T-064; their content moved to the
// workstation page and the motion panel. A page name that is not in this list
// falls back to the workstation page, so a stored or linked old name still
// opens a working screen.
const pages = [
  "workstation",
  "parts",
  "ai",
  "review",
  "history",
  "settings",
  "path",
  "vision",
] as const;
// The menu is three groups (T-076, T-081): the pick-and-place pages, the Path
// page and the Vision page. Both new pages use Material icons because the user's
// icon set has neither a path nor a vision process icon.
const navGroups: {
  caption: string;
  pages: readonly (typeof pages)[number][];
}[] = [
  {
    caption: "navGroupPickAndPlace",
    pages: ["workstation", "parts", "ai", "review", "history", "settings"],
  },
  { caption: "navGroupPath", pages: ["path"] },
  { caption: "navGroupVision", pages: ["vision"] },
];
// The menu uses the user's icon set for five pages. Recovery keeps the
// Material icon it had (T-068), Path a Material route icon and Vision a Material
// focus icon (T-081).
function PageIcon({ page }: { page: (typeof pages)[number] }) {
  switch (page) {
    case "workstation":
      return <WorkstationIcon size={24} />;
    case "parts":
      return <PartsIcon size={24} />;
    case "ai":
      return <VisionIcon size={24} />;
    case "history":
      return <HistoryIcon size={24} />;
    case "settings":
      return <SettingsIcon size={24} />;
    case "path":
      return <RouteOutlined sx={{ fontSize: 24 }} />;
    case "vision":
      return <CenterFocusStrong sx={{ fontSize: 24 }} />;
    default:
      return <HealingOutlined sx={{ fontSize: 24 }} />;
  }
}

export default function App() {
  const { t, i18n } = useTranslation();
  const [user, setUser] = useState<any>(null),
    [setup, setSetup] = useState<any>(null),
    [loading, setLoading] = useState(true);
  const [state, setState] = useState<any>(null),
    [online, setOnline] = useState(false),
    [page, setPage] = useState<string>("workstation");
  // The motion panel remembers whether it was open. A refused storage call
  // must not keep the panel away, so both the read and the write are guarded.
  const [motionOpen, setMotionOpen] = useState(() => {
    try {
      return localStorage.getItem("rp-motion-panel") === "open";
    } catch {
      return false;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem("rp-motion-panel", motionOpen ? "open" : "closed");
    } catch {
      // The panel still opens; only the remembered state is lost.
    }
  }, [motionOpen]);
  const [mobile, setMobile] = useState(false),
    [error, setError] = useState(""),
    [objects, setObjects] = useState<any[]>([]),
    [archivedObjects, setArchivedObjects] = useState<any[]>([]),
    [manipulations, setManipulations] = useState<any[]>([]),
    [stations, setStations] = useState<any[]>([]),
    [archivedStations, setArchivedStations] = useState<any[]>([]),
    [robotModels, setRobotModels] = useState<any[]>([]),
    [users, setUsers] = useState<any[]>([]),
    [jobs, setJobs] = useState<any[]>([]),
    [events, setEvents] = useState<any[]>([]),
    // A short notice after the assistant's approval dialog closes.
    [assistantNotice, setAssistantNotice] = useState("");
  const stateRef = useRef<any>(null),
    cursor = useRef(0);
  const refreshState = useCallback(async () => {
    const value = await api("/state");
    stateRef.current = value;
    setState(value);
  }, []);
  const reload = useCallback(async () => {
    if (!user) return;
    const [allObjects, m, s, j, r] = await Promise.all([
      api("/profiles/objects?include_archived=true"),
      api("/profiles/manipulations"),
      api("/profiles/workstations?include_archived=true"),
      api("/jobs"),
      api("/robot-models"),
    ]);
    setObjects(allObjects.filter((value: any) => !value.archived));
    setArchivedObjects(allObjects.filter((value: any) => value.archived));
    setManipulations(m);
    setStations(s.filter((value: any) => !value.archived));
    setArchivedStations(s.filter((value: any) => value.archived));
    setJobs(j);
    setRobotModels(r);
    if (user.role === "technician") setUsers(await api("/users"));
  }, [user]);
  useEffect(() => {
    api("/setup")
      .then(setSetup)
      .then(() => api("/session"))
      .then((u) => {
        setCsrf(u.csrf);
        setUser(u);
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);
  useEffect(() => {
    if (!user) return;
    reload().catch((e) => setError(e.message));
    refreshState().catch((e) => setError(e.message));
  }, [user, reload, refreshState]);
  useEffect(() => {
    if (!user) return;
    let closed = false;
    let ws: WebSocket | undefined;
    let retry: ReturnType<typeof setTimeout>;
    const connect = () => {
      if (closed) return;
      ws = new WebSocket(
        `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/v1/events/ws?client_id=${clientId}&after=${cursor.current}`,
      );
      ws.onopen = () => setOnline(true);
      ws.onmessage = (e) => {
        const message = JSON.parse(e.data);
        cursor.current = message.cursor;
        stateRef.current = message.state;
        setState(message.state);
        if (message.events.length) {
          setEvents((old) => [...old, ...message.events].slice(-200));
          if (
            message.events.some((x: any) =>
              [
                "RunFinished",
                "PhysicalRunFinished",
                "RobotModelImported",
                "RobotModelValidated",
                "WorkstationRobotModelUpgraded",
                "ProfileArchived",
                "ProfileRestored",
                "ArchivedProfileDeleted",
              ].includes(x.type),
            )
          )
            reload().catch(() => {});
        }
      };
      ws.onclose = () => {
        setOnline(false);
        if (!closed) {
          api("/session").catch((error: Error) => {
            if (!closed && error.message === "LOGIN_REQUIRED") {
              setCsrf("");
              setUser(null);
              api("/setup").then(setSetup).catch(() => {});
            }
          });
          retry = setTimeout(connect, 1500);
        }
      };
      ws.onerror = () => ws?.close();
    };
    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      ws?.close();
    };
  }, [user, reload]);
  useEffect(() => {
    if (!user) return;
    const id = setInterval(() => {
      if (stateRef.current?.control?.owned)
        api("/control/heartbeat", {}).catch(() => {});
    }, 2500);
    return () => clearInterval(id);
  }, [user]);
  const command = async (action: string, params: any = {}) => {
    try {
      const response = await api("/commands", {
        request_id: uuid(),
        expected_revision: stateRef.current?.revision ?? 0,
        action,
        params,
      });
      await refreshState();
      await reload();
      return response;
    } catch (e) {
      const msg = (e as Error).message;
      setError(msg);
      await refreshState().catch(() => {});
      return null;
    }
  };
  const signIn = async (username: string, password: string) => {
    try {
      if (setup?.required) {
        await api("/setup", { username, password });
        setSetup({ ...setup, required: false });
      }
      const value = await api("/login", { username, password });
      setCsrf(value.csrf);
      setUser(value);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const errorText = (code: string) =>
    ({
      CONTROL_REQUIRED: t("controlRequired"),
      TECHNICIAN_REQUIRED: t("techRequired"),
      STALE_STATE: t("stale"),
      WORKSTATION_BUSY: t("busy"),
      SIMULATION_ALREADY_PLAYING: t("simulationAlreadyPlaying"),
      WORKSTATION_CHANGED: t("workstationChanged"),
      MANIPULATION_REBASE_INCOMPATIBLE: t("rebaseIncompatible"),
      FOXGLOVE_START_FAILED: t("foxgloveFailed"),
      TELEMETRY_DISABLED: t("telemetryDisabled"),
      TELEMETRY_UNAVAILABLE: t("TELEMETRY_UNAVAILABLE"),
      PROFILE_ARCHIVED: t("PROFILE_ARCHIVED"),
      PHYSICAL_MOTION_DISABLED: t("PHYSICAL_MOTION_DISABLED"),
      CONTROLLER_CONFIGURATION_REQUIRED: t("CONTROLLER_CONFIGURATION_REQUIRED"),
      CONTROLLER_PROTOCOL_NOT_COMMISSIONED: t("CONTROLLER_PROTOCOL_NOT_COMMISSIONED"),
      CONTROLLER_UNREACHABLE: t("CONTROLLER_UNREACHABLE"),
      CONTROLLER_WAITING_FOR_INBOUND_CONNECTION: t("CONTROLLER_WAITING_FOR_INBOUND_CONNECTION"),
      PHYSICAL_WORKSTATION_NOT_READY: t("PHYSICAL_WORKSTATION_NOT_READY"),
      ESTUN_COMMAND_CHANNEL_UNAVAILABLE: t("ESTUN_COMMAND_CHANNEL_UNAVAILABLE"),
      ESTUN_TAUGHT_POSE_UNAVAILABLE: t("ESTUN_TAUGHT_POSE_UNAVAILABLE"),
      ESTUN_COMMAND_OUTCOME_UNKNOWN: t("ESTUN_COMMAND_OUTCOME_UNKNOWN"),
      ROBOT_MODEL_NOT_VALIDATED: t("ROBOT_MODEL_NOT_VALIDATED"),
      ESTUN_BINDING_REQUIRED: t("ESTUN_BINDING_REQUIRED"),
      SIMULATION_WORKSTATION_CHANGED: t("SIMULATION_WORKSTATION_CHANGED"),
      PHYSICAL_SOURCE_PICK_NOT_VERIFIED: t("PHYSICAL_SOURCE_PICK_NOT_VERIFIED"),
      PHYSICAL_DESTINATION_NOT_VERIFIED: t("PHYSICAL_DESTINATION_NOT_VERIFIED"),
      FOXGLOVE_HEARTBEAT_STALE: t("FOXGLOVE_HEARTBEAT_STALE"),
      FRESH_ADAPTER_RECONCILIATION_REQUIRED: t("reviewContinueBlocked"),
      ASSISTANT_ACTION_NOT_ALLOWED: t("ASSISTANT_ACTION_NOT_ALLOWED"),
      ASSISTANT_NOT_ENABLED: t("ASSISTANT_NOT_ENABLED"),
      ASSISTANT_TOKEN_REQUIRED: t("ASSISTANT_TOKEN_REQUIRED"),
      TOKEN_NOT_FOUND: t("TOKEN_NOT_FOUND"),
      TOKEN_NAME_INVALID: t("TOKEN_NAME_INVALID"),
      TOKEN_REVOKED: t("TOKEN_REVOKED"),
      PROPOSAL_NOT_FOUND: t("PROPOSAL_NOT_FOUND"),
      PROPOSAL_NOT_PENDING: t("PROPOSAL_NOT_PENDING"),
      PROPOSAL_NOT_OWNED: t("PROPOSAL_NOT_OWNED"),
      PROPOSAL_EXPIRED: t("PROPOSAL_EXPIRED"),
      PROPOSAL_STALE: t("PROPOSAL_STALE"),
      PROPOSAL_KIND_INVALID: t("PROPOSAL_KIND_INVALID"),
      PROPOSAL_DECISION_INVALID: t("PROPOSAL_DECISION_INVALID"),
      HUMAN_APPROVAL_REQUIRED: t("HUMAN_APPROVAL_REQUIRED"),
    })[code] || `${t("error")} ${code}`;
  if (loading)
    return (
      <Box className="loading">
        <CircularProgress />
      </Box>
    );
  const notice = (
    <Snackbar
      open={!!error}
      autoHideDuration={8000}
      onClose={() => setError("")}
    >
      <Alert severity="error" onClose={() => setError("")}>
        {errorText(error)}
      </Alert>
    </Snackbar>
  );
  if (!user)
    return (
      <Login setup={setup} signIn={signIn}>
        {notice}
      </Login>
    );
  const isPage = (value: string) =>
    (pages as readonly string[]).includes(value);
  // A page name from a stored or linked address that no longer exists opens
  // the workstation page instead of a blank screen.
  const activePage = isPage(page) ? page : "workstation";
  const navigate = (next: string) => setPage(isPage(next) ? next : "workstation");
  // The assistant chip's token link opens Settings → System. SettingsView reads
  // the stored tab when it mounts and listens for this event when it is already
  // mounted, so the link works from every page.
  const openAssistantTokens = () => {
    localStorage.setItem("rp-settings-tab", "system");
    window.dispatchEvent(
      new CustomEvent("rp-open-settings-tab", { detail: "system" }),
    );
    navigate("settings");
  };
  const ctx: Context = {
    state,
    user,
    objects,
    archivedObjects,
    manipulations,
    stations,
    archivedStations,
    robotModels,
    users,
    jobs,
    online,
    command,
    refreshState,
    reload,
    navigate,
  };
  const owned = state?.control?.owned && online;
  return (
    <div className={`app-shell ${motionOpen ? "motion-panel-open" : ""}`}>
      <aside className={`sidebar ${mobile ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-mark">
            R<span>p</span>
          </div>
          <div>
            Robot Planner<small>WORKCELL PLATFORM</small>
          </div>
        </div>
        {navGroups.map((group) => (
          <div className="nav-group" key={group.caption}>
            <div className="nav-caption">{t(group.caption)}</div>
            <nav>
              {group.pages.map((name) => {
                return (
                  <button
                    key={name}
                    className={activePage === name ? "selected" : ""}
                    onClick={() => {
                      setPage(name);
                      setMobile(false);
                    }}
                  >
                    <PageIcon page={name} />
                    {t(name)}
                    {name === "review" &&
                      jobs.some((j) => j.state === "review") && (
                        <span className="nav-dot" />
                      )}
                  </button>
                );
              })}
            </nav>
          </div>
        ))}
        <div className="sidebar-foot">
          <div className="connection-dot" />
          {state?.workstation_adapter === "estun_socket"
            ? t(state?.hardware_connected ? "robotConnected" : "robotNotConnected")
            : t("simulation")}
          <p>
            Robot Planner · {state?.server_version || "—"}
            {state?.server_commit ? ` · ${state.server_commit}` : ""}
          </p>
        </div>
      </aside>
      {mobile && (
        <div className="nav-backdrop" onClick={() => setMobile(false)} />
      )}
      <div className="main-shell">
        <header>
          <Stack direction="row" alignItems="center" gap={1}>
            <IconButton
              className="menu-toggle"
              onClick={() => setMobile(!mobile)}
              aria-label="Menu"
            >
              <Menu />
            </IconButton>
            <span className="breadcrumb">Robot Planner</span>
            <KeyboardArrowRight fontSize="small" />
            <strong>{t(activePage)}</strong>
          </Stack>
          <Stack direction="row" alignItems="center" gap={1}>
                <Chip
                  size="small"
                  label={t(
                    state?.physical_motion_enabled
                      ? "hardwareReady"
                      : state?.workstation_adapter === "estun_socket"
                        ? state?.hardware_connected
                          ? "robotConnected"
                          : "robotNotConnected"
                        : "simulation",
                  )}
                  color={
                    state?.physical_motion_enabled ||
                    (state?.workstation_adapter === "estun_socket" &&
                      state?.hardware_connected)
                      ? "success"
                      : "warning"
                  }
                  variant="outlined"
                />
            <AssistantChip
              ctx={ctx}
              onManageTokens={openAssistantTokens}
            />
            <Select
              size="small"
              value={i18n.language}
              onChange={(e) => {
                i18n.changeLanguage(e.target.value);
                localStorage.setItem("rp-language", e.target.value);
              }}
              aria-label={t("language")}
            >
              {/* The top bar keeps the short code; the login page shows names. */}
              {availableLanguages.map((language) => (
                <MenuItem key={language.code} value={language.code}>
                  {language.code.toUpperCase()}
                </MenuItem>
              ))}
            </Select>
            <Avatar
              sx={{
                width: 32,
                height: 32,
                bgcolor: "#dcebe7",
                color: "#126c67",
              }}
            >
              {user.username[0].toUpperCase()}
            </Avatar>
            <IconButton
              title={t("logout")}
              onClick={async () => {
                try {
                  await api("/logout", {});
                } finally {
                  setCsrf("");
                  setUser(null);
                }
                setState(null);
                setEvents([]);
                cursor.current = 0;
              }}
            >
              <Logout fontSize="small" />
            </IconButton>
          </Stack>
        </header>
        <div className="control-bar">
          <Stack direction="row" gap={1} alignItems="center">
            <span className={`status-dot ${online ? "on" : ""}`} />
            <span>{online ? t("connected") : t("offline")}</span>
            <span className="bar-divider" />
            <span>
              {state?.control
                ? `${t("owner")}: ${state.control.username}`
                : t("noOwner")}
            </span>
          </Stack>
          <Stack direction="row" gap={1}>
            <Button
              size="small"
              variant={motionOpen ? "contained" : "outlined"}
              startIcon={<MotionIcon size={24} />}
              aria-pressed={motionOpen}
              onClick={() => setMotionOpen(!motionOpen)}
            >
              {t("motionPanelButton")}
            </Button>
            {owned ? (
              <Button size="small" onClick={() => command("control.release")}>
                {t("releaseControl")}
              </Button>
            ) : (
              <Button
                size="small"
                variant="contained"
                disabled={!online}
                onClick={() =>
                  command(
                    state?.control && user.role === "technician"
                      ? "control.takeover"
                      : "control.acquire",
                  )
                }
              >
                {state?.control && user.role === "technician"
                  ? t("takeover")
                  : t("takeControl")}
              </Button>
            )}
          </Stack>
        </div>
        <UnknownOutcomeGate
          state={state}
          user={user}
          online={online}
          navigate={navigate}
          onAcknowledged={() => {
            void refreshState();
            void reload();
          }}
        />
        <main>
          {!online && (
            <Alert severity="warning" sx={{ mb: 2 }}>
              {t("offline")}
            </Alert>
          )}
          {state ? (
            <>
              {activePage === "workstation" && (
                <Dashboard ctx={ctx} events={events} />
              )}
              {activePage === "parts" && <PartsView ctx={ctx} />}
              {activePage === "ai" && <AiVisionView ctx={ctx} />}
              {activePage === "review" && <ReviewView ctx={ctx} />}
              {activePage === "history" && <HistoryView ctx={ctx} />}
              {activePage === "settings" && <SettingsView ctx={ctx} />}
              {activePage === "path" && (
                <PathView ctx={ctx} onOpenMotions={() => setMotionOpen(true)} />
              )}
              {activePage === "vision" && <VisionView ctx={ctx} />}
            </>
          ) : (
            <CircularProgress />
          )}
        </main>
        <footer>
          {t(
            state?.physical_motion_enabled
              ? "physicalReady"
              : state?.workstation_adapter === "estun_socket"
                ? "physicalRealWarning"
                : "physicalWarning",
          )}
        </footer>
      </div>
      {/* The panel reads ctx.state, which is null until the first state
          arrives after login; mounted without it the whole page went white. */}
      {state && (
        <MotionPanel
          ctx={ctx}
          open={motionOpen}
          onClose={() => setMotionOpen(false)}
        />
      )}
      {state && (
        <AssistantApprovalDialog
          ctx={ctx}
          onNotice={setAssistantNotice}
        />
      )}
      <Snackbar
        open={!!assistantNotice}
        autoHideDuration={8000}
        onClose={() => setAssistantNotice("")}
      >
        <Alert severity="info" onClose={() => setAssistantNotice("")}>
          {assistantNotice}
        </Alert>
      </Snackbar>
      {notice}
    </div>
  );
}

function Login({
  setup,
  signIn,
  children,
}: {
  setup: any;
  signIn: (u: string, p: string) => void;
  children: any;
}) {
  const { t, i18n } = useTranslation();
  const [username, setUsername] = useState(""),
    [password, setPassword] = useState("");
  return (
    <div className="login-shell">
      <div className="login-art">
        <div className="brand">
          <div className="brand-mark">Rp</div>Robot Planner
        </div>
        <div>
          <p className="eyebrow">PLAN · TEACH · EXECUTE</p>
          <h1>{t("welcome")}</h1>
          <p>{t("subtitle")}</p>
          <div className="orbit">
            <PrecisionManufacturing sx={{ fontSize: 120 }} />
          </div>
        </div>
        <small>LOCAL-FIRST ROBOTICS PLATFORM</small>
      </div>
      <div className="login-panel">
        <Paper className="login-card" elevation={0}>
          <Select
            size="small"
            value={i18n.language}
            onChange={(e) => {
              i18n.changeLanguage(e.target.value);
              localStorage.setItem("rp-language", e.target.value);
            }}
          >
            {availableLanguages.map((language) => (
              <MenuItem key={language.code} value={language.code}>
                {language.languageName}
              </MenuItem>
            ))}
          </Select>
          <Typography variant="h4" sx={{ mt: 4, mb: 1 }}>
            {setup?.required ? t("setup") : t("login")}
          </Typography>
          <Typography color="text.secondary" sx={{ mb: 4 }}>
            {setup?.required ? t("setupHint") : "Robot Planner"}
          </Typography>
          {setup?.required && !setup.local ? (
            <Alert severity="info">{t("localOnly")}</Alert>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                signIn(username, password);
              }}
            >
              <Stack gap={2}>
                <TextField
                  label={t("username")}
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  autoComplete="username"
                  required
                />
                <TextField
                  label={t("password")}
                  value={password}
                  type="password"
                  onChange={(e) => setPassword(e.target.value)}
                  autoComplete={
                    setup?.required ? "new-password" : "current-password"
                  }
                  required
                  slotProps={{ htmlInput: { minLength: 10 } }}
                />
                <Button
                  type="submit"
                  variant="contained"
                  size="large"
                  endIcon={<ArrowForward />}
                >
                  {setup?.required ? t("setup") : t("login")}
                </Button>
              </Stack>
            </form>
          )}
          <Typography variant="caption" component="p" sx={{ mt: 4 }}>
            {t("httpHint")}
          </Typography>
        </Paper>
      </div>
      {children}
    </div>
  );
}

export function PageTitle({
  title,
  subtitle,
  action,
}: {
  title: string;
  subtitle?: string;
  action?: any;
}) {
  return (
    <div className="page-title">
      <div>
        <Typography variant="h4">{title}</Typography>
        {subtitle && (
          <Typography color="text.secondary" sx={{ mt: 1 }}>
            {subtitle}
          </Typography>
        )}
      </div>
      {action}
    </div>
  );
}
export function Card({
  title,
  children,
  action,
}: {
  title?: string;
  children: any;
  action?: any;
}) {
  return (
    <Paper elevation={0} className="panel">
      {title && (
        <div className="panel-heading">
          <Typography variant="h6">{title}</Typography>
          {action}
        </div>
      )}
      {children}
    </Paper>
  );
}

// The workstation page (T-064): the robot model with the running task beside
// it, the whole MoveAll form and the destination points below it, and the event
// log as a collapsed section at the end. It replaces the separate Tasks page;
// the form itself is unchanged.
function Dashboard({ ctx, events }: { ctx: Context; events: any[] }) {
  const { t } = useTranslation();
  const { state, command } = ctx;
  const active = state.active;
  const status = state.latest_job?.state || "idle";
  const physicalJob = state.latest_job?.snapshot?.mode === "physical";
  const targetCount = typeof state.latest_job?.snapshot?.count === "number"
    ? state.latest_job.snapshot.count
    : null;
  const verified =
    active?.verified ??
    (status === "completed"
      ? (physicalJob ? state.latest_job?.physical_result?.transferred : targetCount)
      : 0) ??
    0;
  const foxglove = state.observability?.foxglove;
  // The diagnostics are off unless a technician switched them on; that is a
  // normal state, not a warning.
  const foxgloveEnabled = foxglove?.enabled === true;
  const foxgloveState = foxgloveEnabled
    ? foxglove?.state || "stopped"
    : t("foxgloveOff");
  const foxgloveSocket = `ws://${location.hostname}:${foxglove?.port || 8765}`;
  // The run reports the skill it executes now in `active.phase`
  // (robot_planner/core.py, `_physical_event`); without a run the job state is
  // shown instead.
  const phase = active?.phase || status;
  const phaseLabel = t(`skillLabel_${phase}`, {
    defaultValue: t(`simulationPhase_${phase}`, {
      defaultValue: t(phase, { defaultValue: phase }),
    }),
  });
  // The last accepted skill is the newest entry of the commissioning evidence,
  // which the server keeps per skill with its completion time.
  const acceptedSkills = Object.values(
    state.commissioning_evidence?.skills || {},
  ) as any[];
  const lastSkill = acceptedSkills.reduce<any>(
    (latest, entry) =>
      (entry?.completed_ns || 0) > (latest?.completed_ns || 0) ? entry : latest,
    null,
  );
  const lastSkillLabel = lastSkill
    ? t(`skillLabel_${lastSkill.skill}`, { defaultValue: lastSkill.skill })
    : "—";
  const lastSkillTime = lastSkill?.completed_ns
    ? new Date(lastSkill.completed_ns / 1e6).toLocaleTimeString()
    : "";
  return (
    <>
      <PageTitle
        title={t("workstation")}
        subtitle={t("subtitle")}
        // Two approved pictures: how the cell works, then what this page shows.
        action={
          <InfographicHelp names={["overview", "page-workstation"]} />
        }
      />
      <div className="dashboard-grid">
        <Card
          title={t("robotVisualization")}
          action={
            <Stack direction="row" gap={1}>
              <Chip
                label={ctx.state.capabilities.mujoco ? "MuJoCo 3.13" : t("mujocoUnavailable")}
                size="small"
                color={ctx.state.capabilities.mujoco ? "success" : "warning"}
              />
              <Chip label="URDF" size="small" variant="outlined" />
              <Chip
                label={`Foxglove: ${foxgloveState}`}
                size="small"
                color={
                  !foxgloveEnabled
                    ? "default"
                    : foxglove?.state === "running"
                      ? "success"
                      : "warning"
                }
              />
              <Button
                size="small"
                startIcon={<OpenInNew />}
                disabled={foxglove?.state !== "running"}
                onClick={() => openFoxgloveDesktop(foxgloveSocket)}
              >
                {t("openFoxglove")}
              </Button>
            </Stack>
          }
        >
          <RobotModelViewer
            modelId={state.workstation.robot_model_id}
            version={state.workstation.robot_model_version}
            status={state.robot_model?.status}
            activeTool={state.active_tool_profile}
            jointState={state.joint_state}
            plannedTrajectory={state.simulation?.joint_trajectory}
            playback={state.simulation_playback}
            onReplay={() => command("simulation.replay")}
          />
          <div className="scene-legend">
            <span>
              <i style={{ background: "#126c67" }} />
              {t("source")}
            </span>
            <span>
              <i style={{ background: "#edac67" }} />
              {t("destination")}
            </span>
            <span>
              {state.workstation.name} · {state.workstation.model}
            </span>
          </div>
        </Card>
        <Card title={t("task")}>
          <div className="task-summary">
            <span className="eyebrow">MOVE ALL</span>
            <Typography variant="h5">
              {state.latest_job?.snapshot?.object?.name || t("idle")}
            </Typography>
            <Stack direction="row" gap={1} alignItems="center" sx={{ mt: 2 }} flexWrap="wrap">
              <Typography variant="caption" color="text.secondary">
                {t("result")}:
              </Typography>
              <Chip
                label={t(status)}
                color={status === "completed" ? "success" : status === "failed" ? "error" : "default"}
              />
            </Stack>
            <Typography variant="body2" sx={{ mt: 2 }}>
              {t("taskPhase")}: {phaseLabel}
            </Typography>
            <Typography variant="body2">
              {t("lastSkill")}: {lastSkillLabel}
              {lastSkillTime ? ` · ${lastSkillTime}` : ""}
            </Typography>
            <LinearProgress
              variant={physicalJob && targetCount === null && active ? "indeterminate" : "determinate"}
              value={status === "completed" ? 100 : targetCount ? Math.min(100, (verified / targetCount) * 100) : 0}
              sx={{ my: 3, height: 8, borderRadius: 4 }}
            />
            <Typography color="text.secondary">
              {verified} / {state.latest_job?.snapshot?.count === "all" ? t("allParts") : targetCount || "—"} ·{" "}
              {t("progress")}
            </Typography>
            {physicalJob && state.latest_job?.reason === "LEARNED_PARTS_EXHAUSTED" && (
              <Alert severity="info" sx={{ mt: 2 }}>
                {t("learnedPartsExhausted", { count: state.latest_job?.physical_result?.unmatched_count || 0 })}
              </Alert>
            )}
            {state.latest_job?.reason &&
              state.latest_job.reason !== "LEARNED_PARTS_EXHAUSTED" && (
                <Alert
                  severity={status === "failed" ? "error" : "warning"}
                  sx={{ mt: 2 }}
                >
                  {t("reason")}: {reasonText(t, state.latest_job.reason)}
                </Alert>
              )}
            <Divider sx={{ my: 3 }} />
            <Stack gap={1}>
              <Button
                variant="outlined"
                startIcon={status === "paused" ? <PlayArrow /> : <Pause />}
                disabled={!active || !ctx.online || !state.control?.owned}
                onClick={() =>
                  command(status === "paused" ? "tasks.resume" : "tasks.pause")
                }
              >
                {t(status === "paused" ? "resume" : "pause")}
              </Button>
              <Button
                color="error"
                variant="outlined"
                startIcon={<Stop />}
                disabled={!active || !ctx.online}
                onClick={() => command("tasks.stop")}
              >
                {t("stop")}
              </Button>
              <Typography variant="caption">{t("stopHint")}</Typography>
            </Stack>
          </div>
        </Card>
      </div>
      <section className="tasks-section">
        <Typography variant="h5">{t("tasks")}</Typography>
        <Typography color="text.secondary" sx={{ mt: 1, mb: 2 }}>
          {t(
            state.workstation_adapter === "estun_socket"
              ? "physicalRealWarning"
              : "physicalWarning",
          )}
        </Typography>
        <TasksSection ctx={ctx} />
      </section>
      {/* The event log is collapsed by default; History keeps the full record. */}
      <details className="panel events-panel">
        <summary>{t("events")}</summary>
        <div className="event-list">
          {events.length ? (
            events
              .slice(-8)
              .reverse()
              .map((e) => (
                <div className="event-row" key={e.sequence}>
                  <span className="event-mark" />
                  <span>{e.type}</span>
                  <small>{e.actor}</small>
                  <time>
                    {new Date(e.timestamp_ns / 1e6).toLocaleTimeString()}
                  </time>
                </div>
              ))
          ) : (
            <Typography color="text.secondary">{t("empty")}</Typography>
          )}
        </div>
      </details>
    </>
  );
}

// The task form selections outlive the page: one localStorage key per field,
// all with the rp-tasks- prefix. A stored id is only a hint until the server
// lists the profiles, and it is dropped when the list no longer offers it.
const taskStorageKeys = {
  object: "rp-tasks-object",
  manipulation: "rp-tasks-manipulation",
  cell: "rp-tasks-cell",
  physicalCount: "rp-tasks-physical-count",
  simulatedCount: "rp-tasks-simulated-count",
};

function storedValue(key: string): string {
  return localStorage.getItem(key) || "";
}

function storedPhysicalCount(): string {
  const value = storedValue(taskStorageKeys.physicalCount);
  if (value === "all") return "all";
  return /^[1-9][0-9]*$/.test(value) && Number.isSafeInteger(Number(value))
    ? value
    : "all";
}

function TasksSection({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  // The recognition method of a run: `part` is the part's own method
  // (robot_planner/core.py, `_recognition_method`); the other two override it.
  const runMethodLabel = (method?: string | null) => {
    if (!method) return "";
    if (method === "part") return t("runMethodPart");
    if (method === "classic") return t("runMethodClassic");
    if (method === "ai_vision") return t("runMethodAi");
    if (method === "vision_process") return t("runMethodVision");
    if (method === "bin_picking") return t("runMethodBinPicking");
    return method;
  };
  const [object, setObject] = useState(() => storedValue(taskStorageKeys.object)),
    [manip, setManip] = useState(() => storedValue(taskStorageKeys.manipulation)),
    [count, setCount] = useState(() => {
      const stored = Number(storedValue(taskStorageKeys.simulatedCount));
      return Number.isInteger(stored) && stored >= 1 ? stored : 3;
    }),
    [physicalCount, setPhysicalCount] = useState<string>(storedPhysicalCount),
    [runMethod, setRunMethod] = useState<RunMethod>("part"),
    [visionProcesses, setVisionProcesses] = useState<any[]>([]),
    [visionProcessId, setVisionProcessId] = useState(""),
    // Text of the four bin-picking fields, kept so a half-typed number does not
    // jump back mid-typing (same pattern as settings/CellPosesTab.tsx).
    [binText, setBinText] = useState<BinFieldText>(loadBinFields),
    [runMode, setRunMode] = useState<"once" | "production">("once"),
    [pollS, setPollS] = useState(5),
    [fault, setFault] = useState(""),
    // Laser test options (T-102). They are sent with the physical start: the
    // look is a dry run over one part and never picks.
    [laserLook, setLaserLook] = useState(false),
    [laserOffsetX, setLaserOffsetX] = useState("0"),
    [laserOffsetY, setLaserOffsetY] = useState("0"),
    [laserLog, setLaserLog] = useState(false);
  const [operatorDialogOpen, setOperatorDialogOpen] = useState(false);
  const [operatorError, setOperatorError] = useState("");
  const [operatorStarting, setOperatorStarting] = useState(false);
  const [physicalCells, setPhysicalCells] = useState<any[]>([]);
  const [cellsLoaded, setCellsLoaded] = useState(false);
  const [physicalCellId, setPhysicalCellId] = useState(() =>
    storedValue(taskStorageKeys.cell),
  );
  const physicalPreview = ctx.state.physical_preview;
  useEffect(() => {
    let cancelled = false;
    setCellsLoaded(false);
    void api("/profiles/cells").then((values: any[]) => {
      if (cancelled) return;
      setPhysicalCells(values.filter((value) => value.status === "verified"));
      setCellsLoaded(true);
    });
    return () => {
      cancelled = true;
    };
  }, [ctx.state.workstation.id]);
  // Vision processes for the run method "Vision process" (T-081). A server that
  // does not know the profile kind yet answers an error; the selector then
  // stays disabled instead of breaking the pick-and-place form.
  useEffect(() => {
    let cancelled = false;
    void api("/profiles/vision_processes")
      .then((values: any[]) => {
        if (!cancelled) {
          setVisionProcesses(Array.isArray(values) ? values : []);
        }
      })
      .catch(() => {
        if (!cancelled) setVisionProcesses([]);
      });
    return () => {
      cancelled = true;
    };
  }, [ctx.state.workstation.id]);
  const trainedVisionProcesses = visionProcesses.filter(
    (value: any) => !value.archived && !!value.locator?.trained,
  );
  const trainedVisionIds = trainedVisionProcesses
    .map((value: any) => value.id)
    .join(",");
  // The profile lists arrive after the state does, so a stored id is checked
  // only once the server has answered with something to compare it against.
  const [profilesReady, setProfilesReady] = useState(false);
  useEffect(() => {
    if (
      ctx.objects.length ||
      ctx.archivedObjects.length ||
      ctx.manipulations.length
    ) {
      setProfilesReady(true);
    }
  }, [ctx.objects, ctx.archivedObjects, ctx.manipulations]);
  const objectPreselectDone = useRef(false);
  const cellPreselectDone = useRef(false);
  useEffect(() => {
    if (!profilesReady) return;
    const verified = ctx.objects.filter(
      (value: any) => value.status === "verified",
    );
    if (object && !verified.some((value: any) => value.id === object)) {
      setObject("");
      return;
    }
    if (!objectPreselectDone.current) {
      objectPreselectDone.current = true;
      if (!object && verified.length === 1) setObject(verified[0].id);
    }
  }, [profilesReady, object, ctx.objects]);
  useEffect(() => {
    if (!profilesReady || !manip) return;
    const offered = ctx.manipulations.some(
      (value: any) =>
        value.id === manip &&
        value.object_id === object &&
        value.status === "verified",
    );
    if (!offered) setManip("");
  }, [profilesReady, manip, object, ctx.manipulations]);
  useEffect(() => {
    if (!cellsLoaded) return;
    if (
      physicalCellId &&
      !physicalCells.some((cell: any) => cell.id === physicalCellId)
    ) {
      setPhysicalCellId("");
      return;
    }
    if (!cellPreselectDone.current) {
      cellPreselectDone.current = true;
      if (!physicalCellId && physicalCells.length === 1) {
        setPhysicalCellId(physicalCells[0].id);
      }
    }
  }, [cellsLoaded, physicalCellId, physicalCells]);
  useEffect(() => {
    localStorage.setItem(taskStorageKeys.object, object);
  }, [object]);
  useEffect(() => {
    localStorage.setItem(taskStorageKeys.manipulation, manip);
  }, [manip]);
  useEffect(() => {
    localStorage.setItem(taskStorageKeys.cell, physicalCellId);
  }, [physicalCellId]);
  useEffect(() => {
    localStorage.setItem(taskStorageKeys.physicalCount, physicalCount);
    localStorage.setItem(taskStorageKeys.simulatedCount, String(count));
  }, [physicalCount, count]);
  const enabled = ctx.online && ctx.state.control?.owned;
  const options = ctx.manipulations.filter(
    (m) => m.object_id === object && m.status === "verified",
  );
  const physicalCountValid = physicalCount === "all" || (
    /^[1-9][0-9]*$/.test(physicalCount) && Number.isSafeInteger(Number(physicalCount))
  );
  // The part's own recognition method and its active AI model
  // (ctx.state.part_methods from core.py, `part_methods`).
  const partMethods = ctx.state.part_methods || {};
  const partMethod = object ? partMethods[object] : undefined;
  const partHasModel = !!partMethod?.model_id;
  const productionActive = runMode === "production";
  const productionPollValid =
    Number.isInteger(pollS) && pollS >= 1 && pollS <= 120;
  // Production needs the count "all" (core.py, `_start_operator_confirmed_job`),
  // so the count select is forced there and the fields below use this value.
  const effectiveCount = productionActive ? "all" : physicalCount;
  const effectiveCountValid = productionActive || physicalCountValid;
  const physicalCountLabel = effectiveCount === "all" ? t("allParts") : effectiveCount;
  const selectedPartName =
    ctx.objects.find((value: any) => value.id === object)?.name || "";
  // Today's path: the full gate is open and a manipulation is selected. The
  // operator path: the controller link is fresh and offers the pick skills,
  // which the operator confirms in the dialog instead of a readback.
  const physicalFullGateReady = !!ctx.state.physical_motion_enabled && !!manip;
  // Production runs only on the operator-confirmed path. The full gate starts a
  // one-off run and has no production mode (core.py, `_start_physical_job`).
  const productionPathAllowed =
    !physicalFullGateReady && !!ctx.state.operator_run_available;
  // The laser look (T-102): a dry run allowed only in the Once mode with count
  // 1. The server accepts it only with transfer verification off, which today
  // is the operator-confirmed path, so it needs that path in the link.
  const laserLookAvailable = !productionActive && effectiveCount === "1";
  const laserLookPathReady = !!ctx.state.operator_run_available;
  const laserOffsetXValid = laserOffsetValid(laserOffsetX);
  const laserOffsetYValid = laserOffsetValid(laserOffsetY);
  const laserLookValid =
    !laserLook ||
    (laserLookAvailable &&
      laserLookPathReady &&
      laserOffsetXValid &&
      laserOffsetYValid);
  useEffect(() => {
    // A part without an active model cannot run AI vision; the server would
    // refuse the run with AI_MODEL_REQUIRED.
    if (runMethod === "ai_vision" && !partHasModel) setRunMethod("part");
  }, [runMethod, partHasModel]);
  useEffect(() => {
    // "Vision process" needs a trained, non-archived process. When the list
    // loses the selected one, the first remaining process takes its place.
    if (runMethod !== "vision_process") return;
    if (!trainedVisionProcesses.length) {
      setRunMethod("part");
      return;
    }
    if (
      !trainedVisionProcesses.some(
        (value: any) => value.id === visionProcessId,
      )
    ) {
      setVisionProcessId(trainedVisionProcesses[0].id);
    }
  }, [runMethod, visionProcessId, trainedVisionIds]);
  useEffect(() => {
    if (runMode === "production" && !productionPathAllowed) setRunMode("once");
  }, [runMode, productionPathAllowed]);
  useEffect(() => {
    // The look exists only for a single part in the Once mode; leaving that
    // combination drops the tick instead of sending an option the server
    // refuses.
    if (!laserLookAvailable) setLaserLook(false);
  }, [laserLookAvailable]);
  // Bin-picking fields (T-113). A request carries the numbers, never the text;
  // an invalid field keeps its error and the gates below refuse to start.
  const bin = parseBinFields(binText);
  const changeBinField = (key: BinFieldKey, text: string) => {
    const next = { ...binText, [key]: text };
    setBinText(next);
    const parsed = parseBinFields(next);
    if (parsed.valid) saveBinParams(parsed.params);
  };
  // The method-specific fields of every request that sends `method`. One helper
  // keeps the four call sites from drifting apart; only the two methods with
  // extra fields add a key, so the other payloads stay exactly as they were.
  const methodFields = (method: RunMethod) => ({
    ...(method === "vision_process"
      ? { vision_process_id: visionProcessId }
      : {}),
    ...(method === "bin_picking" ? { bin_params: bin.params } : {}),
  });
  const methodFieldsValid = runMethod !== "bin_picking" || bin.valid;
  const visionReady =
    runMethod !== "vision_process" || !!visionProcessId;
  const operatorRunReady =
    !!ctx.state.operator_run_available &&
    !!object &&
    !!physicalCellId &&
    effectiveCountValid &&
    visionReady &&
    methodFieldsValid;
  const physicalMoveAllDisabled =
    !enabled || ctx.state.busy || !object || !effectiveCountValid ||
    !visionReady ||
    !methodFieldsValid ||
    !laserLookValid ||
    (productionActive && !productionPollValid) ||
    !(physicalFullGateReady || operatorRunReady);
  // The run that is active now, if any (ctx.state.active from core.py,
  // `_start_operator_confirmed_job`). `active.production` is null for a
  // one-off run; the operator path fills `waiting`, `looks` and
  // `finish_requested` while a production run waits.
  const active = ctx.state.active;
  const activeProduction = active?.production;
  const activeWaiting = activeProduction?.waiting;
  const activePaused = ctx.state.latest_job?.state === "paused";
  const openOperatorDialog = () => {
    setOperatorError("");
    setOperatorDialogOpen(true);
  };
  const startOperatorRun = async () => {
    if (operatorStarting) return;
    setOperatorStarting(true);
    setOperatorError("");
    try {
      await api("/commands", {
        request_id: uuid(),
        expected_revision: ctx.state.revision ?? 0,
        action: "tasks.physical.start",
        params: {
          object_id: object,
          cell_profile_id: physicalCellId,
          count: effectiveCount === "all" ? "all" : Number(effectiveCount),
          method: runMethod,
          ...methodFields(runMethod),
          ...(productionActive
            ? { mode: "production", poll_s: pollS }
            : {}),
          // The laser test options; the look never picks and the operator path
          // is the one with transfer verification off.
          ...(laserLook && laserLookAvailable
            ? {
                laser_look: {
                  offset_mm: [Number(laserOffsetX), Number(laserOffsetY)],
                },
              }
            : {}),
          ...(laserLog && !laserLook ? { laser_log: true } : {}),
          operator_confirmation: {
            automatic_mode: true,
            no_alarm: true,
            tool_active: true,
            workspace_clear: true,
          },
        },
      });
      setOperatorDialogOpen(false);
      await ctx.reload().catch(() => {});
    } catch (e) {
      // ctx.command would report the refusal only through the global message
      // with the raw code, so the dialog reads and translates the code itself.
      setOperatorError(t((e as Error).message, { defaultValue: (e as Error).message }));
    } finally {
      setOperatorStarting(false);
    }
  };
  return (
    <>
      <div className="two-columns">
        <Card title="MoveAll">
          <Stack gap={2}>
            <TextField
              select
              label={t("object")}
              value={object}
              onChange={(e) => {
                setObject(e.target.value);
                setManip("");
              }}
            >
              <MenuItem value="">{t("choose")}</MenuItem>
              {ctx.objects
                .filter((o) => o.status === "verified")
                .map((o) => (
                  <MenuItem key={o.id} value={o.id}>
                    {o.name} · r{o.revision}
                  </MenuItem>
                ))}
            </TextField>
            {object && (
              <Typography variant="caption" color="text.secondary">
                {t("partRecognitionMethod")}:{" "}
                {partMethod?.method === "ai_vision"
                  ? t("recognitionMethodAi", {
                      name: partMethod.model_name,
                      revision: partMethod.model_revision,
                    })
                  : partMethod
                    ? t("recognitionMethodClassic")
                    : t("recognitionMethodUnknown")}
              </Typography>
            )}
            <TextField
              select
              label={t("runMethod")}
              value={runMethod}
              onChange={(event) =>
                setRunMethod(event.target.value as RunMethod)
              }
              disabled={!object}
            >
              <MenuItem value="part">{t("runMethodPart")}</MenuItem>
              <MenuItem value="classic">{t("runMethodClassic")}</MenuItem>
              <MenuItem value="ai_vision" disabled={!partHasModel}>
                {t("runMethodAi")}
              </MenuItem>
              <MenuItem
                value="vision_process"
                disabled={!trainedVisionProcesses.length}
              >
                {t("runMethodVision")}
              </MenuItem>
              <MenuItem value="bin_picking">
                {t("runMethodBinPicking")}
              </MenuItem>
            </TextField>
            {runMethod === "vision_process" && (
              <TextField
                select
                label={t("runMethodVisionProcess")}
                value={visionProcessId}
                onChange={(event) => setVisionProcessId(event.target.value)}
              >
                <MenuItem value="">{t("choose")}</MenuItem>
                {trainedVisionProcesses.map((process: any) => (
                  <MenuItem key={process.id} value={process.id}>
                    {process.name} · r{process.revision}
                  </MenuItem>
                ))}
              </TextField>
            )}
            {runMethod === "bin_picking" && (
              <BinPickingFields
                text={binText}
                invalid={bin.invalid}
                onChange={changeBinField}
              />
            )}
            {object && !partHasModel && (
              <Typography variant="caption" color="text.secondary">
                {t("runMethodAiUnavailable")}
              </Typography>
            )}
            {!trainedVisionProcesses.length && (
              <Typography variant="caption" color="text.secondary">
                {t("runMethodVisionUnavailable")}
              </Typography>
            )}
            <TextField
              select
              label={t("manipulations")}
              value={manip}
              onChange={(e) => setManip(e.target.value)}
            >
              <MenuItem value="">{t("choose")}</MenuItem>
              {options.map((m) => (
                <MenuItem value={m.id} key={m.id}>
                  {m.name}
                </MenuItem>
              ))}
            </TextField>
            <TextField
              type="number"
              label={t("count")}
              value={count}
              onChange={(e) => setCount(Number(e.target.value))}
              slotProps={{ htmlInput: { min: 1, max: 30 } }}
            />
            <TextField
              select
              label={t("fault")}
              value={fault}
              onChange={(e) => setFault(e.target.value)}
            >
              {["", "camera", "grip", "place", "disconnect"].map((f) => (
                <MenuItem key={f} value={f}>
                  {t(f || "none")}
                </MenuItem>
              ))}
            </TextField>
            <Button
              variant="contained"
              startIcon={<PlayArrow />}
              disabled={!enabled || ctx.state.busy || !object || !manip}
              onClick={() =>
                ctx.command("tasks.start", {
                  object_id: object,
                  manipulation_id: manip,
                  count,
                  fault,
                })
              }
            >
              {t("simulationRun")}
            </Button>
            <TextField
              select
              label={t("physicalCell")}
              value={physicalCellId}
              onChange={(event) => setPhysicalCellId(event.target.value)}
            >
              <MenuItem value="">{t("choose")}</MenuItem>
              {physicalCells.map((cell) => (
                <MenuItem key={cell.id} value={cell.id}>{cell.name} · r{cell.revision}</MenuItem>
              ))}
            </TextField>
            <Button
              variant="outlined"
              disabled={!enabled || ctx.state.busy || !object || !physicalCellId || !visionReady || !methodFieldsValid}
              onClick={() => ctx.command("tasks.physical.one.preview", {
                object_id: object,
                cell_profile_id: physicalCellId,
                method: runMethod,
                ...methodFields(runMethod),
              })}
            >
              {t("previewPhysicalPart")}
            </Button>
            {physicalPreview?.object_id === object && (
              <Stack gap={1}>
                <Typography variant="body2">
                  {t("physicalCandidate", {
                    name: physicalPreview.object_name,
                    match: Number(physicalPreview.match_score).toFixed(3),
                    confidence: Number(physicalPreview.confidence).toFixed(3),
                  })}
                </Typography>
                <Typography variant="caption">
                  {t("physicalPickPosition")}: {physicalPreview.position_base_m.map((value: number) => (value * 1000).toFixed(1)).join(", ")} mm · {t("dropAboveBox")}
                </Typography>
                <Box sx={{ position: "relative", width: "100%", maxWidth: 480 }}>
                  <img src={`/api/v1/assets/${physicalPreview.asset_id}`} alt={t("previewPhysicalPart")} style={{ display: "block", width: "100%" }} />
                  <Box sx={{
                    position: "absolute", border: "2px solid #00c48c", pointerEvents: "none",
                    left: `${100 * physicalPreview.bbox_px[0] / physicalPreview.image_width}%`,
                    top: `${100 * physicalPreview.bbox_px[1] / physicalPreview.image_height}%`,
                    width: `${100 * physicalPreview.bbox_px[2] / physicalPreview.image_width}%`,
                    height: `${100 * physicalPreview.bbox_px[3] / physicalPreview.image_height}%`,
                  }} />
                </Box>
                <Button
                  variant="contained"
                  color="warning"
                  disabled={!enabled || ctx.state.busy || !ctx.state.physical_motion_enabled || !manip || !visionReady || !methodFieldsValid}
                  onClick={() => {
                    if (window.confirm(t("confirmOnePhysicalPart"))) {
                      void ctx.command("tasks.physical.one.start", {
                        object_id: object,
                        manipulation_id: manip,
                        preview_id: physicalPreview.id,
                        method: runMethod,
                        ...methodFields(runMethod),
                      });
                    }
                  }}
                >
                  {t("transferOnePhysicalPart")}
                </Button>
              </Stack>
            )}
            <TextField
              select
              label={t("runMode")}
              value={runMode}
              onChange={(event) => {
                const mode = event.target.value as "once" | "production";
                setRunMode(mode);
                // Production needs the count "all"; the select is disabled
                // while it is chosen.
                if (mode === "production") setPhysicalCount("all");
              }}
            >
              <MenuItem value="once">{t("runModeOnce")}</MenuItem>
              <MenuItem value="production" disabled={!productionPathAllowed}>
                {t("runModeProduction")}
              </MenuItem>
            </TextField>
            {physicalFullGateReady && (
              <Typography variant="caption" color="text.secondary">
                {t("runModeProductionFullGate")}
              </Typography>
            )}
            {productionActive && (
              <TextField
                type="number"
                label={t("productionPoll")}
                value={pollS}
                error={!productionPollValid}
                helperText={
                  productionPollValid ? undefined : t("productionPollInvalid")
                }
                onChange={(event) => setPollS(Number(event.target.value))}
                slotProps={{ htmlInput: { min: 1, max: 120, step: 1 } }}
              />
            )}
            <Button
              variant="outlined"
              color="error"
              disabled={physicalMoveAllDisabled}
              onClick={() => {
                // A laser look needs transfer verification off, which is the
                // operator-confirmed path, so it always opens that dialog.
                if (physicalFullGateReady && !laserLook) {
                  if (window.confirm(t("confirmPhysicalMoveAll", { count: physicalCountLabel }))) {
                    void ctx.command("tasks.physical.start", {
                      object_id: object,
                      manipulation_id: manip,
                      count: effectiveCount === "all" ? "all" : Number(effectiveCount),
                      method: runMethod,
                      ...methodFields(runMethod),
                      ...(laserLog ? { laser_log: true } : {}),
                    });
                  }
                  return;
                }
                openOperatorDialog();
              }}
            >
              {laserLook && laserLookAvailable
                ? t("laserLookStart")
                : t("physicalMoveAll")}
            </Button>
            <TextField
              select
              label={t("physicalCount")}
              value={productionActive ? "all" : physicalCount === "all" ? "all" : "count"}
              disabled={productionActive}
              onChange={(e) => setPhysicalCount(e.target.value === "all" ? "all" : "1")}
            >
              <MenuItem value="all">{t("allParts")}</MenuItem>
              <MenuItem value="count">{t("specificCount")}</MenuItem>
            </TextField>
            {!productionActive && physicalCount !== "all" && (
              <TextField
                type="number"
                label={t("specificCount")}
                value={physicalCount}
                error={!physicalCountValid}
                onChange={(e) => setPhysicalCount(e.target.value)}
                slotProps={{ htmlInput: { min: 1, step: 1 } }}
              />
            )}
            {laserLookAvailable && (
              <Stack
                gap={1}
                sx={{ p: 1.5, border: "1px solid #d9e2e4", borderRadius: 2 }}
              >
                <FormControlLabel
                  control={
                    <Checkbox
                      checked={laserLook}
                      disabled={!enabled || !laserLookPathReady}
                      onChange={(event) => {
                        setLaserLook(event.target.checked);
                        // A look never picks, so the pick logging has nothing
                        // to capture in it.
                        if (event.target.checked) setLaserLog(false);
                      }}
                    />
                  }
                  label={t("laserLookTitle")}
                />
                <Typography variant="caption" color="text.secondary">
                  {t("laserLookNote")}
                </Typography>
                {!laserLookPathReady && (
                  <Typography variant="caption" color="warning.main">
                    {t("laserLookPathUnavailable")}
                  </Typography>
                )}
                <Stack
                  direction="row"
                  gap={1.5}
                  flexWrap="wrap"
                  alignItems="flex-start"
                >
                  <TextField
                    type="number"
                    label={t("laserLookOffsetX")}
                    value={laserOffsetX}
                    error={!laserOffsetXValid}
                    onChange={(event) => setLaserOffsetX(event.target.value)}
                    slotProps={{ htmlInput: { min: -10, max: 10, step: 0.5 } }}
                    sx={{ width: 170 }}
                  />
                  <TextField
                    type="number"
                    label={t("laserLookOffsetY")}
                    value={laserOffsetY}
                    error={!laserOffsetYValid}
                    onChange={(event) => setLaserOffsetY(event.target.value)}
                    slotProps={{ htmlInput: { min: -10, max: 10, step: 0.5 } }}
                    sx={{ width: 170 }}
                  />
                </Stack>
                <Typography
                  variant="caption"
                  color={
                    laserOffsetXValid && laserOffsetYValid
                      ? "text.secondary"
                      : "error"
                  }
                >
                  {t("laserLookOffsetHint")}
                </Typography>
              </Stack>
            )}
            <FormControlLabel
              control={
                <Checkbox
                  checked={laserLog}
                  disabled={!enabled || laserLook}
                  onChange={(event) => setLaserLog(event.target.checked)}
                />
              }
              label={t("laserLogTitle")}
            />
            <Typography variant="caption" color="text.secondary">
              {t("laserLogNote")}
            </Typography>
            {active && (
              <div className="run-status">
                <div className="run-status-head">
                  <Typography variant="subtitle2">
                    {t("activeRunTitle")}
                  </Typography>
                  <Chip
                    size="small"
                    color={activeProduction ? "success" : "default"}
                    label={
                      activeProduction
                        ? t("runModeProductionWithPoll", {
                            seconds: activeProduction.poll_s,
                          })
                        : t("runModeOnce")
                    }
                  />
                </div>
                {active.method && (
                  <Typography variant="caption" color="text.secondary">
                    {t("activeRunMethod", {
                      method: runMethodLabel(active.method),
                    })}
                  </Typography>
                )}
                <Typography variant="body2">
                  {t("activeRunMoved", { count: active.verified ?? 0 })}
                </Typography>
                {activeProduction && (
                  <>
                    <Typography
                      variant="body2"
                      color={activeWaiting ? "warning.main" : "text.secondary"}
                    >
                      {activeWaiting
                        ? t("activeRunWaiting", {
                            reason: t(activeWaiting, {
                              defaultValue: activeWaiting,
                            }),
                          })
                        : t("activeRunWorking")}
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      {t("activeRunLooks", {
                        count: activeProduction.looks ?? 0,
                      })}
                    </Typography>
                  </>
                )}
                <Stack direction="row" gap={1} flexWrap="wrap">
                  <Button
                    size="small"
                    variant="outlined"
                    startIcon={activePaused ? <PlayArrow /> : <Pause />}
                    disabled={!ctx.online || !ctx.state.control?.owned}
                    onClick={() =>
                      void ctx.command(
                        activePaused ? "tasks.resume" : "tasks.pause",
                      )
                    }
                  >
                    {t(activePaused ? "resume" : "pause")}
                  </Button>
                  <Button
                    size="small"
                    variant="outlined"
                    color="error"
                    startIcon={<Stop />}
                    disabled={!ctx.online}
                    onClick={() => void ctx.command("tasks.stop")}
                  >
                    {t("stop")}
                  </Button>
                  {activeProduction && (
                    <Button
                      size="small"
                      variant="contained"
                      color="warning"
                      disabled={!ctx.online || !!activeProduction.finish_requested}
                      onClick={() =>
                        void ctx.command("tasks.physical.finish")
                      }
                    >
                      {t("productionFinish")}
                    </Button>
                  )}
                </Stack>
                <Typography variant="caption" color="text.secondary">
                  {t("stopHint")}
                </Typography>
                {activeProduction?.finish_requested && (
                  <Typography variant="caption" color="warning.main">
                    {t("productionFinishRequested")}
                  </Typography>
                )}
              </div>
            )}
            {!ctx.state.physical_motion_enabled && (
              <Typography variant="caption" color="text.secondary">
                {t(ctx.state.operator_run_available ? "operatorRunAvailable" : "physicalCommissioningRequired")}
              </Typography>
            )}
            {!enabled && (
              <Typography variant="caption">{t("controlRequired")}</Typography>
            )}
          </Stack>
        </Card>
        <DestinationPointsCard ctx={ctx} cellProfileId={physicalCellId} />
      </div>
      <Dialog
        open={operatorDialogOpen}
        onClose={() => setOperatorDialogOpen(false)}
        fullWidth
        maxWidth="sm"
      >
        <DialogTitle>{t("operatorRunTitle")}</DialogTitle>
        <DialogContent>
          <Stack gap={2} sx={{ pt: 1 }}>
            <Typography variant="body2">
              {t("operatorRunPart", { name: selectedPartName })}
            </Typography>
            <Typography variant="body2">
              {t("operatorRunCount", { count: physicalCountLabel })}
            </Typography>
            <Typography variant="body2">
              {t("operatorRunMode", {
                mode: t(productionActive ? "runModeProduction" : "runModeOnce"),
              })}
            </Typography>
            {productionActive && (
              <>
                <Typography variant="body2">
                  {t("operatorRunPoll", { seconds: pollS })}
                </Typography>
                <Alert severity="info">
                  {t("operatorRunProduction", { seconds: pollS })}
                </Alert>
              </>
            )}
            <Typography variant="body2">{t("operatorRunDescription")}</Typography>
            {laserLook && laserLookAvailable && (
              <Alert severity="info">
                {t("laserLookDialogLine", {
                  x: Number(laserOffsetX).toFixed(1),
                  y: Number(laserOffsetY).toFixed(1),
                })}
              </Alert>
            )}
            {/* One press of the start button is the operator's confirmation of
                the four statements the server records (user, 2026-11-26: the
                four tick boxes were dropped as a nuisance). */}
            <Alert severity="warning">
              {t("operatorConfirmByRun", {
                button:
                  laserLook && laserLookAvailable
                    ? t("laserLookStart")
                    : t("operatorRunStart"),
              })}
            </Alert>
            <Alert severity="info">{t("operatorRunRecorded")}</Alert>
            {operatorError && <Alert severity="error">{operatorError}</Alert>}
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setOperatorDialogOpen(false)}>{t("cancel")}</Button>
          <Button
            variant="contained"
            color="error"
            disabled={
              operatorStarting ||
              !effectiveCountValid ||
              !visionReady ||
              !laserLookValid ||
              (productionActive && !productionPollValid)
            }
            onClick={() => void startOperatorRun()}
          >
            {laserLook && laserLookAvailable
              ? t("laserLookStart")
              : t("operatorRunStart")}
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
}
export function VectorFields({
  label,
  value,
  onChange,
}: {
  label: string;
  value: number[];
  onChange: (value: number[]) => void;
}) {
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
              onChange(
                value.map((x, j) => (i === j ? Number(e.target.value) : x)),
              )
            }
          />
        ))}
      </div>
    </div>
  );
}

function ReviewView({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const [evidence, setEvidence] = useState<any>(null);
  const jobs = ctx.jobs.filter((j) => j.state === "review");
  const latestJob = ctx.state.latest_job;
  const latestJobKey = latestJob ? `${latestJob.id}:${latestJob.state}` : "";
  useEffect(() => {
    // The job list follows the server: it is re-read when this page opens and
    // again whenever the newest job or the busy flag changes. A physical run
    // ends with its own event, and the page must not wait for a manual reload.
    void ctx.reload().catch(() => {});
  }, [ctx.reload, latestJobKey, ctx.state.busy]);
  return (
    <>
      <PageTitle title={t("review")} subtitle={t("recoveryHint")} />
      {!jobs.length ? (
        <Alert severity="success">{t("noReview")}</Alert>
      ) : (
        jobs.map((job) => (
          <Card key={job.id} title={jobTitle(t, job)}>
            <Alert severity="warning">
              {t("reason")}: {job.reason}
            </Alert>
            <Stack direction="row" gap={1} sx={{ mt: 2 }} flexWrap="wrap">
              <Button
                disabled={!ctx.online || !ctx.state.control?.owned}
                variant="contained"
                onClick={async () =>
                  setEvidence(
                    await ctx.command("review.inspect", { job_id: job.id }),
                  )
                }
              >
                {t("inspect")}
              </Button>
              <Button
                disabled={!ctx.online || !ctx.state.control?.owned}
                onClick={() => {
                  if (window.confirm(t("cancelConfirm")))
                    ctx.command("review.cancel", { job_id: job.id });
                }}
                color="error"
              >
                {t("cancelTask")}
              </Button>
              <Button
                disabled={
                  !evidence?.can_continue ||
                  !ctx.online ||
                  !ctx.state.control?.owned
                }
                onClick={() =>
                  ctx.command("review.continue", { job_id: job.id })
                }
              >
                {t("continueTask")}
              </Button>
            </Stack>
            {evidence && (
              <pre className="evidence">
                {JSON.stringify(evidence, null, 2)}
              </pre>
            )}
          </Card>
        ))
      )}
    </>
  );
}

// A job's display name. Pick-and-place jobs carry the part in the snapshot;
// path runs carry the path instead and have no part, so reading the part name
// alone blanked the History and Review pages after a path run (2026-11-25).
function jobTitle(t: (key: string) => string, job: any): string {
  const snapshot = job?.snapshot ?? {};
  if (snapshot.object?.name) return snapshot.object.name;
  if (snapshot.mode === "path") {
    const name = snapshot.path?.name;
    return name ? `${t("path")}: ${name}` : t("path");
  }
  return t("task");
}

function HistoryView({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  return (
    <>
      <PageTitle title={t("history")} />
      <Card>
        {!ctx.jobs.length ? (
          <Typography>{t("empty")}</Typography>
        ) : (
          ctx.jobs.map((j) => (
            <div className="history-row" key={j.id}>
              <div>
                <strong>{jobTitle(t, j)}</strong>
                <small>
                  {new Date(j.created * 1000).toLocaleString()} ·{" "}
                  {j.id.slice(0, 8)}
                  {j.reason
                    ? ` · ${t("reason")}: ${reasonText(t, j.reason)}`
                    : ""}
                </small>
              </div>
              <Chip
                size="small"
                label={t(j.state)}
                color={j.state === "failed" ? "error" : "default"}
              />
              <Stack direction="row" gap={1}>
                {["json", "mcap"].map((f) => (
                  <Button
                    key={f}
                    size="small"
                    component="a"
                    href={`/api/v1/jobs/${j.id}/export/${f}`}
                    download
                    disabled={["running", "paused", "pause_requested"].includes(
                      j.state,
                    )}
                  >
                    {f.toUpperCase()}
                  </Button>
                ))}
              </Stack>
            </div>
          ))
        )}
      </Card>
    </>
  );
}

