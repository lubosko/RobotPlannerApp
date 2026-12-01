// Settings -> Outputs: the OPC UA server for the PLC (docs/VISION_TOOLS.md,
// "B. OPC UA server"). The server owns the settings and the live status; this
// section shows both, and the node table tells the PLC programmer what to map.
// The password is never returned, so the empty field keeps the saved one.
import {
  Button,
  Chip,
  Divider,
  FormControlLabel,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from "@mui/material";
import { ContentCopy } from "@mui/icons-material";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { api, uuid } from "../api";
import { Card } from "../App";
import {
  OPCUA_LIMITS,
  ipv4Valid,
  opcuaPortValid,
  opcuaUsernameValid,
} from "./outputFields";
import { SecretField } from "./SecretField";
import { useSettings } from "./SettingsProvider";

const STATUS_LABELS: Record<string, string> = {
  off: "opcuaStatusOff",
  starting: "opcuaStatusStarting",
  running: "opcuaStatusRunning",
  failed: "opcuaStatusFailed",
};

const STATUS_COLORS: Record<
  string,
  "default" | "warning" | "info" | "success" | "error"
> = {
  off: "default",
  starting: "info",
  running: "success",
  failed: "error",
};

// ReasonCode (docs/VISION_TOOLS.md, stage 4B). Codes 1-8 reuse the judgment
// texts the Vision page already shows.
const REASON_LABELS: Record<number, string> = {
  0: "opcuaReasonOk",
  1: "NO_PART",
  2: "COUNT_LOW",
  3: "COUNT_HIGH",
  4: "SIZE_OUT_OF_TOLERANCE",
  5: "WRONG_COLOR",
  6: "MEASUREMENT_NOT_FOUND",
  7: "CODE_NOT_READ",
  8: "CODE_MISMATCH",
  9: "opcuaReasonOther",
};

const ERROR_LABELS: Record<number, string> = {
  1: "opcuaErrorProgramUnknown",
  2: "opcuaErrorNotAtInspectA",
  3: "opcuaErrorCaptureFailed",
  4: "opcuaErrorVisionFailed",
  5: "opcuaErrorBusy",
  9: "opcuaErrorOther",
};

// Variable, type and writer are protocol names; only the meaning is translated.
const NODES: [string, string, string, string][] = [
  ["Program", "Int16", "PLC", "opcuaNodeProgram"],
  ["Trigger", "Boolean", "PLC", "opcuaNodeTrigger"],
  ["Ready", "Boolean", "PC", "opcuaNodeReady"],
  ["Busy", "Boolean", "PC", "opcuaNodeBusy"],
  ["Done", "Boolean", "PC", "opcuaNodeDone"],
  ["ResultOK, ResultNG", "Boolean", "PC", "opcuaNodeResult"],
  ["ReasonCode", "Int16", "PC", "opcuaNodeReasonCode"],
  ["Count", "Int16", "PC", "opcuaNodeCount"],
  ["ModelID, ColorID", "Int16", "PC", "opcuaNodeModelColor"],
  ["CodeText", "String", "PC", "opcuaNodeCodeText"],
  ["LengthMm", "Float", "PC", "opcuaNodeLengthMm"],
  ["Xmm, Ymm, AngleDeg", "Float", "PC", "opcuaNodePosition"],
  ["InspectionId", "UInt32", "PC", "opcuaNodeInspectionId"],
  ["Heartbeat", "UInt32", "PC", "opcuaNodeHeartbeat"],
  ["ErrorCode", "Int16", "PC", "opcuaNodeErrorCode"],
  ["TriggersIgnored", "UInt32", "PC", "opcuaNodeTriggersIgnored"],
];

function triggerText(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? new Date(value / 1e6).toLocaleString()
    : "—";
}

export function OutputsSection() {
  const { t } = useTranslation();
  const settings = useSettings();
  const { ctx, enabled, opcua, setOpcua, opcuaBusy, showMessage } = settings;
  const status = (ctx.state.opcua ?? {}) as any;
  const saved = (ctx.state.opcua_settings ?? {}) as any;
  const passwordSet = saved.password_set === true;

  const hostValid = ipv4Valid(opcua.host);
  const portValid = opcuaPortValid(opcua.port);
  const usernameValid = opcuaUsernameValid(opcua.username);
  const passwordLengthValid =
    opcua.password === "" ||
    (opcua.password.length >= OPCUA_LIMITS.passwordMin &&
      opcua.password.length <= OPCUA_LIMITS.passwordMax);
  const passwordPresent =
    opcua.password !== "" || !opcua.username.trim() || passwordSet;
  const canSave =
    enabled &&
    !opcuaBusy &&
    hostValid &&
    portValid &&
    usernameValid &&
    passwordLengthValid &&
    passwordPresent;

  const statusWord = STATUS_LABELS[status.status] ?? "opcuaStatusOff";
  const statusColor = STATUS_COLORS[status.status] ?? "default";
  const last = status.last_result as any;

  const passwordHelper = !passwordLengthValid
    ? t("opcuaInvalidPassword")
    : !passwordPresent
      ? t("opcuaPasswordRequired")
      : passwordSet && !opcua.password
        ? t("opcuaPasswordSet")
        : t("opcuaPasswordHint");

  const copyEndpoint = async () => {
    if (!status.endpoint) return;
    try {
      await navigator.clipboard.writeText(String(status.endpoint));
      showMessage("outputs", t("opcuaEndpointCopied"), "success");
    } catch {
      // A refused clipboard leaves the endpoint selectable in the page.
    }
  };

  return (
    <Card title={t("opcuaTitle")}>
      <Stack gap={2}>
        <FormControlLabel
          control={
            <Switch
              checked={opcua.enabled}
              disabled={!enabled || opcuaBusy}
              onChange={(event) =>
                setOpcua({ ...opcua, enabled: event.target.checked })
              }
            />
          }
          label={t("opcuaEnabled")}
        />
        <Typography variant="body2" color="text.secondary">
          {t("opcuaEnabledHint")}
        </Typography>
        <div className="outputs-fields">
          <TextField
            size="small"
            label={t("opcuaHost")}
            value={opcua.host}
            disabled={!enabled || opcuaBusy}
            error={!hostValid}
            helperText={hostValid ? t("opcuaHostHint") : t("opcuaInvalidHost")}
            onChange={(event) => setOpcua({ ...opcua, host: event.target.value })}
          />
          <TextField
            size="small"
            type="number"
            label={t("opcuaPort")}
            value={opcua.port}
            disabled={!enabled || opcuaBusy}
            error={!portValid}
            helperText={portValid ? undefined : t("opcuaInvalidPort")}
            slotProps={{
              htmlInput: {
                min: OPCUA_LIMITS.portMin,
                max: OPCUA_LIMITS.portMax,
              },
            }}
            onChange={(event) => setOpcua({ ...opcua, port: event.target.value })}
          />
        </div>
        <TextField
          size="small"
          label={t("opcuaUsername")}
          value={opcua.username}
          disabled={!enabled || opcuaBusy}
          error={!usernameValid}
          helperText={
            usernameValid ? t("opcuaUsernameHint") : t("opcuaInvalidUsername")
          }
          onChange={(event) =>
            setOpcua({ ...opcua, username: event.target.value })
          }
          sx={{ maxWidth: 420 }}
        />
        <div className="outputs-narrow">
          <SecretField
            label={t("opcuaPassword")}
            value={opcua.password}
            onChange={(value) => setOpcua({ ...opcua, password: value })}
            disabled={!enabled || opcuaBusy}
            error={!passwordLengthValid || !passwordPresent}
            helperText={passwordHelper}
            autoComplete="new-password"
            fullWidth
          />
        </div>
        <Stack direction="row" gap={1}>
          <Button
            variant="contained"
            disabled={!canSave}
            onClick={() => void settings.saveOpcua()}
          >
            {opcuaBusy ? t("opcuaSaving") : t("opcuaSave")}
          </Button>
        </Stack>
        <Divider />
        <Stack
          direction="row"
          gap={1}
          alignItems="center"
          flexWrap="wrap"
          className="outputs-status"
        >
          <Chip size="small" color={statusColor} label={t(statusWord)} />
          {status.error && (
            <Typography variant="body2" color="error">
              {t(String(status.error), { defaultValue: String(status.error) })}
            </Typography>
          )}
        </Stack>
        <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
          <Typography variant="body2" color="text.secondary">
            {t("opcuaEndpoint")}:
          </Typography>
          <Typography className="outputs-endpoint">
            {status.endpoint || "—"}
          </Typography>
          <Button
            size="small"
            startIcon={<ContentCopy />}
            disabled={!status.endpoint}
            onClick={() => void copyEndpoint()}
          >
            {t("opcuaCopyEndpoint")}
          </Button>
        </Stack>
        <div className="outputs-metrics">
          <div className="outputs-metric">
            <span>{t("opcuaClients")}</span>
            <strong>{status.clients ?? "—"}</strong>
          </div>
          <div className="outputs-metric">
            <span>{t("opcuaChecks")}</span>
            <strong>{status.checks ?? 0}</strong>
          </div>
          <div className="outputs-metric">
            <span>{t("opcuaIgnored")}</span>
            <strong>{status.ignored ?? 0}</strong>
          </div>
          <div className="outputs-metric">
            <span>{t("opcuaLastTrigger")}</span>
            <strong>{triggerText(status.last_trigger_ns)}</strong>
          </div>
        </div>
        <Typography variant="subtitle2">{t("opcuaLastResult")}</Typography>
        {!last ? (
          <Typography color="text.secondary">{t("opcuaNoResult")}</Typography>
        ) : (
          <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
            {last.error_code != null ? (
              <>
                <Chip
                  size="small"
                  color="error"
                  label={`${t("opcuaResultErrorCode")}: ${last.error_code}`}
                />
                <Typography variant="body2">
                  {t(ERROR_LABELS[last.error_code] ?? "opcuaErrorOther")}
                </Typography>
                {last.detail && (
                  <Typography variant="caption" color="text.secondary">
                    {t(String(last.detail), { defaultValue: String(last.detail) })}
                  </Typography>
                )}
              </>
            ) : (
              <>
                <Chip
                  size="small"
                  color={last.ok ? "success" : "error"}
                  label={t(last.ok ? "opcuaResultOk" : "opcuaResultNg")}
                />
                <Typography variant="body2">
                  {t("opcuaResultReason")}: {last.reason_code ?? 0} ·{" "}
                  {t(REASON_LABELS[last.reason_code ?? 0] ?? "opcuaReasonOther")}
                </Typography>
              </>
            )}
            {last.inspection_id != null && (
              <Typography variant="caption" color="text.secondary">
                {t("opcuaResultInspection")}: {last.inspection_id}
              </Typography>
            )}
          </Stack>
        )}
        <Divider />
        <Typography variant="subtitle2">{t("opcuaNodesTitle")}</Typography>
        <Table size="small" className="outputs-node-table">
          <TableHead>
            <TableRow>
              <TableCell>{t("opcuaNodeVariable")}</TableCell>
              <TableCell>{t("opcuaNodeType")}</TableCell>
              <TableCell>{t("opcuaNodeWriter")}</TableCell>
              <TableCell>{t("opcuaNodeMeaning")}</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {NODES.map(([variable, type, writer, meaning]) => (
              <TableRow key={variable}>
                <TableCell sx={{ fontFamily: "Consolas, monospace" }}>
                  {variable}
                </TableCell>
                <TableCell>{type}</TableCell>
                <TableCell>{writer}</TableCell>
                <TableCell>
                  <Typography variant="caption">{t(meaning)}</Typography>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Stack>
    </Card>
  );
}

// Settings -> Outputs: the Vision 4 C switch (docs/LASER_PICK_GUARD.md). The
// server sends a `vision_result` only when the setting is on, the controller
// program offers `vision_vars_v1` and no physical run is active; otherwise it
// records `VisionRobotOutputSkipped` with the reason. The switch saves at once,
// so the operator can stop the output between two checks; a refusal is shown in
// the tab and the switch returns to the last stored value.
export function VisionRobotOutputSection() {
  const { t } = useTranslation();
  const { ctx, tech, enabled, showMessage } = useSettings();
  const saved = ctx.state.vision_robot_output === true;
  const [value, setValue] = useState(saved);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    setValue(saved);
  }, [saved]);
  const save = async (next: boolean) => {
    setBusy(true);
    setValue(next);
    try {
      await api("/commands", {
        request_id: uuid(),
        expected_revision: ctx.state.revision ?? 0,
        action: "vision.robot_output.save",
        params: { enabled: next },
      });
      await ctx.refreshState();
      showMessage(
        "outputs",
        t(next ? "visionRobotOutputEnabled" : "visionRobotOutputDisabled"),
        "success",
      );
    } catch (error) {
      const code = (error as Error).message;
      const shared: Record<string, string> = {
        STALE_STATE: "stale",
        CONTROL_REQUIRED: "controlRequired",
        TECHNICIAN_REQUIRED: "techRequired",
        INVALID_REQUEST: "visionRobotOutputRefused",
      };
      showMessage(
        "outputs",
        t(shared[code] ?? code, { defaultValue: `${t("error")} ${code}` }),
        "error",
      );
      setValue(saved);
      try {
        await ctx.refreshState();
      } catch {
        // The switch already shows the last confirmed value.
      }
    } finally {
      setBusy(false);
    }
  };
  return (
    <Card title={t("visionRobotOutputTitle")}>
      <Stack gap={1.5}>
        <FormControlLabel
          control={
            <Switch
              checked={value}
              disabled={!enabled || busy}
              onChange={(event) => void save(event.target.checked)}
            />
          }
          label={t("visionRobotOutputSwitch")}
        />
        <Typography variant="body2" color="text.secondary">
          {t("visionRobotOutputHint")}
        </Typography>
        {!enabled && (
          <Typography variant="caption" color="text.secondary">
            {t(!ctx.online ? "offline" : tech ? "controlRequired" : "techRequired")}
          </Typography>
        )}
      </Stack>
    </Card>
  );
}
