import {
  Alert,
  Button,
  Chip,
  Divider,
  FormControlLabel,
  Stack,
  Switch,
  Typography,
} from "@mui/material";
import {
  CloudUploadOutlined,
  ContentCopy,
  OpenInNew,
} from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { Card, openFoxgloveDesktop } from "../App";
import { InfographicHelp } from "../infographics/Infographic";
import { AssistantTokens } from "./AssistantTokens";
import { TabMessage, useSettings } from "./SettingsProvider";

export function SystemTab() {
  const { t } = useTranslation();
  const settings = useSettings();
  const { ctx, enabled, tech, modelBusy } = settings;
  const foxglove = ctx.state.observability?.foxglove;
  // `enabled` is the technician's stored choice; `available` tells whether this
  // installation can run Foxglove at all.
  const foxgloveEnabled = foxglove?.enabled === true;
  const foxgloveAvailable = foxglove?.available !== false;
  return (
    <>
      <Card
        title={t("robotModels")}
        action={
          <Stack direction="row" gap={1} alignItems="center">
            <InfographicHelp names={["settings-system"]} />
            <Button
              component="label"
              disabled={!enabled || ctx.state.busy || modelBusy}
              startIcon={<CloudUploadOutlined />}
            >
              {t("importRobotModel")}
              <input
                hidden
                type="file"
                accept=".rpprobot,application/zip"
                onChange={(event) => {
                  void settings.importModel(event.target.files?.[0]);
                  event.target.value = "";
                }}
              />
            </Button>
          </Stack>
        }
      >
        <TabMessage tab="system" />
        {!ctx.robotModels.length ? (
          <Typography color="text.secondary">{t("noRobotModels")}</Typography>
        ) : (
          ctx.robotModels.map((record) => {
            const active =
              ctx.state.workstation?.robot_model_id === record.model_id &&
              ctx.state.workstation?.robot_model_version === record.version;
            return (
            <div
              className="robot-model-row"
              key={`${record.model_id}-${record.version}`}
            >
              <div>
                <strong>
                  {record.manifest.manufacturer} {record.manifest.model}
                </strong>
                <small>
                  {record.model_id} · {record.version} · {record.report.joints}{" "}
                  {t("axes")}
                </small>
                <small>SHA-256 {record.package_hash.slice(0, 16)}…</small>
              </div>
              <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
                <Chip
                  size="small"
                  color={record.report.mujoco === "passed" ? "success" : "warning"}
                  label={`MuJoCo: ${record.report.mujoco}`}
                />
                <Chip size="small" label={t(record.status)} />
                <Button
                  size="small"
                  variant={active ? "outlined" : "contained"}
                  disabled={!enabled || ctx.state.busy || modelBusy || active}
                  onClick={() => void settings.useModelInSimulation(record)}
                >
                  {t(active ? "activeInSimulation" : "useInSimulation")}
                </Button>
                <Button
                  size="small"
                  disabled={!enabled || ctx.state.busy || modelBusy}
                  onClick={() => void settings.validateModel(record)}
                >
                  {t("validate")}
                </Button>
                <Button
                  size="small"
                  component="a"
                  href={`/api/v1/robot-models/${encodeURIComponent(record.model_id)}/${encodeURIComponent(record.version)}/export`}
                  download
                >
                  {t("download")}
                </Button>
              </Stack>
            </div>
            );
          })
        )}
      </Card>
      {tech && (
        <Card
          title={t("users")}
          action={
            <Button disabled={!enabled} onClick={() => settings.openUserForm()}>
              {t("addUser")}
            </Button>
          }
        >
          {ctx.users.map((u) => (
            <div className="history-row" key={u.id}>
              <strong>{u.username}</strong>
              <Chip label={t(u.role)} size="small" />
              <Button
                disabled={!enabled || u.id === ctx.user.id || !u.enabled}
                onClick={() => ctx.command("users.disable", { id: u.id })}
              >
                {t("disable")}
              </Button>
            </div>
          ))}
        </Card>
      )}
      <AssistantTokens />
      <Card title={t("service")}>
        <Typography color="text.secondary">{t("httpHint")}</Typography>
        <Stack gap={1} sx={{ mt: 3 }}>
          <FormControlLabel
            control={
              <Switch
                checked={foxgloveEnabled}
                disabled={!enabled || !foxgloveAvailable || ctx.state.busy}
                onChange={(event) =>
                  void ctx.command("observability.set_enabled", {
                    enabled: event.target.checked,
                  })
                }
              />
            }
            label={t("foxgloveEnabled")}
          />
          <Typography variant="body2" color="text.secondary">
            {t("foxgloveEnabledHint")}
          </Typography>
          {!foxgloveAvailable && (
            <Typography variant="caption" color="text.secondary">
              {t("foxgloveUnavailable")}
            </Typography>
          )}
          <Alert
            severity={
              !foxgloveEnabled
                ? "info"
                : foxglove?.state === "running"
                  ? "success"
                  : "warning"
            }
          >
            {t("foxgloveStatus")}:{" "}
            {foxgloveEnabled ? foxglove?.state || "stopped" : t("foxgloveOff")}
            {foxgloveEnabled && foxglove?.error_code
              ? ` · ${foxglove.error_code}`
              : ""}
          </Alert>
          <Button
            startIcon={<OpenInNew />}
            disabled={!foxgloveEnabled || foxglove?.state !== "running"}
            onClick={() => {
              const socket = `ws://${location.hostname}:${foxglove?.port || 8765}`;
              openFoxgloveDesktop(socket);
            }}
          >
            {t("openFoxglove")}
          </Button>
          <Button
            startIcon={<ContentCopy />}
            disabled={!foxgloveEnabled}
            onClick={() =>
              navigator.clipboard.writeText(
                `ws://${location.hostname}:${foxglove?.port || 8765}`,
              )
            }
          >
            {t("copyFoxglove")}
          </Button>
          <Button
            disabled={!enabled || !foxgloveEnabled}
            onClick={() => ctx.command("observability.restart")}
          >
            {t("restartFoxglove")}
          </Button>
          <Button
            disabled={!enabled || ctx.state.busy}
            variant="outlined"
            onClick={() => ctx.command("maintenance.prepare")}
          >
            {t("maintenance")}
          </Button>
          <Button
            disabled={!enabled}
            onClick={() => ctx.command("maintenance.cancel")}
          >
            {t("maintenanceCancel")}
          </Button>
          {foxgloveEnabled && (
            <>
              <Divider sx={{ my: 1 }} />
              <Typography variant="subtitle2">{t("foxgloveDesktopSetup")}</Typography>
              <Typography variant="body2">
                {t("foxgloveAddress")}: ws://{location.hostname}:{foxglove?.port || 8765}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                {t("foxgloveTopics")}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                {foxglove?.active_model || ctx.state.workstation?.robot_model_id || "—"}
                {` · sequence ${foxglove?.last_sequence ?? "—"}`}
                {foxglove?.last_age_ms != null
                  ? ` · ${t("telemetryAge")} ${Math.round(foxglove.last_age_ms)} ms`
                  : ""}
              </Typography>
            </>
          )}
        </Stack>
      </Card>
    </>
  );
}
