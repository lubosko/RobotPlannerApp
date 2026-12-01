import { useState } from "react";
import {
  Alert,
  Button,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  IconButton,
  Menu,
  MenuItem,
  Stack,
  Typography,
} from "@mui/material";
import ArrowDropDown from "@mui/icons-material/ArrowDropDown";
import { useTranslation } from "react-i18next";
import { Card } from "../App";
import { InfographicHelp } from "../infographics/Infographic";
import { TabMessage, useSettings } from "./SettingsProvider";

// Workstation profiles (T-064). Archive is offered on the arrow menu of every
// workstation that is not active; the active one offers neither Archive nor
// Delete, and the server refuses it too (WORKSTATION_ACTIVE). Delete is offered
// only on an archived profile and asks for confirmation; archived profiles are
// listed in a collapsed section with Restore and Delete.
export function WorkstationTab() {
  const { t } = useTranslation();
  const settings = useSettings();
  const { ctx, enabled, controller, controllerResult } = settings;
  const [menu, setMenu] = useState<{
    anchor: HTMLElement;
    station: any;
  } | null>(null);
  const [deleteStation, setDeleteStation] = useState<any>(null);
  const archived = ctx.archivedStations || [];
  const busy = !enabled || ctx.state.busy;
  const activeId = ctx.state.workstation.id;
  return (
    <>
      <TabMessage tab="workstation" />
      <div className="two-columns">
        <Card
          title={t("stations")}
          action={
            <Stack direction="row" gap={1} alignItems="center">
              <InfographicHelp names={["settings-workstation"]} />
              <Button disabled={!enabled} onClick={() => settings.openStationForm()}>
                {t("newStation")}
              </Button>
            </Stack>
          }
        >
          {ctx.stations.map((s) => (
            <div className="station-row" key={s.id}>
              <div>
                <strong>{s.name}</strong>
                <small>
                  {s.adapter} · r{s.revision}
                </small>
                <small>{s.model}</small>
                {s.adapter === "estun_socket" && (
                  <>
                    <small>
                      {s.controller?.host || "192.168.6.63"}:
                      {s.controller?.command_port || "—"} / {s.controller?.telemetry_port || "—"} · {s.controller?.protocol || "—"}
                    </small>
                    <small>{t("socketPeerIp")}: {s.controller?.socket_peer_ip || s.controller?.host || "—"}</small>
                  </>
                )}
              </div>
              <Stack direction="row" gap={0.5} alignItems="center">
                <Button
                  disabled={busy || s.id === activeId}
                  onClick={() =>
                    ctx.command("workstations.activate", { id: s.id })
                  }
                >
                  {t(s.id === activeId ? "active" : "activate")}
                </Button>
                {/* The active workstation is neither archived nor deleted. */}
                {s.id !== activeId && (
                  <IconButton
                    size="small"
                    disabled={busy}
                    aria-label={t("moreActions")}
                    title={t("moreActions")}
                    onClick={(event) =>
                      setMenu({ anchor: event.currentTarget, station: s })
                    }
                  >
                    <ArrowDropDown fontSize="small" />
                  </IconButton>
                )}
              </Stack>
            </div>
          ))}
          <Menu
            anchorEl={menu?.anchor ?? null}
            open={!!menu}
            onClose={() => setMenu(null)}
          >
            {menu && !menu.station.archived && (
              <MenuItem
                onClick={() => {
                  const id = menu.station.id;
                  setMenu(null);
                  void settings.archiveStation(id);
                }}
              >
                {t("archive")}
              </MenuItem>
            )}
            {menu && menu.station.archived && (
              <MenuItem
                onClick={() => {
                  setDeleteStation(menu.station);
                  setMenu(null);
                }}
              >
                {t("deletePermanently")}
              </MenuItem>
            )}
          </Menu>
          {archived.length > 0 && (
            <details className="archived-stations">
              <summary>
                {t("archivedStations")} ({archived.length})
              </summary>
              {archived.map((s) => (
                <div className="station-row" key={s.id}>
                  <div>
                    <strong>{s.name}</strong>
                    <small>
                      {s.adapter} · r{s.revision}
                    </small>
                    <small>{s.model}</small>
                  </div>
                  <Stack direction="row" gap={1}>
                    <Button
                      disabled={busy}
                      onClick={() => void settings.restoreStation(s.id)}
                    >
                      {t("restore")}
                    </Button>
                    <Button
                      color="error"
                      disabled={busy}
                      onClick={() => setDeleteStation(s)}
                    >
                      {t("deletePermanently")}
                    </Button>
                  </Stack>
                </div>
              ))}
            </details>
          )}
        </Card>
        <Card title={t("service")}>
          <Stack gap={1}>
            <Alert
              severity={ctx.state.controller?.connected ? "success" : "info"}
            >
              {t("controllerStatus")}: {ctx.state.controller?.connected ? t("connected") : t(ctx.state.controller?.error_code || "CONTROLLER_CONFIGURATION_REQUIRED")}
              {ctx.state.controller?.latency_ms != null
                ? ` · ${ctx.state.controller.latency_ms} ms`
                : ""}
            </Alert>
            <Button disabled={!enabled} onClick={() => void settings.testController()}>
              {t("testController")}
            </Button>
            {controllerResult && (
              <Typography variant="caption" color="text.secondary">
                {controllerResult.connected ? t("connected") : t(controllerResult.error_code)}
                {controllerResult.latency_ms != null
                  ? ` · ${controllerResult.latency_ms} ms`
                  : ""}
              </Typography>
            )}
            <Stack direction="row" gap={1} flexWrap="wrap">
              <Chip
                size="small"
                color={controller.channels?.command?.connected ? "success" : "default"}
                label={`${t("commandChannel")}: ${controller.channels?.command?.connected ? t("connected") : t("waiting")}`}
              />
              <Chip
                size="small"
                color={controller.telemetry_available ? "success" : "default"}
                label={`${t("telemetryChannel")}: ${controller.telemetry_available ? t("connected") : t("waiting")}`}
              />
            </Stack>
            <Stack direction="row" gap={1} flexWrap="wrap">
              <Button
                variant="contained"
                disabled={!enabled || controller.listener_state === "running"}
                onClick={() => void ctx.command("controller.communication.start")}
              >
                {t("startControllerCommunication")}
              </Button>
              <Button
                disabled={!enabled || controller.listener_state !== "running"}
                onClick={() => void ctx.command("controller.communication.restart")}
              >
                {t("restartControllerCommunication")}
              </Button>
              <Button
                color="warning"
                disabled={!enabled || controller.listener_state !== "running"}
                onClick={() => void ctx.command("controller.communication.stop")}
              >
                {t("stopControllerCommunication")}
              </Button>
            </Stack>
            {!!ctx.state.physical_motion_blockers?.length && (
              <Alert severity="info">
                {t("physicalBlockers")}: {ctx.state.physical_motion_blockers.map((code: string) => t(code)).join(" · ")}
              </Alert>
            )}
            <Stack direction="row" gap={1}>
              <Button color="warning" disabled={!enabled || !controller.channels?.command?.connected} onClick={() => ctx.command("controller.hold")}>{t("hold")}</Button>
              <Button color="error" disabled={!enabled || !controller.channels?.command?.connected} onClick={() => ctx.command("controller.stop")}>{t("stop")}</Button>
            </Stack>
          </Stack>
        </Card>
      </div>
      <Dialog
        open={!!deleteStation}
        onClose={() => setDeleteStation(null)}
        fullWidth
        maxWidth="sm"
      >
        <DialogTitle>{t("deleteArchivedStation")}</DialogTitle>
        <DialogContent>
          <Alert severity="error">
            {t("deleteArchivedStationWarning", { name: deleteStation?.name })}
          </Alert>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDeleteStation(null)}>{t("cancel")}</Button>
          <Button
            color="error"
            disabled={busy}
            onClick={() => {
              const id = deleteStation?.id;
              setDeleteStation(null);
              if (id) void settings.deleteStation(id);
            }}
          >
            {t("deletePermanently")}
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
}
