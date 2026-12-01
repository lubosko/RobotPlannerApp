import { useEffect, useState } from "react";
import {
  Alert,
  Button,
  FormControlLabel,
  MenuItem,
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
import { useTranslation } from "react-i18next";
import { api, apiRaw } from "../api";
import { Card } from "../App";
import { InfographicHelp } from "../infographics/Infographic";
import {
  CAMERA_CHANNELS,
  LIGHT_MEASURES,
  cameraFieldKey,
  cameraFieldLabelKey,
  cameraSwitchOptions,
  lightMeasureKind,
  lightMeasureLabelKey,
  type CameraChannel,
} from "./cameraFields";
import {
  CameraDriverSection,
  CameraLicences,
  type CameraDriverStatus,
  type CameraLicence,
} from "./CameraDriverSection";
import { CameraVendorFields } from "./CameraVendorFields";
import { TabMessage, useSettings } from "./SettingsProvider";

// A measured value shown in the units of its measure: luminance levels as
// they are, fractions as a percentage.
function measureText(key: string, value: number | null | undefined) {
  if (typeof value !== "number") return "—";
  return lightMeasureKind(key) === "fraction"
    ? `${(value * 100).toFixed(1)} %`
    : value.toFixed(1);
}

export function CameraTab() {
  const { t } = useTranslation();
  const settings = useSettings();
  const {
    enabled,
    ctx,
    camera,
    setCamera,
    cameraProfiles,
    cameraProfileId,
    selectCameraProfile,
    cameraSaved,
    cameraCapture,
    cameraBusy,
  } = settings;
  const report = cameraCapture?.camera_settings;
  const unsupported: string[] = report?.unsupported ?? [];
  const applied = report?.applied ?? {};
  const ranges = report?.ranges ?? {};
  // A successful capture reports every property the camera offers; a property
  // missing from that report is not offered by this camera.
  const reportComplete = !!report && !report.error;
  const notOffered = (channel: string, key: string) =>
    reportComplete && applied?.[channel]?.[key] === undefined;
  const lighting = cameraCapture?.lighting;
  const lightCheck = cameraCapture?.light_check;
  const failures: any[] = lightCheck?.failures ?? [];
  const failedMeasures = new Set(failures.map((failure) => failure.measure));
  const attachedId = ctx.state.workstation?.camera_profile_id;
  const attachedRevision = ctx.state.workstation?.camera_profile_revision;
  const tech = settings.tech;

  // The driver status and the stored licence files belong to this tab alone,
  // so they are loaded here instead of in the settings provider. The tab
  // unmounts when another tab is opened, so this runs on every opening.
  const [driver, setDriver] = useState<CameraDriverStatus | null>(null);
  const [driverError, setDriverError] = useState<string | null>(null);
  const [driverBusy, setDriverBusy] = useState(false);
  const [licences, setLicences] = useState<CameraLicence[]>([]);
  const [licencesError, setLicencesError] = useState<string | null>(null);
  const [licenceImportBusy, setLicenceImportBusy] = useState(false);

  const loadDriver = async () => {
    setDriverBusy(true);
    try {
      setDriver(await api<CameraDriverStatus>("/camera/driver"));
      setDriverError(null);
    } catch (error) {
      setDriverError((error as Error).message);
    } finally {
      setDriverBusy(false);
    }
  };

  const loadLicences = async () => {
    try {
      setLicences(await api<CameraLicence[]>("/licences"));
      setLicencesError(null);
    } catch (error) {
      setLicencesError((error as Error).message);
    }
  };

  useEffect(() => {
    // Both endpoints are technician-only, and only a technician sees the cards.
    if (!tech) return;
    void loadDriver();
    void loadLicences();
  }, [tech]);

  const importLicence = async (file?: File) => {
    if (!file) return;
    setLicenceImportBusy(true);
    try {
      const body = await file.text();
      // The endpoint takes the licence file itself as the body.
      await apiRaw("/licences", body);
      // The device's `licensed` mark may change only after the driver has
      // opened the camera again, but the driver section is refreshed anyway.
      await Promise.all([loadLicences(), loadDriver()]);
      settings.showMessage("camera", t("cameraLicenceImported"), "success");
    } catch (error) {
      const code = (error as Error).message;
      settings.showMessage(
        "camera",
        t(code, { defaultValue: `${t("error")} ${code}` }),
        "error",
      );
    } finally {
      setLicenceImportBusy(false);
    }
  };

  // What the camera reported for one form field, shown next to that field.
  const fieldNote = (channel: string, key: string) => {
    const path = `${channel}.${key}`;
    if (unsupported.includes(path)) return t("cameraPropertyUnsupported");
    if (notOffered(channel, key)) return t("cameraPropertyNotOffered");
    const parts: string[] = [];
    const value = applied?.[channel]?.[key];
    if (typeof value === "boolean") {
      parts.push(`${t("cameraApplied")}: ${value ? t("cameraOn") : t("cameraOff")}`);
    } else if (typeof value === "number") {
      parts.push(`${t("cameraApplied")}: ${value}`);
    }
    const range = ranges?.[channel]?.[key];
    if (range) {
      parts.push(
        `${t("cameraRange")}: ${range.min}–${range.max} · ${t("cameraStep")} ${range.step} · ${t("cameraDefault")} ${range.default}`,
      );
    }
    return parts.join(" · ") || undefined;
  };

  const renderChannel = (channel: CameraChannel) => (
    <div key={channel.channel}>
      <Typography variant="subtitle1" sx={{ mb: 1 }}>
        {t(channel.labelKey)}
      </Typography>
      <Stack gap={1.5}>
        {channel.switches.map((field) => {
          const key = cameraFieldKey(channel.channel, field.key);
          return (
            <TextField
              key={key}
              select
              label={t(field.labelKey)}
              value={camera.choices[key] ?? "keep"}
              disabled={notOffered(channel.channel, field.key)}
              helperText={fieldNote(channel.channel, field.key)}
              onChange={(event) =>
                setCamera({
                  ...camera,
                  choices: { ...camera.choices, [key]: event.target.value },
                })
              }
            >
              {cameraSwitchOptions(field.auto).map(([value, labelKey]) => (
                <MenuItem key={value} value={value}>
                  {t(labelKey)}
                </MenuItem>
              ))}
            </TextField>
          );
        })}
        {channel.numbers.map((field) => {
          const key = cameraFieldKey(channel.channel, field.key);
          const autoKey = cameraFieldKey(channel.channel, field.autoKey);
          // A manual value does nothing while the automatic mode that owns it
          // is on, so the field is disabled in that state.
          const disabled = camera.choices[autoKey] === "auto";
          return (
            <TextField
              key={key}
              type="number"
              label={t(field.labelKey)}
              value={camera.values[key] ?? ""}
              disabled={disabled || notOffered(channel.channel, field.key)}
              helperText={fieldNote(channel.channel, field.key)}
              onChange={(event) =>
                setCamera({
                  ...camera,
                  values: { ...camera.values, [key]: event.target.value },
                })
              }
            />
          );
        })}
      </Stack>
    </div>
  );

  const savedReference = cameraSaved?.light_reference;

  return (
    <>
      <TabMessage tab="camera" />
      <Card
        title={t("settingsTabCamera")}
        action={<InfographicHelp names={["settings-camera"]} />}
      >
        <Stack gap={2}>
          <Alert severity="info">{t("cameraReteachNote")}</Alert>
          <TextField
            select
            label={t("cameraProfile")}
            value={cameraProfileId}
            onChange={(event) => selectCameraProfile(event.target.value)}
          >
            <MenuItem value="">{t("cameraProfileNew")}</MenuItem>
            {cameraProfiles.map((profile: any) => (
              <MenuItem key={profile.id} value={profile.id}>
                {profile.name} · r{profile.revision}
                {profile.id === attachedId ? ` · ${t("active")}` : ""}
              </MenuItem>
            ))}
          </TextField>
          <TextField
            label={t("cameraProfileName")}
            value={camera.name}
            onChange={(event) => setCamera({ ...camera, name: event.target.value })}
          />
          <div className="two-columns">
            {CAMERA_CHANNELS.map(renderChannel)}
          </div>
          <CameraVendorFields
            schema={driver?.describe?.settings_schema?.vendor}
            draft={camera}
            onChange={setCamera}
          />
          <Alert severity="info">{t("cameraLeaveAsIsNote")}</Alert>
          <Stack direction="row" gap={1} flexWrap="wrap">
            <Button
              variant="contained"
              disabled={!enabled || cameraBusy}
              onClick={() => void settings.testCameraCapture()}
            >
              {t(cameraBusy ? "cameraTesting" : "cameraTestCapture")}
            </Button>
            <Button disabled={!enabled} onClick={() => void settings.saveCameraProfile()}>
              {t("cameraSaveProfile")}
            </Button>
            <Button disabled={!enabled} onClick={() => void settings.attachCameraProfile()}>
              {t("cameraAttach")}
            </Button>
          </Stack>
          <Stack gap={0.5}>
            <Typography variant="caption" color="text.secondary">
              {cameraSaved
                ? t("cameraStatusSaved", { revision: cameraSaved.revision })
                : t("cameraStatusNoProfile")}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              {attachedId
                ? t("cameraStatusAttached", { revision: attachedRevision ?? "—" })
                : t("cameraStatusNotAttached")}
            </Typography>
            {cameraSaved && attachedId === cameraSaved.id && attachedRevision !== cameraSaved.revision && (
              <Typography variant="caption" color="warning.main">
                {t("cameraStatusDiffers", { revision: cameraSaved.revision })}
              </Typography>
            )}
          </Stack>
        </Stack>
      </Card>

      {tech && (
        <>
          <CameraDriverSection
            status={driver}
            error={driverError}
            busy={driverBusy}
            onRefresh={() => {
              void loadDriver();
              void loadLicences();
            }}
          />
          <CameraLicences
            licences={licences}
            error={licencesError}
            importing={licenceImportBusy}
            disabled={!enabled}
            onImport={(file) => void importLicence(file)}
          />
        </>
      )}

      {cameraCapture && (
        <Card title={t("cameraTestCaptureResult")}>
          <Stack gap={2}>
            <div className="two-columns">
              <div>
                <Typography variant="caption">{t("cameraColorImage")}</Typography>
                <img
                  src={cameraCapture.url}
                  alt={t("cameraColorImage")}
                  style={{ display: "block", width: "100%" }}
                />
              </div>
              <div>
                <Typography variant="caption">{t("depthPreview")}</Typography>
                <img
                  src={cameraCapture.depth_preview_url}
                  alt={t("depthPreview")}
                  style={{ display: "block", width: "100%" }}
                />
              </div>
            </div>
            {report?.error && (
              <Alert severity="warning">
                {t("cameraSettingsReadbackFailed")}: {report.error}
              </Alert>
            )}
            {unsupported.length > 0 && (
              <Alert severity="warning">
                {t("cameraUnsupportedProperties")}:{" "}
                {unsupported
                  .map((path) => t(cameraFieldLabelKey(path)))
                  .join(" · ")}
              </Alert>
            )}
            {lighting ? (
              <div>
                <Typography variant="subtitle1" sx={{ mb: 1 }}>
                  {t("cameraLightAssessment")}
                </Typography>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>{t("cameraLightMeasure")}</TableCell>
                      <TableCell align="right">{t("cameraLightValue")}</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {LIGHT_MEASURES.map((measure) => (
                      <TableRow
                        key={measure.key}
                        selected={failedMeasures.has(measure.key)}
                      >
                        <TableCell>
                          {t(measure.labelKey)}
                          {failedMeasures.has(measure.key)
                            ? ` · ${t("cameraLightOutOfTolerance")}`
                            : ""}
                        </TableCell>
                        <TableCell align="right">
                          {measureText(measure.key, lighting[measure.key])}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
                <Typography
                  variant="caption"
                  color="text.secondary"
                  sx={{ display: "block", mt: 1 }}
                >
                  {t("cameraLightRegion")}: {lighting.width}×{lighting.height} ·{" "}
                  {t("cameraLightRegionFraction")}:{" "}
                  {(lighting.region ?? []).join(", ")}
                </Typography>
                <Typography
                  variant="caption"
                  color="text.secondary"
                  sx={{ display: "block", mt: 0.5 }}
                >
                  {t("cameraLightRegionNote")}
                </Typography>
              </div>
            ) : (
              <Alert severity="info">{t("cameraLightUnavailable")}</Alert>
            )}
          </Stack>
        </Card>
      )}

      <Card title={t("cameraLightReference")}>
        <Stack gap={2}>
          {!lightCheck ? (
            <Alert severity="info">{t("cameraLightNoReference")}</Alert>
          ) : lightCheck.error ? (
            <Alert severity="warning">
              {t(lightCheck.error, { defaultValue: lightCheck.error })}
            </Alert>
          ) : lightCheck.ok ? (
            <Alert severity="success">{t("cameraLightMatches")}</Alert>
          ) : (
            <>
              <Alert severity="warning">
                {lightCheck.stop_cycle
                  ? t("cameraLightChangedStop")
                  : t("cameraLightChangedNoStop")}
              </Alert>
              <Table size="small">
                <TableHead>
                  <TableRow>
                    <TableCell>{t("cameraLightMeasure")}</TableCell>
                    <TableCell align="right">{t("cameraLightReferenceValue")}</TableCell>
                    <TableCell align="right">{t("cameraLightCurrentValue")}</TableCell>
                    <TableCell align="right">{t("cameraLightAllowedDeviation")}</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {failures.map((failure) => (
                    <TableRow key={failure.measure} selected>
                      <TableCell>{t(lightMeasureLabelKey(failure.measure))}</TableCell>
                      <TableCell align="right">
                        {measureText(failure.measure, failure.reference)}
                      </TableCell>
                      <TableCell align="right">
                        {measureText(failure.measure, failure.current)}
                      </TableCell>
                      <TableCell align="right">
                        {failure.measure.endsWith("_fraction")
                          ? `${(failure.allowed_deviation * 100).toFixed(1)} %`
                          : failure.allowed_deviation}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </>
          )}
          <Stack direction="row" gap={1} flexWrap="wrap">
            <Button
              disabled={!enabled || !cameraCapture}
              onClick={() => void settings.saveCameraReference()}
            >
              {t("cameraSaveReference")}
            </Button>
            <Button
              disabled={!enabled || (!savedReference && !camera.clearReference)}
              onClick={() => void settings.removeCameraReference()}
            >
              {t("cameraRemoveReference")}
            </Button>
          </Stack>
          <Typography variant="caption" color="text.secondary">
            {savedReference
              ? t("cameraReferenceStored", {
                  asset: savedReference.asset_id ?? "—",
                })
              : t("cameraReferenceNoneStored")}
          </Typography>
          <Typography variant="subtitle1">{t("cameraLightTolerance")}</Typography>
          <Typography variant="caption" color="text.secondary">
            {t("cameraLightToleranceNote")}
          </Typography>
          <div className="two-columns">
            {LIGHT_MEASURES.map((measure) => (
              <TextField
                key={measure.key}
                type="number"
                label={t(measure.labelKey)}
                value={camera.tolerance[measure.key] ?? ""}
                slotProps={{
                  htmlInput: {
                    min: 0,
                    max: 255,
                    step: measure.kind === "fraction" ? 0.01 : 1,
                  },
                }}
                onChange={(event) =>
                  setCamera({
                    ...camera,
                    tolerance: {
                      ...camera.tolerance,
                      [measure.key]: event.target.value,
                    },
                  })
                }
              />
            ))}
          </div>
          <FormControlLabel
            control={
              <Switch
                checked={camera.stopCycleOnLightChange}
                onChange={(event) =>
                  setCamera({
                    ...camera,
                    stopCycleOnLightChange: event.target.checked,
                  })
                }
              />
            }
            label={t("cameraStopCycle")}
          />
        </Stack>
      </Card>
    </>
  );
}
