import { useState } from "react";
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Button,
  Chip,
  IconButton,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
} from "@mui/material";
import { CloudUploadOutlined, ContentCopy, ExpandMore, Refresh } from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { Card } from "../App";
import type { VendorSettingsSchema } from "./vendorFields";

// The result of GET /api/v1/camera/driver (robot_planner/camera.py, status).
// Failures are fields, not a failed request: the driver rejects a describe or
// list_devices call with a code and the rest of the answer still arrives.
export type CameraDriverSummary = {
  id?: string | null;
  name?: string | null;
  vendor?: string | null;
  version?: string | null;
  licence?: string | null;
  state?: string | null;
  reason?: string | null;
};

export type CameraDevice = {
  serial?: string | null;
  model?: string | null;
  firmware?: string | null;
  connection?: string | null;
  address?: string | null;
  // true, false, or null when the driver did not check.
  licensed?: boolean | null;
};

export type CameraDriverDescribe = {
  protocol?: number | null;
  driver?: { id?: string | null; version?: string | null } | null;
  capabilities?: {
    typical_capture_ms?: number | null;
    [key: string]: any;
  } | null;
  settings_schema?: {
    vendor?: VendorSettingsSchema;
    [key: string]: any;
  } | null;
};

export type CameraDriverStatus = {
  drivers?: CameraDriverSummary[] | null;
  driver?: string | null;
  error?: string | null;
  describe?: CameraDriverDescribe | null;
  describe_error?: string | null;
  devices?: CameraDevice[] | null;
  devices_error?: string | null;
};

// One entry of GET /api/v1/licences; an unreadable file answers `error`.
export type CameraLicence = {
  file?: string | null;
  product?: string | null;
  serial?: string | null;
  customer?: string | null;
  issued?: string | null;
  expires?: string | null;
  key_id?: string | null;
  error?: string | null;
};

const text = (value: unknown): string =>
  typeof value === "string" && value.trim() !== "" ? value : "—";

// Which camera driver runs, which devices it finds and whether each is
// licensed. The section only reads; Refresh repeats the two questions.
export function CameraDriverSection({
  status,
  error,
  busy,
  onRefresh,
}: {
  status: CameraDriverStatus | null;
  error: string | null;
  busy: boolean;
  onRefresh: () => void;
}) {
  const { t } = useTranslation();
  const drivers = status?.drivers ?? [];
  const chosen = status?.driver
    ? drivers.find((driver) => driver.id === status.driver)
    : undefined;
  const others = drivers.filter((driver) => driver.id !== status?.driver);
  const typical = status?.describe?.capabilities?.typical_capture_ms;
  const [copied, setCopied] = useState("");

  const copySerial = async (serial: string) => {
    try {
      await navigator.clipboard.writeText(serial);
      setCopied(serial);
    } catch {
      // The serial stays selectable in the table.
      setCopied("");
    }
  };

  const licenceMark = (licensed: boolean | null | undefined) => {
    if (licensed === true) {
      return (
        <Chip size="small" color="success" label={t("cameraLicensed")} />
      );
    }
    if (licensed === false) {
      return (
        <Chip size="small" color="warning" label={t("cameraNotLicensed")} />
      );
    }
    return (
      <Chip
        size="small"
        variant="outlined"
        label={t("cameraLicenceUnknown")}
      />
    );
  };

  return (
    <Card
      title={t("cameraDriver")}
      action={
        <Button
          startIcon={<Refresh />}
          disabled={busy}
          onClick={onRefresh}
        >
          {busy ? t("cameraDriverRefreshing") : t("cameraDriverRefresh")}
        </Button>
      }
    >
      <Stack gap={2}>
        {error && (
          <Alert severity="warning">
            {t(error, { defaultValue: `${t("error")} ${error}` })}
          </Alert>
        )}
        {!status ? (
          busy && (
            <Typography color="text.secondary">
              {t("cameraDriverLoading")}
            </Typography>
          )
        ) : (
          <>
            {status.error && (
              <Alert severity="warning">
                {t(status.error, {
                  defaultValue: `${t("error")} ${status.error}`,
                })}
              </Alert>
            )}
            {status.driver && (
              <Stack gap={0.5}>
                <Typography variant="subtitle1">
                  {chosen?.name || status.driver}
                </Typography>
                <Typography variant="caption" color="text.secondary">
                  {t("cameraDriverId")}: {status.driver}
                  {" · "}
                  {t("cameraDriverVendor")}: {text(chosen?.vendor)}
                  {" · "}
                  {t("cameraDriverVersion")}:{" "}
                  {text(chosen?.version ?? status.describe?.driver?.version)}
                  {" · "}
                  {t("cameraDriverLicence")}: {text(chosen?.licence)}
                </Typography>
                {typeof typical === "number" && (
                  <Typography variant="caption" color="text.secondary">
                    {t("cameraDriverTypicalCapture", { ms: typical })}
                  </Typography>
                )}
              </Stack>
            )}
            {status.describe_error && (
              <Alert severity="warning">
                {t("cameraDriverDescribeFailed")}:{" "}
                {t(status.describe_error, {
                  defaultValue: `${t("error")} ${status.describe_error}`,
                })}
              </Alert>
            )}
            <div>
              <Typography variant="subtitle2" sx={{ mb: 1 }}>
                {t("cameraDevices")}
              </Typography>
              {status.devices_error ? (
                <Alert severity="warning">
                  {t(status.devices_error, {
                    defaultValue: `${t("error")} ${status.devices_error}`,
                  })}
                </Alert>
              ) : status.devices == null ? null : !status.devices.length ? (
                <Typography color="text.secondary">
                  {t("cameraNoDevices")}
                </Typography>
              ) : (
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>{t("cameraDeviceModel")}</TableCell>
                      <TableCell>{t("cameraDeviceSerial")}</TableCell>
                      <TableCell>{t("cameraDeviceFirmware")}</TableCell>
                      <TableCell>{t("cameraDeviceConnection")}</TableCell>
                      <TableCell>{t("cameraDeviceLicence")}</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {status.devices.map((device, index) => (
                      <TableRow
                        key={device.serial || index}
                        selected={device.licensed === false}
                      >
                        <TableCell>{text(device.model)}</TableCell>
                        <TableCell>
                          {device.serial ? (
                            <Stack
                              direction="row"
                              gap={0.5}
                              alignItems="center"
                            >
                              <Typography
                                component="span"
                                sx={{ fontFamily: "monospace" }}
                              >
                                {device.serial}
                              </Typography>
                              {device.licensed === false && (
                                <IconButton
                                  size="small"
                                  title={t("cameraCopySerial")}
                                  onClick={() => void copySerial(device.serial!)}
                                >
                                  <ContentCopy fontSize="small" />
                                </IconButton>
                              )}
                            </Stack>
                          ) : (
                            "—"
                          )}
                        </TableCell>
                        <TableCell>{text(device.firmware)}</TableCell>
                        <TableCell>{text(device.connection)}</TableCell>
                        <TableCell>{licenceMark(device.licensed)}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              )}
              {copied && (
                <Typography
                  variant="caption"
                  color="success.main"
                  sx={{ display: "block", mt: 0.5 }}
                >
                  {t("cameraSerialCopied", { serial: copied })}
                </Typography>
              )}
            </div>
            {others.length > 0 && (
              <Accordion>
                <AccordionSummary expandIcon={<ExpandMore />}>
                  <Typography>
                    {t("cameraOtherDrivers")} ({others.length})
                  </Typography>
                </AccordionSummary>
                <AccordionDetails>
                  <Stack gap={1.5}>
                    {others.map((driver, index) => (
                      <Stack key={driver.id || index} gap={0.25}>
                        <Typography variant="subtitle2">
                          {driver.name || driver.id}
                        </Typography>
                        <Typography variant="caption" color="text.secondary">
                          {t("cameraDriverId")}: {text(driver.id)}
                          {" · "}
                          {t("cameraDriverVersion")}: {text(driver.version)}
                          {" · "}
                          {t("cameraDriverState")}:{" "}
                          {driver.state
                            ? t(`cameraDriverState_${driver.state}`, {
                                defaultValue: driver.state,
                              })
                            : "—"}
                        </Typography>
                        {driver.reason && (
                          <Typography variant="caption" color="text.secondary">
                            {driver.reason}
                          </Typography>
                        )}
                      </Stack>
                    ))}
                  </Stack>
                </AccordionDetails>
              </Accordion>
            )}
          </>
        )}
      </Stack>
    </Card>
  );
}

// The licence files the server stores for the drivers. The server never
// decides whether one is valid; a device turns licensed only after the driver
// has checked the file at open.
export function CameraLicences({
  licences,
  error,
  importing,
  disabled,
  onImport,
}: {
  licences: CameraLicence[];
  error: string | null;
  importing: boolean;
  disabled: boolean;
  onImport: (file?: File) => void;
}) {
  const { t } = useTranslation();
  return (
    <Card
      title={t("cameraLicences")}
      action={
        <Button
          component="label"
          variant="outlined"
          startIcon={<CloudUploadOutlined />}
          disabled={disabled || importing}
        >
          {importing ? t("cameraLicenceImporting") : t("cameraLicenceImport")}
          <input
            hidden
            type="file"
            accept=".rpplicense,application/json"
            onChange={(event) => {
              onImport(event.target.files?.[0]);
              event.target.value = "";
            }}
          />
        </Button>
      }
    >
      <Stack gap={2}>
        <Alert severity="info">{t("cameraLicenceStoredNote")}</Alert>
        {error && (
          <Alert severity="warning">
            {t(error, { defaultValue: `${t("error")} ${error}` })}
          </Alert>
        )}
        {!licences.length ? (
          <Typography color="text.secondary">
            {t("cameraLicenceNone")}
          </Typography>
        ) : (
          <Table size="small">
            <TableHead>
              <TableRow>
                <TableCell>{t("cameraLicenceFile")}</TableCell>
                <TableCell>{t("cameraLicenceProduct")}</TableCell>
                <TableCell>{t("cameraLicenceSerial")}</TableCell>
                <TableCell>{t("cameraLicenceCustomer")}</TableCell>
                <TableCell>{t("cameraLicenceIssued")}</TableCell>
                <TableCell>{t("cameraLicenceExpires")}</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {licences.map((licence) => (
                <TableRow key={licence.file || licence.error}>
                  {licence.error ? (
                    <TableCell colSpan={6}>
                      {text(licence.file)}:{" "}
                      {t(licence.error, { defaultValue: licence.error })}
                    </TableCell>
                  ) : (
                    <>
                      <TableCell>{text(licence.file)}</TableCell>
                      <TableCell>{text(licence.product)}</TableCell>
                      <TableCell>{text(licence.serial)}</TableCell>
                      <TableCell>{text(licence.customer)}</TableCell>
                      <TableCell>{text(licence.issued)}</TableCell>
                      <TableCell>
                        {licence.expires
                          ? licence.expires
                          : t("cameraLicenceNoExpiry")}
                      </TableCell>
                    </>
                  )}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Stack>
    </Card>
  );
}
