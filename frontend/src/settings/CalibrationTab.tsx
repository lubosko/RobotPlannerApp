import {
  Alert,
  Button,
  IconButton,
  MenuItem,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from "@mui/material";
import DeleteOutline from "@mui/icons-material/DeleteOutline";
import { useTranslation } from "react-i18next";
import { Card } from "../App";
import { LaserSection } from "./LaserSection";
import { LiveCameraView } from "./LiveCameraView";
import { PlateMarkers } from "./PlateMarkers";
import { ReferenceMeasurement } from "./ReferenceMeasurement";
import {
  CALIBRATION_MINIMUM_OBSERVATIONS,
  TabMessage,
  charucoDictionaries,
  useSettings,
} from "./SettingsProvider";

export function CalibrationTab() {
  const { t } = useTranslation();
  const settings = useSettings();
  const { enabled, controller, calibrationPreview } = settings;
  const preview = calibrationPreview;
  // The captured picture with what the detector found drawn over it. The SVG
  // carries the pixel size of the frame, so the drawing scales with the image.
  const overlay = preview?.image_size;
  const stored: any[] = (() => {
    try {
      const value = JSON.parse(settings.observations);
      return Array.isArray(value) ? value : [];
    } catch {
      return [];
    }
  })();
  const enough = stored.length >= CALIBRATION_MINIMUM_OBSERVATIONS;
  const errorText = (code: string) => t(code, { defaultValue: code });
  // The select offers the dictionaries OpenCV knows. A value loaded from
  // elsewhere that is not in that list is still shown and kept.
  const dictionary: string = settings.board.dictionary ?? "";
  const dictionaries = charucoDictionaries.includes(dictionary)
    ? charucoDictionaries
    : [dictionary, ...charucoDictionaries];

  return (
    <>
      <TabMessage tab="calibration" />
      {/* Plate markers and the reference measurement come first; the hand-eye
          group below then runs in the order the operator works in (T-064). */}
      <PlateMarkers ctx={settings.ctx} />

      <ReferenceMeasurement ctx={settings.ctx} />

      <Card title={t("handEyeCalibration")}>
        <Stack gap={1.5}>
          <Alert severity="info">{t("calibrationPoseNote")}</Alert>
          <div className="two-columns">
            {(
              [
                ["squares_x", "squares_x"],
                ["squares_y", "squares_y"],
                // The measured lengths are kept as the text of the millimetre
                // field; boardParams() converts them to metres.
                ["square_length_mm", "square_length_m"],
                ["marker_length_mm", "marker_length_m"],
              ] as const
            ).map(([key, label]) => (
              <TextField
                key={key}
                type="number"
                label={t(label)}
                value={settings.board[key]}
                onChange={(event) => settings.setBoard({ ...settings.board, [key]: event.target.value })}
              />
            ))}
          </div>
          <TextField
            select
            label={t("charucoDictionary")}
            value={dictionary}
            onChange={(event) =>
              settings.setBoard({ ...settings.board, dictionary: event.target.value })
            }
          >
            {dictionaries.map((name) => (
              <MenuItem key={name} value={name}>
                {name}
              </MenuItem>
            ))}
          </TextField>
          <Stack direction="row" gap={1} flexWrap="wrap">
            <Button
              variant="outlined"
              disabled={!enabled || settings.calibrationBusy}
              onClick={() => void settings.previewCalibrationCapture()}
            >
              {settings.calibrationBusy ? t("calibrationCapturing") : t("calibrationPreview")}
            </Button>
            <Button
              variant="contained"
              disabled={!enabled || !controller.telemetry_available || settings.calibrationBusy}
              onClick={() => void settings.captureCalibrationObservation()}
            >
              {settings.calibrationBusy
                ? t("calibrationCapturing")
                : t("captureCharucoObservation")}
            </Button>
          </Stack>

          {/* The captured image sits directly below the capture button. */}
          {preview && (
            <Stack gap={1.5}>
              <Typography variant="subtitle2">
                {t("calibrationCaptureImage")}
              </Typography>
              <div className="capture-image">
                <img src={preview.url} alt={t("calibrationCaptureImage")} />
                {overlay && (
                  <svg
                    viewBox={`0 0 ${overlay[0]} ${overlay[1]}`}
                    preserveAspectRatio="none"
                    aria-hidden
                  >
                    {(preview.marker_corners_px ?? []).map((marker, index) => (
                      <polygon
                        key={`marker-${index}`}
                        points={marker.map(([x, y]) => `${x},${y}`).join(" ")}
                        className="capture-marker"
                      />
                    ))}
                    {(preview.corners_px ?? []).map(([x, y], index) => (
                      <circle
                        key={`corner-${index}`}
                        cx={x}
                        cy={y}
                        r={4}
                        className="capture-corner"
                      />
                    ))}
                  </svg>
                )}
              </div>
              {preview.passed ? (
                <>
                  <Typography variant="caption" color="text.secondary">
                    {t("charucoPreviewMarkers")}: {preview.marker_count} ·{" "}
                    {t("charucoPreviewCorners")}: {preview.corner_count ?? 0} ·{" "}
                    {t("charucoPreviewRms")}:{" "}
                    {(preview.reprojection_rms_px ?? 0).toFixed(3)} px
                  </Typography>
                  <Alert severity="success">{t("charucoObservationAdded")}</Alert>
                </>
              ) : preview.error ? (
                <>
                  <Alert severity="error">{errorText(preview.error)}</Alert>
                  {preview.error === "CHARUCO_BOARD_MISMATCH" && (
                    <Alert severity="warning">{t("charucoSwapHint")}</Alert>
                  )}
                </>
              ) : (
                <Typography variant="caption" color="text.secondary">
                  {t("calibrationPreviewOnly")}
                </Typography>
              )}
            </Stack>
          )}

          <LiveCameraView enabled={!!enabled} paused={settings.calibrationBusy} />

          <Typography variant="subtitle2" sx={{ mt: 1 }}>
            {t("calibrationObservations")}
          </Typography>
          <Typography variant="caption" color={enough ? "text.secondary" : "warning.main"}>
            {t("calibrationObservationCount", {
              count: stored.length,
              minimum: CALIBRATION_MINIMUM_OBSERVATIONS,
            })}
          </Typography>
          {stored.length > 0 && (
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell>{t("calibrationObservationNumber")}</TableCell>
                  <TableCell align="right">{t("charucoPreviewCorners")}</TableCell>
                  <TableCell align="right">{t("charucoPreviewRms")}</TableCell>
                  <TableCell>{t("calibrationObservationAsset")}</TableCell>
                  <TableCell />
                </TableRow>
              </TableHead>
              <TableBody>
                {stored.map((observation, index) => (
                  <TableRow key={index}>
                    <TableCell>{index + 1}</TableCell>
                    <TableCell align="right">{observation?.corner_count ?? "—"}</TableCell>
                    <TableCell align="right">
                      {typeof observation?.reprojection_rms_px === "number"
                        ? observation.reprojection_rms_px.toFixed(3)
                        : "—"}
                    </TableCell>
                    <TableCell>
                      {observation?.asset_id ? (
                        <a
                          href={`/api/v1/assets/${encodeURIComponent(observation.asset_id)}`}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {observation.asset_id.slice(0, 8)}
                        </a>
                      ) : (
                        "—"
                      )}
                    </TableCell>
                    <TableCell align="right">
                      <IconButton
                        size="small"
                        aria-label={t("calibrationRemoveObservation")}
                        disabled={!enabled}
                        onClick={() => settings.removeCalibrationObservation(index)}
                      >
                        <DeleteOutline fontSize="small" />
                      </IconButton>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
          <TextField
            multiline
            // A fixed height, with the JSON scrolling inside the field, so a
            // long observation list does not push the rest of the tab away.
            rows={4}
            slotProps={{ htmlInput: { style: { resize: "none" } } }}
            label={t("calibrationObservations")}
            value={settings.observations}
            onChange={(event) => settings.setObservations(event.target.value)}
          />
          <div className="two-columns">
            <TextField
              type="number"
              label={t("calibrationTranslationLimitMm")}
              value={settings.translationLimitMm}
              onChange={(event) => settings.setTranslationLimitMm(event.target.value)}
              inputProps={{ min: 0.1, max: 50, step: 0.1 }}
            />
            <TextField
              type="number"
              label={t("calibrationRotationLimitDeg")}
              value={settings.rotationLimitDeg}
              onChange={(event) => settings.setRotationLimitDeg(event.target.value)}
              inputProps={{ min: 0.01, max: 10, step: 0.01 }}
            />
          </div>
          <Typography variant="caption" color="text.secondary">{t("calibrationResidualNote")}</Typography>
          <Button disabled={!enabled} onClick={() => void settings.solveCalibration()}>{t("solveCalibration")}</Button>
        </Stack>
      </Card>

      <LaserSection ctx={settings.ctx} />
    </>
  );
}
