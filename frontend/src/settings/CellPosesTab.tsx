import { useEffect, useState } from "react";
import {
  Alert,
  Button,
  Checkbox,
  FormControlLabel,
  MenuItem,
  Stack,
  Tab,
  Tabs,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { Card } from "../App";
import { InfographicHelp } from "../infographics/Infographic";
import { RegionPicker } from "./RegionPicker";
import { regionFromDraft, roundRegionValue, type Region } from "./regionGeometry";
import { SafetyAreaTab } from "./SafetyAreaTab";
import {
  TabMessage,
  cellPoseLabels,
  cellPoseSkills,
  useSettings,
  type CellDetectionRegion,
  type CellPoseKey,
} from "./SettingsProvider";

const REGION_LABELS = [
  "cellRegionX",
  "cellRegionY",
  "cellRegionWidth",
  "cellRegionHeight",
] as const;
const USE_CURRENT_LABELS = {
  inspect_a: "useCurrentInspectA",
  inspect_b: "useCurrentInspectB",
  safe_home: "useCurrentSafeHome",
  above_b: "useCurrentAboveB",
} as const;

// The two sub-tabs of Settings -> Cell poses. The safety area is kept in the
// same place because both are taught and checked in the same commissioning
// step. The choice is remembered like the main settings tab.
const CELL_POSES_SUBTAB_KEY = "rp-cell-poses-tab";
const cellPosesSubTabs = ["poses", "safety"] as const;
type CellPosesSubTab = (typeof cellPosesSubTabs)[number];

function storedCellPosesSubTab(): CellPosesSubTab {
  const value = localStorage.getItem(CELL_POSES_SUBTAB_KEY);
  return cellPosesSubTabs.includes(value as CellPosesSubTab)
    ? (value as CellPosesSubTab)
    : "poses";
}

export function CellPosesTab() {
  const { t } = useTranslation();
  const settings = useSettings();
  const [subTab, setSubTab] =
    useState<CellPosesSubTab>(storedCellPosesSubTab);
  useEffect(() => {
    localStorage.setItem(CELL_POSES_SUBTAB_KEY, subTab);
  }, [subTab]);
  const { enabled, controller, bindingResult, cell, setCell, cells } =
    settings;
  const selected = cells.find((value: any) => value.id === settings.cellProfileId);
  const useCurrentDisabled = !enabled || !controller.telemetry_available;
  const commandConnected = !!controller.channels?.command?.connected;

  // The arrival at a pose is compared with the copy in the cell profile. The
  // check belongs to one pose at a time, so it is shown only there.
  const poseArrival = (key: CellPoseKey) => {
    const check = settings.poseCheck;
    if (!check || check.skill !== cellPoseSkills[key]) return null;
    const deviations: number[] = Array.isArray(check.deviation_deg)
      ? check.deviation_deg
      : [];
    const largest = deviations.reduce(
      (best, value, index) =>
        Math.abs(value) > Math.abs(deviations[best]) ? index : best,
      0,
    );
    const profileMatches = check.cell_profile_id === cell.id;
    return (
      <Stack gap={1} sx={{ mt: 1 }}>
        <Typography variant="caption" color="text.secondary">
          {t("poseDeviationTitle")}
        </Typography>
        <div className="pose-deviation">
          {deviations.map((value, index) => (
            <span
              key={index}
              className={
                !check.within_tolerance && index === largest
                  ? "pose-axis pose-axis-largest"
                  : "pose-axis"
              }
            >
              J{index + 1}
              <strong>{Number(value).toFixed(3)}°</strong>
            </span>
          ))}
        </div>
        <Typography
          variant="caption"
          color={check.within_tolerance ? "text.secondary" : "error"}
        >
          {t(check.within_tolerance ? "poseWithinTolerance" : "poseOutOfTolerance")}
        </Typography>
        {profileMatches ? (
          <Button
            variant="contained"
            color={check.within_tolerance ? "primary" : "warning"}
            disabled={!enabled || settings.skillBusy}
            onClick={() => void settings.adoptPose(key)}
          >
            {t("adoptPose")}
          </Button>
        ) : (
          <Alert severity="info">{t("poseCheckOtherProfile")}</Alert>
        )}
      </Stack>
    );
  };

  const poseActions = (key: CellPoseKey) => (
    <Stack direction="row" gap={1} flexWrap="wrap">
      <Button
        variant="outlined"
        disabled={useCurrentDisabled}
        onClick={() => settings.cellUseCurrentPose(key)}
      >
        {t(USE_CURRENT_LABELS[key])}
      </Button>
      <Button
        variant="outlined"
        disabled={!enabled || !commandConnected || settings.skillBusy}
        onClick={() => void settings.moveToPose(key)}
      >
        {t("moveToPose")}
      </Button>
    </Stack>
  );

  // Joint positions are stored in radians and shown in degrees; the read-only
  // field keeps the stored value so a save cannot round it.
  const joints = (positions: number[]) => (
    <Stack direction="row" gap={1} flexWrap="wrap">
      {positions.map((value, index) => (
        <TextField
          key={index}
          label={`J${index + 1}`}
          value={`${((value * 180) / Math.PI).toFixed(3)}°`}
          slotProps={{ input: { readOnly: true } }}
          sx={{ width: 116 }}
        />
      ))}
    </Stack>
  );

  // Text of a number field while it is being typed, keyed by pose and index.
  // The draft always keeps numbers; the text is only a stand-in so "0." or a
  // temporarily empty field does not jump back to the stored value mid-typing.
  const [regionText, setRegionText] = useState<Record<string, string>>({});

  // SettingsProvider still types the detection region as four strings (it is
  // outside this task's write scope). The drawn and typed values are numbers;
  // this cast is the only place where the two shapes meet.
  const asDraftRegion = (region: Region): CellDetectionRegion =>
    region as unknown as CellDetectionRegion;

  useEffect(() => {
    // A profile switch or a save refills the form, so a half-typed field must
    // not stay over the restored rectangle.
    setRegionText({});
  }, [settings.cellProfileId, cell.id, cell.base_revision]);

  const clearRegionText = (
    key: "inspect_a" | "inspect_b",
    index: number,
  ) => {
    setRegionText((current) => {
      const name = `${key}:${index}`;
      if (!(name in current)) return current;
      const next = { ...current };
      delete next[name];
      return next;
    });
  };

  const setRegionValues = (
    key: "inspect_a" | "inspect_b",
    region: Region,
  ) => {
    setRegionText((current) => {
      const names = [0, 1, 2, 3]
        .map((index) => `${key}:${index}`)
        .filter((name) => name in current);
      if (!names.length) return current;
      const next = { ...current };
      for (const name of names) delete next[name];
      return next;
    });
    setCell({
      ...cell,
      [key]: { ...cell[key], detection_region: asDraftRegion(region) },
    });
  };

  const changeRegionField = (
    key: "inspect_a" | "inspect_b",
    index: number,
    text: string,
  ) => {
    setRegionText((current) => ({ ...current, [`${key}:${index}`]: text }));
    const value = Number(text);
    // Only a complete number in range reaches the draft; the text stays until
    // the field loses focus, then it is shown from the draft again.
    if (text.trim() === "" || !Number.isFinite(value) || value < 0 || value > 1) {
      return;
    }
    const region = (
      cell[key].detection_region as unknown as Region
    ).map((item, i) =>
      i === index ? roundRegionValue(value) : roundRegionValue(Number(item)),
    ) as Region;
    setCell({
      ...cell,
      [key]: { ...cell[key], detection_region: asDraftRegion(region) },
    });
  };

  const regionFields = (key: "inspect_a" | "inspect_b") => {
    const region = regionFromDraft(cell[key].detection_region);
    return (
      <Stack gap={1}>
        <Typography variant="caption" color="text.secondary">
          {t("cellDetectionRegionNote")}
        </Typography>
        <RegionPicker
          poseKey={key}
          region={region}
          cellProfileId={settings.cellProfileId}
          canCapture={
            settings.enabled &&
            !settings.skillBusy &&
            !settings.ctx.state.busy
          }
          poseCheck={settings.poseCheck}
          onChange={(value) => setRegionValues(key, value)}
        />
        <div className="two-fields">
          {[0, 1, 2, 3].map((index) => {
            const raw = cell[key].detection_region[index];
            const draft = Number(raw);
            const text =
              regionText[`${key}:${index}`] ??
              (String(raw ?? "").trim() !== "" && Number.isFinite(draft)
                ? String(draft)
                : "");
            return (
              <TextField
                key={index}
                type="number"
                label={t(REGION_LABELS[index])}
                value={text}
                onChange={(event) =>
                  changeRegionField(key, index, event.target.value)
                }
                onBlur={() => clearRegionText(key, index)}
                slotProps={{ htmlInput: { min: 0, max: 1, step: "any" } }}
              />
            );
          })}
        </div>
      </Stack>
    );
  };

  const posesContent = (
    <>
      <Alert severity="warning" sx={{ mb: 2 }}>
        {t("commissioningSafety")}
      </Alert>
      <TabMessage tab="cellPoses" />
      <Card
        title={t("referencePoseValidation")}
        action={<InfographicHelp names={["settings-cell-poses"]} />}
      >
        <Stack gap={1.5}>
          <Alert severity="info">{t("referencePoseHint")}</Alert>
          <TextField
            multiline
            // A fixed height, with the JSON scrolling inside the field, like
            // the ChArUco observations in the calibration tab.
            rows={4}
            slotProps={{ htmlInput: { style: { resize: "none" } } }}
            label={t("referencePoseEvidence")}
            value={settings.poseEvidenceText}
            onChange={(event) => settings.setPoseEvidenceText(event.target.value)}
          />
          <Stack direction="row" gap={1} flexWrap="wrap">
            <Button
              variant="outlined"
              disabled={!enabled || !controller.telemetry_available}
              onClick={() => void settings.captureReferencePose()}
            >
              {t("captureCurrentReferencePose")}
            </Button>
            <Button
              variant="contained"
              disabled={!enabled}
              onClick={() => void settings.validateBinding()}
            >
              {t("validateControllerBinding")}
            </Button>
          </Stack>
          {bindingResult && (
            <Alert severity={bindingResult.status === "validated" ? "success" : "error"}>
              {t(bindingResult.status === "validated" ? "bindingValidated" : "bindingValidationFailed")}
              {bindingResult.independent_result && ` · ${(bindingResult.independent_result.position_error_m * 1000).toFixed(3)} mm · ${(bindingResult.independent_result.orientation_error_rad * 180 / Math.PI).toFixed(4)}°`}
            </Alert>
          )}
        </Stack>
      </Card>
      <Card title={t("cellProfile")}>
        <Stack gap={2}>
          <TextField
            select
            label={t("cellProfile")}
            value={settings.cellProfileId}
            onChange={(event) =>
              event.target.value === ""
                ? settings.newCellProfile()
                : settings.selectCellProfile(event.target.value)
            }
          >
            <MenuItem value="">{t("cellProfileNew")}</MenuItem>
            {cells.map((profile: any) => (
              <MenuItem key={profile.id} value={profile.id}>
                {profile.name} · r{profile.revision} · {t(profile.status)}
              </MenuItem>
            ))}
          </TextField>
          <TextField
            label={t("name")}
            value={cell.name}
            onChange={(event) => setCell({ ...cell, name: event.target.value })}
          />

          <Typography variant="caption" color="text.secondary">
            {t("posesTaughtOnPendant")}
          </Typography>

          {(["inspect_a", "inspect_b"] as const).map((key) => (
            <div key={key}>
              <Typography variant="subtitle1">{t(cellPoseLabels[key])}</Typography>
              <Stack gap={1.5} sx={{ mt: 1 }}>
                {joints(cell[key].joint_positions)}
                {poseActions(key)}
                {poseArrival(key)}
                {regionFields(key)}
              </Stack>
            </div>
          ))}

          {(["safe_home", "above_b"] as const).map((key) => (
            <div key={key}>
              <Typography variant="subtitle1">{t(cellPoseLabels[key])}</Typography>
              <Stack gap={1.5} sx={{ mt: 1 }}>
                {joints(cell[key])}
                {poseActions(key)}
                {poseArrival(key)}
              </Stack>
            </div>
          ))}

          <Typography variant="caption" color="text.secondary">
            {t("cellJointValuesNote")}
          </Typography>

          <FormControlLabel
            control={
              <Checkbox
                checked={settings.cellVerified}
                onChange={(event) => settings.setCellVerified(event.target.checked)}
              />
            }
            label={t("inspectPosesVerified")}
          />
          <Stack direction="row" gap={1} flexWrap="wrap">
            <Button disabled={!enabled} onClick={() => void settings.saveCell()}>
              {t("saveCellProfile")}
            </Button>
            <Button
              variant="outlined"
              disabled={!enabled}
              onClick={() => void settings.attachProfiles()}
            >
              {t("attachProfilesAndListen")}
            </Button>
          </Stack>

          {selected && (
            <details>
              <summary>{t("cellProfileRaw")}</summary>
              <pre className="evidence">{JSON.stringify(selected, null, 2)}</pre>
            </details>
          )}
        </Stack>
      </Card>
    </>
  );

  return (
    <>
      <Tabs
        value={subTab}
        onChange={(_event, value: CellPosesSubTab) => setSubTab(value)}
        aria-label={t("cellPosesSections")}
        sx={{ mb: 2 }}
      >
        <Tab value="poses" label={t("cellPosesSubTabPoses")} />
        <Tab value="safety" label={t("safetyAreaTab")} />
      </Tabs>
      {subTab === "safety" ? <SafetyAreaTab /> : posesContent}
    </>
  );
}
