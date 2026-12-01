import { useEffect, useRef } from "react";
import {
  Alert,
  Button,
  Chip,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { Card } from "../App";
import { InfographicHelp } from "../infographics/Infographic";
import {
  CaptureIcon,
  DropIcon,
  HomeIcon,
  PickIcon,
  TransferIcon,
} from "../icons";
import { mmText } from "../units";
import { TabMessage, useSettings } from "./SettingsProvider";

// The cycle order of the commissioning skills, grouped the way the run uses
// them (T-064): the taught poses, the pick sequence, the put-down and the two
// controller acknowledgements. `commissioningSkills` in SettingsProvider keeps
// the flat order.
const skillGroups: { label: string; skills: string[] }[] = [
  {
    label: "skillGroupTaughtPoses",
    skills: ["inspect_a", "inspect_b", "move_above_b", "safe_home"],
  },
  { label: "skillGroupPick", skills: ["approach_pick", "pick", "retreat"] },
  { label: "skillGroupPutDown", skills: ["drop"] },
  { label: "skillGroupStop", skills: ["hold", "stop"] },
];

// The icon of a skill's test button (T-068). `hold` and `stop` keep their
// text-only look, so they get no icon.
function skillIcon(skill: string) {
  switch (skill) {
    case "inspect_a":
    case "inspect_b":
      return <CaptureIcon size={18} />;
    case "approach_pick":
    case "pick":
      return <PickIcon size={18} />;
    case "retreat":
    case "move_above_b":
      return <TransferIcon size={18} />;
    case "drop":
      return <DropIcon size={18} />;
    case "safe_home":
      return <HomeIcon size={18} />;
    default:
      return undefined;
  }
}

export function TestsTab() {
  const { t } = useTranslation();
  const settings = useSettings();
  const { ctx, enabled, controller, skillBusy } = settings;
  // The JSON may still carry `approach_m` in metres, for example in a
  // parameter block copied from elsewhere. When that value appears or changes,
  // show it in the millimetre field; typing in the field afterwards is not
  // overwritten.
  const jsonApproach = useRef<number | null>(null);
  useEffect(() => {
    let value: unknown;
    try {
      value = JSON.parse(settings.skillParamsText)?.approach_m;
    } catch {
      return;
    }
    if (
      typeof value === "number" &&
      Number.isFinite(value) &&
      jsonApproach.current !== value
    ) {
      jsonApproach.current = value;
      settings.setSkillApproachMm(mmText(value));
    }
  }, [settings.skillParamsText]);
  const evidence = ctx.state.commissioning_evidence?.skills || {};
  // The point of the last part preview, if the server holds one. It is the
  // point `approach_pick` descends to when the approach field is the only
  // parameter (robot_planner/core.py, `_test_commissioning_skill`).
  const preview = ctx.state.physical_preview;
  const previewPosition: number[] | null =
    Array.isArray(preview?.position_base_m) &&
    preview.position_base_m.length === 3
      ? preview.position_base_m.map(Number)
      : null;
  const previewCreated = Number(preview?.created_ns);
  const previewAgeSeconds =
    Number.isFinite(previewCreated) && previewCreated > 0
      ? Math.max(0, Math.round((Date.now() * 1e6 - previewCreated) / 1e9))
      : null;
  const previewAgeText =
    previewAgeSeconds === null
      ? ""
      : previewAgeSeconds < 120
        ? t("skillAgeSeconds", { seconds: previewAgeSeconds })
        : t("skillAgeMinutes", { minutes: Math.round(previewAgeSeconds / 60) });
  const previewText =
    previewPosition === null
      ? t("skillPreviewNone")
      : `${t("skillPreviewPoint", {
          x: (previewPosition[0] * 1000).toFixed(1),
          y: (previewPosition[1] * 1000).toFixed(1),
          z: (previewPosition[2] * 1000).toFixed(1),
        })}${previewAgeText ? ` · ${previewAgeText}` : ""}`;
  return (
    <>
      <Alert severity="warning" sx={{ mb: 2 }}>
        {t("commissioningSafety")}
      </Alert>
      <TabMessage tab="tests" />
      <Card
        title={t("skillAcceptance")}
        action={<InfographicHelp names={["settings-tests"]} />}
      >
        <Stack gap={2}>
          <Alert severity="warning">{t("skillAcceptanceWarning")}</Alert>
          <Alert severity="info">{t("taughtPoseTestNote")}</Alert>
          {skillGroups.map((group) => (
            <Stack gap={1} key={group.label}>
              <Typography variant="subtitle1" fontWeight={700}>
                {t(group.label)}
              </Typography>
              {group.skills.map((skill) => {
                const last = evidence[skill];
                const completed = Number(last?.completed_ns);
                const accepted = last?.state === "completed";
                return (
                  <div className="skill-row" key={skill}>
                    <Stack gap={0.5} sx={{ flex: 1, minWidth: 0 }}>
                      <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
                        <Typography fontWeight={700}>
                          {t(`skillLabel_${skill}`, { defaultValue: skill })}
                        </Typography>
                        {accepted && (
                          <Chip size="small" color="success" label={t("accepted")} />
                        )}
                      </Stack>
                      <Typography variant="caption" color="text.secondary">
                        {t(`skillSentence_${skill}`, { defaultValue: "" })}
                      </Typography>
                      {skill === "approach_pick" && (
                        <Stack gap={1} sx={{ mt: 0.5 }}>
                          <Typography variant="caption">{previewText}</Typography>
                          <TextField
                            size="small"
                            type="number"
                            label={t("skillApproachMm")}
                            value={settings.skillApproachMm}
                            onChange={(event) =>
                              settings.setSkillApproachMm(event.target.value)
                            }
                            helperText={t("skillApproachHint")}
                            slotProps={{ htmlInput: { min: 0.001, step: "any" } }}
                            sx={{ maxWidth: 320 }}
                          />
                        </Stack>
                      )}
                      <Typography variant="caption" color="text.secondary">
                        {last
                          ? t("skillLastResult", {
                              state: t(String(last.state), {
                                defaultValue: String(last.state),
                              }),
                              time: completed
                                ? new Date(completed / 1e6).toLocaleString()
                                : "—",
                            })
                          : t("skillLastResultNone")}
                      </Typography>
                    </Stack>
                    <Button
                      size="small"
                      color={accepted ? "success" : "warning"}
                      variant={accepted ? "contained" : "outlined"}
                      startIcon={skillIcon(skill)}
                      disabled={
                        !enabled ||
                        skillBusy ||
                        !controller.channels?.command?.connected
                      }
                      onClick={() => void settings.runSkill(skill)}
                    >
                      {t("skillTest")}
                    </Button>
                  </div>
                );
              })}
            </Stack>
          ))}
          <details className="tests-advanced">
            <summary>{t("advanced")}</summary>
            <TextField
              multiline
              // A fixed height, with the JSON scrolling inside the field, like
              // the ChArUco observations in the calibration tab.
              rows={4}
              fullWidth
              slotProps={{ htmlInput: { style: { resize: "none" } } }}
              label={t("skillParameters")}
              value={settings.skillParamsText}
              onChange={(event) => settings.setSkillParamsText(event.target.value)}
              sx={{ mt: 1.5 }}
            />
          </details>
        </Stack>
      </Card>
    </>
  );
}
