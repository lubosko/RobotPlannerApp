// The motion speeds card (T-064). It moved here from Settings -> Workstation
// and connection so that it sits at the end of the motion panel next to the
// motions that use it. The fields, limits, feature chip and the
// `motion.speeds.save` command are the same as before; the card sends the
// command itself so that a refused save is shown here with its translated code
// instead of only in the global message.

import { useEffect, useRef, useState } from "react";
import { Alert, Button, Chip, Stack, TextField, Typography } from "@mui/material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "./api";
import { Card, type Context } from "./App";
import {
  motionSpeedLimits,
  motionSpeedValue,
  motionSpeedsValid,
  type MotionSpeeds as Speeds,
} from "./settings/SettingsProvider";

// The estimate under the fields is a product, so it can carry a long fraction;
// one decimal is as much as the operator can use.
const formatEffective = (value: number) => String(Number(value.toFixed(1)));

export function MotionSpeeds({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const [speeds, setSpeeds] = useState<Speeds>({
    jointPercent: "",
    linearMmS: "",
    overridePercent: "",
  });
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  // The revision the save carries, kept here as well as in ctx.state, so a save
  // right after another command does not fail as STALE_STATE.
  const revisionRef = useRef(ctx.state.revision ?? 0);
  useEffect(() => {
    revisionRef.current = ctx.state.revision ?? 0;
  }, [ctx.state.revision]);
  const refreshRevision = async () => {
    try {
      const state = await api("/state");
      revisionRef.current = state?.revision ?? revisionRef.current;
    } catch {
      // Keep the last known revision; the next save reports STALE_STATE.
    }
  };

  // Show the stored speeds once the server reports them; an empty form means
  // nothing is stored yet. A value the older setting does not hold is left
  // empty, so an incomplete setting is shown as incomplete instead of
  // "undefined" and is completed before the next save.
  const savedSpeeds = ctx.state.motion_speeds;
  useEffect(() => {
    if (!savedSpeeds) return;
    const text = (value: any) =>
      typeof value === "number" ? String(value) : "";
    setSpeeds({
      jointPercent: text(savedSpeeds.joint_percent),
      linearMmS: text(savedSpeeds.linear_mm_s),
      overridePercent: text(savedSpeeds.override_percent),
    });
  }, [
    savedSpeeds?.joint_percent,
    savedSpeeds?.linear_mm_s,
    savedSpeeds?.override_percent,
  ]);

  const speedsTaken = (ctx.state.link_features || []).includes("speeds_v1");
  // The same enabling rule the card had in Settings -> Workstation.
  const enabled =
    ctx.user.role === "technician" &&
    ctx.online &&
    !!ctx.state.control?.owned;
  const speedsSavedComplete = ["joint_percent", "linear_mm_s", "override_percent"].every(
    (key) => typeof savedSpeeds?.[key] === "number",
  );
  const jointPercent = motionSpeedValue("jointPercent", speeds.jointPercent);
  const linearMmS = motionSpeedValue("linearMmS", speeds.linearMmS);
  const overridePercent = motionSpeedValue("overridePercent", speeds.overridePercent);
  // The effective speed is the entered speed scaled by the global speed.
  const effectiveTravel =
    jointPercent !== null && overridePercent !== null
      ? (jointPercent * overridePercent) / 100
      : null;
  const effectiveVertical =
    linearMmS !== null && overridePercent !== null
      ? (linearMmS * overridePercent) / 100
      : null;
  const updateSpeed = (key: keyof Speeds, value: string) => {
    setSpeeds({ ...speeds, [key]: value });
  };
  const speedFields = [
    ["jointPercent", "travelSpeedPercent"],
    ["linearMmS", "verticalSpeedMmS"],
    ["overridePercent", "overridePercent"],
  ] as const;
  const speedPlaceholders: Record<keyof Speeds, string> = {
    jointPercent: "50",
    linearMmS: "50",
    overridePercent: "100",
  };
  const save = async () => {
    if (saving) return;
    setError("");
    if (
      jointPercent === null ||
      linearMmS === null ||
      overridePercent === null
    ) {
      setError(t("motionSpeedsInvalid"));
      return;
    }
    setSaving(true);
    try {
      const value = await api("/commands", {
        request_id: uuid(),
        expected_revision: revisionRef.current,
        action: "motion.speeds.save",
        params: {
          joint_percent: jointPercent,
          linear_mm_s: linearMmS,
          override_percent: overridePercent,
        },
      });
      setResult(value);
      setSpeeds({
        jointPercent: String(value.joint_percent),
        linearMmS: String(value.linear_mm_s),
        overridePercent: String(value.override_percent),
      });
    } catch (e) {
      const code = (e as Error).message;
      setError(t(code, { defaultValue: code }));
    } finally {
      await refreshRevision();
      setSaving(false);
    }
  };
  return (
    <Card title={t("motionSpeeds")}>
      <Stack gap={1.5}>
        <Stack direction="row" gap={1} flexWrap="wrap">
          <Chip
            size="small"
            color={speedsTaken ? "success" : "default"}
            label={`${t("speedsFeature")}: ${speedsTaken ? t("speedsFeatureOffered") : t("speedsFeatureNotOffered")}`}
          />
        </Stack>
        <Stack direction="row" gap={1.5} flexWrap="wrap">
          {speedFields.map(([key, label]) => {
            const { min, max } = motionSpeedLimits[key];
            const entered = speeds[key];
            const outsideRange =
              entered.trim() !== "" && motionSpeedValue(key, entered) === null;
            return (
              <TextField
                key={key}
                size="small"
                type="number"
                label={t(label)}
                value={entered}
                // The range stays at the field, and the save button below
                // stays disabled until every value is a whole number in it.
                error={outsideRange}
                helperText={
                  outsideRange ? t("speedsRangeHint", { min, max }) : undefined
                }
                // The suggested values are placeholders; nothing is sent until
                // the operator saves.
                placeholder={savedSpeeds ? undefined : speedPlaceholders[key]}
                onChange={(event) => updateSpeed(key, event.target.value)}
                slotProps={{ htmlInput: { min, max, step: 1 } }}
                sx={{ flex: "1 1 190px" }}
              />
            );
          })}
        </Stack>
        {effectiveTravel !== null && effectiveVertical !== null && (
          <Typography variant="caption" color="text.secondary">
            {t("speedsEffective", {
              travel: formatEffective(effectiveTravel),
              vertical: formatEffective(effectiveVertical),
            })}
          </Typography>
        )}
        {effectiveVertical !== null && effectiveVertical > 100 && (
          <Alert severity="warning">
            {t("speedsVerticalWarning", {
              vertical: formatEffective(effectiveVertical),
            })}
          </Alert>
        )}
        <Typography variant="caption" color="text.secondary">
          {savedSpeeds
            ? speedsSavedComplete
              ? t("speedsSaved", {
                  joint: savedSpeeds.joint_percent,
                  linear: savedSpeeds.linear_mm_s,
                  override: savedSpeeds.override_percent,
                })
              : t("speedsIncomplete")
            : t("speedsNone")}
        </Typography>
        <Alert severity={speedsTaken ? "success" : "info"}>
          {t(speedsTaken ? "speedsProgramTakes" : "speedsProgramDoesNotTake")}
        </Alert>
        <Button
          disabled={!enabled || saving || !motionSpeedsValid(speeds)}
          onClick={() => void save()}
        >
          {t("saveSpeeds")}
        </Button>
        {result && (
          <Alert severity={result.applied ? "success" : "info"}>
            {t(result.applied ? "speedsApplied" : "speedsStored")}
          </Alert>
        )}
        {error && <Alert severity="error">{error}</Alert>}
        <Typography variant="caption" color="text.secondary">
          {t("speedsOverrideNote")}
        </Typography>
      </Stack>
    </Card>
  );
}
