// Settings -> Outputs: stage 4 B (docs/VISION_TOOLS.md), the OPC UA server for
// the PLC, and the Vision 4 C switch (docs/LASER_PICK_GUARD.md).
import { Alert, Stack } from "@mui/material";
import { useTranslation } from "react-i18next";
import { OutputsSection, VisionRobotOutputSection } from "./OutputsSection";
import { TabMessage, useSettings } from "./SettingsProvider";

export function OutputsTab() {
  const { t } = useTranslation();
  const { ctx, tech, enabled } = useSettings();
  return (
    <>
      <TabMessage tab="outputs" />
      {!enabled && (
        <Alert severity="warning" sx={{ mb: 2 }}>
          {t(!ctx.online ? "offline" : tech ? "controlRequired" : "techRequired")}
        </Alert>
      )}
      <Stack gap={2}>
        <OutputsSection />
        <VisionRobotOutputSection />
      </Stack>
    </>
  );
}
