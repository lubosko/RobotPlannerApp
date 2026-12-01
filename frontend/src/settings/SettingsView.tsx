import { useEffect, useState } from "react";
import { Tab, Tabs } from "@mui/material";
import { LanOutlined } from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { PageTitle, type Context } from "../App";
import {
  CalibrationIcon,
  CameraIcon,
  PosesIcon,
  SystemIcon,
  TestsIcon,
  ToolIcon,
  WorkstationIcon,
} from "../icons";
import { CameraTab } from "./CameraTab";
import { CalibrationTab } from "./CalibrationTab";
import { CellPosesTab } from "./CellPosesTab";
import { OutputsTab } from "./OutputsTab";
import { SystemTab } from "./SystemTab";
import { TestsTab } from "./TestsTab";
import { ToolTab } from "./ToolTab";
import { WorkstationTab } from "./WorkstationTab";
import {
  SettingsProvider,
  settingsTabIds,
  settingsTabStorageKey,
  technicianSettingsTabs,
  type SettingsTabId,
} from "./SettingsProvider";

const tabLabels: Record<SettingsTabId, string> = {
  workstation: "settingsTabWorkstation",
  tool: "settingsTabTool",
  camera: "settingsTabCamera",
  calibration: "settingsTabCalibration",
  cellPoses: "settingsTabCellPoses",
  tests: "settingsTabTests",
  system: "settingsTabSystem",
  outputs: "settingsTabOutputs",
};

// The user's icon set next to every tab label (T-068). Outputs uses a Material
// icon because the set has no outputs icon (T-087).
const OutputsIcon = ({ size }: { size: number }) => (
  <LanOutlined sx={{ fontSize: size }} />
);
const tabIcons = {
  workstation: WorkstationIcon,
  tool: ToolIcon,
  camera: CameraIcon,
  calibration: CalibrationIcon,
  cellPoses: PosesIcon,
  tests: TestsIcon,
  system: SystemIcon,
  outputs: OutputsIcon,
};

function storedTab(): SettingsTabId {
  const value = localStorage.getItem(settingsTabStorageKey);
  return settingsTabIds.includes(value as SettingsTabId)
    ? (value as SettingsTabId)
    : "workstation";
}

export function SettingsView({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const tech = ctx.user.role === "technician";
  const [tab, setTab] = useState<SettingsTabId>(storedTab);
  const visibleTabs = tech
    ? settingsTabIds
    : settingsTabIds.filter((id) => !technicianSettingsTabs.includes(id));
  const activeTab = visibleTabs.includes(tab) ? tab : "workstation";
  useEffect(() => {
    localStorage.setItem(settingsTabStorageKey, activeTab);
  }, [activeTab]);
  // The assistant chip's token link opens Settings → System even when this page
  // is already mounted (App.tsx dispatches `rp-open-settings-tab`).
  useEffect(() => {
    const open = (event: Event) => {
      const requested = (event as CustomEvent<string>).detail;
      if (settingsTabIds.includes(requested as SettingsTabId)) {
        setTab(requested as SettingsTabId);
      }
    };
    window.addEventListener("rp-open-settings-tab", open);
    return () => window.removeEventListener("rp-open-settings-tab", open);
  }, []);
  return (
    <SettingsProvider ctx={ctx}>
      <PageTitle title={t("settings")} />
      <Tabs
        className="settings-tabs"
        value={activeTab}
        onChange={(_event, value: SettingsTabId) => setTab(value)}
        variant="scrollable"
        scrollButtons="auto"
        aria-label={t("settingsSections")}
      >
        {visibleTabs.map((id) => {
          const Icon = tabIcons[id];
          return (
            <Tab
              key={id}
              value={id}
              label={t(tabLabels[id])}
              icon={<Icon size={18} />}
              iconPosition="start"
            />
          );
        })}
      </Tabs>
      {activeTab === "workstation" && <WorkstationTab />}
      {activeTab === "tool" && <ToolTab />}
      {activeTab === "camera" && <CameraTab />}
      {activeTab === "calibration" && <CalibrationTab />}
      {activeTab === "cellPoses" && <CellPosesTab />}
      {activeTab === "tests" && <TestsTab />}
      {activeTab === "system" && <SystemTab />}
      {activeTab === "outputs" && <OutputsTab />}
    </SettingsProvider>
  );
}
