import {
  Alert,
  Button,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { Card } from "../App";
import { Infographic } from "../infographics/Infographic";
import { TabMessage, useSettings } from "./SettingsProvider";

// How the saved profile was verified. The server never reports an operator
// confirmation as a controller readback, and neither does this page.
const verificationLabels: Record<string, string> = {
  operator_confirmed: "toolOperatorConfirmed",
  controller_readback: "toolControllerReadback",
};

export function ToolTab() {
  const { t } = useTranslation();
  const settings = useSettings();
  const {
    enabled,
    tool,
    setTool,
    isVacuum,
    toolVerification,
    setToolVerification,
    pickDepthMm,
    setPickDepthMm,
  } = settings;
  const savedTool = settings.tools.find((value) => value.id === "estun-tool-2");
  const savedVerification = savedTool
    ? savedTool.verification
      ? t(verificationLabels[savedTool.verification] ?? savedTool.verification)
      : t("toolNotVerified")
    : "—";
  return (
    <>
      <TabMessage tab="tool" />
      <Card title={t("settingsTabTool")}>
        <div className="tool-layout">
        <Stack gap={1.5}>
          <TextField label={t("name")} value={tool.name} onChange={(event) => setTool({ ...tool, name: event.target.value })} />
          <TextField
            type="number"
            label={t("controllerToolId")}
            value={tool.controller_tool_id}
            onChange={(event) => setTool({ ...tool, controller_tool_id: Number(event.target.value) })}
          />
          <Alert
            severity={
              // A warning only when the controller reports a tool and it is a
              // different one; no report at all is the normal state of the
              // present controller program.
              settings.ctx.state.controller_joint_state?.active_tool_id != null &&
              settings.ctx.state.controller_joint_state.active_tool_id !== tool.controller_tool_id
                ? "warning"
                : "info"
            }
          >
            <div>
              {settings.ctx.state.controller_joint_state?.active_tool_id != null
                ? `${t("controllerToolReadback")}: ${settings.ctx.state.controller_joint_state.active_tool_id}`
                : t("controllerToolNotReported")}
            </div>
            <div>
              {t("toolVerificationSaved")}: {savedVerification}
            </div>
          </Alert>
          <Typography variant="caption">{t("toolTcpMmDeg")}</Typography>
          <div className="two-columns">
            {tool.tcp_mm_deg.map((value: number, index: number) => (
              <TextField
                key={index}
                type="number"
                label={["X mm", "Y mm", "Z mm", "A deg", "B deg", "C deg"][index]}
                value={value}
                onChange={(event) => {
                  const tcp = [...tool.tcp_mm_deg];
                  tcp[index] = Number(event.target.value);
                  setTool({ ...tool, tcp_mm_deg: tcp });
                }}
              />
            ))}
          </div>
          {!isVacuum && <TextField
            select
            label={t("gripperControlMode")}
            value={tool.gripper_control_mode || "dual_output"}
            onChange={(event) => setTool({
              ...tool,
              gripper_control_mode: event.target.value,
              open_output: "",
              close_output: "",
              control_output: event.target.value === "single_output" ? 10 : "",
              open_level: event.target.value === "single_output" ? 0 : "",
              closed_level: event.target.value === "single_output" ? 1 : "",
            })}
          >
            <MenuItem value="dual_output">{t("dualOutputGripper")}</MenuItem>
            <MenuItem value="single_output">{t("singleOutputGripper")}</MenuItem>
          </TextField>}
          {isVacuum && <Alert severity="info">{t("vacuumNoSensor")}</Alert>}
          {(isVacuum || tool.gripper_control_mode === "single_output"
            ? (["control_output", "open_level", "closed_level"] as const)
            : (["open_output", "close_output"] as const)
          ).map((key) => (
            <TextField
              key={key}
              type="number"
              label={t(isVacuum ? ({ control_output: "vacuum_output", open_level: "vacuum_off_level", closed_level: "vacuum_on_level" } as Record<string, string>)[key] : key)}
              value={tool[key]}
              slotProps={{ htmlInput: key === "open_level" || key === "closed_level" ? { min: 0, max: 1, step: 1 } : { min: 0 } }}
              onChange={(event) => setTool({ ...tool, [key]: event.target.value === "" ? "" : Number(event.target.value) })}
            />
          ))}
          {!isVacuum && (["open_input", "closed_input"] as const).map((key) => (
            <TextField
              key={key}
              type="number"
              label={t(key)}
              value={tool[key]}
              onChange={(event) => setTool({ ...tool, [key]: event.target.value === "" ? "" : Number(event.target.value) })}
            />
          ))}
          <TextField
            type="number"
            label={t("toolPickDepthMm")}
            value={pickDepthMm}
            helperText={t("toolPickDepthHelp")}
            slotProps={{ htmlInput: { min: 0, max: 10, step: 0.5 } }}
            onChange={(event) => setPickDepthMm(event.target.value)}
          />
          <TextField
            select
            label={t("toolVerification")}
            value={toolVerification}
            helperText={t("toolVerificationHelp")}
            onChange={(event) => setToolVerification(event.target.value)}
          >
            <MenuItem value="">{t("toolNotVerified")}</MenuItem>
            <MenuItem value="operator_confirmed">{t("toolOperatorConfirmed")}</MenuItem>
            <MenuItem value="controller_readback">{t("toolControllerReadback")}</MenuItem>
          </TextField>
          {toolVerification === "operator_confirmed" && (
            <Alert severity="info">{t("toolOperatorConfirmedNote")}</Alert>
          )}
          <Button disabled={!enabled} onClick={() => void settings.saveTool()}>{t("saveToolProfile")}</Button>
          <Button
            variant="outlined"
            disabled={!enabled || !settings.tools.some((value) => value.id === "estun-tool-2")}
            onClick={() => void settings.activateToolForSimulation()}
          >
            {t("activateToolForSimulation")}
          </Button>
        </Stack>
        {/* The approved picture stays here permanently (T-069); the TCP values
            are read from the form and are not a controller readback. */}
        <Stack gap={1.5} className="tool-aside">
          <div className="tool-picture-box">
            <Typography variant="subtitle2">{t("toolPictureTitle")}</Typography>
            <Infographic name="settings-tool" />
          </div>
          <Typography variant="caption">{t("toolTcpCurrent")}</Typography>
          <div className="tool-tcp-values">
            {tool.tcp_mm_deg.map((value: number, index: number) => (
              <Typography variant="body2" key={index}>
                {["X", "Y", "Z", "A", "B", "C"][index]}: {value}
                {index < 3 ? " mm" : " °"}
              </Typography>
            ))}
          </div>
        </Stack>
        </div>
      </Card>
    </>
  );
}
