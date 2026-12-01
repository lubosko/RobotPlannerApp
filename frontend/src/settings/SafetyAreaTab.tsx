// The safety area of the whole robot (T-108). One box in controller World
// coordinates, x/y/z from-to in millimetres, as the pendant shows them. The
// server stores it and sends it to the controller (rev21); this tab is only the
// interface. The contract is in docs/ROBOT_LINK_V2.md, section
// "Bezpecna oblast (revizia 21)".

import { useEffect, useRef, useState } from "react";
import { Alert, Button, Stack, TextField, Typography } from "@mui/material";
import { Edges, Html } from "@react-three/drei";
import { useThree } from "@react-three/fiber";
import { useTranslation } from "react-i18next";
import * as THREE from "three";
import { api, uuid } from "../api";
import { Card } from "../App";
import { RobotModelViewer } from "../RobotModelViewer";
import { useSettings } from "./SettingsProvider";

type Axis = "x" | "y" | "z";
type AxisRange = [number, number];
export type SafetyArea = {
  x_mm: AxisRange;
  y_mm: AxisRange;
  z_mm: AxisRange;
};

const AXES: Axis[] = ["x", "y", "z"];
const AXIS_LABEL_KEYS: Record<Axis, string> = {
  x: "safetyAreaAxisX",
  y: "safetyAreaAxisY",
  z: "safetyAreaAxisZ",
};
const AXIS_COLORS: Record<Axis, string> = {
  x: "#ff8a80",
  y: "#a5d6a7",
  z: "#90caf9",
};

// The server sends no area until it knows the setting; this is the default
// from the contract, matching the limits the PC used before rev21.
export const DEFAULT_SAFETY_AREA: SafetyArea = {
  x_mm: [-1000, 1000],
  y_mm: [-330.81, 398.89],
  z_mm: [15.2, 1000],
};

// The server state is JSON; show it only when it is a complete area, so a
// missing or half-written value cannot put NaN into the 3D scene.
function normalizeArea(value: any): SafetyArea | null {
  if (!value || typeof value !== "object") return null;
  const ranges: Partial<Record<Axis, AxisRange>> = {};
  for (const axis of AXES) {
    const range = value[`${axis}_mm`];
    if (
      !Array.isArray(range) ||
      range.length !== 2 ||
      !range.every((item: any) => typeof item === "number" && Number.isFinite(item))
    ) {
      return null;
    }
    ranges[axis] = [range[0], range[1]];
  }
  return {
    x_mm: ranges.x as AxisRange,
    y_mm: ranges.y as AxisRange,
    z_mm: ranges.z as AxisRange,
  };
}

// Slovak users type a decimal comma. Only a complete number reaches the draft;
// a partial text such as "-" or "1," stays in the field until the user is done.
function parseNumber(text: string): number | null {
  const normalized = text.trim().replace(",", ".");
  if (!/^[+-]?(\d+(\.\d*)?|\.\d+)$/.test(normalized)) return null;
  const value = Number(normalized);
  return Number.isFinite(value) ? value : null;
}

const fieldName = (axis: Axis, index: number) => `${axis}:${index}`;

function areaTexts(area: SafetyArea): Record<string, string> {
  const texts: Record<string, string> = {};
  for (const axis of AXES) {
    texts[fieldName(axis, 0)] = String(area[`${axis}_mm`][0]);
    texts[fieldName(axis, 1)] = String(area[`${axis}_mm`][1]);
  }
  return texts;
}

// World -> the URDF root frame: model x = -World Y, model y = World X,
// model z = World Z, in metres (robot_planner/robot_link.py,
// _encode_world_position). The box is drawn inside a group with the same
// rotation as the loaded URDF, so the centre and size below are model values.
type SceneBox = {
  center: [number, number, number];
  size: [number, number, number];
};

function sceneBox(area: SafetyArea): SceneBox {
  const [xMin, xMax] = area.x_mm;
  const [yMin, yMax] = area.y_mm;
  const [zMin, zMax] = area.z_mm;
  return {
    center: [-(yMin + yMax) / 2000, (xMin + xMax) / 2000, (zMin + zMax) / 2000],
    size: [
      Math.abs(yMax - yMin) / 1000,
      Math.abs(xMax - xMin) / 1000,
      Math.abs(zMax - zMin) / 1000,
    ],
  };
}

const SCENE_ROTATION = new THREE.Euler(-Math.PI / 2, 0, 0);
const CAMERA_TARGET = new THREE.Vector3(0, 0.45, 0);
// The viewer's default camera distance, kept as the minimum so a small safety
// area never zooms in and pushes the robot out of the picture.
const DEFAULT_CAMERA_DISTANCE = Math.hypot(1.4, 1.0 - 0.45, 1.4);

function sceneCorners(box: SceneBox): THREE.Vector3[] {
  const [cx, cy, cz] = box.center;
  const [sx, sy, sz] = box.size;
  const corners: THREE.Vector3[] = [];
  for (const dx of [-0.5, 0.5]) {
    for (const dy of [-0.5, 0.5]) {
      for (const dz of [-0.5, 0.5]) {
        corners.push(
          new THREE.Vector3(cx + dx * sx, cy + dy * sy, cz + dz * sz).applyEuler(
            SCENE_ROTATION,
          ),
        );
      }
    }
  }
  return corners;
}

// The viewer's default camera sits close to the near bottom corner of the
// default box, so the box would be cropped. This child fits the camera along
// the direction it already looks from, keeping the viewer's own camera and the
// OrbitControls target. It refits on resize and when the saved area changes,
// not on every keystroke, so typing does not move the view.
function SafetyAreaCameraFit({ box, fitKey }: { box: SceneBox; fitKey: string }) {
  const camera = useThree((state) => state.camera);
  const size = useThree((state) => state.size);
  const invalidate = useThree((state) => state.invalidate);
  useEffect(() => {
    if (!(camera instanceof THREE.PerspectiveCamera)) return;
    const direction = camera.position.clone().sub(CAMERA_TARGET);
    if (direction.lengthSq() < 1e-6) direction.set(1.4, 0.55, 1.4);
    direction.normalize();
    const forward = direction.clone().negate();
    const right = new THREE.Vector3().crossVectors(
      forward,
      new THREE.Vector3(0, 1, 0),
    );
    if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
    right.normalize();
    const up = new THREE.Vector3().crossVectors(right, forward).normalize();
    const tangent = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    // The canvas can report a zero size before its first measurement; a zero
    // aspect would put the camera at infinity.
    const aspect = Math.max(size.width, 1) / Math.max(size.height, 1);
    let distance = DEFAULT_CAMERA_DISTANCE;
    for (const corner of sceneCorners(box)) {
      const relative = corner.clone().sub(CAMERA_TARGET);
      const along = relative.dot(direction);
      distance = Math.max(
        distance,
        along + Math.abs(relative.dot(right)) / (tangent * aspect),
        along + Math.abs(relative.dot(up)) / tangent,
      );
    }
    camera.position
      .copy(CAMERA_TARGET)
      .addScaledVector(direction, distance * 1.15);
    camera.lookAt(CAMERA_TARGET);
    camera.updateProjectionMatrix();
    invalidate();
    // `box` is deliberately not a dependency: the view is fitted on mount,
    // on resize and when the saved area changes, not on every keystroke.
  }, [camera, size.width, size.height, invalidate, fitKey]);
  return null;
}

function SafetyAreaBox({ area }: { area: SafetyArea }) {
  const { t } = useTranslation();
  const box = sceneBox(area);
  const [cx, cy, cz] = box.center;
  const [sx, sy, sz] = box.size;
  const labels: { axis: Axis; position: [number, number, number] }[] = [
    // The group frame has +World X on +y and +World Y on -x.
    { axis: "x", position: [cx, cy + sy / 2 + 0.06, cz] },
    { axis: "y", position: [cx - sx / 2 - 0.06, cy, cz] },
    { axis: "z", position: [cx, cy, cz + sz / 2 + 0.06] },
  ];
  return (
    <group rotation={[-Math.PI / 2, 0, 0]}>
      <mesh position={[cx, cy, cz]} name="safety_area_box">
        <boxGeometry
          args={[
            Math.max(sx, 0.001),
            Math.max(sy, 0.001),
            Math.max(sz, 0.001),
          ]}
        />
        <meshBasicMaterial
          color="#edac67"
          transparent
          opacity={0.16}
          depthWrite={false}
          side={THREE.DoubleSide}
        />
        <Edges color="#f5c98f" />
      </mesh>
      {labels.map(({ axis, position }) => (
        <Html
          key={axis}
          center
          position={position}
          style={{ pointerEvents: "none" }}
        >
          <span
            style={{
              color: AXIS_COLORS[axis],
              background: "rgba(16, 44, 53, 0.78)",
              borderRadius: 3,
              padding: "1px 4px",
              fontSize: 10,
              fontFamily: "monospace",
              fontWeight: 700,
            }}
          >
            {t(AXIS_LABEL_KEYS[axis])}
          </span>
        </Html>
      ))}
    </group>
  );
}

export function SafetyAreaTab() {
  const { t } = useTranslation();
  const settings = useSettings();
  const ctx = settings.ctx;
  const saved = normalizeArea(ctx.state.safety_area);
  const savedKey = saved ? JSON.stringify(saved) : "";
  const [area, setArea] = useState<SafetyArea>(saved ?? DEFAULT_SAFETY_AREA);
  const [texts, setTexts] = useState<Record<string, string>>(() =>
    areaTexts(saved ?? DEFAULT_SAFETY_AREA),
  );
  const [saving, setSaving] = useState(false);
  const [result, setResult] = useState<{
    text: string;
    severity: "success" | "error";
  } | null>(null);
  // The revision is kept here as well as in ctx.state so a save right after
  // another command does not fail as STALE_STATE.
  const revisionRef = useRef(ctx.state.revision ?? 0);
  useEffect(() => {
    revisionRef.current = ctx.state.revision ?? 0;
  }, [ctx.state.revision]);
  // A save or a state refresh from another tab refills the form. The text
  // buffers are cleared so a half-typed field does not stay over the new value.
  useEffect(() => {
    const next = normalizeArea(ctx.state.safety_area) ?? DEFAULT_SAFETY_AREA;
    setArea(next);
    setTexts(areaTexts(next));
  }, [savedKey]);

  const values: Record<Axis, [number | null, number | null]> = {
    x: [parseNumber(texts["x:0"] ?? ""), parseNumber(texts["x:1"] ?? "")],
    y: [parseNumber(texts["y:0"] ?? ""), parseNumber(texts["y:1"] ?? "")],
    z: [parseNumber(texts["z:0"] ?? ""), parseNumber(texts["z:1"] ?? "")],
  };

  // The same rules as the server: |X|, |Y| <= 1500, Z from 0 to 200, Z to at
  // most 1500, and every axis at least 10 mm wide.
  const fieldError = (axis: Axis, index: 0 | 1): string | null => {
    const value = values[axis][index];
    if (value === null) return "safetyAreaInvalidField";
    if ((axis === "x" || axis === "y") && Math.abs(value) > 1500) {
      return "safetyAreaLimitXy";
    }
    if (axis === "z" && index === 0 && (value < 0 || value > 200)) {
      return "safetyAreaLimitZMin";
    }
    if (axis === "z" && index === 1 && value > 1500) {
      return "safetyAreaLimitZMax";
    }
    return null;
  };
  const rangeError = (axis: Axis): string | null => {
    const [min, max] = values[axis];
    if (min === null || max === null) return null;
    return max - min < 10 ? "safetyAreaRange" : null;
  };
  const errorFor = (axis: Axis, index: 0 | 1) =>
    fieldError(axis, index) ?? rangeError(axis);
  const valid = AXES.every((axis) =>
    ([0, 1] as const).every((index) => errorFor(axis, index) === null),
  );

  const changeField = (axis: Axis, index: 0 | 1, text: string) => {
    setTexts((current) => ({ ...current, [fieldName(axis, index)]: text }));
    const value = parseNumber(text);
    if (value === null) return;
    setArea((current) => {
      const range = [...current[`${axis}_mm`]] as AxisRange;
      range[index] = value;
      return { ...current, [`${axis}_mm`]: range };
    });
  };
  const clearField = (axis: Axis, index: 0 | 1) => {
    // Only a complete number stays in the text buffer; anything else falls
    // back to the draft, like the detection-region fields in the poses tab.
    const current = texts[fieldName(axis, index)] ?? "";
    if (parseNumber(current) !== null) return;
    setTexts((all) => ({
      ...all,
      [fieldName(axis, index)]: String(area[`${axis}_mm`][index]),
    }));
  };

  const reset = () => {
    const next = saved ?? DEFAULT_SAFETY_AREA;
    setArea(next);
    setTexts(areaTexts(next));
    setResult(null);
  };

  // ctx.command reports a refusal only through the global message, which has no
  // text for SAFETY_AREA_INVALID. The tab sends the command itself and shows
  // the translated code in its own area, like DestinationPointsCard does.
  const save = async () => {
    if (saving || !valid) return;
    const [xMin, xMax] = values.x;
    const [yMin, yMax] = values.y;
    const [zMin, zMax] = values.z;
    if (
      xMin === null ||
      xMax === null ||
      yMin === null ||
      yMax === null ||
      zMin === null ||
      zMax === null
    ) {
      return;
    }
    const params: SafetyArea = {
      x_mm: [xMin, xMax],
      y_mm: [yMin, yMax],
      z_mm: [zMin, zMax],
    };
    setSaving(true);
    setResult(null);
    try {
      const response = await api("/commands", {
        request_id: uuid(),
        expected_revision: revisionRef.current,
        action: "safety.area.save",
        params,
      });
      // The save is complete at this point. A failed read-back must not turn it
      // into a reported error, so the state read is guarded separately.
      let stored = normalizeArea(response) ?? params;
      try {
        const state = await api("/state");
        revisionRef.current = state?.revision ?? revisionRef.current;
        stored = normalizeArea(state?.safety_area) ?? stored;
      } catch {
        // Keep the values that were sent; the next refresh will confirm them.
      }
      setArea(stored);
      setTexts(areaTexts(stored));
      setResult({ text: t("safetyAreaSaved"), severity: "success" });
      void ctx.refreshState().catch(() => {});
      void ctx.reload().catch(() => {});
    } catch (error) {
      const code = (error as Error).message;
      setResult({
        text: t(code, { defaultValue: code }),
        severity: "error",
      });
      try {
        const state = await api("/state");
        revisionRef.current = state?.revision ?? revisionRef.current;
      } catch {
        // Keep the last known revision; the next save reports STALE_STATE.
      }
    } finally {
      setSaving(false);
    }
  };

  // The server reports how far the controller program got with the area. A
  // missing key means the server does not know it, so it is shown as unknown
  // rather than as applied.
  const controllerState = ctx.state.safety_area_controller;
  const controllerLine =
    controllerState === "applied"
      ? { severity: "success" as const, text: t("safetyAreaControllerApplied") }
      : controllerState === "pending"
        ? { severity: "info" as const, text: t("safetyAreaControllerPending") }
        : controllerState === "unsupported"
          ? {
              severity: "warning" as const,
              text: t("safetyAreaControllerUnsupported"),
            }
          : controllerState === "not_connected"
            ? {
                severity: "warning" as const,
                text: t("safetyAreaControllerNotConnected"),
              }
            : {
                severity: "info" as const,
                text: t("safetyAreaControllerUnknown"),
              };

  return (
    <Card title={t("safetyAreaTab")}>
      <Stack gap={2}>
        {!saved && <Alert severity="info">{t("safetyAreaDefaultNote")}</Alert>}
        <RobotModelViewer
          modelId={ctx.state.workstation?.robot_model_id}
          version={ctx.state.workstation?.robot_model_version}
          status={ctx.state.robot_model?.status}
          activeTool={ctx.state.active_tool_profile}
          jointState={ctx.state.joint_state}
        >
          <SafetyAreaBox area={area} />
          <SafetyAreaCameraFit box={sceneBox(area)} fitKey={savedKey} />
        </RobotModelViewer>
        <Stack gap={1.5}>
          {AXES.map((axis) => (
            <Stack
              key={axis}
              direction="row"
              alignItems="flex-start"
              gap={1.5}
              flexWrap="wrap"
            >
              <Typography
                variant="subtitle1"
                sx={{ width: 20, lineHeight: "56px", fontWeight: 700 }}
              >
                {t(AXIS_LABEL_KEYS[axis])}
              </Typography>
              {([0, 1] as const).map((index) => {
                const error = errorFor(axis, index);
                return (
                  <TextField
                    key={index}
                    type="text"
                    label={t(index === 0 ? "safetyAreaFrom" : "safetyAreaTo")}
                    value={
                      texts[fieldName(axis, index)] ??
                      String(area[`${axis}_mm`][index])
                    }
                    error={error !== null}
                    helperText={error ? t(error) : undefined}
                    onChange={(event) =>
                      changeField(axis, index, event.target.value)
                    }
                    onBlur={() => clearField(axis, index)}
                    slotProps={{ htmlInput: { inputMode: "decimal" } }}
                    sx={{ width: 170 }}
                  />
                );
              })}
            </Stack>
          ))}
        </Stack>
        <Alert severity={controllerLine.severity}>{controllerLine.text}</Alert>
        <Stack direction="row" gap={1} flexWrap="wrap">
          <Button
            variant="contained"
            disabled={!settings.enabled || saving || !valid}
            onClick={() => void save()}
          >
            {t("safetyAreaSave")}
          </Button>
          <Button variant="outlined" disabled={saving} onClick={reset}>
            {t("safetyAreaReset")}
          </Button>
        </Stack>
        {result && (
          <Alert severity={result.severity} onClose={() => setResult(null)}>
            {result.text}
          </Alert>
        )}
        <Typography variant="caption" color="text.secondary">
          {t("safetyAreaHint")}
        </Typography>
      </Stack>
    </Card>
  );
}
