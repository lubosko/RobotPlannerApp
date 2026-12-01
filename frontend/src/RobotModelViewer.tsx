import { Suspense, useEffect, useMemo, useState, type ReactNode } from "react";
import { Html, OrbitControls, PerspectiveCamera } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { Box, Button, Chip, LinearProgress, Stack, Typography } from "@mui/material";
import * as THREE from "three";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import URDFLoader, { type URDFRobot } from "urdf-loader";
import { useTranslation } from "react-i18next";

type JointState = {
  source: "controller" | "simulation" | "replay";
  sequence: number;
  stale: boolean;
  names: string[];
  positions: number[];
};

type Props = {
  modelId?: string | null;
  version?: string | null;
  status?: string;
  activeTool?: {
    id?: string;
    revision?: number;
    name?: string;
    controller_tool_id?: number;
    tcp_mm_deg?: number[];
  } | null;
  jointState?: JointState | null;
  plannedTrajectory?: {
    joint_names: string[];
    frames: number[][];
  } | null;
  playback?: {
    state: "playing";
    frame_index: number;
    frame_count: number;
  } | null;
  onReplay?: () => void;
  // Extra scene objects, drawn inside the Canvas. The default viewer passes
  // nothing, so its scene is unchanged.
  children?: ReactNode;
};

function RobotObject({
  url,
  modelId,
  version,
  jointState,
  onError,
  color,
  opacity,
}: {
  url: string;
  modelId: string;
  version: string;
  jointState?: JointState | null;
  onError: (value: string) => void;
  color: string;
  opacity: number;
}) {
  const [robot, setRobot] = useState<URDFRobot | null>(null);
  useEffect(() => {
    let disposed = false;
    const manager = new THREE.LoadingManager();
    const loader = new URDFLoader(manager);
    loader.fetchOptions = { credentials: "same-origin" };
    loader.packages = {
      "robot-planner-model": `/api/v1/robot-models/${encodeURIComponent(modelId)}/${encodeURIComponent(version)}/files`,
    };
    loader.loadMeshCb = (resource, meshManager, done) => {
      if (!/\.stl$/i.test(resource)) {
        const error = new Error(`UNSUPPORTED_MODEL_ASSET: ${resource}`);
        onError(error.message);
        done(new THREE.Group(), error);
        return;
      }
      const load = (retries: number) => {
        const meshLoader = new STLLoader(meshManager);
        meshLoader.load(
          resource,
          (geometry) => {
            done(new THREE.Mesh(geometry, new THREE.MeshPhongMaterial()));
          },
          undefined,
          (failure) => {
            if (retries > 0) {
              window.setTimeout(() => load(retries - 1), 200);
              return;
            }
            const error = failure instanceof Error ? failure : new Error(String(failure));
            onError(`MODEL_ASSET_FAILED: ${resource}`);
            done(new THREE.Group(), error);
          },
        );
      };
      load(1);
    };
    loader.load(
      url,
      (loaded) => {
        if (disposed) {
          loaded.traverse((object: any) => {
            object.geometry?.dispose?.();
            if (Array.isArray(object.material)) object.material.forEach((material: any) => material.dispose?.());
            else object.material?.dispose?.();
          });
          return;
        }
        loaded.rotation.x = -Math.PI / 2;
        loaded.traverse((object: any) => {
          if (!object.isMesh || !object.material) return;
          const materials = Array.isArray(object.material)
            ? object.material
            : [object.material];
          const customized = materials.map((material: any) => {
            const result = material.clone();
            result.color?.set(color);
            result.opacity = opacity;
            result.transparent = opacity < 1;
            result.depthWrite = opacity >= 1;
            return result;
          });
          object.material = Array.isArray(object.material)
            ? customized
            : customized[0];
        });
        loaded.updateMatrixWorld(true);
        const tcpFrame = loaded.links?.active_tcp;
        if (tcpFrame) {
          const axes = new THREE.AxesHelper(0.09);
          axes.name = "active_tcp_axes";
          tcpFrame.add(axes);
        }
        setRobot(loaded);
      },
      undefined,
      (error) => onError(error instanceof Error ? error.message : "MODEL_LOAD_FAILED"),
    );
    return () => {
      disposed = true;
      setRobot((loaded) => {
        loaded?.traverse((object: any) => {
          object.geometry?.dispose?.();
          if (Array.isArray(object.material)) object.material.forEach((material: any) => material.dispose?.());
          else object.material?.dispose?.();
        });
        return null;
      });
    };
  }, [url, modelId, version, onError, color, opacity]);

  useEffect(() => {
    if (!robot || !jointState || jointState.stale) return;
    jointState.names.forEach((name, index) => {
      const value = jointState.positions[index];
      if (Number.isFinite(value) && robot.joints[name]) {
        robot.joints[name].setJointValue(value);
      }
    });
    robot.updateMatrixWorld(true);
  }, [robot, jointState]);

  if (!robot) {
    return (
      <Html center>
        <div className="model-loading">Loading URDF…</div>
      </Html>
    );
  }
  return <primitive object={robot} />;
}

export function RobotModelViewer({
  modelId,
  version,
  status,
  activeTool,
  jointState,
  plannedTrajectory,
  playback,
  onReplay,
  children,
}: Props) {
  const { t } = useTranslation();
  const [error, setError] = useState("");
  const modelUrl = useMemo(
    () => modelId && version ? "/api/v1/runtime/robot.urdf" : null,
    [modelId, version],
  );
  const modelKey = `${modelId || ""}@${version || ""}:${activeTool?.id || ""}:${activeTool?.revision || ""}`;
  useEffect(() => setError(""), [modelKey]);
  const replayActive = playback?.state === "playing";
  const replayProgress = replayActive && playback.frame_count
    ? Math.min(100, (playback.frame_index / playback.frame_count) * 100)
    : 0;

  return (
    <div className="robot-model-window">
      <div className="robot-model-status">
        <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
          <Chip
            size="small"
            color={jointState?.stale ? "warning" : "success"}
            label={jointState?.stale ? t("telemetryStale") : t("telemetryFresh")}
          />
          <Chip size="small" variant="outlined" label={jointState?.source || "simulation"} />
          {status && <Chip size="small" variant="outlined" label={t(status)} />}
          {activeTool && (
            <Chip
              size="small"
              color="info"
              variant="outlined"
              label={activeTool.controller_tool_id != null
                ? `${activeTool.name || t("tool")} · ID ${activeTool.controller_tool_id}`
                : activeTool.name || t("tool")}
            />
          )}
          <Chip
            size="small"
            color={replayActive ? "warning" : "default"}
            label={t(replayActive ? "simulationReplay" : "simulationIdle")}
          />
        </Stack>
        <Typography variant="caption">
          {modelId && version ? `${modelId} · ${version}` : t("robotModelRequired")}
        </Typography>
      </div>
      {modelUrl ? (
        <Canvas
          frameloop={jointState?.stale ? "demand" : "always"}
          dpr={[1, 1.75]}
          gl={{ antialias: true, alpha: false }}
          onCreated={({ gl }) => gl.setClearColor("#102c35")}
        >
          <PerspectiveCamera makeDefault position={[1.4, 1.0, 1.4]} fov={42} />
          <ambientLight intensity={1.4} />
          <directionalLight position={[2, 4, 3]} intensity={2.4} castShadow />
          <directionalLight position={[-2, 1, -2]} intensity={0.7} />
          <gridHelper args={[4, 40, "#4e9383", "#274550"]} />
          <axesHelper args={[0.35]} />
          <Suspense fallback={null}>
            <RobotObject
              key={modelKey}
              url={modelUrl}
              modelId={modelId!}
              version={version!}
              jointState={jointState}
              onError={setError}
              color="#67d4bd"
              opacity={1}
            />
          </Suspense>
          {children}
          <OrbitControls makeDefault target={[0, 0.45, 0]} />
        </Canvas>
      ) : (
        <Box className="robot-model-empty">
          <Typography variant="h6">{t("robotModelRequired")}</Typography>
          <Typography color="text.secondary">{t("robotModelRequiredHint")}</Typography>
        </Box>
      )}
      {error && <div className="robot-model-error">{error}</div>}
      {!!plannedTrajectory?.frames.length && (
        <div className="trajectory-controls">
          <Button
            className="trajectory-replay"
            size="small"
            variant="contained"
            disabled={replayActive}
            onClick={onReplay}
          >
            {t("replaySimulation")}
          </Button>
          {replayActive && (
            <div className="trajectory-progress">
              <LinearProgress variant="determinate" value={replayProgress} />
              <Typography variant="caption">
                {playback.frame_index} / {playback.frame_count}
              </Typography>
            </div>
          )}
        </div>
      )}
      <div className="trajectory-legend">
        <span><i className="actual-motion" />{t("actualMotion")}</span>
      </div>
    </div>
  );
}
