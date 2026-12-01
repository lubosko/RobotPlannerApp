// The live check above the dot grid (T-102, docs/LASER_CHECK.md "Alignment").
//
// `POST /api/v1/laser/live-check` takes one capture and answers the image, the
// detected line, the point where the cup axis meets the grid plane and how far
// the line runs beside it. The page polls it about once a second. The loop is
// paused while the page is hidden, while the operator switches the view off and
// while the parent pauses it: a capture already in flight is finished first, so
// the calibration observations never hit a busy camera.

import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  type SyntheticEvent,
} from "react";
import {
  Alert,
  FormControlLabel,
  Stack,
  Switch,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api } from "../api";
import {
  laserLineRuns,
  laserNumber,
  type LaserLiveResult,
} from "./LaserTypes";

export type LaserLiveHandle = {
  // Finish the capture that is in flight, then stop asking for frames.
  pause: () => Promise<void>;
  resume: () => void;
};

export const LaserLiveView = forwardRef<
  LaserLiveHandle,
  { enabled: boolean }
>(function LaserLiveView({ enabled }, ref) {
  const { t } = useTranslation();
  const [on, setOn] = useState(true);
  const [hidden, setHidden] = useState(
    () => typeof document !== "undefined" && document.visibilityState === "hidden",
  );
  const [result, setResult] = useState<LaserLiveResult | null>(null);
  const [error, setError] = useState("");
  const [size, setSize] = useState<[number, number] | null>(null);

  const pausedRef = useRef(false);
  const capturingRef = useRef(false);
  const idleWaitersRef = useRef<(() => void)[]>([]);
  const tRef = useRef(t);
  tRef.current = t;
  const conditionsRef = useRef({ enabled, on, hidden });
  conditionsRef.current = { enabled, on, hidden };

  useImperativeHandle(
    ref,
    () => ({
      pause: () => {
        pausedRef.current = true;
        if (!capturingRef.current) return Promise.resolve();
        return new Promise<void>((resolve) => {
          idleWaitersRef.current.push(resolve);
        });
      },
      resume: () => {
        pausedRef.current = false;
      },
    }),
    [],
  );

  useEffect(() => {
    const update = () => setHidden(document.visibilityState === "hidden");
    document.addEventListener("visibilitychange", update);
    update();
    return () => document.removeEventListener("visibilitychange", update);
  }, []);

  useEffect(() => {
    let mounted = true;
    const wait = (milliseconds: number) =>
      new Promise<void>((resolve) => setTimeout(resolve, milliseconds));
    const loop = async () => {
      while (mounted) {
        const conditions = conditionsRef.current;
        if (
          !conditions.enabled ||
          !conditions.on ||
          conditions.hidden ||
          pausedRef.current
        ) {
          await wait(200);
          continue;
        }
        capturingRef.current = true;
        try {
          const value = await api<LaserLiveResult>("/laser/live-check", {});
          if (!mounted) break;
          setResult(value);
          setError("");
        } catch (failure) {
          const code = (failure as Error).message;
          // A capture already running answers CAMERA_BUSY; the next second
          // asks again instead of showing an error.
          if (mounted && code !== "CAMERA_BUSY") {
            setError(tRef.current(code, { defaultValue: code }));
          }
        } finally {
          capturingRef.current = false;
          const waiting = idleWaitersRef.current;
          idleWaitersRef.current = [];
          waiting.forEach((resolve) => resolve());
        }
        await wait(800);
      }
    };
    void loop();
    return () => {
      mounted = false;
      // A parent waiting for the in-flight capture must not wait forever.
      const waiting = idleWaitersRef.current;
      idleWaitersRef.current = [];
      waiting.forEach((resolve) => resolve());
    };
  }, []);

  const readSize = (event: SyntheticEvent<HTMLImageElement>) => {
    const image = event.currentTarget;
    const width = image.naturalWidth;
    const height = image.naturalHeight;
    if (!width || !height) return;
    setSize((current) =>
      current && current[0] === width && current[1] === height
        ? current
        : [width, height],
    );
  };

  const target = result?.axis_point_px ?? null;
  const points: [number, number][] = Array.isArray(result?.line_points_px)
    ? (result?.line_points_px as [number, number][])
    : [];
  // The arrow points from the line to the mark, the way the operator has to
  // turn the laser; it is drawn and angled in image pixels.
  let arrow: { from: [number, number]; angle: number } | null = null;
  if (target && points.length) {
    let nearest = points[0];
    let best = Number.POSITIVE_INFINITY;
    for (const point of points) {
      const distance =
        (point[0] - target[0]) ** 2 + (point[1] - target[1]) ** 2;
      if (distance < best) {
        best = distance;
        nearest = point;
      }
    }
    if (best > 4) {
      arrow = {
        from: nearest,
        angle:
          (Math.atan2(target[1] - nearest[1], target[0] - nearest[0]) * 180) /
          Math.PI,
      };
    }
  }
  const offset =
    typeof result?.offset_mm === "number" ? Math.abs(result.offset_mm) : null;

  return (
    <Stack gap={1.5} className="laser-live">
      <Stack direction="row" alignItems="center" gap={2} flexWrap="wrap">
        <Typography variant="subtitle2">{t("laserLiveTitle")}</Typography>
        <FormControlLabel
          control={
            <Switch
              checked={on}
              disabled={!enabled}
              onChange={(event) => setOn(event.target.checked)}
              size="small"
            />
          }
          label={t("laserLiveOn")}
        />
      </Stack>
      <Typography variant="caption" color="text.secondary">
        {t("laserLiveNote")}
      </Typography>
      {result && (
        <div className="capture-image">
          <img
            src={`data:image/jpeg;base64,${result.image_jpeg_base64}`}
            alt={t("laserLiveTitle")}
            draggable={false}
            onLoad={readSize}
          />
          {size && (
            <svg
              viewBox={`0 0 ${size[0]} ${size[1]}`}
              preserveAspectRatio="none"
              aria-hidden
            >
              <defs>
                <marker
                  id="laser-live-arrowhead"
                  markerWidth="8"
                  markerHeight="8"
                  refX="6"
                  refY="3"
                  orient="auto"
                >
                  <path d="M0,0 L6,3 L0,6 Z" className="laser-arrow-head" />
                </marker>
              </defs>
              {result.line_found &&
                laserLineRuns(points).map((run, index) => (
                  <polyline
                    key={index}
                    className="laser-line"
                    points={run.map(([x, y]) => `${x},${y}`).join(" ")}
                  />
                ))}
              {target && (
                <g className="laser-target">
                  <circle cx={target[0]} cy={target[1]} r={12} />
                  <line
                    x1={target[0] - 20}
                    y1={target[1]}
                    x2={target[0] + 20}
                    y2={target[1]}
                  />
                  <line
                    x1={target[0]}
                    y1={target[1] - 20}
                    x2={target[0]}
                    y2={target[1] + 20}
                  />
                </g>
              )}
              {arrow && target && (
                <line
                  className="laser-arrow-line"
                  x1={arrow.from[0]}
                  y1={arrow.from[1]}
                  x2={target[0]}
                  y2={target[1]}
                  markerEnd="url(#laser-live-arrowhead)"
                />
              )}
            </svg>
          )}
        </div>
      )}
      {!result && !error && on && (
        <Typography variant="caption" color="text.secondary">
          {t("laserLiveWaiting")}
        </Typography>
      )}
      {result?.line_found && result.aligned && (
        <div className="laser-status laser-status-ok">
          {t("laserLiveAligned")}
        </div>
      )}
      {result?.line_found && result.at_approach_height === false && (
        <Alert severity="info">
          {t("laserLiveOffHeight", {
            approach: laserNumber(result.approach_mm, 0),
            height: laserNumber(result.height_above_grid_mm, 1),
          })}
        </Alert>
      )}
      {result?.line_found &&
        result.at_approach_height !== false &&
        !result.aligned &&
        offset !== null && (
        <div className="laser-status laser-status-offset">
          <span
            className="laser-status-arrow"
            style={{ transform: `rotate(${arrow?.angle ?? 0}deg)` }}
            aria-hidden
          >
            ➜
          </span>
          <span>
            {t("laserLiveBeside", { offset: offset.toFixed(1) })}
          </span>
        </div>
      )}
      {result && !result.line_found && (
        <Alert severity="warning">{t("laserLiveNoLine")}</Alert>
      )}
      {typeof result?.height_above_grid_mm === "number" && (
        <Typography variant="caption" color="text.secondary">
          {t("laserLiveHeight", {
            height: laserNumber(result.height_above_grid_mm, 1),
          })}
        </Typography>
      )}
      {error && <Alert severity="error">{error}</Alert>}
    </Stack>
  );
});
