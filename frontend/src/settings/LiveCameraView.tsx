import { useEffect, useRef, useState } from "react";
import { FormControlLabel, Stack, Switch, Typography } from "@mui/material";
import { useTranslation } from "react-i18next";
import { apiBlob } from "../api";

// The camera image refreshed about once a second while switched on, so the
// operator sees the board while jogging the robot (2026-10-27). Frames are
// saved nowhere; a capture of an observation pauses it.
export function LiveCameraView({ enabled, paused }: { enabled: boolean; paused: boolean }) {
  const { t } = useTranslation();
  const [on, setOn] = useState(false);
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fps, setFps] = useState<number | null>(null);
  const pausedRef = useRef(paused);
  pausedRef.current = paused;

  useEffect(() => {
    if (!on || !enabled) return;
    let stop = false;
    let current: string | null = null;
    const loop = async () => {
      while (!stop) {
        if (pausedRef.current) {
          await new Promise((resolve) => setTimeout(resolve, 300));
          continue;
        }
        const started = performance.now();
        try {
          const blob = await apiBlob("/camera/live-frame");
          if (stop) break;
          const next = URL.createObjectURL(blob);
          setUrl(next);
          if (current) URL.revokeObjectURL(current);
          current = next;
          setError(null);
          setFps(1000 / Math.max(1, performance.now() - started));
        } catch (e) {
          const code = (e as Error).message;
          if (code !== "CAMERA_BUSY") setError(t(code, { defaultValue: code }));
          await new Promise((resolve) => setTimeout(resolve, 500));
        }
      }
    };
    void loop();
    return () => {
      stop = true;
      if (current) URL.revokeObjectURL(current);
    };
  }, [on, enabled, t]);

  return (
    <Stack gap={1}>
      <FormControlLabel
        control={<Switch checked={on} disabled={!enabled} onChange={(event) => setOn(event.target.checked)} />}
        label={t("liveCameraView")}
      />
      {on && (
        <>
          {url ? (
            <img src={url} alt={t("liveCameraView")} style={{ width: "100%", maxWidth: 960, borderRadius: 8 }} />
          ) : (
            <Typography variant="caption" color="text.secondary">{t("liveCameraWaiting")}</Typography>
          )}
          <Typography variant="caption" color={error ? "error" : "text.secondary"}>
            {error || (fps ? t("liveCameraRate", { fps: fps.toFixed(1) }) : "")}
          </Typography>
        </>
      )}
    </Stack>
  );
}
