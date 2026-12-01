import { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Button,
  Chip,
  LinearProgress,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api } from "../api";
import { Card } from "../App";
import { refusalText, type RunCommand } from "./types";

const MODELS = ["yolo26n-obb", "yolo26s-obb"];
const DEFAULT_EPOCHS = 100;
const MINIMUM_EPOCHS = 5;
const MAXIMUM_EPOCHS = 300;
const RUNNING_STATES = ["starting", "training", "exporting"];
const POLL_INTERVAL_MS = 3000;

function metric(value: any): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(3)
    : "—";
}

// The live progress carries the trainer's own metric names, the finished run
// the short ones of the export. Both are shown as they come.
function metricLabel(key: string): string {
  return key.replace(/^metrics\//, "").replace(/\(B\)$/, "");
}

/**
 * Training on the server's own copy of the dataset.
 *
 * The server trains on the processor, which takes minutes to hours, so the
 * state is polled while a run is going and not at all when none is. The poll
 * only reads `GET /ai/training`.
 */
export function AiTrainingSection({
  objectId,
  enabled,
  runCommand,
  onRegistered,
}: {
  objectId: string;
  enabled: boolean;
  runCommand: RunCommand;
  onRegistered: () => void;
}) {
  const { t } = useTranslation();
  const [model, setModel] = useState(MODELS[0]);
  const [epochs, setEpochs] = useState(DEFAULT_EPOCHS);
  const [training, setTraining] = useState<any>(null);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    try {
      setTraining(await api("/ai/training"));
      setError("");
    } catch (failure) {
      setError(refusalText(t, failure));
    }
  }, [t]);
  useEffect(() => {
    void refresh();
  }, [refresh]);
  const state = training?.state ?? "none";
  const running = RUNNING_STATES.includes(state);
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => void refresh(), POLL_INTERVAL_MS);
    return () => clearInterval(id);
  }, [running, refresh]);
  const registeredId = training?.registered_model_id;
  useEffect(() => {
    if (state === "done" && registeredId) onRegistered();
  }, [state, registeredId, onRegistered]);

  const epochsValid =
    Number.isInteger(epochs) &&
    epochs >= MINIMUM_EPOCHS &&
    epochs <= MAXIMUM_EPOCHS;
  const start = async () => {
    if (!epochsValid) return;
    setError("");
    try {
      await runCommand("ai.train.start", {
        object_id: objectId,
        model,
        epochs,
      });
      await refresh();
    } catch (failure) {
      setError(refusalText(t, failure));
    }
  };
  const cancel = async () => {
    try {
      await runCommand("ai.train.cancel", {});
      await refresh();
    } catch (failure) {
      setError(refusalText(t, failure));
    }
  };
  const totalEpochs = training?.epochs ?? training?.epochs_requested ?? 0;
  const doneEpochs = training?.epoch ?? 0;

  return (
    <Card title={t("aiTraining")}>
      <Stack gap={1.5}>
        <div className="two-columns">
          <TextField
            select
            label={t("aiModelSize")}
            value={model}
            disabled={running}
            onChange={(event) => setModel(event.target.value)}
          >
            {MODELS.map((value) => (
              <MenuItem key={value} value={value}>
                {value}
              </MenuItem>
            ))}
          </TextField>
          <TextField
            type="number"
            label={t("aiEpochs")}
            value={epochs}
            disabled={running}
            error={!epochsValid}
            helperText={
              epochsValid
                ? undefined
                : t("aiEpochsRange", { minimum: MINIMUM_EPOCHS, maximum: MAXIMUM_EPOCHS })
            }
            onChange={(event) => setEpochs(Number(event.target.value))}
            slotProps={{ htmlInput: { min: MINIMUM_EPOCHS, max: MAXIMUM_EPOCHS, step: 1 } }}
          />
        </div>
        <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">
          <Button
            variant="contained"
            disabled={!enabled || !objectId || running || !epochsValid}
            onClick={() => void start()}
          >
            {t("aiStartTraining")}
          </Button>
          <Button color="error" disabled={!enabled || !running} onClick={() => void cancel()}>
            {t("aiCancelTraining")}
          </Button>
        </Stack>
        {error && (
          <Alert severity="error" onClose={() => setError("")}>
            {error}
          </Alert>
        )}
        {state === "none" ? (
          <Typography color="text.secondary">{t("aiTrainingIdle")}</Typography>
        ) : (
          <Stack gap={1}>
            <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">
              <Chip size="small" label={t(`aiTrainingState_${state}`, { defaultValue: state })} />
              {training?.model && <Chip size="small" variant="outlined" label={training.model} />}
              {typeof training?.images === "number" && (
                <Chip
                  size="small"
                  variant="outlined"
                  label={t("aiTrainingImages", { count: training.images })}
                />
              )}
            </Stack>
            {training?.object_id && training.object_id !== objectId && (
              <Alert severity="info">
                {t("aiTrainingForOther", { name: training.object_name || training.object_id })}
              </Alert>
            )}
            {running && (
              <>
                <LinearProgress
                  variant={totalEpochs ? "determinate" : "indeterminate"}
                  value={totalEpochs ? Math.min(100, (doneEpochs / totalEpochs) * 100) : 0}
                  sx={{ height: 8, borderRadius: 4 }}
                />
                <Typography variant="caption">
                  {t("aiTrainingProgress", { epoch: doneEpochs, epochs: totalEpochs })}
                </Typography>
              </>
            )}
            {training?.metrics && Object.keys(training.metrics).length > 0 && (
              <Stack direction="row" gap={1} flexWrap="wrap">
                {Object.entries(training.metrics)
                  .slice(0, 8)
                  .map(([key, value]) => (
                    <Chip
                      key={key}
                      size="small"
                      variant="outlined"
                      label={`${metricLabel(key)} ${metric(value)}`}
                    />
                  ))}
              </Stack>
            )}
            {state === "done" && (
              <Alert severity="success">
                {t("aiTrainingDone")}
                {registeredId ? ` · ${String(registeredId).slice(0, 8)}` : ""}
              </Alert>
            )}
            {state === "failed" && (
              <Alert severity="error">
                {t("aiTrainingFailed")}{" "}
                {training?.error
                  ? t(training.error, { defaultValue: training.error })
                  : ""}
              </Alert>
            )}
          </Stack>
        )}
      </Stack>
    </Card>
  );
}
