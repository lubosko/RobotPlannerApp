import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Button,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "./api";
import { Card, PageTitle, type Context } from "./App";
import { AiDatasetSection } from "./ai/AiDatasetSection";
import { AiModelsSection } from "./ai/AiModelsSection";
import { AiTestSection } from "./ai/AiTestSection";
import { AiTrainingSection } from "./ai/AiTrainingSection";
import { refusalText, type AiModelsState, type RunCommand } from "./ai/types";

// The two selections outlive the page, one localStorage key each, like the
// Tasks form. A stored id is only a hint until the server lists the profiles.
const objectKey = "rp-ai-object";
const cellKey = "rp-ai-cell";

/**
 * AI vision: the second, alternative method of recognising parts.
 *
 * The classic depth recognition is untouched and stays the default; this page
 * collects and labels images at `inspect_a`, starts a YOLO26-OBB training on
 * the server, keeps the trained models and switches the part between the two
 * methods. Only a technician with control can change anything; everyone else
 * sees the same state read-only.
 */
export function AiVisionView({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const [objectId, setObjectId] = useState(() => localStorage.getItem(objectKey) || "");
  const [cellId, setCellId] = useState(() => localStorage.getItem(cellKey) || "");
  const [cells, setCells] = useState<any[]>([]);
  const [cellsLoaded, setCellsLoaded] = useState(false);
  const [modelsState, setModelsState] = useState<AiModelsState>({
    models: [],
    active: {},
    mount: "",
  });
  const [error, setError] = useState("");
  const revision = useRef(ctx.state?.revision ?? 0);
  const objectPreselect = useRef(false);
  const cellPreselect = useRef(false);
  const enabled =
    ctx.online && !!ctx.state.control?.owned && ctx.user.role === "technician";
  const verifiedObjects = ctx.objects.filter((value: any) => value.status === "verified");

  useEffect(() => {
    revision.current = ctx.state?.revision ?? revision.current;
  }, [ctx.state]);
  useEffect(() => {
    let cancelled = false;
    void api("/profiles/cells")
      .then((values: any[]) => {
        if (cancelled) return;
        setCells(values.filter((value) => value.status === "verified"));
        setCellsLoaded(true);
      })
      .catch((failure) => setError(refusalText(t, failure)));
    return () => {
      cancelled = true;
    };
  }, [t]);
  // The profile lists arrive after the state does, so a stored id is checked
  // only once the server has answered with something to compare it against.
  useEffect(() => {
    if (!ctx.objects.length) return;
    if (objectId && !verifiedObjects.some((value: any) => value.id === objectId)) {
      setObjectId("");
      return;
    }
    if (!objectPreselect.current) {
      objectPreselect.current = true;
      if (!objectId && verifiedObjects.length === 1) {
        setObjectId(verifiedObjects[0].id);
      }
    }
  }, [objectId, ctx.objects]);
  useEffect(() => {
    if (!cellsLoaded) return;
    if (cellId && !cells.some((value: any) => value.id === cellId)) {
      setCellId("");
      return;
    }
    if (!cellPreselect.current) {
      cellPreselect.current = true;
      if (!cellId && cells.length === 1) setCellId(cells[0].id);
    }
  }, [cellsLoaded, cellId, cells]);
  useEffect(() => {
    localStorage.setItem(objectKey, objectId);
  }, [objectId]);
  useEffect(() => {
    localStorage.setItem(cellKey, cellId);
  }, [cellId]);

  const loadModels = useCallback(async () => {
    try {
      setModelsState(await api<AiModelsState>("/ai/models"));
    } catch (failure) {
      setError(refusalText(t, failure));
    }
  }, [t]);
  useEffect(() => {
    void loadModels();
  }, [loadModels]);

  // The sections report a refusal with a translated code in their own area, so
  // they send the command here and read the next revision back themselves.
  const runCommand: RunCommand = useCallback(
    async (action: string, params: any = {}) => {
      try {
        const response = await api("/commands", {
          request_id: uuid(),
          expected_revision: revision.current,
          action,
          params,
        });
        revision.current = response?.state_revision ?? revision.current;
        await ctx.reload().catch(() => {});
        return response;
      } catch (failure) {
        try {
          const state = await api("/state");
          revision.current = state?.revision ?? revision.current;
        } catch {
          // Keep the last known revision; the next command reports STALE_STATE.
        }
        throw failure;
      }
    },
    [ctx.reload],
  );

  const accessNotice = !enabled && (
    <Alert
      severity="warning"
      action={
        ctx.online && ctx.user.role === "technician" && !ctx.state.control && (
          <Button onClick={() => ctx.command("control.acquire")}>{t("takeControl")}</Button>
        )
      }
    >
      {t(
        !ctx.online
          ? "offline"
          : ctx.user.role !== "technician"
            ? "aiReadOnly"
            : "controlRequired",
      )}
    </Alert>
  );

  return (
    <>
      <PageTitle title={t("ai")} subtitle={t("aiVisionHint")} />
      <Alert severity="info" sx={{ mb: 3 }}>
        {t("aiVisionNote")}
      </Alert>
      {accessNotice}
      {error && (
        <Alert severity="error" onClose={() => setError("")} sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}
      <Card title={t("aiSelection")}>
        <Stack gap={2}>
          <div className="two-columns">
            <TextField
              select
              label={t("object")}
              value={objectId}
              onChange={(event) => setObjectId(event.target.value)}
            >
              <MenuItem value="">{t("choose")}</MenuItem>
              {verifiedObjects.map((value: any) => (
                <MenuItem key={value.id} value={value.id}>
                  {value.name} · r{value.revision}
                </MenuItem>
              ))}
            </TextField>
            <TextField
              select
              label={t("physicalCell")}
              value={cellId}
              onChange={(event) => setCellId(event.target.value)}
            >
              <MenuItem value="">{t("choose")}</MenuItem>
              {cells.map((cell) => (
                <MenuItem key={cell.id} value={cell.id}>
                  {cell.name} · r{cell.revision}
                </MenuItem>
              ))}
            </TextField>
          </div>
          <Typography variant="caption" color="text.secondary">
            {t(
              modelsState.mount
                ? "aiMountNote"
                : "aiMountUnknown",
              {
                mount: t(`aiMount_${modelsState.mount}`, {
                  defaultValue: modelsState.mount || "—",
                }),
              },
            )}
          </Typography>
          {!verifiedObjects.length && (
            <Typography color="text.secondary">{t("aiNoVerifiedParts")}</Typography>
          )}
        </Stack>
      </Card>
      <AiDatasetSection
        objectId={objectId}
        cellId={cellId}
        enabled={enabled}
        runCommand={runCommand}
      />
      <AiTrainingSection
        objectId={objectId}
        enabled={enabled}
        runCommand={runCommand}
        onRegistered={loadModels}
      />
      <AiModelsSection
        objectId={objectId}
        enabled={enabled}
        runCommand={runCommand}
        models={modelsState.models}
        active={modelsState.active}
        mount={modelsState.mount}
        onChanged={loadModels}
      />
      <AiTestSection
        objectId={objectId}
        cellId={cellId}
        enabled={enabled}
        runCommand={runCommand}
        models={modelsState.models}
        active={modelsState.active}
      />
    </>
  );
}
