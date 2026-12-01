import { useState } from "react";
import {
  Alert,
  Button,
  Chip,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { Card } from "../App";
import { refusalText, type AiModel, type RunCommand } from "./types";

function metric(value: any): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(3)
    : "—";
}

function createdText(value: any): string {
  return typeof value === "number" && value > 0
    ? new Date(value / 1_000_000).toLocaleString()
    : "—";
}

/** The trained models of the part, and which method the part uses now. */
export function AiModelsSection({
  objectId,
  enabled,
  runCommand,
  models,
  active,
  mount,
  onChanged,
}: {
  objectId: string;
  enabled: boolean;
  runCommand: RunCommand;
  models: AiModel[];
  active: Record<string, string>;
  mount: string;
  onChanged: () => void;
}) {
  const { t } = useTranslation();
  const [error, setError] = useState("");
  const partModels = models.filter((model) => model.object_id === objectId);
  const activeModel = partModels.find((model) => model.id === active?.[objectId]);

  const activate = async (modelId: string | null) => {
    setError("");
    try {
      await runCommand("ai.model.activate", {
        object_id: objectId,
        model_id: modelId,
      });
      onChanged();
    } catch (failure) {
      setError(refusalText(t, failure));
    }
  };

  return (
    <Card title={t("aiModels")}>
      <Stack gap={1.5}>
        <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">
          <Typography variant="body2">{t("aiMethodNow")}</Typography>
          <Chip
            size="small"
            color={activeModel ? "success" : "default"}
            label={activeModel ? activeModel.name : t("aiMethodClassic")}
          />
          {mount && (
            <Chip
              size="small"
              variant="outlined"
              label={`${t("aiMount")}: ${t(`aiMount_${mount}`, { defaultValue: mount })}`}
            />
          )}
          <Button
            size="small"
            disabled={!enabled || !activeModel}
            onClick={() => void activate(null)}
          >
            {t("aiUseClassic")}
          </Button>
        </Stack>
        {error && (
          <Alert severity="error" onClose={() => setError("")}>
            {error}
          </Alert>
        )}
        {!objectId ? (
          <Typography color="text.secondary">{t("aiChoosePart")}</Typography>
        ) : !partModels.length ? (
          <Typography color="text.secondary">{t("aiNoModels")}</Typography>
        ) : (
          <Table size="small">
            <TableHead>
              <TableRow>
                <TableCell>{t("aiColumnModel")}</TableCell>
                <TableCell>{t("aiColumnDate")}</TableCell>
                <TableCell align="right">{t("aiColumnImages")}</TableCell>
                <TableCell align="right">{t("aiColumnPrecision")}</TableCell>
                <TableCell align="right">{t("aiColumnRecall")}</TableCell>
                <TableCell align="right">{t("aiColumnMap")}</TableCell>
                <TableCell />
              </TableRow>
            </TableHead>
            <TableBody>
              {partModels.map((model) => {
                const inUse = model.id === active?.[objectId];
                const otherMount = !!mount && model.mount !== mount;
                return (
                  <TableRow key={model.id}>
                    <TableCell>
                      {model.name}
                      {otherMount && (
                        <Typography variant="caption" color="warning.main" display="block">
                          {t("aiModelMountMismatch")}
                        </Typography>
                      )}
                    </TableCell>
                    <TableCell>{createdText(model.created_ns)}</TableCell>
                    <TableCell align="right">{model.images ?? "—"}</TableCell>
                    <TableCell align="right">{metric(model.metrics?.precision)}</TableCell>
                    <TableCell align="right">{metric(model.metrics?.recall)}</TableCell>
                    <TableCell align="right">{metric(model.metrics?.mAP50)}</TableCell>
                    <TableCell align="right">
                      <Button
                        size="small"
                        disabled={!enabled || inUse || otherMount}
                        onClick={() => void activate(model.id)}
                      >
                        {t(inUse ? "aiActive" : "aiUseModel")}
                      </Button>
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        )}
      </Stack>
    </Card>
  );
}
