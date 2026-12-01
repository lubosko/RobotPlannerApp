// The list of saved vision processes (T-081): new, select, rename and archive,
// with the locator type, the revision and whether a model is taught. The server
// owns the list; the page only shows what GET /profiles/vision_processes
// answered.

import { Alert, Button, IconButton, Stack, Tooltip, Typography } from "@mui/material";
import { Add, Archive, Edit } from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { Card } from "../App";
import type { VisionProcess } from "./types";
import { isTrained } from "./types";

export function ProcessList({
  processes,
  selectedId,
  error,
  disabled,
  busy,
  onNew,
  onSelect,
  onRename,
  onArchive,
}: {
  processes: VisionProcess[];
  selectedId: string;
  error: string;
  disabled: boolean;
  busy: boolean;
  onNew: () => void;
  onSelect: (process: VisionProcess) => void;
  onRename: (process: VisionProcess) => void;
  onArchive: (process: VisionProcess) => void;
}) {
  const { t } = useTranslation();
  return (
    <Card
      title={t("visionProcesses")}
      action={
        <Button
          size="small"
          variant="outlined"
          startIcon={<Add />}
          disabled={disabled || busy}
          onClick={onNew}
        >
          {t("visionNewProcess")}
        </Button>
      }
    >
      <Stack gap={1}>
        {error && (
          <Alert severity="error">
            {error}
          </Alert>
        )}
        {!processes.length && !error && (
          <Typography variant="body2" color="text.secondary">
            {t("visionNoProcesses")}
          </Typography>
        )}
        <div className="vision-process-list">
          {processes.map((process) => {
            const reader = process.locator?.type === "reader";
            const type = reader
              ? t("visionTypeReader")
              : process.locator?.type === "blob"
                ? t("visionTypeBlob")
                : t("visionTypeGpm");
            const trained = isTrained(process);
            return (
              <div
                key={process.id}
                className={
                  process.id === selectedId
                    ? "vision-process selected"
                    : "vision-process"
                }
                onClick={() => onSelect(process)}
              >
                <div className="vision-process-body">
                  <strong>{process.name || process.id}</strong>
                  <span className="vision-process-meta">
                    {type} · r{process.revision}
                    {typeof process.program_number === "number" && (
                      <>
                        {" · "}
                        {t("visionPlcProgramShort", {
                          program: process.program_number,
                        })}
                      </>
                    )}
                    {!reader && (
                      <>
                        {" · "}
                        <span
                          className={
                            trained
                              ? "vision-process-trained"
                              : "vision-process-untrained"
                          }
                        >
                          {t(trained ? "visionTrained" : "visionNotTrained")}
                        </span>
                      </>
                    )}
                  </span>
                </div>
                <Stack direction="row" gap={0.25}>
                  <Tooltip title={t("visionRename")}>
                    <span>
                      <IconButton
                        size="small"
                        disabled={disabled || busy}
                        onClick={(event) => {
                          event.stopPropagation();
                          onRename(process);
                        }}
                      >
                        <Edit fontSize="small" />
                      </IconButton>
                    </span>
                  </Tooltip>
                  <Tooltip title={t("visionArchive")}>
                    <span>
                      <IconButton
                        size="small"
                        color="error"
                        disabled={disabled || busy}
                        onClick={(event) => {
                          event.stopPropagation();
                          onArchive(process);
                        }}
                      >
                        <Archive fontSize="small" />
                      </IconButton>
                    </span>
                  </Tooltip>
                </Stack>
              </div>
            );
          })}
        </div>
      </Stack>
    </Card>
  );
}
