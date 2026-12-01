// The action summary of a path: how many actions it has, how long its fixed
// waits take, and which digital outputs it switches. The warning beside the
// ports is deliberately fixed; the same text is shown in the run dialog while
// the dry run is off (docs/PATH_ACTIONS.md, Data and Server).

import { Alert, Chip, Stack, Typography } from "@mui/material";
import { useTranslation } from "react-i18next";
import { actionsTotal, doPorts, pathActionsError, totalWaitMs } from "./actions";
import type { PathPoint } from "./types";

export function PathActionsSummary({
  points,
  hideWhenEmpty = false,
}: {
  points: PathPoint[];
  hideWhenEmpty?: boolean;
}) {
  const { t } = useTranslation();
  const count = actionsTotal(points);
  const invalid = pathActionsError(points);
  const ports = doPorts(points);
  const waitMs = totalWaitMs(points);
  if (hideWhenEmpty && count === 0) return null;
  return (
    <div className="path-actions-summary">
      <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
        <Typography variant="subtitle2">{t("pathActionsSummary")}</Typography>
        <Chip size="small" label={t("pathActionsTotal", { count })} />
        <Chip size="small" label={t("pathActionsWaitTotal", { ms: waitMs })} />
      </Stack>
      {invalid && <Alert severity="error">{t(invalid)}</Alert>}
      {ports.length > 0 ? (
        <Alert severity="warning">
          <Typography variant="body2">
            {t("pathActionsDoPorts", { ports: ports.join(", ") })}
          </Typography>
          <Typography variant="body2">{t("pathActionsDoWarning")}</Typography>
        </Alert>
      ) : (
        <Typography variant="caption" color="text.secondary">
          {t("pathActionsDoNone")}
        </Typography>
      )}
    </div>
  );
}
