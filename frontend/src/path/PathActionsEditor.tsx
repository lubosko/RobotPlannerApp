// The editor of the ordered action list of one path point. It opens from the
// point row, validates every field against docs/PATH_ACTIONS.md, and writes the
// list back to the point on each change; the page refuses to send a path with
// an invalid action.

import { useEffect, useState } from "react";
import {
  Add,
  ArrowDownward,
  ArrowUpward,
  ContentCopy,
  Delete,
} from "@mui/icons-material";
import {
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  IconButton,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import {
  ACTIONS_MAX_PER_PATH,
  ACTIONS_MAX_PER_POINT,
  ACTION_PORT_MAX,
  ACTION_PORT_MIN,
  WAIT_DI_TIMEOUT_MAX,
  WAIT_DI_TIMEOUT_MIN,
  WAIT_MS_MAX,
  WAIT_MS_MIN,
  actionFieldErrors,
  newPathAction,
} from "./actions";
import type { PathAction, PathActionType } from "./types";

function ActionNumberField({
  label,
  value,
  error,
  min,
  max,
  onChange,
}: {
  label: string;
  value: string;
  error?: string;
  min: number;
  max: number;
  onChange: (value: string) => void;
}) {
  const { t } = useTranslation();
  return (
    <TextField
      size="small"
      type="number"
      label={label}
      value={value}
      error={!!error}
      helperText={error ? t(error) : undefined}
      onChange={(event) => onChange(event.target.value)}
      slotProps={{ htmlInput: { min, max, step: 1 } }}
      sx={{ width: 165 }}
    />
  );
}

export function PathActionsEditor({
  open,
  pointIndex,
  pointCount,
  actions,
  totalActions,
  onChange,
  onCopy,
  onClose,
}: {
  open: boolean;
  pointIndex: number | null;
  pointCount: number;
  actions: PathAction[];
  totalActions: number;
  onChange: (actions: PathAction[]) => void;
  onCopy: (targetIndex: number) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const [addType, setAddType] = useState<PathActionType>("set_do");
  const [copyTarget, setCopyTarget] = useState("");

  useEffect(() => {
    if (open) setCopyTarget("");
  }, [open, pointIndex]);

  const atPointLimit = actions.length >= ACTIONS_MAX_PER_POINT;
  const atPathLimit = totalActions >= ACTIONS_MAX_PER_PATH;
  const addDisabled = atPointLimit || atPathLimit;
  const targets = Array.from({ length: pointCount }, (_value, index) => index).filter(
    (index) => index !== pointIndex,
  );

  const changeType = (index: number, type: PathActionType) => {
    const current = actions[index];
    if (!current || current.type === type) return;
    const replacement = newPathAction(type, current.key);
    onChange(
      actions.map((action, position) =>
        position === index ? replacement : action,
      ),
    );
  };

  const changePort = (index: number, port: string) => {
    onChange(
      actions.map((action, position) => {
        if (position !== index) return action;
        if (action.type === "set_do") return { ...action, port };
        if (action.type === "wait_di") return { ...action, port };
        return action;
      }),
    );
  };

  const changeMs = (index: number, ms: string) => {
    onChange(
      actions.map((action, position) =>
        position === index && action.type === "wait_ms"
          ? { ...action, ms }
          : action,
      ),
    );
  };

  const changeTimeout = (index: number, timeout: string) => {
    onChange(
      actions.map((action, position) =>
        position === index && action.type === "wait_di"
          ? { ...action, timeout_ms: timeout }
          : action,
      ),
    );
  };

  const changeValue = (index: number, value: 0 | 1) => {
    onChange(
      actions.map((action, position) => {
        if (position !== index) return action;
        if (action.type === "set_do") return { ...action, value };
        if (action.type === "wait_di") return { ...action, value };
        return action;
      }),
    );
  };

  const moveAction = (index: number, offset: number) => {
    const target = index + offset;
    if (target < 0 || target >= actions.length) return;
    const next = [...actions];
    [next[index], next[target]] = [next[target], next[index]];
    onChange(next);
  };

  const removeAction = (index: number) => {
    onChange(actions.filter((_action, position) => position !== index));
  };

  const addAction = () => {
    if (addDisabled) return;
    onChange([...actions, newPathAction(addType)]);
  };

  const valueSelect = (index: number, value: 0 | 1) => (
    <TextField
      select
      size="small"
      label={t("pathActionValue")}
      value={String(value)}
      onChange={(event) =>
        changeValue(index, event.target.value === "1" ? 1 : 0)
      }
      sx={{ width: 120 }}
    >
      <MenuItem value="0">0</MenuItem>
      <MenuItem value="1">1</MenuItem>
    </TextField>
  );

  return (
    <Dialog open={open} onClose={onClose} fullWidth maxWidth="md">
      <DialogTitle>
        {pointIndex !== null
          ? t("pathActionsTitle", { index: pointIndex + 1 })
          : t("pathActionsEdit")}
      </DialogTitle>
      <DialogContent>
        <Stack gap={2} sx={{ pt: 1 }}>
          <Stack direction="row" gap={2} alignItems="center" flexWrap="wrap">
            <Typography variant="body2">
              {t("pathActionsPointCount", {
                count: actions.length,
                max: ACTIONS_MAX_PER_POINT,
              })}
            </Typography>
            {atPointLimit && (
              <Typography variant="caption" color="warning.main">
                {t("pathActionsMaxPoint", { max: ACTIONS_MAX_PER_POINT })}
              </Typography>
            )}
            {atPathLimit && (
              <Typography variant="caption" color="warning.main">
                {t("pathActionsMaxPath", { max: ACTIONS_MAX_PER_PATH })}
              </Typography>
            )}
          </Stack>
          {actions.length === 0 ? (
            <Typography variant="caption" color="text.secondary">
              {t("pathActionsNone")}
            </Typography>
          ) : (
            actions.map((action, index) => {
              const errors = actionFieldErrors(action);
              return (
                <div className="path-action-row" key={action.key}>
                  <Stack
                    direction="row"
                    gap={1}
                    alignItems="center"
                    flexWrap="wrap"
                  >
                    <TextField
                      select
                      size="small"
                      label={t("pathActionsAddType")}
                      value={action.type}
                      onChange={(event) =>
                        changeType(index, event.target.value as PathActionType)
                      }
                      sx={{ minWidth: 240 }}
                    >
                      <MenuItem value="set_do">
                        {t("pathActionTypeSetDo")}
                      </MenuItem>
                      <MenuItem value="wait_ms">
                        {t("pathActionTypeWaitMs")}
                      </MenuItem>
                      <MenuItem value="wait_di">
                        {t("pathActionTypeWaitDi")}
                      </MenuItem>
                    </TextField>
                    {(action.type === "set_do" ||
                      action.type === "wait_di") && (
                      <ActionNumberField
                        label={t("pathActionPort")}
                        value={action.port}
                        error={errors.port}
                        min={ACTION_PORT_MIN}
                        max={ACTION_PORT_MAX}
                        onChange={(port) => changePort(index, port)}
                      />
                    )}
                    {action.type === "wait_ms" && (
                      <ActionNumberField
                        label={t("pathActionMs")}
                        value={action.ms}
                        error={errors.ms}
                        min={WAIT_MS_MIN}
                        max={WAIT_MS_MAX}
                        onChange={(ms) => changeMs(index, ms)}
                      />
                    )}
                    {(action.type === "set_do" ||
                      action.type === "wait_di") &&
                      valueSelect(index, action.value)}
                    {action.type === "wait_di" && (
                      <ActionNumberField
                        label={t("pathActionTimeoutMs")}
                        value={action.timeout_ms}
                        error={errors.timeout_ms}
                        min={WAIT_DI_TIMEOUT_MIN}
                        max={WAIT_DI_TIMEOUT_MAX}
                        onChange={(timeout) => changeTimeout(index, timeout)}
                      />
                    )}
                    <IconButton
                      size="small"
                      title={t("pathMoveUp")}
                      disabled={index === 0}
                      onClick={() => moveAction(index, -1)}
                    >
                      <ArrowUpward fontSize="small" />
                    </IconButton>
                    <IconButton
                      size="small"
                      title={t("pathMoveDown")}
                      disabled={index === actions.length - 1}
                      onClick={() => moveAction(index, 1)}
                    >
                      <ArrowDownward fontSize="small" />
                    </IconButton>
                    <IconButton
                      size="small"
                      title={t("delete")}
                      onClick={() => removeAction(index)}
                    >
                      <Delete fontSize="small" />
                    </IconButton>
                  </Stack>
                </div>
              );
            })
          )}
          <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
            <TextField
              select
              size="small"
              label={t("pathActionsAddType")}
              value={addType}
              onChange={(event) =>
                setAddType(event.target.value as PathActionType)
              }
              sx={{ minWidth: 240 }}
            >
              <MenuItem value="set_do">{t("pathActionTypeSetDo")}</MenuItem>
              <MenuItem value="wait_ms">{t("pathActionTypeWaitMs")}</MenuItem>
              <MenuItem value="wait_di">{t("pathActionTypeWaitDi")}</MenuItem>
            </TextField>
            <Button
              variant="outlined"
              startIcon={<Add />}
              disabled={addDisabled}
              onClick={addAction}
            >
              {t("pathActionsAdd")}
            </Button>
          </Stack>
          <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
            <TextField
              select
              size="small"
              label={t("pathActionsCopyTo")}
              value={copyTarget}
              onChange={(event) => setCopyTarget(event.target.value)}
              disabled={targets.length === 0 || actions.length === 0}
              sx={{ minWidth: 200 }}
            >
              {targets.map((target) => (
                <MenuItem key={target} value={String(target)}>
                  #{target + 1}
                </MenuItem>
              ))}
            </TextField>
            <Button
              variant="outlined"
              startIcon={<ContentCopy />}
              disabled={copyTarget === "" || actions.length === 0}
              onClick={() => onCopy(Number(copyTarget))}
            >
              {t("pathActionsCopy")}
            </Button>
            {pointCount < 2 && (
              <Typography variant="caption" color="text.secondary">
                {t("pathActionsNeedTwoPoints")}
              </Typography>
            )}
          </Stack>
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>{t("close")}</Button>
      </DialogActions>
    </Dialog>
  );
}
