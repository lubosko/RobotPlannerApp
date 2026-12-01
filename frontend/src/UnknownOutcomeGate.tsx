import { useState } from "react";
import {
  Alert,
  Button,
  Checkbox,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControlLabel,
  Stack,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "./api";

type UnknownOutcomeGateProps = {
  state: any;
  user: any;
  online: boolean;
  navigate: (page: string) => void;
  onAcknowledged: () => void;
};

// The three statements the operator makes before the motion gate is released.
function emptyChecks() {
  return { pose_checked: false, alarm_cleared: false, vacuum_known: false };
}

// A refusal carries a code. The dialog translates it itself; OPERATOR_CONFIRMATION_REQUIRED
// and WORKSTATION_BUSY name a different statement set than the global texts do, so they get
// their own wording here. Everything else is looked up in the shared translations first.
function refusalText(t: any, code: string) {
  if (code === "OPERATOR_CONFIRMATION_REQUIRED")
    return t("outcomeUnknownConfirmationRequired");
  if (code === "WORKSTATION_BUSY") return t("outcomeUnknownBusyHint");
  if (code === "CONTROL_REQUIRED") return t("controlRequired");
  if (code === "TECHNICIAN_REQUIRED") return t("techRequired");
  if (code === "STALE_STATE") return t("stale");
  return t(code, { defaultValue: "" }) || `${t("error")} ${code}`;
}

// The link refuses every further motion while the last one ended unknown. The banner
// states that block on every page; the dialog is the only way to release it, and only a
// technician who holds control may do so. Nothing here repeats the interrupted motion.
export function UnknownOutcomeGate({
  state,
  user,
  online,
  navigate,
  onAcknowledged,
}: UnknownOutcomeGateProps) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [checks, setChecks] = useState(emptyChecks);
  const [refusal, setRefusal] = useState("");
  const [sending, setSending] = useState(false);
  const unknown = !!state?.outcome_unknown;
  const canConfirm =
    unknown && online && user?.role === "technician" && !!state?.control?.owned;
  const allChecked = Object.values(checks).every(Boolean);
  const openDialog = () => {
    setChecks(emptyChecks());
    setRefusal("");
    setOpen(true);
  };
  const confirm = async () => {
    if (!allChecked || sending) return;
    setSending(true);
    setRefusal("");
    try {
      await api("/commands", {
        request_id: uuid(),
        expected_revision: state?.revision ?? 0,
        action: "link.outcome.acknowledge",
        params: { robot_checked: true },
      });
      setOpen(false);
      onAcknowledged();
    } catch (error) {
      // The refusal belongs in this dialog: the global message would print the raw code.
      setRefusal((error as Error).message);
    } finally {
      setSending(false);
    }
  };
  if (!unknown) return null;
  return (
    <>
      <Alert
        severity="warning"
        className="outcome-unknown-banner"
        action={
          canConfirm ? (
            <Button color="inherit" size="small" onClick={openDialog}>
              {t("outcomeUnknownAction")}
            </Button>
          ) : undefined
        }
      >
        {t("outcomeUnknownBanner")}
        {!canConfirm && (
          <Typography variant="caption" component="span" sx={{ display: "block" }}>
            {t("outcomeUnknownTechnicianOnly")}
          </Typography>
        )}
      </Alert>
      <Dialog
        open={open}
        onClose={() => setOpen(false)}
        fullWidth
        maxWidth="sm"
      >
        <DialogTitle>{t("outcomeUnknownDialogTitle")}</DialogTitle>
        <DialogContent>
          <Stack gap={2} sx={{ pt: 1 }}>
            <FormControlLabel
              control={
                <Checkbox
                  checked={checks.pose_checked}
                  onChange={(event) =>
                    setChecks({ ...checks, pose_checked: event.target.checked })
                  }
                />
              }
              label={t("outcomeUnknownConfirmPose")}
            />
            <FormControlLabel
              control={
                <Checkbox
                  checked={checks.alarm_cleared}
                  onChange={(event) =>
                    setChecks({ ...checks, alarm_cleared: event.target.checked })
                  }
                />
              }
              label={t("outcomeUnknownConfirmAlarm")}
            />
            <FormControlLabel
              control={
                <Checkbox
                  checked={checks.vacuum_known}
                  onChange={(event) =>
                    setChecks({ ...checks, vacuum_known: event.target.checked })
                  }
                />
              }
              label={t("outcomeUnknownConfirmVacuum")}
            />
            <Typography variant="body2">
              {t("outcomeUnknownDialogNote")}
            </Typography>
            {refusal && (
              <Alert
                severity="error"
                action={
                  refusal === "WORKSTATION_BUSY" ? (
                    <Button
                      color="inherit"
                      size="small"
                      onClick={() => {
                        setOpen(false);
                        navigate("review");
                      }}
                    >
                      {t("outcomeUnknownGoToRecovery")}
                    </Button>
                  ) : undefined
                }
              >
                {refusalText(t, refusal)}
              </Alert>
            )}
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setOpen(false)}>{t("cancel")}</Button>
          <Button
            variant="contained"
            color="error"
            disabled={!allChecked || sending}
            onClick={() => void confirm()}
          >
            {t("outcomeUnknownConfirm")}
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
}
