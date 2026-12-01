// The approval dialog for the MCP assistant (T-072). The dialog opens by
// itself for the oldest pending proposal while the person in this window holds
// control and has bound one of their own tokens. It never decides anything by
// itself: Approve is a deliberate click, and for a motion it needs the same
// four operator confirmations the MoveAll dialog collects.

import { useEffect, useRef, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Checkbox,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Divider,
  FormControlLabel,
  LinearProgress,
  Stack,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api, uuid } from "./api";
import type { Context } from "./App";
import {
  assetUrl,
  assistantDropPointText,
  assistantKindText,
  assistantMethodText,
  assistantMmText,
  assistantPoseText,
  assistantSpeedsText,
  assistantDestinationModeText,
  isMotionKind,
  type AssistantProposal,
} from "./assistant";

type OperatorConfirm = {
  automatic_mode: boolean;
  no_alarm: boolean;
  tool_active: boolean;
  workspace_clear: boolean;
};

const emptyConfirm = (): OperatorConfirm => ({
  automatic_mode: false,
  no_alarm: false,
  tool_active: false,
  workspace_clear: false,
});

export function AssistantApprovalDialog({
  ctx,
  onNotice,
}: {
  ctx: Context;
  onNotice: (text: string) => void;
}) {
  const { t } = useTranslation();
  // The confirmations belong to one proposal: a new proposal starts unchecked,
  // not with the previous one's ticks for a frame.
  const [confirmState, setConfirmState] = useState<{
    id: string;
    values: OperatorConfirm;
  }>({ id: "", values: emptyConfirm() });
  // The countdown is kept with the proposal it belongs to: the next proposal
  // must never inherit the previous one's zero and look expired at once.
  const [countdown, setCountdown] = useState<{
    id: string;
    seconds: number;
  } | null>(null);
  const [enlarged, setEnlarged] = useState(false);
  const [busy, setBusy] = useState(false);
  const [inlineError, setInlineError] = useState("");
  // A message for one proposal is shown once: the countdown and a refused
  // decision can both discover that the same proposal is no longer pending.
  const noticed = useRef("");

  const assistant = ctx.state?.assistant;
  const binding = assistant?.binding || null;
  const proposals: AssistantProposal[] = assistant?.proposals || [];
  const holdsControl = !!ctx.online && !!ctx.state?.control?.owned;
  // Oldest first. The server lists pending proposals newest first.
  const proposal = holdsControl
    ? proposals
        .filter((value) => value.status === "pending")
        .sort((left, right) => (left.created_ns || 0) - (right.created_ns || 0))[0]
    : undefined;
  // A proposal left over from a control session whose binding has ended can
  // still be rejected, but the server would refuse to approve it.
  const canApprove = !!binding;
  const motion = !!proposal && isMotionKind(proposal.kind);
  const operatorConfirm =
    proposal && confirmState.id === proposal.id
      ? confirmState.values
      : emptyConfirm();
  const operatorConfirmAll = Object.values(operatorConfirm).every(Boolean);
  const remaining = proposal
    ? countdown?.id === proposal.id
      ? countdown.seconds
      : Math.max(0, Math.ceil(Number(proposal.remaining_s) || 0))
    : 0;

  // The countdown starts from the remaining time the server sent with this
  // proposal and runs on the browser clock, so a state update does not reset
  // the deadline the server enforces.
  useEffect(() => {
    if (!proposal) return;
    const seconds = Math.max(0, Number(proposal.remaining_s) || 0);
    const deadline = Date.now() + seconds * 1000;
    setCountdown({ id: proposal.id, seconds: Math.ceil(seconds) });
    const id = window.setInterval(() => {
      setCountdown({
        id: proposal.id,
        seconds: Math.max(0, Math.ceil((deadline - Date.now()) / 1000)),
      });
    }, 250);
    return () => window.clearInterval(id);
  }, [proposal?.id]);

  // A new proposal starts with a closed picture.
  useEffect(() => {
    setInlineError("");
    setEnlarged(false);
  }, [proposal?.id]);

  const setConfirm = (patch: Partial<OperatorConfirm>) => {
    if (!proposal) return;
    setConfirmState({
      id: proposal.id,
      values: { ...operatorConfirm, ...patch },
    });
  };

  // The server expires a proposal on its own; reading the state again shows
  // that, and this short notice says why the dialog disappeared.
  useEffect(() => {
    // While a decision is on its way the server may have claimed the proposal;
    // its execution running past the countdown is not an expiry.
    if (!proposal || remaining > 0 || busy) return;
    if (noticed.current === proposal.id) return;
    noticed.current = proposal.id;
    onNotice(t("assistantApprovalExpired"));
    void ctx.refreshState().catch(() => {});
  }, [remaining, proposal?.id, busy, onNotice, t, ctx.refreshState]);

  const errorText = (code: string) => {
    if (code === "STALE_STATE") return t("stale");
    if (code === "CONTROL_REQUIRED") return t("controlRequired");
    return t(code, { defaultValue: code });
  };

  const send = async (decision: "approve" | "reject") => {
    if (!proposal || busy) return;
    setBusy(true);
    setInlineError("");
    try {
      const answer = await api<any>("/commands", {
        request_id: uuid(),
        expected_revision: ctx.state?.revision ?? 0,
        action: "assistant.proposal.decide",
        params: {
          proposal_id: proposal.id,
          decision,
          ...(decision === "approve" && motion
            ? { operator_confirmation: { ...operatorConfirm } }
            : {}),
        },
      });
      const status = answer?.proposal?.status;
      const code = answer?.proposal?.result?.error;
      if (status === "failed") {
        onNotice(
          code == null || code === ""
            ? t("assistantUnknown")
            : errorText(String(code)),
        );
      } else {
        onNotice(
          t(
            decision === "approve"
              ? "assistantApprovedNotice"
              : "assistantRejectedNotice",
          ),
        );
      }
      await ctx.refreshState().catch(() => {});
    } catch (error) {
      const code = (error as Error).message;
      const text = errorText(code);
      if (
        ["PROPOSAL_EXPIRED", "PROPOSAL_STALE", "PROPOSAL_NOT_PENDING", "PROPOSAL_NOT_FOUND"].includes(
          code,
        )
      ) {
        if (noticed.current !== proposal.id) {
          noticed.current = proposal.id;
          onNotice(text);
        }
      } else {
        setInlineError(text);
      }
      await ctx.refreshState().catch(() => {});
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open={!!proposal}
      fullWidth
      maxWidth="lg"
      disableEscapeKeyDown
      aria-labelledby="assistant-approval-title"
    >
      {proposal && (
        <>
          <DialogTitle id="assistant-approval-title">
            <Stack
              direction="row"
              justifyContent="space-between"
              alignItems="center"
              gap={2}
            >
              <Box>
                <Typography variant="h6">
                  {t("assistantApprovalTitle")}
                </Typography>
                <Typography variant="caption" color="text.secondary">
                  {assistantKindText(t, proposal.kind)}
                </Typography>
              </Box>
              <Chip
                color={remaining <= 10 ? "error" : "default"}
                label={t("assistantApprovalCountdown", { seconds: remaining })}
              />
            </Stack>
          </DialogTitle>
          <DialogContent>
            <Stack gap={2} sx={{ pt: 1 }}>
              {proposal.image_asset_id && (
                <Box>
                  <Box
                    component="img"
                    src={assetUrl(proposal.image_asset_id)}
                    alt={t("assistantApprovalImage")}
                    onClick={() => setEnlarged(!enlarged)}
                    sx={{
                      display: "block",
                      width: "100%",
                      maxWidth: enlarged ? "100%" : 560,
                      borderRadius: 1,
                      border: "1px solid",
                      borderColor: "divider",
                      cursor: "zoom-in",
                    }}
                  />
                  <Typography variant="caption" color="text.secondary">
                    {t("assistantApprovalImageHint")}
                  </Typography>
                </Box>
              )}

              <ProposalDetails t={t} proposal={proposal} />

              <Typography variant="caption" color="text.secondary">
                {t("assistantApprovalProposedBy", {
                  username: proposal.proposed_by?.username || "-",
                  token: proposal.proposed_by?.token_name || "-",
                })}
              </Typography>

              {!canApprove && (
                <Alert severity="warning">{t("ASSISTANT_NOT_ENABLED")}</Alert>
              )}

              {remaining <= 0 && !busy && (
                <Alert severity="warning">
                  {t("assistantApprovalExpired")}
                </Alert>
              )}

              {(proposal.kind === "move_to_pose" ||
                proposal.kind === "pick_one") && (
                <Alert severity="warning">
                  {t("assistantApprovalMotionWarning")}
                </Alert>
              )}

              {motion && (
                <Box>
                  <Divider sx={{ mb: 1 }} />
                  <FormControlLabel
                    control={
                      <Checkbox
                        checked={operatorConfirm.automatic_mode}
                        onChange={(event) =>
                          setConfirm({
                            automatic_mode: event.target.checked,
                          })
                        }
                      />
                    }
                    label={t("operatorConfirmAutomaticMode")}
                  />
                  <FormControlLabel
                    control={
                      <Checkbox
                        checked={operatorConfirm.no_alarm}
                        onChange={(event) =>
                          setConfirm({
                            no_alarm: event.target.checked,
                          })
                        }
                      />
                    }
                    label={t("operatorConfirmNoAlarm")}
                  />
                  <FormControlLabel
                    control={
                      <Checkbox
                        checked={operatorConfirm.tool_active}
                        onChange={(event) =>
                          setConfirm({
                            tool_active: event.target.checked,
                          })
                        }
                      />
                    }
                    label={t("operatorConfirmToolActive")}
                  />
                  <FormControlLabel
                    control={
                      <Checkbox
                        checked={operatorConfirm.workspace_clear}
                        onChange={(event) =>
                          setConfirm({
                            workspace_clear: event.target.checked,
                          })
                        }
                      />
                    }
                    label={t("operatorConfirmWorkspaceClear")}
                  />
                </Box>
              )}

              {busy && (
                <Box>
                  <LinearProgress />
                  <Typography variant="caption" color="text.secondary">
                    {t("assistantApprovalSending")}
                  </Typography>
                </Box>
              )}
              {inlineError && <Alert severity="error">{inlineError}</Alert>}
            </Stack>
          </DialogContent>
          <DialogActions>
            <Button disabled={busy} onClick={() => void send("reject")}>
              {t("assistantReject")}
            </Button>
            <Button
              variant="contained"
              color={motion ? "error" : "primary"}
              disabled={
                busy ||
                !canApprove ||
                remaining <= 0 ||
                (motion && !operatorConfirmAll)
              }
              startIcon={
                busy ? <CircularProgress size={16} color="inherit" /> : undefined
              }
              onClick={() => void send("approve")}
            >
              {t("assistantApprove")}
            </Button>
          </DialogActions>
        </>
      )}
    </Dialog>
  );
}

function ProposalDetails({
  t,
  proposal,
}: {
  t: (key: string, options?: any) => string;
  proposal: AssistantProposal;
}) {
  const summary = proposal.summary || {};
  switch (proposal.kind) {
    case "move_to_pose":
      return (
        <Typography>
          {t("assistantApprovalMovePose", {
            pose: assistantPoseText(t, summary.pose),
          })}
        </Typography>
      );
    case "pick_one": {
      const score =
        typeof summary.match_score === "number"
          ? summary.match_score.toFixed(3)
          : "-";
      return (
        <Stack gap={0.5}>
          <Typography>
            {t("assistantApprovalPick", { name: summary.object_name || "-" })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalCandidate", {
              id: summary.candidate_id ?? "-",
            })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalPosition", {
              position: assistantMmText(summary.position_base_m),
            })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalScore", { score })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalMethod", {
              method: assistantMethodText(t, summary.method),
            })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalSpeeds", {
              speeds: assistantSpeedsText(t, summary.speeds),
            })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalDropPoint", {
              point: assistantDropPointText(t, summary.drop_point),
            })}
          </Typography>
        </Stack>
      );
    }
    case "move_all":
      return (
        <Stack gap={0.5}>
          <Typography>
            {t("assistantApprovalMoveAll", {
              name: summary.object_name || "-",
            })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalCount", {
              count:
                summary.count === "all"
                  ? t("allParts")
                  : (summary.count ?? "-"),
            })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalSpeeds", {
              speeds: assistantSpeedsText(t, summary.speeds),
            })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalDropMode", {
              mode: assistantDestinationModeText(t, summary.drop_mode),
            })}
          </Typography>
        </Stack>
      );
    case "verify_part": {
      const samples: string[] = Array.isArray(summary.sample_asset_ids)
        ? summary.sample_asset_ids
        : [];
      return (
        <Stack gap={1}>
          <Typography>
            {t("assistantApprovalVerify", {
              name: summary.object_name || "-",
              revision: summary.revision ?? "-",
            })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalDimensions", {
              dimensions: assistantMmText(summary.dimensions_mm),
            })}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {t("assistantApprovalTolerances", {
              tolerances: assistantMmText(summary.tolerances_mm),
            })}
          </Typography>
          {samples.length > 0 && (
            <Stack direction="row" gap={1} flexWrap="wrap">
              {samples.map((assetId) => (
                <Box
                  key={assetId}
                  component="img"
                  src={assetUrl(assetId)}
                  alt={t("assistantApprovalSample")}
                  sx={{
                    width: 88,
                    height: 88,
                    objectFit: "cover",
                    borderRadius: 1,
                    border: "1px solid",
                    borderColor: "divider",
                  }}
                />
              ))}
            </Stack>
          )}
          {summary.test_asset_id && (
            <Stack direction="row" gap={1} alignItems="flex-start">
              <Box
                component="img"
                src={assetUrl(summary.test_asset_id)}
                alt={t("assistantApprovalTest")}
                sx={{
                  width: 160,
                  height: 160,
                  objectFit: "cover",
                  borderRadius: 1,
                  border: "1px solid",
                  borderColor: "divider",
                }}
              />
              <Typography variant="body2" color="text.secondary">
                {t("assistantApprovalTest")}
              </Typography>
            </Stack>
          )}
        </Stack>
      );
    }
    default:
      return (
        <Alert severity="warning">
          {t("assistantApprovalUnknownKind", { kind: proposal.kind })}
        </Alert>
      );
  }
}
