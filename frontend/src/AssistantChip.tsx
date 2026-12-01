// The assistant chip in the header (T-072). It shows whether a language-model
// client is bound to the person who holds control, and how many proposals are
// waiting. The menu binds one of the person's own tokens, switches the binding
// off, links to token management and lists recent decisions. The approval
// itself is a separate dialog; nothing here can approve a proposal.

import { useEffect, useState } from "react";
import {
  Alert,
  Box,
  Chip,
  Divider,
  Menu,
  MenuItem,
  Stack,
  Typography,
} from "@mui/material";
import { KeyOutlined, SmartToyOutlined } from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { api } from "./api";
import type { Context } from "./App";
import {
  assistantKindText,
  assistantResultText,
  assistantStatusColor,
  assistantStatusText,
  assistantTimeText,
  type AssistantProposal,
} from "./assistant";

export function AssistantChip({
  ctx,
  onManageTokens,
}: {
  ctx: Context;
  onManageTokens: () => void;
}) {
  const { t } = useTranslation();
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const [tokens, setTokens] = useState<any[]>([]);
  const [tokensError, setTokensError] = useState("");
  const [busy, setBusy] = useState(false);

  const assistant = ctx.state?.assistant;
  const binding = assistant?.binding || null;
  const proposals: AssistantProposal[] = assistant?.proposals || [];
  const pending = proposals.filter((proposal) => proposal.status === "pending");
  const recent = proposals.filter((proposal) => proposal.status !== "pending");
  const holdsControl = !!ctx.online && !!ctx.state?.control?.owned;

  // My own tokens are read only while the menu is open and I hold control;
  // the binding needs control, so without it there is nothing to offer.
  useEffect(() => {
    if (!anchor || !holdsControl) return;
    let cancelled = false;
    api<{ tokens: any[] }>("/tokens")
      .then((answer) => {
        if (cancelled) return;
        setTokens(answer.tokens || []);
        setTokensError("");
      })
      .catch((error: Error) => {
        if (cancelled) return;
        setTokens([]);
        setTokensError(t(error.message, { defaultValue: error.message }));
      });
    return () => {
      cancelled = true;
    };
  }, [anchor, holdsControl, t]);

  // ctx.command refreshes the state and reports a refusal in the global
  // message; the error codes have translations in the locale files.
  const run = async (action: string, params: any = {}) => {
    if (busy) return;
    setBusy(true);
    try {
      const answer = await ctx.command(action, params);
      if (answer) setAnchor(null);
    } finally {
      setBusy(false);
    }
  };

  let label = t("assistantChipOff");
  let color: "default" | "success" | "warning" = "default";
  let variant: "outlined" | "filled" = "outlined";
  if (binding) {
    label = t("assistantChipOn", { name: binding.token_name });
    color = "success";
  }
  if (pending.length) {
    label = t("assistantChipPending", { count: pending.length });
    color = "warning";
    variant = "filled";
  }

  return (
    <>
      <Chip
        size="small"
        clickable
        icon={<SmartToyOutlined />}
        label={label}
        color={color}
        variant={variant}
        aria-label={t("assistantMenuTitle")}
        title={
          binding
            ? t("assistantChipOn", { name: binding.token_name })
            : t("assistantChipOff")
        }
        onClick={(event) => setAnchor(event.currentTarget)}
      />
      <Menu
        anchorEl={anchor}
        open={!!anchor}
        onClose={() => setAnchor(null)}
        slotProps={{ paper: { sx: { width: 380, maxHeight: 560 } } }}
      >
        <Box sx={{ px: 2, pb: 1 }}>
          <Typography variant="subtitle1">{t("assistantMenuTitle")}</Typography>
          <Typography variant="caption" color="text.secondary">
            {t("assistantMenuHint")}
          </Typography>
        </Box>
        <Divider />
        {!holdsControl && (
          <Box sx={{ px: 2, py: 1 }}>
            <Typography variant="body2" color="warning.main">
              {t("assistantControlNeeded")}
            </Typography>
          </Box>
        )}
        {holdsControl && !binding && (
          <Box sx={{ px: 2, py: 1 }}>
            <Typography
              variant="caption"
              color="text.secondary"
              component="p"
              sx={{ mb: 0.5 }}
            >
              {t("assistantChooseToken")}
            </Typography>
            {tokensError ? (
              <Alert severity="error">{tokensError}</Alert>
            ) : tokens.filter((token) => !token.revoked).length === 0 ? (
              <Typography variant="body2" color="text.secondary">
                {t("assistantNoTokens")}
              </Typography>
            ) : (
              tokens
                .filter((token) => !token.revoked)
                .map((token) => (
                  <MenuItem
                    key={token.id}
                    disabled={busy}
                    onClick={() =>
                      void run("assistant.enable", { token_id: token.id })
                    }
                  >
                    {token.name}
                  </MenuItem>
                ))
            )}
          </Box>
        )}
        {binding && (
          <>
            <Box sx={{ px: 2, py: 1 }}>
              <Typography variant="body2">
                {t("assistantChipOn", { name: binding.token_name })}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                {t("assistantBoundUser", { username: binding.username })}
              </Typography>
            </Box>
            {holdsControl && (
              <MenuItem
                disabled={busy}
                onClick={() => void run("assistant.disable")}
              >
                {t("assistantSwitchOff")}
              </MenuItem>
            )}
          </>
        )}
        <Divider />
        <MenuItem
          onClick={() => {
            setAnchor(null);
            onManageTokens();
          }}
        >
          <KeyOutlined fontSize="small" sx={{ mr: 1 }} />
          {t("assistantManageTokens")}
        </MenuItem>
        <Divider />
        <Box sx={{ px: 2, py: 1 }}>
          <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
            {t("assistantRecentTitle")}
          </Typography>
          {recent.length === 0 ? (
            <Typography variant="body2" color="text.secondary">
              {t("assistantNoRecent")}
            </Typography>
          ) : (
            <Stack gap={0.75} sx={{ maxHeight: 220, overflowY: "auto", pr: 0.5 }}>
              {recent.map((proposal) => {
                const result = assistantResultText(t, proposal.result);
                return (
                  <Box key={proposal.id}>
                    <Stack
                      direction="row"
                      alignItems="center"
                      justifyContent="space-between"
                      gap={1}
                    >
                      <Typography variant="body2">
                        {assistantKindText(t, proposal.kind)}
                      </Typography>
                      <Chip
                        size="small"
                        color={assistantStatusColor(proposal.status)}
                        label={assistantStatusText(t, proposal.status)}
                      />
                    </Stack>
                    <Typography variant="caption" color="text.secondary">
                      {assistantTimeText(
                        proposal.decided_ns || proposal.created_ns,
                      )}
                      {result ? ` · ${result}` : ""}
                    </Typography>
                  </Box>
                );
              })}
            </Stack>
          )}
        </Box>
      </Menu>
    </>
  );
}
