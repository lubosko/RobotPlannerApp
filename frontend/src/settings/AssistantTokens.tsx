// Personal access tokens of the signed-in user (T-072). A token lets a
// language-model client connect to the MCP endpoint; the secret is shown once,
// in the answer to the create request, and never read back.

import { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Divider,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { ContentCopy, DownloadOutlined } from "@mui/icons-material";
import { useTranslation } from "react-i18next";
import { api } from "../api";
import { Card } from "../App";
import { assistantTimeText } from "../assistant";
import { useSettings } from "./SettingsProvider";

type CreatedToken = {
  id: string;
  name: string;
  token: string;
  created_ns: number;
};

export function AssistantTokens() {
  const { t } = useTranslation();
  const { ctx } = useSettings();
  const [tokens, setTokens] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [name, setName] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState("");
  const [created, setCreated] = useState<CreatedToken | null>(null);
  const [copied, setCopied] = useState("");
  const origin = window.location.origin;

  const errorText = (error: unknown) => {
    const code = error instanceof Error ? error.message : String(error);
    return t(code, { defaultValue: code });
  };

  const load = useCallback(async () => {
    try {
      const answer = await api<{ tokens: any[] }>("/tokens");
      setTokens(answer.tokens || []);
      setLoadError("");
    } catch (error) {
      setLoadError(errorText(error));
    } finally {
      setLoading(false);
    }
  }, [t]);

  useEffect(() => {
    void load();
  }, [load]);

  const trimmed = name.trim();
  const nameValid = trimmed.length >= 1 && trimmed.length <= 60;

  const create = async () => {
    if (!nameValid || creating) return;
    setCreating(true);
    setCreateError("");
    try {
      const answer = await api<CreatedToken>("/tokens", { name: trimmed });
      setCreated(answer);
      setName("");
      await load();
    } catch (error) {
      setCreateError(errorText(error));
    } finally {
      setCreating(false);
    }
  };

  const revoke = async (token: any) => {
    if (!window.confirm(t("assistantTokenRevokeConfirm", { name: token.name }))) {
      return;
    }
    try {
      await api(`/tokens/${encodeURIComponent(token.id)}/revoke`, {});
      await load();
    } catch (error) {
      setLoadError(errorText(error));
    }
  };

  const copy = async (key: string, value: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(key);
      window.setTimeout(() => setCopied(""), 2000);
    } catch {
      // A browser without clipboard access leaves the text selectable in place.
      setCopied("");
    }
  };

  const claudeSnippet = created
    ? `claude mcp add --transport http robot-planner ${origin}/mcp --header "Authorization: Bearer ${created.token}"`
    : "";
  const codexSnippet = created
    ? `[mcp_servers.robot_planner]\nurl = "${origin}/mcp"\nbearer_token_env_var = "ROBOT_PLANNER_TOKEN"`
    : "";

  return (
    <>
      <Card title={t("assistantTokensTitle")}>
        <Typography color="text.secondary" sx={{ mb: 2 }}>
          {t("assistantTokensHint")}
        </Typography>
        {loadError && (
          <Alert severity="error" sx={{ mb: 2 }}>
            {loadError}
          </Alert>
        )}
        {!loading && tokens.length === 0 ? (
          <Typography color="text.secondary">
            {t("assistantTokensEmpty")}
          </Typography>
        ) : (
          tokens.map((token) => (
            <div className="history-row" key={token.id}>
              <div>
                <strong>{token.name}</strong>
                <small>
                  {t("assistantTokenCreated")}:{" "}
                  {assistantTimeText(token.created_ns)} ·{" "}
                  {t("assistantTokenLastUsed")}:{" "}
                  {token.last_used_ns
                    ? assistantTimeText(token.last_used_ns)
                    : t("assistantTokenNever")}
                </small>
              </div>
              <Chip
                size="small"
                color={token.revoked ? "default" : "success"}
                label={t(
                  token.revoked ? "assistantTokenRevoked" : "assistantTokenActive",
                )}
              />
              <Button
                size="small"
                disabled={token.revoked || !ctx.online}
                onClick={() => void revoke(token)}
              >
                {t("assistantTokenRevoke")}
              </Button>
            </div>
          ))
        )}
        <Stack
          direction={{ xs: "column", sm: "row" }}
          gap={1}
          alignItems={{ xs: "stretch", sm: "flex-start" }}
          sx={{ mt: 2 }}
        >
          <TextField
            label={t("assistantTokenName")}
            value={name}
            onChange={(event) => setName(event.target.value)}
            error={name.length > 0 && !nameValid}
            helperText={
              name.length > 0 && !nameValid
                ? t("assistantTokenNameInvalid")
                : undefined
            }
            slotProps={{ htmlInput: { maxLength: 60 } }}
            sx={{ flex: 1 }}
          />
          <Button
            variant="contained"
            disabled={!nameValid || creating || !ctx.online}
            onClick={() => void create()}
            sx={{ alignSelf: { sm: "flex-start" } }}
          >
            {t("assistantTokenCreate")}
          </Button>
        </Stack>
        {createError && (
          <Alert severity="error" sx={{ mt: 2 }}>
            {createError}
          </Alert>
        )}
      </Card>

      <Dialog
        open={!!created}
        onClose={() => setCreated(null)}
        fullWidth
        maxWidth="md"
      >
        <DialogTitle>{t("assistantTokenCreateTitle")}</DialogTitle>
        <DialogContent>
          <Stack gap={2} sx={{ pt: 1 }}>
            <Alert severity="warning">{t("assistantTokenOnce")}</Alert>
            <Box>
              <Typography variant="caption" color="text.secondary">
                {t("assistantTokenLabel")}
              </Typography>
              <Stack direction="row" gap={1} alignItems="center">
                <TextField
                  fullWidth
                  value={created?.token || ""}
                  slotProps={{
                    htmlInput: {
                      readOnly: true,
                      className: "assistant-token-value",
                    },
                  }}
                />
                <Button
                  startIcon={<ContentCopy />}
                  onClick={() => void copy("token", created?.token || "")}
                >
                  {t(
                    copied === "token"
                      ? "assistantTokenCopied"
                      : "assistantTokenCopy",
                  )}
                </Button>
              </Stack>
            </Box>
            <Divider />
            <Typography variant="subtitle2">
              {t("assistantTokenClaudeTitle")}
            </Typography>
            <Typography variant="body2" color="text.secondary">
              {t("assistantTokenClaudeHint")}
            </Typography>
            <pre className="assistant-token-snippet">{claudeSnippet}</pre>
            <Button
              startIcon={<ContentCopy />}
              onClick={() => void copy("claude", claudeSnippet)}
            >
              {t(
                copied === "claude"
                  ? "assistantTokenCopied"
                  : "assistantTokenCopy",
              )}
            </Button>
            <Divider />
            <Typography variant="subtitle2">
              {t("assistantTokenCodexTitle")}
            </Typography>
            <Typography variant="body2" color="text.secondary">
              {t("assistantTokenCodexHint")}
            </Typography>
            <pre className="assistant-token-snippet">{codexSnippet}</pre>
            <Button
              startIcon={<ContentCopy />}
              onClick={() => void copy("codex", codexSnippet)}
            >
              {t(
                copied === "codex"
                  ? "assistantTokenCopied"
                  : "assistantTokenCopy",
              )}
            </Button>
            <Typography variant="body2">
              {t("assistantTokenCodexEnv")}
            </Typography>
            <Divider />
            <Typography variant="body2" color="text.secondary">
              {t("assistantTokenCa")}
            </Typography>
            <Button
              component="a"
              href="/robot-planner-ca.crt"
              download
              startIcon={<DownloadOutlined />}
              sx={{ alignSelf: "flex-start" }}
            >
              {t("assistantTokenCaDownload")}
            </Button>
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button variant="contained" onClick={() => setCreated(null)}>
            {t("close")}
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
}
