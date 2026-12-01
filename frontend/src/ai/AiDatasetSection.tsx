import { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Button,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Stack,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api } from "../api";
import { Card } from "../App";
import { ObbEditor } from "./ObbEditor";
import { cloneCorners, isCorners, type Corners } from "./obb";
import { refusalText, type AiDataset, type AiItem, type RunCommand } from "./types";

const MINIMUM_IMAGES = 4;

/**
 * The image collection of the selected part: capture at `inspect_a`, then
 * confirm or correct the boxes depth proposed.
 *
 * The stored image is already the detection region crop, so every pixel here is
 * a crop pixel and the corners go to the server unchanged.
 */
export function AiDatasetSection({
  objectId,
  cellId,
  enabled,
  runCommand,
}: {
  objectId: string;
  cellId: string;
  enabled: boolean;
  runCommand: RunCommand;
}) {
  const { t } = useTranslation();
  const [dataset, setDataset] = useState<AiDataset | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [boxes, setBoxes] = useState<Corners[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [note, setNote] = useState("");

  const load = useCallback(async () => {
    if (!objectId) {
      setDataset(null);
      return;
    }
    try {
      setDataset(await api<AiDataset>(`/ai/datasets/${encodeURIComponent(objectId)}`));
      setError("");
    } catch (failure) {
      setError(refusalText(t, failure));
    }
  }, [objectId, t]);
  useEffect(() => {
    setSelectedId("");
    setBoxes([]);
    setNote("");
    void load();
  }, [load]);

  const items = dataset?.items ?? [];
  const confirmed = items.filter((item) => item.confirmed);
  const withPart = confirmed.filter((item) => (item.boxes ?? []).length > 0);
  const background = confirmed.filter((item) => (item.boxes ?? []).length === 0);
  const waiting = items.filter((item) => !item.confirmed);
  const selectedItem = items.find((item) => item.id === selectedId) ?? null;
  const imageUrl = (itemId: string) =>
    `/api/v1/ai/datasets/${encodeURIComponent(objectId)}/images/${itemId}`;

  const capture = async () => {
    if (busy || !enabled || !objectId || !cellId) return;
    setBusy(true);
    setNote("");
    try {
      const item = await runCommand("ai.dataset.capture", {
        object_id: objectId,
        cell_profile_id: cellId,
      });
      if (item) {
        setNote(
          item.proposal_note
            ? t("aiProposalNote", {
                code: t(item.proposal_note, { defaultValue: item.proposal_note }),
              })
            : "",
        );
        await load();
        openItem(item);
      }
    } catch (failure) {
      setError(refusalText(t, failure));
    } finally {
      setBusy(false);
    }
  };
  // An item is edited through the boxes it was confirmed with; before the first
  // confirmation the proposals of the depth detector are the starting point.
  const openItem = (item: AiItem) => {
    setSelectedId(item.id);
    const stored = item.confirmed
      ? (item.boxes ?? []).map((box) => (isCorners(box) ? cloneCorners(box) : null))
      : (item.proposals ?? []).map((proposal: any) =>
          isCorners(proposal?.corners_px) ? cloneCorners(proposal.corners_px) : null,
        );
    setBoxes(stored.filter((box): box is Corners => box !== null));
    setError("");
  };
  const confirm = async (value: Corners[]) => {
    if (!selectedItem || busy) return;
    setBusy(true);
    try {
      await runCommand("ai.dataset.confirm", {
        object_id: objectId,
        item_id: selectedItem.id,
        boxes: value,
      });
      setSelectedId("");
      await load();
    } catch (failure) {
      setError(refusalText(t, failure));
    } finally {
      setBusy(false);
    }
  };
  const remove = async () => {
    if (!selectedItem || busy) return;
    if (!window.confirm(t("aiRemoveItemConfirm"))) return;
    setBusy(true);
    try {
      await runCommand("ai.dataset.remove", {
        object_id: objectId,
        item_id: selectedItem.id,
      });
      setSelectedId("");
      await load();
    } catch (failure) {
      setError(refusalText(t, failure));
    } finally {
      setBusy(false);
    }
  };
  const proposalNotice = (() => {
    if (!selectedItem) return "";
    if (selectedItem.confirmed) return "";
    const proposals = selectedItem.proposals ?? [];
    if (proposals.some((proposal: any) => proposal?.clipped)) {
      return t("aiProposalClipped");
    }
    return proposals.length ? "" : t("aiNoProposals");
  })();

  return (
    <Card
      title={t("aiDataset")}
      action={
        <Button
          variant="contained"
          disabled={!enabled || busy || !objectId || !cellId}
          onClick={() => void capture()}
        >
          {t(busy ? "aiCapturing" : "aiCapture")}
        </Button>
      }
    >
      <Stack gap={1.5}>
        <Alert severity="info">{t("aiCaptureHint")}</Alert>
        {!objectId && <Typography variant="caption">{t("aiChoosePart")}</Typography>}
        {objectId && !cellId && (
          <Typography variant="caption">{t("aiChooseCell")}</Typography>
        )}
        <Stack direction="row" gap={1} flexWrap="wrap">
          <Chip
            size="small"
            color="success"
            label={t("aiConfirmedWithPart", { count: withPart.length })}
          />
          <Chip
            size="small"
            label={t("aiConfirmedBackground", { count: background.length })}
          />
          <Chip
            size="small"
            variant="outlined"
            label={t("aiWaitingCount", { count: waiting.length })}
          />
          <Chip
            size="small"
            color={withPart.length >= MINIMUM_IMAGES ? "success" : "warning"}
            label={t("aiMinimumImages", { count: withPart.length, minimum: MINIMUM_IMAGES })}
          />
        </Stack>
        {note && <Alert severity="warning">{note}</Alert>}
        {error && (
          <Alert severity="error" onClose={() => setError("")}>
            {error}
          </Alert>
        )}
        {objectId && !items.length ? (
          <Typography color="text.secondary">{t("aiDatasetEmpty")}</Typography>
        ) : (
          <div className="ai-item-grid">
            {items.map((item) => (
              <div
                key={item.id}
                role="button"
                tabIndex={0}
                className={`ai-item ${item.id === selectedId ? "selected" : ""}`}
                onClick={() => openItem(item)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") openItem(item);
                }}
              >
                <img src={imageUrl(item.id)} alt={t("aiItem")} draggable={false} />
                <Stack direction="row" gap={0.5} flexWrap="wrap" sx={{ p: 0.5 }}>
                  <Chip
                    size="small"
                    color={item.confirmed ? "success" : "default"}
                    label={t(item.confirmed ? "aiItemConfirmed" : "aiItemWaiting")}
                  />
                  <Chip
                    size="small"
                    variant="outlined"
                    label={
                      item.confirmed && !(item.boxes ?? []).length
                        ? t("aiItemBackground")
                        : t(item.confirmed ? "aiBoxCount" : "aiProposalCount", {
                            count: (item.confirmed ? item.boxes : item.proposals)?.length ?? 0,
                          })
                    }
                  />
                </Stack>
              </div>
            ))}
          </div>
        )}
      </Stack>
      <Dialog
        open={!!selectedItem}
        onClose={() => setSelectedId("")}
        fullWidth
        maxWidth="md"
      >
        <DialogTitle>{t("aiEditorTitle")}</DialogTitle>
        <DialogContent>
          {selectedItem && (
            <Stack gap={1.5} sx={{ pt: 1 }}>
              <Typography variant="caption" color="text.secondary">
                {t("aiCropSize", {
                  width: selectedItem.size_px?.[0] ?? 0,
                  height: selectedItem.size_px?.[1] ?? 0,
                })}
              </Typography>
              {proposalNotice && <Alert severity="warning">{proposalNotice}</Alert>}
              {error && (
                <Alert severity="error" onClose={() => setError("")}>
                  {error}
                </Alert>
              )}
              <ObbEditor
                src={imageUrl(selectedItem.id)}
                width={selectedItem.size_px?.[0] || 1}
                height={selectedItem.size_px?.[1] || 1}
                boxes={boxes}
                onChange={setBoxes}
                disabled={!enabled || busy}
              />
            </Stack>
          )}
        </DialogContent>
        <DialogActions>
          <Button color="error" disabled={!enabled || busy} onClick={() => void remove()}>
            {t("aiRemoveItem")}
          </Button>
          <Button onClick={() => setSelectedId("")}>{t("close")}</Button>
          <Button disabled={!enabled || busy} onClick={() => void confirm([])}>
            {t("aiNoPart")}
          </Button>
          <Button
            variant="contained"
            disabled={!enabled || busy}
            onClick={() => void confirm(boxes)}
          >
            {t("aiConfirm")}
          </Button>
        </DialogActions>
      </Dialog>
    </Card>
  );
}
