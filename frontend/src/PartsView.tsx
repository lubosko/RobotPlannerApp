import { useRef, useState } from "react";
import {
  Alert,
  Button,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import { useTranslation } from "react-i18next";
import { api } from "./api";
import { Card, PageTitle, VectorFields, type Context } from "./App";
import { InfographicHelp } from "./infographics/Infographic";
import { metresFromMm } from "./units";

// The values saved by the measurement dialog (T-051), all in millimetres.
type MeasurementLimits = { footprint: number; height: number; score: number };

// The outline polygon of one candidate in image pixels, the same shape the
// region picker draws (T-049): the fitted rectangle, or the axis-aligned box
// when an older server sends no outline.
function outlinePoints(outline: unknown, bbox: unknown): string | null {
  if (
    Array.isArray(outline) &&
    outline.length === 4 &&
    outline.every(
      (corner) =>
        Array.isArray(corner) &&
        corner.length === 2 &&
        corner.every((value) => Number.isFinite(Number(value))),
    )
  ) {
    return outline
      .map((corner) => `${Number(corner[0])},${Number(corner[1])}`)
      .join(" ");
  }
  if (Array.isArray(bbox) && bbox.length === 4) {
    const [x, y, width, height] = bbox.map(Number);
    return `${x},${y} ${x + width},${y} ${x + width},${y + height} ${x},${y + height}`;
  }
  return null;
}

// A measurement value as text; null and NaN are an honest dash, never a zero.
function reading(value: unknown, digits = 1): string {
  const number = Number(value);
  if (value === null || value === undefined || !Number.isFinite(number)) {
    return "–";
  }
  return number.toFixed(digits);
}

// The band the profile uses now, as the candidate record reports it.
function bandText(candidate: any): string {
  const band = candidate?.size_band_footprint_mm;
  if (!Array.isArray(band) || band.length !== 2) return "–";
  return `${reading(band[0][0])}–${reading(band[0][1])} × ${reading(band[1][0])}–${reading(band[1][1])}`;
}

// The first taught sample on a part card, cropped to its ROI. The image is the
// asset endpoint of the sample and the crop is CSS only: the picture is scaled
// up by the inverse of the region so that the region fills the fixed window.
// Without a sample, or with an unusable one, the window shows a placeholder.
function PartThumbnail({ sample }: { sample: any }) {
  const { t } = useTranslation();
  const roi =
    Array.isArray(sample?.roi) && sample.roi.length === 4
      ? sample.roi.map(Number)
      : null;
  const usable =
    !!sample?.asset_id &&
    !!roi &&
    roi.every((value: number) => Number.isFinite(value)) &&
    roi[2] > 0 &&
    roi[3] > 0;
  if (!usable || !roi || !sample?.asset_id)
    return (
      <div className="part-thumbnail part-thumbnail-empty">
        {t("partSampleNone")}
      </div>
    );
  return (
    <div className="part-thumbnail">
      <img
        src={`/api/v1/assets/${sample.asset_id}`}
        alt={t("sample")}
        className="part-thumbnail-image"
        style={{
          width: `${100 / roi[2]}%`,
          height: `${100 / roi[3]}%`,
          left: `${(-roi[0] / roi[2]) * 100}%`,
          top: `${(-roi[1] / roi[3]) * 100}%`,
        }}
      />
    </div>
  );
}

export function PartsView({ ctx }: { ctx: Context }) {
  const { t } = useTranslation();
  const [capturing, setCapturing] = useState(false);
  const [draft, setDraft] = useState<any>(null),
    [asset, setAsset] = useState<any>(null),
    [roi, setRoi] = useState([0.25, 0.2, 0.5, 0.6]),
    [error, setError] = useState(""),
    [test, setTest] = useState<any>(null),
    [result, setResult] = useState<any>(null),
    [manip, setManip] = useState<any>(null),
    [deletePart, setDeletePart] = useState<any>(null),
    // Limits from measurement (T-051): the captures the operator showed, the
    // labels of their candidates and the last evaluation of the server.
    [measure, setMeasure] = useState<any>(null),
    [measureAssets, setMeasureAssets] = useState<any[]>([]),
    [measureCells, setMeasureCells] = useState<any[]>([]),
    [measureCell, setMeasureCell] = useState(""),
    [measureLabels, setMeasureLabels] = useState<
      Record<string, Record<string, string>>
    >({}),
    [measureResult, setMeasureResult] = useState<any>(null),
    [measureStale, setMeasureStale] = useState(false),
    [measureLimits, setMeasureLimits] = useState<MeasurementLimits>({
      footprint: 4,
      height: 4,
      score: 0.85,
    }),
    [measuring, setMeasuring] = useState(false),
    [measureError, setMeasureError] = useState("");
  const anchor = useRef<number[] | null>(null);
  const enabled =
    ctx.online && ctx.state.control?.owned && ctx.user.role === "technician";
  const accessNotice = !enabled && (
    <Alert severity="warning" action={ctx.online && ctx.user.role === "technician" && !ctx.state.control && <Button onClick={() => ctx.command("control.acquire")}>{t("takeControl")}</Button>}>
      {t(!ctx.online ? "offline" : ctx.user.role !== "technician" ? "techRequired" : "controlRequired")}
    </Alert>
  );
  const capture = async (file?: File, source = "camera") => {
    if (capturing) return;
    setCapturing(true);
    setAsset(null);
    setError("");
    try {
      const form = new FormData();
      if (file) form.append("file", file);
      setAsset(
        await api(
          file ? "/teaching/upload" : `/teaching/capture?source=${source}`,
          file ? form : {},
        ),
      );
      setError("");
      setResult(null);
    } catch (e) {
      setError(t((e as Error).message, { defaultValue: (e as Error).message }));
    } finally {
      setCapturing(false);
    }
  };
  const point = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return [
      Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)),
      Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)),
    ];
  };
  // Limits from measurement (T-051). The operator captures real parts, marks
  // the candidates, and the server says what the classic method measured next
  // to the limits the profile uses now. Nothing here moves the robot.
  const openMeasurement = async (part: any) => {
    setMeasure(part);
    setMeasureAssets([]);
    setMeasureLabels({});
    setMeasureResult(null);
    setMeasureStale(false);
    setMeasureError("");
    setAsset(null);
    const dimensions = Array.isArray(part.dimensions_mm)
      ? part.dimensions_mm.map(Number)
      : [40, 40, 20];
    const fixedFootprint = Math.max(
      5,
      0.15 * Math.max(dimensions[0] || 0, dimensions[1] || 0),
    );
    const fixedHeight = Math.max(4, 0.15 * (dimensions[2] || 0));
    setMeasureLimits({
      footprint: Math.round(
        Number(part.size_tolerance_mm?.footprint ?? fixedFootprint) * 10,
      ) / 10,
      height:
        Math.round(
          Number(part.size_tolerance_mm?.height ?? fixedHeight) * 10,
        ) / 10,
      score: Number(part.confidence_min ?? 0.85),
    });
    try {
      const values = await api("/profiles/cells");
      const cells = Array.isArray(values) ? values : [];
      setMeasureCells(cells);
      const linked = cells.find(
        (cell: any) => cell.id === ctx.state.workstation?.cell_profile_id,
      );
      setMeasureCell(linked?.id || (cells.length === 1 ? cells[0].id : ""));
      if (!cells.length) setMeasureError(t("measureNoCell"));
    } catch (e) {
      setMeasureCells([]);
      setMeasureError(t((e as Error).message, { defaultValue: (e as Error).message }));
    }
  };
  const captureMeasurement = async () => {
    if (measuring) return;
    setMeasuring(true);
    setMeasureError("");
    try {
      const captured = await api("/teaching/capture?source=camera", {});
      setMeasureAssets((previous) => [...previous, captured].slice(0, 10));
      // A new capture has no measured candidates until the server evaluates
      // again; the old result would be presented as if it held this image.
      setMeasureResult(null);
      setMeasureStale(false);
    } catch (e) {
      setMeasureError(
        t((e as Error).message, { defaultValue: (e as Error).message }),
      );
    } finally {
      setMeasuring(false);
    }
  };
  const cycleMeasurementLabel = (assetId: string, candidateId: string) => {
    const current = measureLabels[assetId]?.[candidateId];
    const next =
      current === undefined ? "part" : current === "part" ? "not_part" : undefined;
    setMeasureLabels((previous) => {
      const labels = { ...(previous[assetId] || {}) };
      if (next) labels[candidateId] = next;
      else delete labels[candidateId];
      return { ...previous, [assetId]: labels };
    });
    setMeasureStale(true);
  };
  const evaluateMeasurement = async () => {
    if (!measure || !measureAssets.length || !measureCell || measuring) return;
    setMeasuring(true);
    setMeasureError("");
    const response = await ctx.command("objects.measure_limits", {
      object_id: measure.id,
      revision: measure.revision,
      cell_profile_id: measureCell,
      asset_ids: measureAssets.map((capture) => capture.asset_id),
      labels: measureLabels,
    });
    if (response) {
      setMeasureResult(response);
      setMeasureStale(false);
      const suggested = response.suggestion?.suggested || {};
      const footprint = Number(suggested.footprint_mm);
      const height = Number(suggested.height_mm);
      const score = Number(suggested.score_min);
      setMeasureLimits((previous) => ({
        footprint: Number.isFinite(footprint) ? footprint : previous.footprint,
        height: Number.isFinite(height) ? height : previous.height,
        score: Number.isFinite(score) ? score : previous.score,
      }));
    }
    setMeasuring(false);
  };
  const saveMeasurement = async () => {
    if (!measure || !measureResult) return;
    const footprint = Number(measureLimits.footprint);
    const height = Number(measureLimits.height);
    const score = Number(measureLimits.score);
    if (
      !Number.isFinite(footprint) ||
      footprint < 1 ||
      footprint > 50 ||
      !Number.isFinite(height) ||
      height < 1 ||
      height > 50 ||
      !Number.isFinite(score) ||
      score < 0.5 ||
      score > 1
    ) {
      setMeasureError(t("measureInvalidLimits"));
      return;
    }
    setMeasureError("");
    const suggestion = measureResult.suggestion || {};
    const saved = await ctx.command("profiles.save", {
      ...measure,
      kind: "objects",
      base_revision: measure.revision,
      confidence_min: score,
      size_tolerance_mm: { footprint, height },
      limits_source: {
        measured_ns: measureResult.measured_ns,
        asset_ids: measureResult.asset_ids,
        part_count: Number(suggestion.part_count) || 0,
        not_part_count: Number(suggestion.not_part_count) || 0,
      },
    });
    if (saved) {
      setMeasure(null);
      setMeasureResult(null);
    }
  };
  const imageEditor = (
    <>
      <Stack direction="row" gap={1} sx={{ my: 2 }}>
        <Button variant="contained" disabled={!enabled || capturing} onClick={() => capture()}>{t(capturing ? "capturingCamera" : "captureCamera")}</Button>
        <Button disabled={!enabled || capturing} onClick={() => capture(undefined, "synthetic")}>{t("generateSynthetic")}</Button>
        <Button component="label" disabled={!enabled || capturing}>
          {t("upload")}
          <input
            hidden
            type="file"
            accept="image/png,image/jpeg"
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.currentTarget.value = "";
              if (file) void capture(file);
            }}
          />
        </Button>
      </Stack>
      {asset && (
        <>
          <Typography variant="caption">
            {t(asset.depth_available ? "cameraDepth" : "noDepth")} · {asset.source} · {asset.asset_id} · {new Date((asset.captured_time_ns || 0) / 1_000_000).toLocaleString()} · {t("selectHint")}
          </Typography>
          <div
            style={{ position: "relative", touchAction: "none", maxWidth: 640 }}
            onPointerDown={(e) => {
              anchor.current = point(e);
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            onPointerMove={(e) => {
              if (anchor.current) {
                const p = point(e),
                  a = anchor.current;
                setRoi([
                  Math.min(a[0], p[0]),
                  Math.min(a[1], p[1]),
                  Math.max(0.001, Math.abs(p[0] - a[0])),
                  Math.max(0.001, Math.abs(p[1] - a[1])),
                ]);
              }
            }}
            onPointerUp={() => {
              anchor.current = null;
            }}
            onPointerCancel={() => {
              anchor.current = null;
            }}
          >
            <img
              src={asset.url}
              draggable={false}
              alt={t("sample")}
              style={{ display: "block", width: "100%" }}
            />
            <div
              style={{
                position: "absolute",
                pointerEvents: "none",
                border: "2px solid #00c48c",
                background: "#00c48c22",
                left: `${roi[0] * 100}%`,
                top: `${roi[1] * 100}%`,
                width: `${roi[2] * 100}%`,
                height: `${roi[3] * 100}%`,
              }}
            />
          </div>
          {asset.depth_available && <>
            <Alert severity="info">{t("depthUnaligned")}</Alert>
            <img src={asset.depth_preview_url} alt={t("depthPreview")} style={{ width: "100%", maxWidth: 424 }} />
          </>}
        </>
      )}
    </>
  );
  return (
    <>
      <PageTitle
        title={t("profiles")}
        subtitle={t("profilesHint")}
        action={
          <Stack direction="row" gap={1} alignItems="center">
            <InfographicHelp names={["page-parts"]} />
            <Button
              variant="contained"
              disabled={!enabled}
              onClick={() => {
                setDraft({
                  name: "",
                  dimensions_mm: [40, 40, 20],
                  tolerances_mm: [2, 2, 1],
                  orientations: "flat",
                  confidence_min: 0.85,
                  samples: [],
                });
                setAsset(null);
                setError("");
              }}
            >
              {t("teach")}
            </Button>
          </Stack>
        }
      />
      <Alert severity="info" sx={{ mb: 3 }}>
        {t("physicalWarning")}
      </Alert>
      {accessNotice}
      {error && (
        <Alert severity="error" onClose={() => setError("")}>
          {error}
        </Alert>
      )}
      {ctx.objects.map((o) => (
        <Card key={o.id} title={o.name}>
          <div className="part-card-body">
            <div className="part-card-main">
              <Stack direction="row" gap={1} flexWrap="wrap">
                <Chip label={`${t("revision")} ${o.revision}`} />
                <Chip label={t(o.status)} />
                <Typography>{o.dimensions_mm.join(" × ")} mm</Typography>
                <Button
                  disabled={!enabled}
                  onClick={() => {
                    setDraft({ ...o, base_revision: o.revision });
                    setAsset(null);
                  }}
                >
                  {t("edit")}
                </Button>
                <Button
                  disabled={!enabled}
                  onClick={() => {
                    setTest(o);
                    setAsset(null);
                    setResult(null);
                  }}
                >
                  {t("test")}
                </Button>
                <Button
                  disabled={!enabled || !o.samples?.length}
                  onClick={() => void openMeasurement(o)}
                >
                  {t("measureLimits")}
                </Button>
                <Button
                  disabled={!enabled || o.status !== "verified"}
                  onClick={() =>
                    setManip({
                      name: o.name,
                      object_id: o.id,
                      object_revision: o.revision,
                      // The dialog works in millimetres; the profile is saved in
                      // metres in the save handler.
                      grasp_mm: [0, 0, 0],
                      orientation_xyzw: [0, 0, 0, 1],
                      approach_mm: 100,
                    })
                  }
                >
                  {t("newManipulation")}
                </Button>
                {o.status !== "verified" && (
                  <Typography variant="caption" color="warning.main">
                    {t("manipulationNeedsVerifiedPart")}
                  </Typography>
                )}
                <Button
                  color="warning"
                  disabled={!enabled || ctx.state.busy}
                  onClick={() =>
                    ctx.command("profiles.archive", { kind: "objects", id: o.id })
                  }
                >
                  {t("archive")}
                </Button>
              </Stack>
              {ctx.manipulations
                .filter((m) => m.object_id === o.id)
                .map((m) => {
                  const workstationChanged =
                    m.workstation_id !== ctx.state.workstation.id ||
                    m.workstation_revision !== ctx.state.workstation.revision;
                  // The part was verified as a newer revision than the one this
                  // manipulation was made from; the update moves it there too.
                  const partChanged =
                    o.status === "verified" && m.object_revision !== o.revision;
                  const updateRequired = workstationChanged || partChanged;
                  return (
                    <Stack
                      direction="row"
                      gap={1}
                      alignItems="center"
                      key={m.id}
                      sx={{ mt: 2 }}
                      flexWrap="wrap"
                    >
                      <Typography>
                        {m.name} · r{m.revision} · {m.tool}
                      </Typography>
                      <Chip label={t(m.status)} />
                      {workstationChanged && (
                        <Chip
                          color="warning"
                          label={t("workstationUpdateRequired")}
                        />
                      )}
                      {partChanged && (
                        <Chip
                          color="warning"
                          label={t("partUpdateRequired", {
                            from: m.object_revision,
                            to: o.revision,
                          })}
                        />
                      )}
                      <Button
                        disabled={!enabled}
                        onClick={async () => {
                          if (updateRequired) {
                            await ctx.command("profiles.rebase", {
                              id: m.id,
                              revision: m.revision,
                              workstation_id: ctx.state.workstation.id,
                              workstation_revision: ctx.state.workstation.revision,
                            });
                            return;
                          }
                          const response = await ctx.command("profiles.test", {
                            kind: "manipulations",
                            id: m.id,
                            revision: m.revision,
                          });
                          if (response?.passed) ctx.navigate("workstation");
                        }}
                      >
                        {t(
                          workstationChanged
                            ? "updateForWorkstation"
                            : partChanged
                              ? "updateForPart"
                              : "validateManipulation",
                        )}
                      </Button>
                    </Stack>
                  );
                })}
            </div>
            <PartThumbnail sample={o.samples?.[0]} />
          </div>
        </Card>
      ))}
      <Dialog
        open={!!draft}
        onClose={() => setDraft(null)}
        fullWidth
        maxWidth="md"
      >
        <DialogTitle>{t("teach")}</DialogTitle>
        <DialogContent>
          {draft && (
            <Stack gap={2}>
              {accessNotice}
              <Alert severity="info">{t("teachingSteps")}</Alert>
              {error && <Alert severity="error" onClose={() => setError("")}>{error}</Alert>}
              <TextField
                label={t("name")}
                value={draft.name}
                onChange={(e) => setDraft({ ...draft, name: e.target.value })}
              />
              {imageEditor}
              {asset && <Alert severity="info">{t("referencePending")}</Alert>}
              <Button
                variant="contained"
                disabled={!asset || draft.samples.length >= 12}
                onClick={() => {
                  if (roi[2] < .03 || roi[3] < .03) {
                    setError(t("selectionTooSmall"));
                    return;
                  }
                  setError("");
                  setDraft({
                    ...draft,
                    samples: [
                      ...draft.samples,
                      {
                        asset_id: asset.asset_id,
                        roi: [...roi],
                        source: asset.source,
                        captured_time_ns: asset.captured_time_ns,
                      },
                    ],
                  });
                  setAsset(null);
                }}
              >
                {t("addSample")} ({draft.samples.length}/12)
              </Button>
              <Stack direction="row" flexWrap="wrap" gap={1}>
                {draft.samples.map((s: any, i: number) => (
                  <Stack key={`${s.asset_id}-${i}`} alignItems="center" gap={0.5}>
                    <img
                      src={`/api/v1/assets/${s.asset_id}`}
                      alt={`${t("sample")} ${i + 1}`}
                      style={{ width: 112, height: 84, objectFit: "cover", borderRadius: 8 }}
                    />
                    <Chip
                      label={`${t("sample")} ${i + 1} · ${s.source || "stored"}`}
                      onDelete={() =>
                        setDraft({
                          ...draft,
                          samples: draft.samples.filter(
                            (_: any, j: number) => j !== i,
                          ),
                        })
                      }
                    />
                  </Stack>
                ))}
              </Stack>
              <Typography variant="body2" color="text.secondary">
                {t("partSizeNote")}
              </Typography>
              <VectorFields
                label={t("dimensions")}
                value={draft.dimensions_mm}
                onChange={(dimensions_mm) =>
                  setDraft({ ...draft, dimensions_mm })
                }
              />
              <VectorFields
                label={t("tolerances")}
                value={draft.tolerances_mm}
                onChange={(tolerances_mm) =>
                  setDraft({ ...draft, tolerances_mm })
                }
              />
              <TextField
                select
                label={t("orientation")}
                value={draft.orientations}
                onChange={(e) =>
                  setDraft({ ...draft, orientations: e.target.value })
                }
              >
                {["flat", "flat_rotated"].map((v) => (
                  <MenuItem key={v} value={v}>
                    {t(v)}
                  </MenuItem>
                ))}
              </TextField>
              <TextField
                type="number"
                label={t("threshold")}
                value={draft.confidence_min}
                onChange={(e) =>
                  setDraft({ ...draft, confidence_min: Number(e.target.value) })
                }
              />
            </Stack>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDraft(null)}>{t("close")}</Button>
          <Button
            disabled={!enabled}
            onClick={async () => {
              if (!draft.name.trim()) { setError(t("partNameRequired")); return; }
              if (!draft.samples.length) { setError(t("referenceRequired")); return; }
              setError("");
              if (
                await ctx.command("profiles.save", {
                  ...draft,
                  kind: "objects",
                })
              )
                setDraft(null);
            }}
          >
            {t("save")}
          </Button>
        </DialogActions>
      </Dialog>
      {ctx.archivedObjects.length > 0 && (
        <Card title={t("archivedParts")}>
          <Stack gap={1}>
            {ctx.archivedObjects.map((part) => (
              <Stack key={part.id} direction="row" gap={1} alignItems="center">
                <Typography sx={{ flex: 1 }}>
                  {part.name} · {t("revision")} {part.revision}
                </Typography>
                <Button
                  disabled={!enabled || ctx.state.busy}
                  onClick={() =>
                    ctx.command("profiles.restore", { kind: "objects", id: part.id })
                  }
                >
                  {t("restore")}
                </Button>
                <Button
                  color="error"
                  disabled={!enabled || ctx.state.busy}
                  onClick={() => setDeletePart(part)}
                >
                  {t("deletePermanently")}
                </Button>
              </Stack>
            ))}
          </Stack>
        </Card>
      )}
      <Dialog open={!!deletePart} onClose={() => setDeletePart(null)}>
        <DialogTitle>{t("deleteArchivedPart")}</DialogTitle>
        <DialogContent>
          <Alert severity="error">
            {t("deleteArchivedPartWarning", { name: deletePart?.name })}
          </Alert>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDeletePart(null)}>{t("close")}</Button>
          <Button
            color="error"
            variant="contained"
            disabled={!enabled || ctx.state.busy}
            onClick={async () => {
              if (
                await ctx.command("profiles.delete_archived", {
                  kind: "objects",
                  id: deletePart.id,
                })
              ) {
                setDeletePart(null);
              }
            }}
          >
            {t("deletePermanently")}
          </Button>
        </DialogActions>
      </Dialog>
      <Dialog
        open={!!test}
        onClose={() => setTest(null)}
        fullWidth
        maxWidth="md"
      >
        <DialogTitle>
          {t("test")} · {test?.name}
        </DialogTitle>
        <DialogContent>
          {error && <Alert severity="error">{error}</Alert>}
          {imageEditor}
          {result && (
            <Alert severity={result.passed ? "success" : "warning"}>
              {t(result.passed ? "testPass" : "testFail")}{" "}
              {result.score?.toFixed(3)}
            </Alert>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setTest(null)}>{t("close")}</Button>
          <Button
            disabled={!asset || !enabled || !!result?.passed}
            onClick={async () =>
              setResult(
                await ctx.command("profiles.test", {
                  kind: "objects",
                  id: test.id,
                  revision: test.revision,
                  asset_id: asset.asset_id,
                  roi,
                }),
              )
            }
          >
            {t("runTest")}
          </Button>
        </DialogActions>
      </Dialog>
      <Dialog
        open={!!measure}
        onClose={() => setMeasure(null)}
        fullWidth
        maxWidth="md"
      >
        <DialogTitle>
          {t("measureLimitsTitle", { name: measure?.name || "" })}
        </DialogTitle>
        <DialogContent>
          {measure && (
            <Stack gap={2} sx={{ pt: 1 }}>
              <Alert severity="info">{t("measureLimitsHint")}</Alert>
              {measureError && (
                <Alert severity="error" onClose={() => setMeasureError("")}>
                  {measureError}
                </Alert>
              )}
              <TextField
                select
                label={t("measureCell")}
                value={measureCell}
                onChange={(e) => {
                  setMeasureCell(e.target.value);
                  // The detection region belongs to the cell; another cell
                  // makes the measured candidates belong to another question.
                  setMeasureResult(null);
                  setMeasureStale(false);
                }}
                sx={{ maxWidth: 420 }}
              >
                {measureCells.map((cell: any) => (
                  <MenuItem key={cell.id} value={cell.id}>
                    {cell.name} · {t("revision")} {cell.revision}
                  </MenuItem>
                ))}
              </TextField>
              <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">
                <Button
                  variant="contained"
                  disabled={!enabled || measuring || measureAssets.length >= 10}
                  onClick={() => void captureMeasurement()}
                >
                  {t(measuring ? "measureCapturing" : "measureCapture")}
                </Button>
                <Typography variant="caption" color="text.secondary">
                  {t("measureCaptures", { count: measureAssets.length })}
                </Typography>
              </Stack>
              <Typography variant="caption" color="text.secondary">
                {t("measureClickHint")}
              </Typography>
              {!measureAssets.length && (
                <Alert severity="info">{t("measureNoCaptures")}</Alert>
              )}
              {!measureResult && measureAssets.length > 0 && (
                <Stack direction="row" gap={1} flexWrap="wrap">
                  {measureAssets.map((capture: any) => (
                    <Stack key={capture.asset_id} alignItems="center" gap={0.5}>
                      <img
                        src={capture.url || `/api/v1/assets/${capture.asset_id}`}
                        alt={t("measureCaptureAlt", { id: capture.asset_id })}
                        style={{
                          width: 160,
                          height: 90,
                          objectFit: "cover",
                          borderRadius: 8,
                        }}
                      />
                      <Button
                        size="small"
                        color="error"
                        onClick={() => {
                          setMeasureAssets((previous) =>
                            previous.filter(
                              (value: any) => value.asset_id !== capture.asset_id,
                            ),
                          );
                          setMeasureResult(null);
                          setMeasureStale(false);
                        }}
                      >
                        {t("measureRemove")}
                      </Button>
                    </Stack>
                  ))}
                </Stack>
              )}
              <div>
                <Button
                  variant="contained"
                  disabled={
                    !enabled || measuring || !measureAssets.length || !measureCell
                  }
                  onClick={() => void evaluateMeasurement()}
                >
                  {t(measuring ? "measureEvaluating" : "measureEvaluate")}
                </Button>
              </div>
              {measureResult && (
                <Stack gap={2}>
                  {(measureResult.assets || []).map((assetResult: any) => {
                    const width = Number(assetResult.image_width) || 0;
                    const height = Number(assetResult.image_height) || 0;
                    const candidates: any[] = Array.isArray(assetResult.candidates)
                      ? assetResult.candidates
                      : [];
                    return (
                      <Stack key={assetResult.asset_id} gap={1}>
                        <Typography variant="subtitle2">
                          {t("measureAssetTitle", {
                            id: assetResult.asset_id,
                            count: candidates.length,
                          })}
                        </Typography>
                        {assetResult.error && (
                          <Alert severity="warning">
                            {t("measureAssetFailed", {
                              error: t(assetResult.error, {
                                defaultValue: assetResult.error,
                              }),
                            })}
                          </Alert>
                        )}
                        {!assetResult.error && (
                          <div
                            style={{
                              position: "relative",
                              maxWidth: 560,
                              background: "#e7ecef",
                              borderRadius: 8,
                              overflow: "hidden",
                            }}
                          >
                            <img
                              src={`/api/v1/assets/${assetResult.asset_id}`}
                              alt={t("measureCaptureAlt", {
                                id: assetResult.asset_id,
                              })}
                              style={{ display: "block", width: "100%" }}
                            />
                            {width > 0 && height > 0 && (
                              <svg
                                viewBox={`0 0 ${width} ${height}`}
                                preserveAspectRatio="none"
                                aria-hidden="true"
                                style={{
                                  position: "absolute",
                                  inset: 0,
                                  width: "100%",
                                  height: "100%",
                                  pointerEvents: "none",
                                }}
                              >
                                {candidates.map((candidate: any) => {
                                  const points = outlinePoints(
                                    candidate.outline_px,
                                    candidate.bbox_px,
                                  );
                                  if (!points) return null;
                                  return (
                                    <polygon
                                      key={`outline-${candidate.candidate_id}`}
                                      points={points}
                                      fill="rgba(44, 127, 184, 0.14)"
                                      stroke="#2c7fb8"
                                      strokeWidth={2}
                                      vectorEffect="non-scaling-stroke"
                                    />
                                  );
                                })}
                              </svg>
                            )}
                            {width > 0 &&
                              height > 0 &&
                              candidates.map((candidate: any, index: number) => {
                                const bbox =
                                  Array.isArray(candidate.bbox_px) &&
                                  candidate.bbox_px.length === 4
                                    ? candidate.bbox_px.map(Number)
                                    : null;
                                const left = bbox
                                  ? ((bbox[0] + bbox[2] / 2) / width) * 100
                                  : 50;
                                const top = bbox
                                  ? ((bbox[1] + bbox[3] / 2) / height) * 100
                                  : 50;
                                const label =
                                  measureLabels[assetResult.asset_id]?.[
                                    candidate.candidate_id
                                  ];
                                return (
                                  <button
                                    key={`marker-${candidate.candidate_id}`}
                                    type="button"
                                    title={t("measureCandidate", {
                                      index: index + 1,
                                    })}
                                    onClick={() =>
                                      cycleMeasurementLabel(
                                        assetResult.asset_id,
                                        candidate.candidate_id,
                                      )
                                    }
                                    style={{
                                      position: "absolute",
                                      left: `${left}%`,
                                      top: `${top}%`,
                                      transform: "translate(-50%, -50%)",
                                      minWidth: 24,
                                      height: 24,
                                      padding: 0,
                                      borderRadius: 12,
                                      border: "2px solid #ffffff",
                                      background:
                                        label === "part"
                                          ? "#2e7d32"
                                          : label === "not_part"
                                            ? "#c62828"
                                            : "#607d8b",
                                      color: "#ffffff",
                                      fontSize: 11,
                                      fontWeight: 700,
                                      cursor: "pointer",
                                    }}
                                  >
                                    {index + 1}
                                  </button>
                                );
                              })}
                          </div>
                        )}
                        {candidates.map((candidate: any, index: number) => {
                          const label =
                            measureLabels[assetResult.asset_id]?.[
                              candidate.candidate_id
                            ];
                          const verdictColor =
                            candidate.verdict === "match"
                              ? "success.main"
                              : candidate.verdict === "uncertain"
                                ? "warning.main"
                                : "error.main";
                          return (
                            <Stack
                              key={candidate.candidate_id}
                              gap={0.5}
                              onClick={() =>
                                cycleMeasurementLabel(
                                  assetResult.asset_id,
                                  candidate.candidate_id,
                                )
                              }
                              sx={{
                                cursor: "pointer",
                                border: 1,
                                borderColor: "divider",
                                borderRadius: 1,
                                p: 1,
                              }}
                            >
                              <Stack direction="row" gap={1} flexWrap="wrap">
                                <Chip
                                  size="small"
                                  label={`${t("measureCandidate", {
                                    index: index + 1,
                                  })} · ${t(
                                    label === "part"
                                      ? "measurePart"
                                      : label === "not_part"
                                        ? "measureNotPart"
                                        : "measureUnlabelled",
                                  )}`}
                                  sx={
                                    label === "part"
                                      ? { bgcolor: "#2e7d32", color: "#fff" }
                                      : label === "not_part"
                                        ? { bgcolor: "#c62828", color: "#fff" }
                                        : undefined
                                  }
                                />
                                <Chip
                                  size="small"
                                  color={
                                    candidate.verdict === "match"
                                      ? "success"
                                      : candidate.verdict === "uncertain"
                                        ? "warning"
                                        : "error"
                                  }
                                  label={t(
                                    candidate.verdict === "match"
                                      ? "measureOk"
                                      : "measureNg",
                                  )}
                                />
                              </Stack>
                              <Typography variant="body2" color={verdictColor}>
                                {t("measureMeasured")}:{" "}
                                {reading(candidate.footprint_mm?.[0])} ×{" "}
                                {reading(candidate.footprint_mm?.[1])} mm · Ø{" "}
                                {reading(candidate.footprint_diameter_mm)} mm ·{" "}
                                {t("measureHeight")}{" "}
                                {reading(candidate.dimensions_mm?.[2])} mm ·{" "}
                                {t("measureScore")} {reading(candidate.score, 3)}
                              </Typography>
                              <Typography
                                variant="caption"
                                color="text.secondary"
                              >
                                {t("measureBand")}: {bandText(candidate)} mm · Ø{" "}
                                {reading(candidate.size_band_disc_mm?.[0])}–
                                {reading(candidate.size_band_disc_mm?.[1])} mm ·{" "}
                                {t("measureHeight")}{" "}
                                {reading(candidate.size_band_height_mm?.[0])}–
                                {reading(candidate.size_band_height_mm?.[1])} mm ·{" "}
                                {t("measureThresholdShort", {
                                  value: reading(measure.confidence_min, 2),
                                })}
                              </Typography>
                            </Stack>
                          );
                        })}
                      </Stack>
                    );
                  })}
                  {(() => {
                    const suggestion = measureResult.suggestion || {};
                    const sizeRows: [string, any][] = [
                      [
                        "measureFootprintShort",
                        suggestion.measures?.footprint_short_mm,
                      ],
                      [
                        "measureFootprintLong",
                        suggestion.measures?.footprint_long_mm,
                      ],
                      ["measureDisc", suggestion.measures?.disc_mm],
                      ["measureHeight", suggestion.measures?.height_mm],
                    ];
                    const footprint = suggestion.footprint;
                    const score = suggestion.score;
                    return (
                      <Stack gap={1}>
                        <Typography variant="subtitle2">
                          {t("measureResult")}
                        </Typography>
                        {!suggestion.enough_parts && (
                          <Alert severity="warning">
                            {t("measureFewParts", {
                              count: suggestion.part_count ?? 0,
                            })}
                          </Alert>
                        )}
                        {sizeRows.map(
                          ([key, row]) =>
                            row && (
                              <Stack key={key} gap={0.25}>
                                <Typography variant="body2">
                                  {t(key)}:{" "}
                                  {t("measureCurrentValue", {
                                    value: `${reading(row.current_mm)} mm`,
                                  })}{" "}
                                  →{" "}
                                  {row.suggested_mm === null ||
                                  row.suggested_mm === undefined
                                    ? t("measureNoSuggestion")
                                    : `${reading(row.suggested_mm)} mm`}
                                </Typography>
                                {row.suggested_mm !== null &&
                                  row.suggested_mm !== undefined && (
                                    <Typography
                                      variant="caption"
                                      color="text.secondary"
                                    >
                                      {t("measureAcceptCounts", {
                                        parts: row.accepted_parts ?? 0,
                                        labelledParts:
                                          suggestion.part_count ?? 0,
                                        notParts: row.accepted_not_parts ?? 0,
                                        labelledNotParts:
                                          suggestion.not_part_count ?? 0,
                                      })}
                                    </Typography>
                                  )}
                                {!row.separable &&
                                  (row.measured_parts ?? 0) > 0 && (
                                    <Typography
                                      variant="caption"
                                      color="warning.main"
                                    >
                                      {t("measureNotSeparable", {
                                        measure: t(key),
                                      })}
                                    </Typography>
                                  )}
                              </Stack>
                            ),
                        )}
                        {footprint && (
                          <Typography variant="body2">
                            {t("measureFootprint")}:{" "}
                            {t("measureCurrentValue", {
                              value: `${reading(footprint.current_mm)} mm`,
                            })}{" "}
                            →{" "}
                            {footprint.suggested_mm === null ||
                            footprint.suggested_mm === undefined
                              ? t("measureNoSuggestion")
                              : `${reading(footprint.suggested_mm)} mm`}
                          </Typography>
                        )}
                        {score && (
                          <Stack gap={0.25}>
                            <Typography variant="body2">
                              {t("measureScore")}:{" "}
                              {t("measureCurrentValue", {
                                value: reading(score.current, 2),
                              })}{" "}
                              →{" "}
                              {score.suggested === null ||
                              score.suggested === undefined
                                ? t("measureNoSuggestion")
                                : reading(score.suggested, 2)}
                            </Typography>
                            {score.suggested !== null &&
                              score.suggested !== undefined && (
                                <Typography
                                  variant="caption"
                                  color="text.secondary"
                                >
                                  {t("measureAcceptCounts", {
                                    parts: score.accepted_parts ?? 0,
                                    labelledParts: suggestion.part_count ?? 0,
                                    notParts: score.accepted_not_parts ?? 0,
                                    labelledNotParts:
                                      suggestion.not_part_count ?? 0,
                                  })}
                                </Typography>
                              )}
                            {!score.separable &&
                              (score.measured_parts ?? 0) > 0 && (
                                <Typography
                                  variant="caption"
                                  color="warning.main"
                                >
                                  {t("measureNotSeparable", {
                                    measure: t("measureScore"),
                                  })}
                                </Typography>
                              )}
                          </Stack>
                        )}
                        <Typography variant="body2">
                          {t("measureAllAccept", {
                            parts: suggestion.accepted?.parts ?? 0,
                            partCount: suggestion.accepted?.part_count ?? 0,
                            notParts: suggestion.accepted?.not_parts ?? 0,
                            notPartCount:
                              suggestion.accepted?.not_part_count ?? 0,
                          })}
                        </Typography>
                        <Typography variant="subtitle2" sx={{ mt: 1 }}>
                          {t("measureSaveTitle")}
                        </Typography>
                        <Stack direction="row" gap={2} flexWrap="wrap">
                          <TextField
                            type="number"
                            label={t("measureFootprintTolerance")}
                            value={measureLimits.footprint}
                            onChange={(e) =>
                              setMeasureLimits({
                                ...measureLimits,
                                footprint: Number(e.target.value),
                              })
                            }
                          />
                          <TextField
                            type="number"
                            label={t("measureHeightTolerance")}
                            value={measureLimits.height}
                            onChange={(e) =>
                              setMeasureLimits({
                                ...measureLimits,
                                height: Number(e.target.value),
                              })
                            }
                          />
                          <TextField
                            type="number"
                            label={t("threshold")}
                            value={measureLimits.score}
                            onChange={(e) =>
                              setMeasureLimits({
                                ...measureLimits,
                                score: Number(e.target.value),
                              })
                            }
                          />
                        </Stack>
                        <Typography variant="caption" color="text.secondary">
                          {t("measureSaveHint")}
                        </Typography>
                        {measureStale && (
                          <Alert severity="warning">
                            {t("measureStale")}
                          </Alert>
                        )}
                        <div>
                          <Button
                            variant="contained"
                            disabled={
                              !enabled ||
                              measuring ||
                              measureStale ||
                              !measureResult
                            }
                            onClick={() => void saveMeasurement()}
                          >
                            {t("saveAsNewRevision")}
                          </Button>
                        </div>
                      </Stack>
                    );
                  })()}
                </Stack>
              )}
            </Stack>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setMeasure(null)}>{t("close")}</Button>
        </DialogActions>
      </Dialog>
      <Dialog open={!!manip} onClose={() => setManip(null)} fullWidth>
        <DialogTitle>{t("newManipulation")}</DialogTitle>
        <DialogContent>
          {manip && (
            <Stack gap={2} sx={{ pt: 1 }}>
              <TextField
                label={t("name")}
                value={manip.name}
                onChange={(e) => setManip({ ...manip, name: e.target.value })}
              />
              <Typography>
                {ctx.state.workstation.name} · {ctx.state.workstation.tool}
              </Typography>
              <VectorFields
                label={t("grasp")}
                value={manip.grasp_mm}
                onChange={(grasp_mm) => setManip({ ...manip, grasp_mm })}
              />
              <VectorFields
                label="Quaternion XYZW"
                value={manip.orientation_xyzw}
                onChange={(orientation_xyzw) =>
                  setManip({ ...manip, orientation_xyzw })
                }
              />
              <TextField
                label={t("approach")}
                type="number"
                value={manip.approach_mm}
                onChange={(e) =>
                  setManip({ ...manip, approach_mm: Number(e.target.value) })
                }
              />
            </Stack>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setManip(null)}>{t("close")}</Button>
          <Button
            disabled={!enabled}
            onClick={async () => {
              // The dialog holds millimetres; the manipulation profile keeps
              // the SI units the server and the simulation use.
              const { grasp_mm, approach_mm, ...profile } = manip;
              const saved = await ctx.command("profiles.save", {
                ...profile,
                grasp_m: grasp_mm.map(metresFromMm),
                approach_m: metresFromMm(Number(approach_mm)),
                kind: "manipulations",
              });
              if (saved) setManip(null);
            }}
          >
            {t("save")}
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
}
