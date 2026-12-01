import { useState } from "react";
import { Alert, Button, Stack, Typography } from "@mui/material";
import { useTranslation } from "react-i18next";
import {
  centroid,
  cloneCorners,
  pointInBox,
  polygonPoints,
  rotate,
  squareAt,
  translate,
  type Corners,
} from "./obb";

const ROTATION_STEP_RAD = Math.PI / 36; // 5 degrees

/**
 * The label editor of one captured crop.
 *
 * The crop is shown at its own pixel size through the SVG viewBox, so the
 * corners coming from `propose_obb_labels` and the corners sent back to
 * `ai.dataset.confirm` are the same numbers. Dragging inside a box moves it,
 * the buttons rotate or delete the selected one, and "Add box" places a new one
 * at the next click, taking the size of the last box.
 */
export function ObbEditor({
  src,
  width,
  height,
  boxes,
  onChange,
  disabled,
}: {
  src: string;
  width: number;
  height: number;
  boxes: Corners[];
  onChange: (boxes: Corners[]) => void;
  disabled: boolean;
}) {
  const { t } = useTranslation();
  const [selected, setSelected] = useState(-1);
  const [adding, setAdding] = useState(false);
  const [drag, setDrag] = useState<{
    index: number;
    start: [number, number];
    corners: Corners;
  } | null>(null);
  const point = (event: React.PointerEvent<HTMLDivElement>): [number, number] => {
    const rect = event.currentTarget.getBoundingClientRect();
    return [
      ((event.clientX - rect.left) / rect.width) * width,
      ((event.clientY - rect.top) / rect.height) * height,
    ];
  };
  const addBox = (x: number, y: number) => {
    const template = boxes.length ? boxes[boxes.length - 1] : null;
    const next = template
      ? translate(
          template,
          x - centroid(template)[0],
          y - centroid(template)[1],
        )
      : squareAt(x, y, Math.max(20, Math.min(width, height) * 0.25));
    onChange([...boxes, next]);
    setSelected(boxes.length);
  };
  const rotateSelected = (radians: number) => {
    if (selected < 0) return;
    onChange(
      boxes.map((box, index) =>
        index === selected ? rotate(box, radians) : box,
      ),
    );
  };
  const removeSelected = () => {
    if (selected < 0) return;
    onChange(boxes.filter((_box, index) => index !== selected));
    setSelected(-1);
  };
  return (
    <Stack gap={1}>
      <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">
        <Button
          size="small"
          variant={adding ? "contained" : "outlined"}
          disabled={disabled}
          onClick={() => setAdding(!adding)}
        >
          {t("aiAddBox")}
        </Button>
        <Button
          size="small"
          disabled={disabled || selected < 0}
          onClick={() => rotateSelected(-ROTATION_STEP_RAD)}
        >
          −5°
        </Button>
        <Button
          size="small"
          disabled={disabled || selected < 0}
          onClick={() => rotateSelected(ROTATION_STEP_RAD)}
        >
          +5°
        </Button>
        <Button
          size="small"
          color="error"
          disabled={disabled || selected < 0}
          onClick={removeSelected}
        >
          {t("aiDeleteBox")}
        </Button>
        <Typography variant="caption" color="text.secondary">
          {t("aiBoxCount", { count: boxes.length })}
        </Typography>
      </Stack>
      {adding && <Alert severity="info">{t("aiAddBoxHint")}</Alert>}
      <div
        className="ai-editor"
        style={{ touchAction: "none" }}
        onPointerDown={(event) => {
          if (disabled) return;
          const [x, y] = point(event);
          if (adding) {
            addBox(x, y);
            setAdding(false);
            return;
          }
          let hit = -1;
          boxes.forEach((box, index) => {
            if (pointInBox(box, x, y)) hit = index;
          });
          setSelected(hit);
          if (hit >= 0) {
            event.currentTarget.setPointerCapture(event.pointerId);
            setDrag({ index: hit, start: [x, y], corners: cloneCorners(boxes[hit]) });
          }
        }}
        onPointerMove={(event) => {
          if (!drag) return;
          const [x, y] = point(event);
          const moved = translate(
            drag.corners,
            x - drag.start[0],
            y - drag.start[1],
          );
          onChange(
            boxes.map((box, index) => (index === drag.index ? moved : box)),
          );
        }}
        onPointerUp={() => setDrag(null)}
        onPointerCancel={() => setDrag(null)}
      >
        <img src={src} alt={t("aiEditorTitle")} draggable={false} />
        <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden>
          {boxes.map((box, index) => (
            <polygon
              key={index}
              points={polygonPoints(box)}
              className={index === selected ? "ai-box selected" : "ai-box"}
            />
          ))}
        </svg>
      </div>
      <Typography variant="caption" color="text.secondary">
        {t("aiEditorHint")}
      </Typography>
    </Stack>
  );
}
