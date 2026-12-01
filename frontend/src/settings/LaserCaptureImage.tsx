// The capture of one `laser.observe`, with what the server found drawn over it
// (T-102). The dots are the FANUC grid centres and the line is the laser stripe
// in the pixels of the full image; the SVG carries the pixel size of the frame,
// so the drawing scales with the picture.

import { useEffect, useState, type SyntheticEvent } from "react";
import { useTranslation } from "react-i18next";
import { laserLineRuns, type LaserObservation } from "./LaserTypes";

export function LaserCaptureImage({
  observation,
}: {
  observation: LaserObservation;
}) {
  const { t } = useTranslation();
  const [size, setSize] = useState<[number, number] | null>(null);
  const source = observation.url;

  // The picture is replaced by a new capture; its size is read again from the
  // new image, never reused for the previous one.
  useEffect(() => {
    setSize(null);
  }, [source]);

  const readSize = (event: SyntheticEvent<HTMLImageElement>) => {
    const image = event.currentTarget;
    const width = image.naturalWidth;
    const height = image.naturalHeight;
    if (!width || !height) return;
    setSize((current) =>
      current && current[0] === width && current[1] === height
        ? current
        : [width, height],
    );
  };

  const dots = Array.isArray(observation.dots_px) ? observation.dots_px : [];
  const line = Array.isArray(observation.line_points_px)
    ? observation.line_points_px
    : [];

  return (
    <div className="capture-image">
      <img
        src={source}
        alt={t("laserCaptureImage")}
        draggable={false}
        onLoad={readSize}
      />
      {size && (
        <svg
          viewBox={`0 0 ${size[0]} ${size[1]}`}
          preserveAspectRatio="none"
          aria-hidden
        >
          {laserLineRuns(line).map((run, index) => (
            <polyline
              key={index}
              className="laser-line"
              points={run.map(([x, y]) => `${x},${y}`).join(" ")}
            />
          ))}
          {dots.map(([x, y], index) => (
            <circle
              key={index}
              className="laser-grid-dot"
              cx={x}
              cy={y}
              r={4}
            />
          ))}
        </svg>
      )}
    </div>
  );
}
