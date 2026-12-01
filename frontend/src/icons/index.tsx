// The user's icon set from docs/infographics/v2/robot_planner_icons/, inlined
// as React components so that currentColor and --icon-accent reach the shapes
// (an <img> would drop both). Each component keeps the geometry of its source
// file, named above it.

import { RobotIcon, accent, surface, type RobotIconProps } from "./RobotIcon";

export type { RobotIconProps } from "./RobotIcon";

// Source: workstation.svg. The one filled icon of the set.
export function WorkstationIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path
        d="M4 20v-5L10 5l2-2 8 4 2 5v2h-3l-2-5-6-3-5 9v5Z"
        fill={accent}
        stroke="none"
      />
      <g fill={surface} strokeWidth={1.1}>
        <rect x="2" y="20" width="8" height="2" rx=".4" />
        <circle cx="5.5" cy="15" r="1.6" />
        <circle cx="12" cy="5" r="1.6" />
        <circle cx="19" cy="9" r="1.6" />
        <rect x="19.5" y="9" width="4" height="2.5" rx=".4" />
        <rect x="20" y="14" width="2.5" height="1" rx=".2" />
      </g>
      <g strokeWidth={0.8}>
        <circle cx="20.6" cy="10.25" r=".5" />
        <circle cx="22.3" cy="10.25" r=".5" />
        <path
          d="M20.8 15v2h1v-2m-1 2-1.2 1.3q1.7 1 3.4 0L21.8 17"
          stroke={accent}
        />
      </g>
    </RobotIcon>
  );
}

// Source: parts.svg
export function PartsIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M4 8l8-4 8 4-8 4-8-4v9l8 4 8-4V8M12 12v9" />
      <path d="m8 6 8 4" stroke={accent} />
    </RobotIcon>
  );
}

// Source: vision.svg
export function VisionIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12Z" />
      <circle cx="12" cy="12" r="3" stroke={accent} />
      <path d="M3 5V3h3m12 0h3v2M3 19v2h3m12 0h3v-2" />
    </RobotIcon>
  );
}

// Source: review.svg. Not used yet: Recovery keeps its Material icon (T-068).
export function ReviewIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M5 4h14v16H5ZM8 8h8m-8 8h3" />
      <path d="m9 12 2 2 4-4" stroke={accent} />
    </RobotIcon>
  );
}

// Source: history.svg
export function HistoryIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M3 11a9 9 0 1 1 2 7M3 4v7h7" />
      <path d="M12 7v5l4 2" stroke={accent} />
    </RobotIcon>
  );
}

// Source: settings.svg
export function SettingsIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M4 6h16M4 12h16M4 18h16" />
      <path d="M8 4v4m8 2v4m-6 2v4" stroke={accent} />
    </RobotIcon>
  );
}

// Source: camera.svg
export function CameraIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M3 7h5l2-3h4l2 3h5v13H3Z" />
      <circle cx="12" cy="13" r="4" stroke={accent} />
      <path d="M18 10h.1" />
    </RobotIcon>
  );
}

// Source: tool.svg, cup drawn after docs/infographics/v3
export function ToolIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      {/* Vacuum cup instead of the set's finger outline (user, 2026-10-29); the
          flange and stem follow docs/infographics/v3, the cup is the accent. */}
      <path d="M7 3h10v5H7ZM10 8v7h4V8" />
      <path d="m10 15-4 5q6 4 12 0l-4-5Z" stroke={accent} />
    </RobotIcon>
  );
}

// Source: calibration.svg
export function CalibrationIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M4 4h16v16H4ZM4 9h16M4 14h16M9 4v16m5-16v16" />
      <path d="M14 14h6v6h-6Z" stroke={accent} />
      <path d="M2 12h4m12 0h4M12 2v4m0 12v4" stroke={accent} />
    </RobotIcon>
  );
}

// Source: poses.svg
export function PosesIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M4 20h16M6 17V9m12 8V9" />
      <path
        d="M9 7a3 3 0 1 0-6 0c0 2 3 5 3 5s3-3 3-5Zm12 0a3 3 0 1 0-6 0c0 2 3 5 3 5s3-3 3-5Z"
        stroke={accent}
      />
    </RobotIcon>
  );
}

// Source: motion.svg
export function MotionIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M12 3v18M3 12h18" />
      <path
        d="m9 6 3-3 3 3m-6 12 3 3 3-3M6 9l-3 3 3 3m12-6 3 3-3 3"
        stroke={accent}
      />
    </RobotIcon>
  );
}

// Source: tests.svg
export function TestsIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M4 3h12v18H4ZM7 7h5M7 11h3m-3 4h3" />
      <path d="m15 10 6 4-6 4Z" stroke={accent} />
    </RobotIcon>
  );
}

// Source: system.svg
export function SystemIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M3 4h18v13H3ZM8 21h8m-4-4v4" />
      <path d="m6 11 3-3 3 5 3-4h3" stroke={accent} />
    </RobotIcon>
  );
}

// Source: capture.svg
export function CaptureIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5" />
      <circle cx="12" cy="12" r="5" stroke={accent} />
      <circle cx="12" cy="12" r="1" />
    </RobotIcon>
  );
}

// Source: pick.svg, redrawn with a vacuum cup
export function PickIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      {/* Vacuum cup coming down onto a part instead of the set's finger
          gripper (user, 2026-10-29). */}
      <path d="M12 2v5m-2-2 2 2 2-2" stroke={accent} />
      <path d="M10 9h4v4h-4Zm0 4-4 4q6 3 12 0l-4-4" />
      <path d="M7 21h10" stroke={accent} />
    </RobotIcon>
  );
}

// Source: transfer.svg
export function TransferIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M3 16v5h6v-5H3Zm12 0v5h6v-5h-6Z" />
      <path d="M5 12C5 3 19 3 19 12m-3-3 3 3 3-3" stroke={accent} />
    </RobotIcon>
  );
}

// Source: drop.svg
export function DropIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M3 16v5h18v-5" />
      <path d="M12 3v12m-4-4 4 4 4-4" stroke={accent} />
    </RobotIcon>
  );
}

// Source: home.svg
export function HomeIcon(props: RobotIconProps) {
  return (
    <RobotIcon {...props}>
      <path d="M3 11l9-8 9 8M5 9v12h14V9" />
      <path d="M10 21v-7h4v7" stroke={accent} />
    </RobotIcon>
  );
}
