import type { ReactNode, SVGProps } from "react";

// Accent and cut-out colour of the user's icon set
// (docs/infographics/v2/robot_planner_icons/README.sk.md). Both are CSS
// variables so that a dark surface can use the light accent without another
// copy of the geometry.
export const accent = "var(--icon-accent, #126c67)";
export const surface = "var(--icon-surface, #fff)";

export type RobotIconProps = SVGProps<SVGSVGElement> & {
  // Side of the square icon in pixels; the set is drawn on a 24x24 grid.
  size?: number;
  // Accessible name for an icon that no visible text names. Omit it next to a
  // label, where the icon is decorative and hidden from screen readers.
  title?: string;
};

// Shared frame of the set: 24x24 viewBox, no fill, currentColor outline at
// 1.7, round caps and joins, accent through --icon-accent.
export function RobotIcon({
  size = 24,
  title,
  children,
  className,
  ...props
}: RobotIconProps & { children?: ReactNode }) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 24 24"
      width={size}
      height={size}
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="round"
      strokeLinejoin="round"
      role={title ? "img" : undefined}
      aria-hidden={title ? undefined : true}
      focusable="false"
      className={className ? `robot-icon ${className}` : "robot-icon"}
      {...props}
    >
      {title ? <title>{title}</title> : null}
      {children}
    </svg>
  );
}
