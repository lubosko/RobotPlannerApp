/// <reference types="vite/client" />
// The approved infographics v3 (T-069), embedded as inline SVG so that the
// button labels follow the selected interface language. The SVG files here are
// copies of docs/infographics/v3/ with the dark-palette media query removed;
// see README.md next to them.
//
// The markup is prepared as one string and inserted with
// dangerouslySetInnerHTML. React therefore never owns the SVG nodes, and the
// language change simply rebuilds the string: no DOM effect fights React.

import { useId, useMemo, useState } from "react";
import {
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  IconButton,
} from "@mui/material";
import { InfoOutlined } from "@mui/icons-material";
import { useTranslation } from "react-i18next";

import overview from "./overview.svg?raw";
import pageParts from "./page-parts.svg?raw";
import pageWorkstation from "./page-workstation.svg?raw";
import panelMotions from "./panel-motions.svg?raw";
import settingsCalibration from "./settings-calibration.svg?raw";
import settingsCamera from "./settings-camera.svg?raw";
import settingsCellPoses from "./settings-cell-poses.svg?raw";
import settingsSystem from "./settings-system.svg?raw";
import settingsTests from "./settings-tests.svg?raw";
import settingsTool from "./settings-tool.svg?raw";
import settingsWorkstation from "./settings-workstation.svg?raw";

export type InfographicName =
  | "overview"
  | "page-workstation"
  | "page-parts"
  | "panel-motions"
  | "settings-workstation"
  | "settings-tool"
  | "settings-camera"
  | "settings-calibration"
  | "settings-cell-poses"
  | "settings-tests"
  | "settings-system";

const SOURCES: Record<InfographicName, string> = {
  overview,
  "page-workstation": pageWorkstation,
  "page-parts": pageParts,
  "panel-motions": panelMotions,
  "settings-workstation": settingsWorkstation,
  "settings-tool": settingsTool,
  "settings-camera": settingsCamera,
  "settings-calibration": settingsCalibration,
  "settings-cell-poses": settingsCellPoses,
  "settings-tests": settingsTests,
  "settings-system": settingsSystem,
};

// The translated accessible name and dialog title of each picture.
export const TITLE_KEYS: Record<InfographicName, string> = {
  overview: "infographicOverview",
  "page-workstation": "infographicPageWorkstation",
  "page-parts": "infographicPageParts",
  "panel-motions": "infographicPanelMotions",
  "settings-workstation": "infographicSettingsWorkstation",
  "settings-tool": "infographicSettingsTool",
  "settings-camera": "infographicSettingsCamera",
  "settings-calibration": "infographicSettingsCalibration",
  "settings-cell-poses": "infographicSettingsCellPoses",
  "settings-tests": "infographicSettingsTests",
  "settings-system": "infographicSettingsSystem",
};

const BUTTON_GROUP = /<g\b[^>]*\bclass="ui-button\b[^>]*>[\s\S]*?<\/g>/g;
const BUTTON_LABEL =
  /(<text\b[^>]*\bclass="ui-button__label"[^>]*>)[\s\S]*?(<\/text>)/;
const DATA_I18N = /\bdata-i18n="([^"]+)"/;
const SVG_ROOT = /<svg\b[^>]*>/;

// The translated label is escaped before it becomes part of the SVG markup. All
// labels are plain text; the empty text element in the source is filled here.
function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function buildMarkup(
  source: string,
  title: string,
  translate: (key: string) => string,
): string {
  const labeled = source.replace(BUTTON_GROUP, (group) => {
    const key = DATA_I18N.exec(group)?.[1];
    if (!key) return group;
    return group.replace(
      BUTTON_LABEL,
      (_match, open: string, close: string) =>
        `${open}${escapeHtml(translate(key))}${close}`,
    );
  });
  return labeled.replace(SVG_ROOT, (tag) => {
    const label = escapeHtml(title);
    return tag.includes('role="img"')
      ? tag.replace('role="img"', `role="img" aria-label="${label}"`)
      : tag.replace(/^<svg/, `<svg role="img" aria-label="${label}"`);
  });
}

export function Infographic({
  name,
  className,
}: {
  name: InfographicName;
  className?: string;
}) {
  const { t, i18n } = useTranslation();
  const title = t(TITLE_KEYS[name]);
  const markup = useMemo(
    () => buildMarkup(SOURCES[name], title, (key) => String(t(key))),
    // The translations change with the language; rebuilding the string is what
    // refreshes the labels and the accessible name.
    [name, title, t, i18n.resolvedLanguage],
  );
  return (
    <div
      className={className ? `infographic ${className}` : "infographic"}
      dangerouslySetInnerHTML={{ __html: markup }}
    />
  );
}

// A small "i" button for a card or page header. The pictures open in a dialog,
// so the card keeps its size; nothing is shown before the operator asks for it.
export function InfographicHelp({
  names,
  className,
}: {
  names: InfographicName[];
  className?: string;
}) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const titleId = useId();
  const title = names.map((name) => t(TITLE_KEYS[name])).join(" · ");
  return (
    <>
      <IconButton
        size="small"
        className={className}
        aria-label={t("infographicHelp")}
        title={t("infographicHelp")}
        onClick={() => setOpen(true)}
      >
        <InfoOutlined fontSize="small" />
      </IconButton>
      <Dialog
        open={open}
        onClose={() => setOpen(false)}
        maxWidth="md"
        fullWidth
        aria-labelledby={titleId}
      >
        <DialogTitle id={titleId}>{title}</DialogTitle>
        <DialogContent>
          <div className="infographic-dialog-list">
            {names.map((name) => (
              <Infographic key={name} name={name} />
            ))}
          </div>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setOpen(false)}>{t("close")}</Button>
        </DialogActions>
      </Dialog>
    </>
  );
}
