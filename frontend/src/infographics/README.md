# Infographics in the interface

The eleven SVG files in this folder are copies of the approved set `docs/infographics/v3/` of 29 Oct 2026 (T-067). `Infographic.tsx` inserts them as inline SVG through a `?raw` import; nothing is imported from `docs/` directly.

The files differ from the approved originals in one way only: each has its `@media(prefers-color-scheme:dark){…}` rule removed. The application has only a light theme, so a picture must stay light even under a dark Windows theme.

The rest of each file is unchanged. The buttons stay empty, and the component fills in their labels in the chosen language.

## Restoring a copy

1. Copy the relevant `<name>.svg` from `docs/infographics/v3/` here.
2. In the file, find the `@media(prefers-color-scheme:dark){…}` block right after the base palette `svg{…}` and remove it.
3. Leave everything else unchanged: the empty `text.ui-button__label` elements, the `data-i18n` attributes and the button classes.
4. From the `frontend` folder, run `node node_modules\typescript\bin\tsc -b`.

If the number or names of the pictures change, update `InfographicName`, `SOURCES` and `TITLE_KEYS` in `Infographic.tsx`. Also update the `infographic*` keys in `frontend/src/locales/en.json` and `sk.json`.
