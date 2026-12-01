# Infografiky v rozhraní

Jedenásť SVG súborov v tomto priečinku sú kópie schválenej sady
`docs/infographics/v3/` z 29. 10. 2026 (T-067). Do rozhrania sa vkladajú ako
inline SVG cez `?raw` import v `Infographic.tsx`; priamo z `docs/` sa neimportuje.

Rozdiel oproti schválenej predlohe je jediný: z každého súboru je odstránené
pravidlo `@media(prefers-color-scheme:dark){…}`. Aplikácia má len svetlú tému,
takže obrázok musí zostať svetlý aj pri tmavej téme Windows. Zvyšok súboru je
bez zmeny; tlačidlá zostávajú prázdne a ich popisy doplní až komponent podľa
zvoleného jazyka.

## Obnova kópie

1. Skopírujte príslušný `<názov>.svg` z `docs/infographics/v3/` sem.
2. V súbore nájdite blok `@media(prefers-color-scheme:dark){…}` hneď za
   základnou paletou `svg{…}` a odstráňte ho.
3. Zvyšok nechajte bez zmeny: prázdne `text.ui-button__label`, atribúty
   `data-i18n` aj triedy tlačidiel.
4. Z priečinka `frontend` spustite `node node_modules\typescript\bin\tsc -b`.

Ak sa mení počet alebo názvy obrázkov, upravte `InfographicName`, `SOURCES`
a `TITLE_KEYS` v `Infographic.tsx` a kľúče `infographic*` v
`frontend/src/locales/en.json` a `sk.json`.
