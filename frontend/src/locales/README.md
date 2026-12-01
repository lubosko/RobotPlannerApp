# Jazykové súbory rozhrania

Každý jazyk rozhrania je jeden súbor JSON v tomto priečinku. Názov súboru je kód
jazyka (`sk.json`, `en.json`) a nahradzuje sa do `resources` v i18next. Súbor
`en.json` je referencia a záložný jazyk: všetky ostatné súbory musia mať tie isté
kľúče.

## Ako pridať jazyk

1. Skopírujte `en.json` pod novým kódom, napríklad `de.json`.
2. Zmeňte `languageName` na názov jazyka tak, ako sa má zobraziť v prepínači
   (`"Deutsch"`). Bez neho sa v prepínači zobrazí kód súboru.
3. Preložte hodnoty. Kľúče nemeniť ani nepridávať – nové texty najprv vzniknú
   v `en.json` a až potom sa preložia.
4. Miesta na doplnenie (`{{name}}`, `{{max}}` a podobne) nechajte presne také
   isté; prekladať sa má iba text okolo nich.
5. Spustite kontrolu nižšie a type check frontendu. Prepínač jazykov v rozhraní
   ponúkne nový súbor sám, netreba meniť `i18n.ts` ani `App.tsx`.

Poradie jazykov v prepínači: angličtina prvá (referencia), ostatné podľa kódu.
Predvolený jazyk je slovenčina, záložný angličtina; voľba sa ukladá v prehliadači
pod kľúčom `rp-language`.

## Kontrola

Z koreňa repozitára:

```powershell
.venv\Scripts\python.exe tools\check_locales.py
```

Skript porovná každý súbor s `en.json` a vypíše chýbajúce kľúče, prebytočné
kľúče a hodnoty, v ktorých sa líšia `{{placeholders}}`. Pri akejkoľvek chybe
skončí s návratovým kódom 1. Iný priečinok sa dá zadať cez
`--locales-dir <cesta>`, čo používa aj test `tests/test_check_locales.py`.

Type check frontendu (z priečinka `frontend`):

```powershell
node node_modules\typescript\bin\tsc -b
```

## Poznámky

- Hodnoty musia byť reťazce. Viacriadkový text patrí do jedného JSON reťazca.
- Poradie kľúčov v `en.json` držte rovnaké ako v ostatných súboroch, aby sa
  porovnávanie v gite dalo čítať.
- Chýbajúci kľúč sa v rozhraní zobrazí po anglicky (fallback), ale kontrola ho
  aj tak ohlási ako chybu.
