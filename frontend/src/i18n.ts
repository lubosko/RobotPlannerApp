/// <reference types="vite/client" />
import i18n from "i18next";
import { initReactI18next } from "react-i18next";

// One JSON file per language under locales/. The file name is the language code
// and its "languageName" value is the label the language select shows. English
// (en.json) is the reference and the fallback.
export interface LanguageOption {
  code: string;
  languageName: string;
}

const modules = import.meta.glob("./locales/*.json", {
  eager: true,
  import: "default",
}) as Record<string, Record<string, string>>;

const resources: Record<string, { translation: Record<string, string> }> = {};
const availableLanguages: LanguageOption[] = [];

for (const [filePath, messages] of Object.entries(modules)) {
  const code = filePath.slice(filePath.lastIndexOf("/") + 1, -".json".length);
  resources[code] = { translation: messages };
  availableLanguages.push({
    code,
    languageName: messages.languageName || code,
  });
}

availableLanguages.sort((a, b) => {
  if (a.code === "en") return -1;
  if (b.code === "en") return 1;
  return a.code.localeCompare(b.code);
});

export { availableLanguages };

i18n.use(initReactI18next).init({
  resources,
  lng: localStorage.getItem("rp-language") || "sk",
  fallbackLng: "en",
  interpolation: { escapeValue: false },
});

export default i18n;
