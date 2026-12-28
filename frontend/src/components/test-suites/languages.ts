// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The languages a case can be held in, by the codes the API stores.

const NAMES: Record<string, string> = {
  en: "English", hi: "Hindi", bn: "Bengali", gu: "Gujarati", kn: "Kannada", ml: "Malayalam", mr: "Marathi", pa: "Punjabi", ta: "Tamil", te: "Telugu", ur: "Urdu",
  ar: "Arabic", de: "German", es: "Spanish", fr: "French", id: "Indonesian", it: "Italian", ja: "Japanese", ko: "Korean", nl: "Dutch", pt: "Portuguese", zh: "Chinese",
};

export const languageName = (code: string) => NAMES[code] ?? code;

/** Every named language, and the saved code when it is none of them, so that it stays what it is. */
export function languageOptions(saved: string) {
  const options = Object.entries(NAMES).map(([value, label]) => ({ value, label }));
  return !saved || saved in NAMES ? options : [{ value: saved, label: saved }, ...options];
}
