// Colours of the Insights map. Twelve fixed hues in a fixed order, one for each group a map can have, so no
// two groups share a colour. The first eight were checked for colour-blind separation on both of the app's
// surfaces; the last four were added by eye. The night theme has its own steps of the same hues.
import { useMemo } from "react";
import { type Theme, useTheme } from "../../lib/prefs";

const GROUPS: Record<Theme, string[]> = {
  paper: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#2bb3e6", "#c13fc4", "#9c6b3f", "#93bd1a"],
  night: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263", "#4cc4f2", "#d05ad6", "#b98552", "#a4cc2e"],
};

/** How many groups can each have a colour of their own. */
export const GROUP_COLOURS = GROUPS.paper.length;

export interface MapPalette {
  theme: Theme;
  /** Colour of a group, by the colour slot the server gave it. */
  group: (slot: number) => string;
  /** Items outside every group, unanswered items, hulls that carry no colour of their own. */
  neutral: string;
  passed: string;
  failed: string;
  surface: string;
  ink: string;
  muted: string;
  line: string;
}

export function useMapPalette(): MapPalette {
  const theme = useTheme();
  return useMemo(() => {
    const night = theme === "night";
    return {
      theme,
      group: (slot: number) => GROUPS[theme][((slot % GROUP_COLOURS) + GROUP_COLOURS) % GROUP_COLOURS],
      neutral: night ? "#8089b4" : "#7a83a9",
      passed: "#0aac23",
      failed: night ? "#eb6263" : "#dc3c3d",
      surface: night ? "#161a30" : "#ffffff",
      ink: night ? "#eef0fc" : "#151a31",
      muted: night ? "#99a1c8" : "#5b6284",
      line: night ? "#2a3050" : "#dfe2ef",
    };
  }, [theme]);
}

/** "#rrggbb" with an alpha, for canvas fills. */
export function alpha(hex: string, a: number): string {
  if (!hex.startsWith("#") || hex.length !== 7) return hex;
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
