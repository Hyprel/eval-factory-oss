// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Who a test conversation was: its persona and its test profile, by name.
import { Badge } from "@/components/ui/badge";

export const personName = (name: string) => name || "None";

export function WhoChips({ persona, profile }: { persona: string; profile: string }) {
  return (
    <span className="flex min-w-0 flex-wrap gap-1.5">
      {([["result-persona", "Persona", persona], ["result-profile", "Profile", profile]] as const).map(([id, label, name]) => (
        <Badge key={id} variant="outline" className="min-w-0 max-w-full shrink items-start whitespace-normal break-words">
          <span>{label}:</span>
          <span data-testid={id} className="min-w-0 break-words text-ink">
            {personName(name)}
          </span>
        </Badge>
      ))}
    </span>
  );
}
