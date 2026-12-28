// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { X } from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

/** Adds the new values, skipping blanks and ones already there in any case. */
export function addValues(values: string[], added: string[]): string[] {
  const out = [...values];
  for (const value of added.map((v) => v.trim()).filter(Boolean)) {
    if (!out.some((v) => v.toLowerCase() === value.toLowerCase())) out.push(value);
  }
  return out;
}

export function ChipInput({ values, onChange, pending, onPending, id, testId, placeholder, empty }: {
  values: string[];
  onChange: (values: string[]) => void;
  pending?: string;
  onPending?: (text: string) => void;
  id: string;
  testId?: string;
  placeholder: string;
  empty: string;
}) {
  const [own, setOwn] = useState("");
  const text = pending ?? own;
  const setText = onPending ?? setOwn;
  const add = (added: string[]) => {
    onChange(addValues(values, added));
    setText("");
  };
  return (
    <div className="space-y-2">
      <div className="flex gap-2">
        <Input
          id={id}
          data-testid={testId}
          placeholder={placeholder}
          maxLength={500}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key !== "Enter") return;
            e.preventDefault();
            add([text]);
          }}
          onPaste={(e) => {
            const pasted = e.clipboardData.getData("text");
            if (!pasted.includes("\n")) return;
            e.preventDefault();
            add(pasted.split("\n"));
          }}
        />
        <Button variant="outline" className="h-8" disabled={!text.trim()} onClick={() => add([text])}>
          Add
        </Button>
      </div>
      {values.length === 0 ? (
        <p className="text-[12px] text-muted-foreground">{empty}</p>
      ) : (
        <ul className="flex flex-wrap gap-1.5">
          {values.map((value) => (
            <li key={value}>
              <Badge variant="secondary" className="max-w-full gap-1 pr-0.5">
                <span className="truncate">{value}</span>
                <Button variant="ghost" size="icon" className="size-4 rounded" aria-label={`Remove ${value}`} onClick={() => onChange(values.filter((v) => v !== value))}>
                  <X />
                </Button>
              </Badge>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
