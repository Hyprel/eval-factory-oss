// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Reordering a list of rows: drag a row by its handle, or press the arrow keys on the handle.
import { type DragEvent, type KeyboardEvent, useRef, useState } from "react";
import { flushSync } from "react-dom";

let last = 0;
/** A row's identity while it is edited, so that moving or removing a row carries its state along. Never sent to the API. */
export const newKey = () => ++last;

export function moved<T>(list: T[], from: number, to: number): T[] {
  const next = [...list];
  next.splice(to, 0, ...next.splice(from, 1));
  return next;
}

// its own type, so that a row dropped on a text field types nothing into it
const DRAG_TYPE = "application/x-row";

export function useReorder(length: number, onMove: (from: number, to: number) => void) {
  const dragged = useRef<number | null>(null);
  const [over, setOver] = useState<number | null>(null);
  const end = () => {
    dragged.current = null;
    setOver(null);
  };
  return {
    /** The row whose place a drop would take. */
    over,
    handle: (i: number) => ({
      draggable: true,
      onDragStart: (e: DragEvent<HTMLElement>) => {
        dragged.current = i;
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData(DRAG_TYPE, String(i)); // Firefox starts no drag without data
        const row = e.currentTarget.closest("[data-drag-row]");
        if (row) e.dataTransfer.setDragImage(row, 16, 16);
      },
      onDragEnd: end,
      onKeyDown: (e: KeyboardEvent<HTMLElement>) => {
        const to = e.key === "ArrowUp" ? i - 1 : e.key === "ArrowDown" ? i + 1 : null;
        if (to === null) return;
        e.preventDefault();
        if (to < 0 || to >= length) return;
        const handle = e.currentTarget;
        flushSync(() => onMove(i, to));
        handle.focus(); // moving the row in the document drops focus
      },
    }),
    row: (i: number) => ({
      "data-drag-row": true,
      onDragOver: (e: DragEvent<HTMLElement>) => {
        if (dragged.current === null) return;
        e.preventDefault();
        setOver(i);
      },
      onDrop: (e: DragEvent<HTMLElement>) => {
        if (dragged.current === null) return;
        e.preventDefault();
        if (dragged.current !== i) onMove(dragged.current, i);
        end();
      },
    }),
  };
}
