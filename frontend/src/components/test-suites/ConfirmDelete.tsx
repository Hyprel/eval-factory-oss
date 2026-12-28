// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { type ReactNode, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { del } from "../../lib/api";
import { useMutationOnce } from "../../lib/hooks";
import { ErrorNote } from "../ui";

/** A "Delete" button that asks first and says what is lost. */
export function ConfirmDelete({ what, name, lost, path, onDeleted }: { what: string; name: string; lost: ReactNode; path: string; onDeleted: () => void }) {
  const [open, setOpen] = useState(false);
  const remove = useMutationOnce({
    mutationFn: () => del(path),
    onSuccess: () => {
      setOpen(false);
      onDeleted();
    },
  });
  return (
    <Dialog
      open={open}
      onOpenChange={(o) => {
        setOpen(o);
        remove.reset();
      }}
    >
      <DialogTrigger asChild>
        <Button variant="ghost" size="sm" aria-label={`Delete ${what} ${name}`}>
          Delete
        </Button>
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Delete {what}?</DialogTitle>
          <DialogDescription>
            <span className="break-words font-medium text-foreground">{name}</span>: {lost}
          </DialogDescription>
        </DialogHeader>
        <ErrorNote error={remove.error} />
        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)}>
            Cancel
          </Button>
          <Button variant="destructive" disabled={remove.isPending} onClick={() => remove.mutate()}>
            Delete {what}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
