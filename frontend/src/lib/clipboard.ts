// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/** Copy to the clipboard; false when the browser refuses (permission denied, a plain HTTP page, no clipboard). */
export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

/**
 * Copy once `done` has succeeded, leaving the clipboard as it was if `done` fails. The write is started inside the click, with the
 * text handed over as a promise, so a browser that wants a click behind every write still gets one.
 */
export async function copyTextAfter(done: Promise<unknown>, text: string): Promise<boolean> {
  try {
    if (typeof ClipboardItem !== "undefined" && navigator.clipboard.write) {
      const blob = done.then(() => new Blob([text], { type: "text/plain" }));
      blob.catch(() => undefined);
      await navigator.clipboard.write([new ClipboardItem({ "text/plain": blob })]);
      return true;
    }
    await done;
    return await copyText(text);
  } catch {
    return false;
  }
}
