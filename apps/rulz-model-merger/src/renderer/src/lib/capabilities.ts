// Pure helpers for refreshing the server's model lists (no React, no IPC).

/** Waits before each automatic retry of a failed capabilities read, while the server stays reachable. */
export const CAPABILITY_RETRY_MS = [2000, 5000, 15000]

/** A merge job whose file was moved into the models folder just now (the server lists a new model). */
export function mergeMovedIn(prev: { output: { movedTo: string | null } | null } | undefined, next: { output: { movedTo: string | null } | null }): boolean {
  return !!next.output?.movedTo && !prev?.output?.movedTo
}

/** A LoRA merge or quantize job that just finished with a file in the models folder. */
export function fileSavedInModels(prev: { status: string } | undefined, next: { status: string; output: unknown }): boolean {
  return next.status === 'done' && !!next.output && prev?.status !== 'done'
}
