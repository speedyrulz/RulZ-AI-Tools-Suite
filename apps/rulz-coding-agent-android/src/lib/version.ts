// The computer's RulZ Coding Agent version decides which buttons the phone shows: older ones don't know the newer requests.

/** Notes while a task runs (task:note, task:cancelNote, task:interrupt). */
export const NOTES_MIN_VERSION = '0.11.0'
/** Deleting a message and running a request again (task:deleteItem, task:redo). */
export const MESSAGE_ACTIONS_MIN_VERSION = '0.12.0'
/** The task queue (queue:state, queue:add, queue:start…). */
export const QUEUE_MIN_VERSION = '0.29.0'
/** Practice batch runs (batch:state, batch:changed). */
export const BATCH_MIN_VERSION = '0.22.0'
/** Pictures sent from the phone (the pdf:upload channels refuse them before). */
export const PICTURES_MIN_VERSION = '0.37.0'
/** A picture of the app's web page (run:screenshot). */
export const APP_SHOT_MIN_VERSION = '0.37.0'

/** "0.27.1", "v0.28.0-beta" and "1.2" give their numbers; anything else (empty, garbled) gives null. */
export function parseVersion(version: string | undefined | null): number[] | null {
  const m = /^v?(\d+(?:\.\d+)*)(?:[-+].*)?$/i.exec((version ?? '').trim())
  return m ? m[1].split('.').map(Number) : null
}

/** Is `version` at least `min`? Compared number by number ("0.9.2" is below "0.11.0"); a pre-release suffix is ignored; a missing or garbled version is never enough. */
export function computerAtLeast(version: string | undefined | null, min: string): boolean {
  const have = parseVersion(version)
  const need = parseVersion(min)
  if (!have || !need) return false
  for (let i = 0; i < Math.max(have.length, need.length); i++) {
    const a = have[i] ?? 0
    const b = need[i] ?? 0
    if (a !== b) return a > b
  }
  return true
}
