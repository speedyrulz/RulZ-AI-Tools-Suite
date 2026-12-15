// One request at a time for a file: the editors and the sending of waiting drafts (stores/draftSync.ts) both save
// files, and two saves of one file under way at once could each take the other's text for somebody else's change. A
// save holds the lock of its file until the computer has answered or the connection is lost, also when the editor let
// go of the file meanwhile.

const held = new Map<string, { free: Promise<void> }>()

/** The lock's key. Windows does not tell upper and lower case apart in paths. */
export function lockKey(computerId: string, folder: string, path: string): string {
  return `${computerId}\n${folder}\n${path}`.toLowerCase()
}

/** Takes the lock if it is free, and gives what releases it; null when somebody holds it. */
export function tryLock(key: string): (() => void) | null {
  if (held.has(key)) return null
  let done = (): void => undefined
  const free = new Promise<void>((resolve) => (done = resolve))
  const mine = { free }
  held.set(key, mine)
  return () => {
    // A second call, or one after the lock went to somebody else, does nothing.
    if (held.get(key) !== mine) return
    held.delete(key)
    done()
  }
}

export function isLocked(key: string): boolean {
  return held.has(key)
}

/** Resolves once the present holder is done (at once when there is none). Somebody else may hold it by then: look again. */
export async function whenFree(key: string): Promise<void> {
  await held.get(key)?.free
}

/** For tests (the app starts again): nobody holds anything. */
export function resetLocks(): void {
  held.clear()
}

/** Waits for the lock and takes it. */
export async function lockFile(key: string): Promise<() => void> {
  for (;;) {
    const release = tryLock(key)
    if (release) return release
    await whenFree(key)
  }
}
