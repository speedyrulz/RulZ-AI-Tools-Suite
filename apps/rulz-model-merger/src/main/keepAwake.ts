// Keeps Windows from going to sleep by itself while long work runs. Each kind of work sets its own reason, and one blocker
// is held for as long as any reason is left. The screen may still turn off.

export interface KeepAwake {
  set(reason: string, on: boolean): void
  /** The app is quitting: lets go for good. */
  release(): void
}

/** start and stop are Electron's powerSaveBlocker. A call that fails never reaches the job: it is tried again at the next set. */
export function keepAwake(start: () => number, stop: (id: number) => void): KeepAwake {
  const reasons = new Set<string>()
  let blocker: number | null = null
  let released = false
  const sync = (): void => {
    try {
      if (reasons.size > 0 && blocker === null) blocker = start()
      else if (reasons.size === 0 && blocker !== null) {
        stop(blocker)
        blocker = null
      }
    } catch {
      // Staying awake is a help, not a condition.
    }
  }
  return {
    set(reason, on) {
      if (released) return
      if (on) reasons.add(reason)
      else reasons.delete(reason)
      sync()
    },
    release() {
      released = true
      reasons.clear()
      sync()
    }
  }
}
