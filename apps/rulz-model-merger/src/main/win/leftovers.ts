// Cleaning up after a job: only "already gone" (ENOENT) is silent. Any other failure (a file held open, no access, a
// folder that is not empty) never stops the cleanup, but it is remembered, logged, and said in one sentence that names
// the file or folder left behind, so it is never a silent leak.

export const isEnoent = (e: unknown): boolean => (e as NodeJS.ErrnoException | null)?.code === 'ENOENT'

export class Leftovers {
  /** What is left, by path (a path is named once however often its removal was tried). */
  private readonly left = new Map<string, string>()

  constructor(private readonly log: (text: string) => void = (t) => console.warn(`[merger] ${t}`)) {}

  /** Runs one removal: ENOENT is fine, any other failure is remembered under `path`. Never throws. */
  async attempt(path: string, remove: () => Promise<unknown>): Promise<boolean> {
    try {
      await remove()
      this.left.delete(path)
      return true
    } catch (e) {
      if (isEnoent(e)) {
        this.left.delete(path)
        return true
      }
      const why = (e as NodeJS.ErrnoException).code ?? (e as Error).message
      if (!this.left.has(path)) this.log(`Could not remove ${path} (${why}).`)
      this.left.set(path, String(why))
      return false
    }
  }

  /** True when something is left. */
  get any(): boolean {
    return this.left.size > 0
  }

  /** The paths left, in the order they were first found. */
  paths(): string[] {
    return [...this.left.keys()]
  }

  /** One sentence naming everything left, or null when nothing is. */
  sentence(): string | null {
    if (!this.left.size) return null
    const items = [...this.left].map(([p, why]) => `${p} (${why})`)
    const one = this.left.size === 1
    return `Could not remove ${one ? 'a leftover file or folder' : `${this.left.size} leftover files or folders`} of this job: ${items.join('; ')}. Delete ${one ? 'it' : 'them'} by hand.`
  }
}

/** `text` followed by `note` (when there is one), as one message. */
export function withNote(text: string, note: string | null | undefined): string {
  return note ? `${text} ${note}` : text
}
