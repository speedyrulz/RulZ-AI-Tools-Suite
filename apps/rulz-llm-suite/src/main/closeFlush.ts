// The close-time handshake (data safety rule 4): before the window closes it is asked to save what is only in it, and it
// answers with what it could not save, so the user can be asked before that is lost.

export type FlushPart = 'novel' | 'chat'
const PARTS: FlushPart[] = ['novel', 'chat']

export class CloseFlush {
  /** How long the window may take to answer. A window that hangs must not keep the app from closing. */
  timeoutMs = 3000
  private answers = new Map<FlushPart, (failed: string[]) => void>()
  private running: Promise<string[]> | null = null

  /** `ask` sends the window its request; false = that part has nothing to save, so no answer is waited for. */
  constructor(private ask: (part: FlushPart) => boolean) {}

  /** Resolves to the names of what could not be saved. Calls that overlap share one round. */
  run(): Promise<string[]> {
    this.running ??= Promise.all(PARTS.map((part) => this.one(part)))
      .then((failed) => failed.flat())
      .finally(() => {
        // A cancelled close must not leave a settled promise that skips the next flush.
        this.running = null
      })
    return this.running
  }

  /** The window's answer for one part. */
  done(part: FlushPart, failed: unknown): void {
    this.answers.get(part)?.(Array.isArray(failed) ? failed.map(String) : [])
  }

  private one(part: FlushPart): Promise<string[]> {
    return new Promise((resolve) => {
      const finish = (failed: string[]): void => {
        clearTimeout(timer)
        this.answers.delete(part)
        resolve(failed)
      }
      const timer = setTimeout(() => finish([]), this.timeoutMs)
      this.answers.set(part, finish)
      if (!this.ask(part)) finish([])
    })
  }
}

const SHOWN = 8

/** The question before closing over unsaved text. Its first button closes. */
export function unsavedQuestion(failed: string[]): { message: string; detail: string; buttons: string[]; defaultId: number; cancelId: number } {
  const list = failed.slice(0, SHOWN).map((name) => `- ${name}`)
  if (failed.length > SHOWN) list.push(`- and ${failed.length - SHOWN} more`)
  return {
    message: 'Some text could not be saved. Close anyway?',
    detail: `${list.join('\n')}\n\nIf you close now, the unsaved changes are lost. If you cancel, the app keeps trying to save them.`,
    buttons: ['Close anyway', 'Cancel'],
    defaultId: 1,
    cancelId: 1
  }
}
