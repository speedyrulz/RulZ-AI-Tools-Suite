// The hand-over of unsaved quantization mixes while a window unloads (close, Ctrl+R reload). The renderer cannot await anything
// while it unloads, so it sends the mixes with a synchronous IPC call; the main process answers at once and writes in the
// background. before-quit waits for these writes (whenIdle).
import { BrowserWindow } from 'electron'
import type { QuantMix } from '@shared/quant'

export interface UnloadSenderEvent {
  senderFrame?: { parent: unknown } | null
  sender?: unknown
  returnValue?: unknown
}

export interface UnloadSaveDeps {
  /** Starts the write (QuantService.saveMixes; its report store runs it after every save already sent). */
  save: (reportId: string, mixes: QuantMix[]) => Promise<unknown>
  /** Tells the user a write failed: the window is gone, so a dialog is the only place left. */
  fail: (message: string) => void
}

/** Same rule as handle() in ipc.ts: only one of our windows, from its top frame; a frame that is already gone (senderFrame
 *  null) counts when its web contents are a window's. */
export function senderIsOurWindow(event: UnloadSenderEvent): boolean {
  const frame = event.senderFrame
  if (frame) return frame.parent === null
  return BrowserWindow.fromWebContents(event.sender as never) !== null
}

export class UnloadSaves {
  private readonly pending = new Set<Promise<void>>()

  constructor(private readonly deps: UnloadSaveDeps) {}

  /** The ipcMain.on('quant:saveMixesOnUnload') body. Answers true at once when the write was started, false when refused. */
  handle(event: UnloadSenderEvent, reportId: unknown, mixes: unknown): void {
    if (!senderIsOurWindow(event) || typeof reportId !== 'string' || !Array.isArray(mixes)) {
      event.returnValue = false
      return
    }
    let started: Promise<unknown>
    try {
      started = this.deps.save(reportId, mixes as QuantMix[])
    } catch (e) {
      started = Promise.reject(e)
    }
    const write: Promise<void> = started.then(
      () => undefined,
      (e) => this.deps.fail(`The mix edits could not be saved: ${e instanceof Error ? e.message : String(e)}`)
    ).finally(() => {
      this.pending.delete(write)
    })
    this.pending.add(write)
    event.returnValue = true
  }

  /** Tracks an ordinary save (quant:saveMixes) so the quit waits for it as well: a save still being written when the last
   *  window closes would otherwise be cut off. Returns the save's own promise, so the page still gets its result. A failure
   *  when no window is left to show it goes to the dialog. */
  track<T>(started: Promise<T>, noWindowLeft: () => boolean): Promise<T> {
    const write: Promise<void> = started
      .then(
        () => undefined,
        (e) => {
          if (noWindowLeft()) this.deps.fail(`The mix edits could not be saved: ${e instanceof Error ? e.message : String(e)}`)
        }
      )
      .finally(() => {
        this.pending.delete(write)
      })
    this.pending.add(write)
    return started
  }

  /** Resolves when every write handed over or tracked so far has ended (never rejects). */
  async whenIdle(): Promise<void> {
    while (this.pending.size > 0) await Promise.all([...this.pending]).catch(() => undefined)
  }

  get size(): number {
    return this.pending.size
  }
}
