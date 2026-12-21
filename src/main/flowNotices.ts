import { readFile, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { readState, readWorkflow, type Status, type Workflow } from '@shared/flow/run'

// A Windows notification when a workflow waits for the user, is done or failed: once for each such change, while the
// launcher runs (in the tray, normally). The files are looked at every few seconds, the window open or not. The first look
// only takes note of what is there, so a start of the launcher announces nothing old. A state that cannot be read now
// changes nothing: the last one counts until it can be read again.

export interface Notice {
  title: string
  body: string
}

export interface NoticeDeps {
  runs(): Promise<string[]>
  notify(notice: Notice): void
  everyMs?: number
  log?(line: string): void
}

const TOLD: readonly Status[] = ['waiting-for-you', 'done', 'failed']

interface Seen {
  file: string
  key: string
  workflow: Workflow | null
}

/** What a notice says of a run that came to this status. */
export function noticeOf(name: string, status: Status, step: { type: 'job' | 'review'; kind?: string } | null, error: string | null): Notice | null {
  if (status === 'waiting-for-you') {
    const what = step?.type === 'review' ? 'Look at the pictures, then go on.' : 'The dataset check wants you to look at it, then go on.'
    return { title: `${name} waits for you`, body: what }
  }
  if (status === 'done') return { title: `${name} is done`, body: 'Open Workflows to see the result.' }
  if (status === 'failed') {
    const why = (error ?? 'Something went wrong.').slice(0, 200)
    return { title: `${name} stopped with a problem`, body: why }
  }
  return null
}

export class FlowNotices {
  private timer: ReturnType<typeof setInterval> | null = null
  private busy = false
  private first = true
  private readonly seen = new Map<string, Seen>()

  constructor(private readonly d: NoticeDeps) {}

  start(): void {
    if (this.timer) return
    this.timer = setInterval(() => void this.tick(), this.d.everyMs ?? 5000)
    this.timer.unref?.()
    void this.tick()
  }

  dispose(): void {
    if (this.timer) clearInterval(this.timer)
    this.timer = null
  }

  async tick(): Promise<void> {
    if (this.busy) return
    this.busy = true
    try {
      let folders: string[]
      try {
        folders = await this.d.runs()
      } catch {
        return
      }
      for (const f of folders) await this.lookAt(f, this.first)
      for (const f of [...this.seen.keys()]) if (!folders.includes(f)) this.seen.delete(f)
      this.first = false
    } catch (e) {
      this.d.log?.(`Workflow notices: ${String(e)}`)
    } finally {
      this.busy = false
    }
  }

  private async lookAt(folder: string, first: boolean): Promise<void> {
    const file = join(folder, 'state.json')
    let sig: string
    try {
      const st = await stat(file)
      sig = `${st.mtimeMs}:${st.size}`
    } catch {
      // Not begun, or not there now.
      if (!this.seen.has(folder)) this.seen.set(folder, { file: '', key: '', workflow: null })
      return
    }
    const was = this.seen.get(folder)
    if (was?.file === sig) return
    let workflow = was?.workflow ?? null
    let state
    try {
      workflow ??= readWorkflow(JSON.parse(await readFile(join(folder, 'workflow.json'), 'utf8')))
      if (!workflow) return
      const s = readState(JSON.parse(await readFile(file, 'utf8')), workflow)
      if (typeof s === 'string') return
      state = s
    } catch {
      // (read again on the next look)
      return
    }
    const at = state.steps[state.step]
    const key = `${state.status} ${state.step} ${at?.attempt ?? 0}`
    this.seen.set(folder, { file: sig, key, workflow })
    // A run seen for the first time after the launcher started is only noted; one made since is new to the user.
    if ((first && !was) || was?.key === key || !TOLD.includes(state.status)) return
    const step = workflow.steps.find((x) => x.id === state.step) ?? null
    const notice = noticeOf(workflow.name, state.status, step && { type: step.type, ...(step.type === 'job' ? { kind: step.kind } : {}) }, at?.error?.message ?? null)
    if (notice) this.d.notify(notice)
  }
}
