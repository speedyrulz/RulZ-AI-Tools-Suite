import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { obj } from '@shared/flow/contract'
import { readFlowSettings, type StoredFlowSettings } from '@shared/flow/settings'
import type { FlowSettings } from '@shared/flow/window'
import { renameRetrying } from './archive'

// The Workflows window's settings, `<userData>/flow/settings.json` (shared/flow/settings.ts). The launcher is their only
// writer; the runner reads `keepAwake` from the file at every change of a workflow's status.

const KEYS: Record<keyof FlowSettings, (v: unknown) => boolean> = {
  keepAwake: (v) => typeof v === 'boolean',
  theme: (v) => v === 'dark' || v === 'light'
}

/** A change from the window: only known keys with values of their kind; null when it is not one. */
export function readSettingsChange(x: unknown): Partial<FlowSettings> | null {
  if (!obj(x) || Array.isArray(x) || !Object.keys(x).length) return null
  const out: Partial<FlowSettings> = {}
  for (const [k, v] of Object.entries(x)) {
    if (!Object.hasOwn(KEYS, k) || !KEYS[k as keyof FlowSettings](v)) return null
    ;(out as Record<string, unknown>)[k] = v
  }
  return out
}

export class FlowSettingsStore {
  private saved: StoredFlowSettings | null = null
  private chain: Promise<unknown> = Promise.resolve()

  constructor(private readonly o: { userData: string; documents: string }) {}

  get file(): string {
    return join(this.o.userData, 'flow', 'settings.json')
  }

  /** The settings, read once from the file and then kept: nobody else writes it. */
  async read(): Promise<StoredFlowSettings> {
    try {
      return await this.load()
    } catch {
      // Held by another program for a moment: the defaults for now, and read again the next time.
      return readFlowSettings(undefined)
    }
  }

  /** As read, but throws when the file is there and can't be read: a change must not be written over it from the defaults. */
  private async load(): Promise<StoredFlowSettings> {
    if (this.saved) return { ...this.saved }
    let x: unknown
    try {
      x = JSON.parse(await readFile(this.file, 'utf8')) as unknown
    } catch (e) {
      // Not there yet, or damaged: the defaults, and the file is made new at the next change.
      if (!(e instanceof SyntaxError) && (e as NodeJS.ErrnoException).code !== 'ENOENT') {
        throw new Error('The settings of the Workflows window cannot be read right now. Try again.')
      }
    }
    this.saved ??= readFlowSettings(x)
    return { ...this.saved }
  }

  async view(): Promise<FlowSettings> {
    const s = await this.read()
    return { keepAwake: s.keepAwake, theme: s.theme }
  }

  /** Where new runs are saved. */
  async runsFolder(): Promise<string> {
    return (await this.read()).runsFolder ?? join(this.o.documents, 'RulZ Workflows')
  }

  /** Saves a change from the window. Throws a sentence for anything else than known keys with values of their kind. */
  change(x: unknown): Promise<FlowSettings> {
    const change = readSettingsChange(x)
    if (!change) return Promise.reject(new Error('That setting cannot be changed.'))
    return this.inTurn(async () => {
      await this.write({ ...(await this.load()), ...change })
      return this.view()
    })
  }

  setRunsFolder(folder: string): Promise<void> {
    return this.inTurn(async () => this.write({ ...(await this.load()), runsFolder: folder }))
  }

  private inTurn<T>(act: () => Promise<T>): Promise<T> {
    const turn = this.chain.then(act)
    this.chain = turn.catch(() => undefined)
    return turn
  }

  /** Written beside its place, then renamed: never half there. Kept in memory only once it is on the disk. */
  private async write(s: StoredFlowSettings): Promise<void> {
    await mkdir(join(this.o.userData, 'flow'), { recursive: true })
    const part = `${this.file}.part`
    await writeFile(part, JSON.stringify({ version: 1, ...s }, null, 1), 'utf8')
    await renameRetrying(part, this.file)
    this.saved = { ...s }
  }
}
