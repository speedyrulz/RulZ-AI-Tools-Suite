// Prompt library (0.72.0): the saved prompts, kept in "<app data>\prompts.json". No Electron import: the file dialogs
// are handed in by index.ts.
import { randomUUID } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { cleanPrompt, MAX_PROMPTS, MAX_PROMPT_TEXT, MAX_PROMPT_TITLE, parsePromptFile, type SavedPrompt } from '@shared/prompts'
import { corruptName, readJson, writeJsonAtomic } from '../util/jsonFile'

const MAX_IMPORT_BYTES = 5 * 1024 * 1024

export class PromptStore {
  private list: SavedPrompt[] = []
  private loaded: Promise<void> | null = null
  private changes: Promise<unknown> = Promise.resolve()

  constructor(
    private readonly path: string,
    private readonly now: () => number = Date.now
  ) {}

  private load(): Promise<void> {
    const none = { prompts: [] }
    this.loaded ??= readJson<{ prompts?: unknown } | null>(this.path, none).then(async (body) => {
      const t = this.now()
      this.list = []
      const prompts = body?.prompts
      if (!Array.isArray(prompts)) {
        // Valid JSON of the wrong kind (a bare list, for example): kept aside, so the next save cannot destroy it.
        const aside = corruptName(this.path)
        await fs.rename(this.path, aside).catch(() => fs.copyFile(this.path, aside))
        console.warn(`${this.path} did not hold a prompt list; kept it as ${aside}.`)
        return
      }
      for (const p of prompts) {
        const clean = cleanPrompt(p, t)
        if (clean && clean.id && !this.list.some((x) => x.id === clean.id)) this.list.push(clean)
      }
    }).catch((e) => {
      // Read again at the next use.
      this.loaded = null
      throw e
    })
    return this.loaded
  }

  /** One change after another, each on a copy of the list (null = nothing to change); memory only changes once the file is written. */
  private async change(edit: (list: SavedPrompt[]) => SavedPrompt[] | null): Promise<void> {
    await this.load()
    const run = this.changes.then(async () => {
      const next = edit([...this.list])
      if (!next) return
      await writeJsonAtomic(this.path, { version: 1, prompts: next })
      this.list = next
    })
    // A change that failed must not stop the next one.
    this.changes = run.catch(() => undefined)
    return run
  }

  private sorted(): SavedPrompt[] {
    return [...this.list].sort((a, b) => a.title.localeCompare(b.title, undefined, { sensitivity: 'base', numeric: true }))
  }

  async all(): Promise<SavedPrompt[]> {
    await this.load()
    return this.sorted()
  }

  async save(raw: unknown): Promise<SavedPrompt[]> {
    await this.load()
    const r = (raw ?? {}) as Record<string, unknown>
    if (typeof r.title !== 'string' || !r.title.trim()) throw new Error('Give the prompt a title.')
    if (r.title.trim().length > MAX_PROMPT_TITLE) throw new Error(`The title can be at most ${MAX_PROMPT_TITLE} characters.`)
    if (typeof r.text !== 'string' || !r.text.trim()) throw new Error('The prompt has no text.')
    if (r.text.length > MAX_PROMPT_TEXT) throw new Error(`The text can be at most ${MAX_PROMPT_TEXT.toLocaleString()} characters.`)
    const { title, text } = r
    const t = this.now()
    const id = typeof r.id === 'string' ? r.id : ''
    await this.change((list) => {
      const at = id ? list.findIndex((p) => p.id === id) : -1
      if (id && at < 0) throw new Error('That prompt was deleted meanwhile.')
      if (at >= 0) {
        const old = list[at]
        list[at] = { ...old, ...cleanPrompt({ ...old, title, text }, t)!, id: old.id, createdAt: old.createdAt, updatedAt: t, uses: old.uses }
      } else {
        if (list.length >= MAX_PROMPTS) throw new Error(`The library holds at most ${MAX_PROMPTS} prompts. Delete some first.`)
        list.push({ ...cleanPrompt({ title, text }, t)!, id: randomUUID(), createdAt: t, updatedAt: t, uses: 0 })
      }
      return list
    })
    return this.sorted()
  }

  async remove(id: string): Promise<SavedPrompt[]> {
    await this.change((list) => list.filter((p) => p.id !== id))
    return this.sorted()
  }

  async used(id: string): Promise<void> {
    await this.change((list) => (list.some((p) => p.id === id) ? list.map((p) => (p.id === id ? { ...p, uses: p.uses + 1 } : p)) : null))
  }

  /** Adds the prompts of an exported file; one with the same title and text as a saved one is skipped. */
  async importFile(file: string): Promise<{ added: number; skipped: number; list: SavedPrompt[] }> {
    await this.load()
    const st = await fs.stat(file)
    if (st.size > MAX_IMPORT_BYTES) throw new Error('The file is too large for a prompt list.')
    let body: unknown
    try {
      body = JSON.parse((await fs.readFile(file, 'utf8')).replace(/^\uFEFF/, ''))
    } catch {
      throw new Error('The file is not JSON.')
    }
    const t = this.now()
    const incoming = parsePromptFile(body, t)
    let added = 0
    let skipped = 0
    await this.change((list) => {
      for (const p of incoming) {
        if (list.some((x) => x.title === p.title && x.text === p.text) || list.length >= MAX_PROMPTS) {
          skipped++
          continue
        }
        list.push({ ...p, id: randomUUID(), uses: 0 })
        added++
      }
      return added ? list : null
    })
    return { added, skipped, list: this.sorted() }
  }

  async exportFile(file: string): Promise<number> {
    await this.load()
    const prompts = this.sorted().map(({ title, text, createdAt, updatedAt }) => ({ title, text, createdAt, updatedAt }))
    await writeJsonAtomic(file, { app: 'RulZ LLM Suite', kind: 'prompts', version: 1, prompts })
    return prompts.length
  }
}
