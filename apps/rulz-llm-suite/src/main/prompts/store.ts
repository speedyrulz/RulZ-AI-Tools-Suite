// Prompt library (0.72.0): the saved prompts, kept in "<app data>\prompts.json". No Electron import: the file dialogs
// are handed in by index.ts.
import { randomUUID } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { cleanPrompt, MAX_PROMPTS, MAX_PROMPT_TEXT, MAX_PROMPT_TITLE, parsePromptFile, type SavedPrompt } from '@shared/prompts'
import { readJson, writeJsonAtomic } from '../util/jsonFile'

const MAX_IMPORT_BYTES = 5 * 1024 * 1024

export class PromptStore {
  private list: SavedPrompt[] = []
  private loaded: Promise<void> | null = null
  private saving: Promise<void> = Promise.resolve()

  constructor(
    private readonly path: string,
    private readonly now: () => number = Date.now
  ) {}

  private load(): Promise<void> {
    this.loaded ??= readJson<{ prompts?: unknown }>(this.path, {}).then((body) => {
      const t = this.now()
      this.list = []
      for (const p of Array.isArray(body?.prompts) ? body.prompts : []) {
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

  private persist(): Promise<void> {
    const data = { version: 1, prompts: structuredClone(this.list) }
    // A write that failed must not stop the next one.
    this.saving = this.saving.catch(() => undefined).then(() => writeJsonAtomic(this.path, data))
    return this.saving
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
    const t = this.now()
    const id = typeof r.id === 'string' ? r.id : ''
    const at = id ? this.list.findIndex((p) => p.id === id) : -1
    if (id && at < 0) throw new Error('That prompt was deleted meanwhile.')
    if (at >= 0) {
      const old = this.list[at]
      this.list[at] = { ...old, ...cleanPrompt({ ...old, title: r.title, text: r.text }, t)!, id: old.id, createdAt: old.createdAt, updatedAt: t, uses: old.uses }
    } else {
      if (this.list.length >= MAX_PROMPTS) throw new Error(`The library holds at most ${MAX_PROMPTS} prompts. Delete some first.`)
      this.list.push({ ...cleanPrompt({ title: r.title, text: r.text }, t)!, id: randomUUID(), createdAt: t, updatedAt: t, uses: 0 })
    }
    await this.persist()
    return this.sorted()
  }

  async remove(id: string): Promise<SavedPrompt[]> {
    await this.load()
    this.list = this.list.filter((p) => p.id !== id)
    await this.persist()
    return this.sorted()
  }

  async used(id: string): Promise<void> {
    await this.load()
    const p = this.list.find((x) => x.id === id)
    if (!p) return
    p.uses++
    await this.persist()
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
    for (const p of incoming) {
      if (this.list.some((x) => x.title === p.title && x.text === p.text) || this.list.length >= MAX_PROMPTS) {
        skipped++
        continue
      }
      this.list.push({ ...p, id: randomUUID(), uses: 0 })
      added++
    }
    if (added) await this.persist()
    return { added, skipped, list: this.sorted() }
  }

  async exportFile(file: string): Promise<number> {
    await this.load()
    const prompts = this.sorted().map(({ title, text, createdAt, updatedAt }) => ({ title, text, createdAt, updatedAt }))
    await writeJsonAtomic(file, { app: 'RulZ LLM Suite', kind: 'prompts', version: 1, prompts })
    return prompts.length
  }
}
