// Prompt library (0.72.0): saved prompts with fill-in fields, used from the chat box with a "/" command. Pure functions
// shared by main (the store) and the window (the picker and the fill-in form).

export interface SavedPrompt {
  id: string
  /** What the "/" list shows and matches; also the command: "/summarize" matches the title "Summarize". */
  title: string
  /** The text, with fields written {{name}} or {{name|default}}. */
  text: string
  createdAt: number
  updatedAt: number
  /** Times it was used, to list the common ones first. */
  uses: number
}

export interface PromptField {
  name: string
  default: string
  /** A field the app fills itself: {{date}}, {{time}}, {{clipboard}}. */
  builtin: boolean
}

export const MAX_PROMPTS = 500
export const MAX_PROMPT_TEXT = 20000
export const MAX_PROMPT_TITLE = 80

export const BUILTIN_FIELDS = ['date', 'time', 'clipboard'] as const
const FIELD_RE = /\{\{\s*([A-Za-z][A-Za-z0-9 _-]{0,39}?)\s*(?:\|([^}]{0,200}))?\}\}/g

/** The fields of a text, each once, in the order they first appear. */
export function promptFields(text: string): PromptField[] {
  const out: PromptField[] = []
  for (const m of text.matchAll(FIELD_RE)) {
    const name = m[1].trim()
    if (out.some((f) => f.name.toLowerCase() === name.toLowerCase())) continue
    out.push({ name, default: (m[2] ?? '').trim(), builtin: (BUILTIN_FIELDS as readonly string[]).includes(name.toLowerCase()) })
  }
  return out
}

/** The text with every field replaced: by `values` (by name, any case), else by its default. */
export function fillPrompt(text: string, values: Record<string, string>): string {
  const lower = new Map(Object.entries(values).map(([k, v]) => [k.toLowerCase(), v]))
  return text.replace(FIELD_RE, (_all, name: string, def?: string) => lower.get(name.trim().toLowerCase()) ?? (def ?? '').trim())
}

/** Values of the built-in fields at `now`. */
export function builtinValues(now: Date, clipboard: string): Record<string, string> {
  return {
    date: now.toLocaleDateString(undefined, { year: 'numeric', month: 'long', day: 'numeric' }),
    time: now.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' }),
    clipboard
  }
}

/** The "/" command typed so far: "/sum" gives "sum"; null when the box does not hold a command. */
export function slashQuery(text: string): string | null {
  const m = /^\/([^\s/]{0,40})$/.exec(text)
  return m ? m[1] : null
}

/** Only letters and digits count, of every script. */
const norm = (s: string): string => s.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{M}\p{N}]+/gu, '')

/** Prompts that match a "/" query: titles starting with it first, then containing it, the most used first in each. */
export function matchPrompts(list: SavedPrompt[], query: string, max = 8): SavedPrompt[] {
  const q = norm(query)
  const score = (p: SavedPrompt): number => {
    const t = norm(p.title)
    // Nothing typed yet lists every prompt; a query of signs alone matches none.
    if (!q) return query ? 0 : 1
    if (t.startsWith(q)) return 2
    if (t.includes(q) || norm(p.text).includes(q)) return 1
    return 0
  }
  return list
    .map((p) => ({ p, s: score(p) }))
    .filter((x) => x.s > 0)
    .sort((a, b) => b.s - a.s || b.p.uses - a.p.uses || a.p.title.localeCompare(b.p.title))
    .slice(0, max)
    .map((x) => x.p)
}

/** A prompt from a file or the window, or null when it is not one. */
export function cleanPrompt(raw: unknown, now: number): SavedPrompt | null {
  const r = (raw ?? {}) as Record<string, unknown>
  const title = typeof r.title === 'string' ? r.title.trim().replace(/\s+/g, ' ').slice(0, MAX_PROMPT_TITLE) : ''
  const text = typeof r.text === 'string' ? r.text.slice(0, MAX_PROMPT_TEXT) : ''
  if (!title || !text.trim()) return null
  const id = typeof r.id === 'string' && /^[A-Za-z0-9_-]{1,64}$/.test(r.id) ? r.id : ''
  const num = (v: unknown, d: number): number => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : d)
  return { id, title, text, createdAt: num(r.createdAt, now), updatedAt: num(r.updatedAt, now), uses: Math.floor(num(r.uses, 0)) }
}

/** Prompts from an exported file ({ prompts: [...] } or a bare list); entries that are not prompts are left out. */
export function parsePromptFile(body: unknown, now: number): SavedPrompt[] {
  const list = Array.isArray(body) ? body : Array.isArray((body as { prompts?: unknown })?.prompts) ? (body as { prompts: unknown[] }).prompts : null
  if (!list) throw new Error('This file holds no prompts.')
  return list.map((p) => cleanPrompt(p, now)).filter((p): p is SavedPrompt => !!p)
}

export interface PromptsIpcInvoke {
  'prompts:list': () => SavedPrompt[]
  /** Adds (empty id) or changes a prompt. Returns the whole list. */
  'prompts:save': (prompt: Pick<SavedPrompt, 'id' | 'title' | 'text'>) => SavedPrompt[]
  'prompts:delete': (id: string) => SavedPrompt[]
  /** Counts a use (to list common prompts first). */
  'prompts:used': (id: string) => void
  /** Asks for a JSON file and adds its prompts; a prompt with the same title and text is not added twice. Null when cancelled. */
  'prompts:import': () => { added: number; skipped: number; list: SavedPrompt[] } | null
  /** Asks where to save every prompt as JSON. Null when cancelled. */
  'prompts:export': () => { path: string; count: number } | null
}
