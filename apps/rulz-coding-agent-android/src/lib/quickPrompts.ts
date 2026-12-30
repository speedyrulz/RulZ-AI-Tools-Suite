// Saved quick prompts: one list on the phone for every project and computer. Pure list rules, so tests can run them.

export interface QuickPrompt {
  id: string
  text: string
}

export const MAX_QUICK_PROMPTS = 30
export const MAX_QUICK_PROMPT_CHARS = 2000

export type QuickPromptResult = { ok: true; list: QuickPrompt[] } | { ok: false; reason: string }

const clean = (text: string): string => text.trim()
const key = (text: string): string => clean(text).replace(/\s+/g, ' ').toLowerCase()

/** Reads what was saved: anything that isn't a list of prompts with text is dropped, so an old or damaged value never breaks the row. */
export function sanitizeQuickPrompts(raw: unknown): QuickPrompt[] {
  if (!Array.isArray(raw)) return []
  const out: QuickPrompt[] = []
  for (const r of raw) {
    const o = r as Partial<QuickPrompt> | null
    if (!o || typeof o.id !== 'string' || typeof o.text !== 'string') continue
    const text = clean(o.text).slice(0, MAX_QUICK_PROMPT_CHARS)
    if (!text || out.some((p) => p.id === o.id || key(p.text) === key(text))) continue
    out.push({ id: o.id, text })
  }
  return out.slice(0, MAX_QUICK_PROMPTS)
}

/** Adds a prompt at the front. Empty text, a copy of one already saved, and a full list are turned down. */
export function addQuickPrompt(list: QuickPrompt[], text: string, id: string): QuickPromptResult {
  const t = clean(text)
  if (!t) return { ok: false, reason: 'Type something in the box first.' }
  if (t.length > MAX_QUICK_PROMPT_CHARS) return { ok: false, reason: `A quick prompt can have up to ${MAX_QUICK_PROMPT_CHARS} characters.` }
  if (list.some((p) => key(p.text) === key(t))) return { ok: false, reason: 'You already saved that.' }
  if (list.length >= MAX_QUICK_PROMPTS) return { ok: false, reason: `You can save up to ${MAX_QUICK_PROMPTS} quick prompts. Delete one first.` }
  return { ok: true, list: [{ id, text: t }, ...list] }
}

/** Changes the text of one prompt; empty text and a copy of another prompt are turned down. */
export function editQuickPrompt(list: QuickPrompt[], id: string, text: string): QuickPromptResult {
  const t = clean(text)
  if (!list.some((p) => p.id === id)) return { ok: false, reason: 'That quick prompt is gone.' }
  if (!t) return { ok: false, reason: 'A quick prompt can’t be empty. Delete it instead.' }
  if (t.length > MAX_QUICK_PROMPT_CHARS) return { ok: false, reason: `A quick prompt can have up to ${MAX_QUICK_PROMPT_CHARS} characters.` }
  if (list.some((p) => p.id !== id && key(p.text) === key(t))) return { ok: false, reason: 'You already saved that.' }
  return { ok: true, list: list.map((p) => (p.id === id ? { ...p, text: t } : p)) }
}

export function deleteQuickPrompt(list: QuickPrompt[], id: string): QuickPrompt[] {
  return list.filter((p) => p.id !== id)
}

/** Puts a deleted prompt back where it was in `order` (ids, as before the deletions); turned down when the same text was
 *  saved again or the list is full. */
export function restoreQuickPrompt(list: QuickPrompt[], prompt: QuickPrompt, order: string[]): QuickPromptResult {
  if (list.some((p) => p.id === prompt.id || key(p.text) === key(prompt.text))) return { ok: false, reason: 'You already saved that.' }
  if (list.length >= MAX_QUICK_PROMPTS) return { ok: false, reason: `You can save up to ${MAX_QUICK_PROMPTS} quick prompts. Delete one first.` }
  const place = order.indexOf(prompt.id)
  const next = list.findIndex((p) => order.indexOf(p.id) > place)
  const at = next < 0 ? list.length : next
  return { ok: true, list: [...list.slice(0, at), prompt, ...list.slice(at)] }
}

/** What tapping a chip does to the box: an empty box takes the prompt; a box with text gets the prompt added on a new line. Never sends. */
export function withQuickPrompt(current: string, prompt: string): string {
  if (!current.trim()) return prompt
  return `${current.replace(/\s+$/, '')}\n${prompt}`
}

/** The chip's label: the first line, cut short. */
export function quickPromptLabel(text: string, max = 28): string {
  const line = text.split(/\r?\n/).find((l) => l.trim())?.trim() ?? ''
  return line.length > max ? `${line.slice(0, max - 1).trimEnd()}…` : line
}
