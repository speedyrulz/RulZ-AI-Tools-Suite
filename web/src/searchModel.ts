// The Ctrl+K search without a screen: what is searchable, how a query matches, and what each result does. Every result only
// goes somewhere (a place, a run, a topic, a setting on the Train page); nothing here starts, queues or changes anything.
import { placeHref, PLACES } from './router'
import { runHref, SETTINGS_HREF } from './route'
import { findSetting, hiddenReason } from './settingJump'
import { TRAIN_BASE, type Layout } from './trainModel'
import type { IndexTopic } from './helpStore'
import type { RunRow } from './runTypes'
import type { Draft, Schema } from './trainTypes'

export const GROUPS = ['Settings', 'Runs', 'Places and pages', 'Help topics'] as const
export type SearchGroup = (typeof GROUPS)[number]

export type SearchAction =
  | { kind: 'nav'; href: string }
  | { kind: 'classic' }
  | { kind: 'run'; id: string }
  | { kind: 'topic'; id: string }
  | { kind: 'setting'; key: string }

export interface SearchEntry {
  id: string
  group: SearchGroup
  title: string
  /** The second line: where it is, what it is. */
  sub: string
  /** What is matched, each text with a weight. */
  hay: { text: string; w: number }[]
  action: SearchAction
  /** A note under the result (a setting that is hidden now, or has no control). */
  note?: string
}

export interface SearchSources {
  schema: Schema | null
  layout: Layout | null
  draft: Draft | null
  runs: RunRow[]
  topics: IndexTopic[]
}

export function buildEntries(src: SearchSources): SearchEntry[] {
  const out: SearchEntry[] = []
  const { schema, layout, draft } = src
  for (const s of schema?.settings ?? []) {
    const found = findSetting(layout, s.key)
    let note: string | undefined
    if (!found) note = 'No control on the Train page: opens its help text'
    else {
      const why = hiddenReason(found, draft, layout!, schema)
      if (why) note = `Not shown now: ${why}`
    }
    out.push({
      id: `setting:${s.key}`,
      group: 'Settings',
      title: s.label || s.key,
      sub: `${s.section}${s.subgroup ? ` > ${s.subgroup}` : ''}`,
      hay: [
        { text: s.label, w: 3 },
        { text: s.key.replace(/_/g, ' '), w: 2 },
        { text: s.key, w: 2 },
        { text: s.section, w: 1 },
        { text: s.subgroup, w: 1 },
        ...s.form_keys.filter((k) => k !== s.key).map((k) => ({ text: k.replace(/_/g, ' '), w: 1 }))
      ],
      action: { kind: 'setting', key: s.key },
      note
    })
  }
  for (const r of src.runs) {
    const title = r.label || r.name || r.id
    out.push({
      id: `run:${r.id}`,
      group: 'Runs',
      title,
      sub: [r.state, r.model, r.adapter].filter(Boolean).join(' · '),
      hay: [
        { text: r.label, w: 3 },
        { text: r.name, w: 3 },
        { text: r.job, w: 2 },
        { text: r.model, w: 1 },
        { text: r.adapter, w: 1 },
        { text: r.state, w: 0.5 },
        { text: r.experiment?.name ?? '', w: 1 }
      ],
      action: { kind: 'run', id: r.id }
    })
  }
  const page = (id: string, title: string, sub: string, action: SearchAction, extra = '') =>
    out.push({ id: `page:${id}`, group: 'Places and pages', title, sub, hay: [{ text: title, w: 3 }, { text: sub, w: 1 }, { text: extra, w: 1 }], action })
  for (const p of PLACES) page(p.id, p.label, 'Place', { kind: 'nav', href: placeHref(p.id) })
  page('settings', 'Settings', 'Page: notifications, folders, keys', { kind: 'nav', href: SETTINGS_HREF }, 'tokens keys api hugging face civitai vast.ai notifications folders')
  for (const s of layout?.sections ?? []) page(`train-${s.id}`, `Train: ${s.name}`, 'Section of the Train page', { kind: 'nav', href: `${TRAIN_BASE}/${s.id}` })
  page('classic', 'Back to the classic UI', 'Leaves the new UI', { kind: 'classic' }, 'old webui')
  for (const t of src.topics) {
    out.push({
      id: `topic:${t.id}`,
      group: 'Help topics',
      title: t.title,
      sub: t.summary,
      hay: [{ text: t.title, w: 3 }, { text: t.summary, w: 1 }, ...t.headings.map((h) => ({ text: h, w: 1 })), { text: t.words, w: 0.4 }],
      action: { kind: 'topic', id: t.id }
    })
  }
  return out
}

// ---------------------------------------------------------------- matching

const norm = (s: string): string => s.toLowerCase()

/** One word against one text: how well it matches (0 = not at all): the whole text, its start, the start of a word in it, or inside it. */
function wordScore(word: string, text: string): number {
  const t = norm(text)
  if (!t) return 0
  if (t === word) return 100
  if (t.startsWith(word)) return 60
  const at = t.indexOf(word)
  if (at >= 0) return /[\s_\-:>/.(]/.test(t[at - 1] ?? ' ') ? 45 : 25
  return 0
}

/** The score of an entry for a query: every word must match something; null when one does not. */
export function scoreEntry(query: string, e: SearchEntry): number | null {
  const words = norm(query).split(/[\s_]+/).filter(Boolean)
  if (!words.length) return 0
  let total = 0
  for (const w of words) {
    let best = 0
    for (const h of e.hay) best = Math.max(best, wordScore(w, h.text) * h.w)
    if (best <= 0) return null
    total += best
  }
  return total
}

export interface ResultGroup {
  group: SearchGroup
  entries: SearchEntry[]
}

const LIMIT: Record<SearchGroup, number> = { Settings: 8, Runs: 6, 'Places and pages': 6, 'Help topics': 6 }

/** The results, in the four groups' order. An empty query shows the places, a few runs and topics (no settings). */
export function search(entries: SearchEntry[], query: string): ResultGroup[] {
  const q = query.trim()
  const groups: ResultGroup[] = []
  for (const g of GROUPS) {
    const mine = entries.filter((e) => e.group === g)
    let list: SearchEntry[]
    if (!q) list = g === 'Settings' ? [] : mine.slice(0, g === 'Places and pages' ? 8 : 5)
    else {
      list = mine
        .map((e) => ({ e, s: scoreEntry(q, e) }))
        .filter((x): x is { e: SearchEntry; s: number } => x.s != null)
        .sort((a, b) => b.s - a.s || a.e.title.localeCompare(b.e.title))
        .slice(0, LIMIT[g])
        .map((x) => x.e)
    }
    if (list.length) groups.push({ group: g, entries: list })
  }
  return groups
}

/** The runs path of an entry (for the tests and the palette's link). */
export const entryHref = (e: SearchEntry): string | null =>
  e.action.kind === 'nav' ? e.action.href : e.action.kind === 'run' ? runHref(e.action.id) : null
