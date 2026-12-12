import { describe, expect, it } from 'vitest'
import { linkTarget, parseInline, parseMarkdown } from './markdownModel'
import { helpHash, parseHelpHash } from './helpStore'
import { buildEntries, scoreEntry, search, type SearchEntry } from './searchModel'
import { FIRST_RUN_KEY, lookWasChosen, markFirstRunSeen, shouldShowFirstRun } from './firstRunModel'
import { buildLayout } from './trainModel'
import { draftFixture, schemaFixture } from './trainFixtures'
import type { IndexTopic } from './helpStore'
import type { RunRow } from './runTypes'

class Mem {
  m = new Map<string, string>()
  getItem(k: string) { return this.m.get(k) ?? null }
  setItem(k: string, v: string) { this.m.set(k, v) }
}

describe('the safe Markdown reader', () => {
  it('reads headings, lists, code, tables, bold, italic and inline code', () => {
    const b = parseMarkdown('# Title\n\nSome **bold** and *em* and `code`.\n\n- one\n- two\n  - nested\n\n1. a\n2. b\n\n```\nx = 1\n```\n\n| A | B |\n|---|---|\n| 1 | 2 |\n')
    expect(b.map((x) => x.t)).toEqual(['h', 'p', 'ul', 'ol', 'code', 'table'])
    const ul = b[2] as { items: { sub?: unknown }[] }
    expect(ul.items).toHaveLength(2)
    expect(ul.items[1].sub).toBeTruthy()
    expect((b[5] as { rows: unknown[] }).rows).toHaveLength(1)
  })

  it('keeps an HTML string as text: nothing becomes an element', () => {
    const [p] = parseMarkdown('<script>alert(1)</script> and <img src=x onerror=alert(1)>')
    expect(p.t).toBe('p')
    const inl = (p as { c: { t: string; v?: string }[] }).c
    expect(inl.every((x) => x.t === 'text')).toBe(true)
    expect(inl.map((x) => x.v).join('')).toContain('<script>alert(1)</script>')
  })

  it('allows topic:, setting: and https links, and shows the words of any other link without a link', () => {
    expect(linkTarget('topic:lora-basics')).toEqual({ kind: 'topic', value: 'lora-basics' })
    expect(linkTarget('setting:lora_rank')).toEqual({ kind: 'setting', value: 'lora_rank' })
    expect(linkTarget('https://example.com/a')?.kind).toBe('url')
    for (const bad of ['javascript:alert(1)', 'http://example.com', '/relative', 'data:text/html,x', 'topic:', 'setting:a b']) expect(linkTarget(bad)).toBeNull()
    const out = parseInline('[click](javascript:alert)')
    expect(out).toEqual([{ t: 'text', v: 'click' }])
  })

  it('does not take snake_case for emphasis', () => {
    expect(parseInline('set lora_rank and lora_alpha')).toEqual([{ t: 'text', v: 'set lora_rank and lora_alpha' }])
  })
})

describe('the address of the Help panel', () => {
  it('writes and reads a topic, a setting and the list', () => {
    expect(parseHelpHash(helpHash({ kind: 'topic', id: 'lora' }))).toEqual({ kind: 'topic', id: 'lora' })
    expect(parseHelpHash(helpHash({ kind: 'setting', key: 'lora_rank' }))).toEqual({ kind: 'setting', key: 'lora_rank' })
    expect(parseHelpHash(helpHash({ kind: 'list' }))).toEqual({ kind: 'list' })
    expect(parseHelpHash('#other')).toBeNull()
    expect(parseHelpHash('')).toBeNull()
  })
})

describe('the search', () => {
  const schema = schemaFixture()
  const layout = buildLayout(schema)
  const draft = draftFixture()
  const runs = [{ id: 'history:a', label: 'Elena v4', name: 'elena_v4', job: 'elena_v4', model: 'Krea-2-Raw', adapter: 'lora', state: 'finished', experiment: null }] as unknown as RunRow[]
  const topics: IndexTopic[] = [{ id: 'lora', title: 'LoRA basics', summary: 'What rank means', headings: ['Rank and alpha'], words: 'rank alpha adapter' }]
  const entries = buildEntries({ schema, layout, draft, runs, topics })

  it('groups results as Settings, Runs, Places and pages, Help topics, in that order', () => {
    const g = search(entries, 'rank')
    expect(g.map((x) => x.group)).toEqual(['Settings', 'Help topics'])
    const all = search(entries, 'e')
    expect(all.map((x) => x.group)).toEqual(['Settings', 'Runs', 'Places and pages', 'Help topics'])
  })

  it('matches the label, the key, the section and a run name, with every word needed', () => {
    expect(search(entries, 'lora rank')[0].entries[0].title).toBe('Rank')
    expect(search(entries, 'learning_rate')[0].entries[0].title).toBe('Learning rate')
    expect(search(entries, 'elena')[0].group).toBe('Runs')
    expect(search(entries, 'rank xyzzy')).toEqual([])
    expect(search(entries, 'headings')).toEqual([])
    expect(search(entries, 'alpha')[1].entries[0].id).toBe('topic:lora') // a topic is found by its words
  })

  it('finds a config-only setting and says it opens its help text', () => {
    const e = search(entries, 'no control')[0].entries[0]
    expect(e.action).toEqual({ kind: 'setting', key: 'no_control' })
    expect(e.note).toMatch(/help text/)
  })

  it('says why a setting the draft hides is not shown', () => {
    const e = entries.find((x) => x.id === 'setting:reward_lr')!
    expect(e.note).toBe('Not shown now: shown when Reward steps is on')
  })

  it('only navigates: no entry starts or queues anything', () => {
    expect(new Set(entries.map((x) => x.action.kind))).toEqual(new Set(['setting', 'run', 'nav', 'classic', 'topic']))
    expect(entries.some((x) => /start|queue/i.test(x.title) && x.group === 'Places and pages')).toBe(false)
  })

  it('an empty query shows places, runs and topics but no settings', () => {
    expect(search(entries, '').map((x) => x.group)).toEqual(['Runs', 'Places and pages', 'Help topics'])
  })

  it('scores an exact word above a loose one', () => {
    const e = (title: string): SearchEntry => ({ id: title, group: 'Settings', title, sub: '', hay: [{ text: title, w: 3 }], action: { kind: 'setting', key: title } })
    expect(scoreEntry('rank', e('Rank'))!).toBeGreaterThan(scoreEntry('rank', e('Frank'))!)
    expect(scoreEntry('rank', e('Learning'))).toBeNull()
  })
})

describe('the first-run guide marker', () => {
  it('shows until it was seen, once per browser', () => {
    const s = new Mem()
    expect(shouldShowFirstRun(s)).toBe(true)
    markFirstRunSeen(s)
    expect(s.getItem(FIRST_RUN_KEY)).toBe('1')
    expect(shouldShowFirstRun(s)).toBe(false)
  })

  it('counts the classic look chooser as a look already chosen', () => {
    const s = new Mem()
    expect(lookWasChosen(s)).toBe(false)
    s.setItem('rulz.theme', 'light')
    expect(lookWasChosen(s)).toBe(true)
  })
})
