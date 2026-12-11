import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import { enterAction, matchesQuery, rankBySearch, searchScore, searchWords } from '@shared/search'
import type { AppView, CatalogApp, InstalledInfo, JobState } from '@shared/types'

/** A made-up app: every text empty unless the test gives it. */
function fake(id: string, over: Partial<CatalogApp> = {}): CatalogApp {
  return { ...CATALOG[0], id, name: id, tagline: '', description: '', category: '', highlights: [], keywords: [], ...over }
}

const order = (apps: CatalogApp[], query: string): string[] => rankBySearch(apps, query, (a) => a).map((a) => a.id)
const byId = (id: string): CatalogApp => CATALOG.find((a) => a.id === id)!
const rank = (query: string): string[] => order(CATALOG, query)

describe('searchWords', () => {
  it('lower-cases and splits on any whitespace', () => {
    expect(searchWords('  Wizard \t LoRA ')).toEqual(['wizard', 'lora'])
    expect(searchWords('   ')).toEqual([])
    expect(searchWords('')).toEqual([])
  })
})

describe('tiers of one word', () => {
  const score = (app: CatalogApp, q: string): number | null => searchScore(app, q)

  it('0: a word of the name starts with it (after a space, hyphen, dot or underscore too)', () => {
    expect(score(fake('a', { name: 'RulZ Image Grid' }), 'image')).toBe(0)
    expect(score(fake('a', { name: 'RulZ Image Grid' }), 'rul')).toBe(0)
    expect(score(fake('a', { name: 'Ace-Step_tool.exe' }), 'step')).toBe(0)
    expect(score(fake('a', { name: 'Ace-Step_tool.exe' }), 'tool')).toBe(0)
    expect(score(fake('a', { name: 'Ace-Step_tool.exe' }), 'exe')).toBe(0)
  })

  it('1: the name has it somewhere else', () => {
    expect(score(fake('a', { name: 'RulZ Image Grid' }), 'mage')).toBe(1001)
    expect(score(fake('a', { name: 'Trainer' }), 'ain')).toBe(1001)
  })

  it('2: a keyword or the id has it at a word start', () => {
    expect(score(fake('a', { name: 'x', keywords: ['hugging face'] }), 'face')).toBe(2000 + 2)
    expect(score(fake('hf-manager', { name: 'x' }), 'hf')).toBe(2002)
    expect(score(fake('hf-manager', { name: 'x' }), 'man')).toBe(2002)
    // Only at a word start: the middle of a keyword does not count (and nothing else has it).
    expect(score(fake('a', { name: 'x', keywords: ['hugging face'] }), 'gging')).toBeNull()
  })

  it('3: the tagline, a highlight or the category has it anywhere', () => {
    expect(score(fake('a', { name: 'x', tagline: 'Makes a collage' }), 'olla')).toBe(3003)
    expect(score(fake('a', { name: 'x', highlights: ['Fast export'] }), 'xpor')).toBe(3003)
    expect(score(fake('a', { name: 'x', category: 'Video' }), 'ide')).toBe(3003)
  })

  it('4: only the long description has it', () => {
    expect(score(fake('a', { name: 'x', description: 'Works with sidecar files' }), 'sidecar')).toBe(4004)
  })

  it('takes the best tier a word reaches, and ignores case', () => {
    const app = fake('a', { name: 'Grid Tool', keywords: ['grid'], tagline: 'grid', description: 'grid' })
    expect(score(app, 'GRID')).toBe(0)
  })

  it('null when the word is nowhere', () => {
    expect(score(fake('a', { name: 'x' }), 'zzz')).toBeNull()
  })
})

describe('several words', () => {
  const name = fake('n', { name: 'Alpha Beta' })
  const desc = fake('d', { name: 'x', description: 'alpha beta' })
  const mixed = fake('m', { name: 'Alpha', description: 'beta' })

  it('every word must match; a word that matches nowhere gives null', () => {
    expect(searchScore(name, 'alpha zzz')).toBeNull()
    expect(matchesQuery(name, 'alpha zzz')).toBe(false)
    expect(matchesQuery(name, 'beta alpha')).toBe(true)
    expect(matchesQuery(name, '  alpha \t beta ')).toBe(true)
  })

  it('ranks by the worst word first, then by the sum, then by the input order', () => {
    // worst: n 0, m 4, d 4; sum: n 0, m 4, d 8.
    expect(order([desc, mixed, name], 'alpha beta')).toEqual(['n', 'm', 'd'])
    expect(searchScore(name, 'alpha beta')).toBe(0)
    expect(searchScore(mixed, 'alpha beta')).toBe(4004)
    expect(searchScore(desc, 'alpha beta')).toBe(4008)
    // A worst tier of 1 beats a worst tier of 2 even when the sum is bigger.
    const low = fake('low', { name: 'xalphax xbetax xgammax' }) // 1 + 1 + 1 = worst 1, sum 3
    const high = fake('high', { name: 'alpha', tagline: 'beta' }) // 0 + 3 = worst 3, sum 3
    expect(order([high, low], 'alpha beta')).toEqual(['low', 'high'])
    // Equal scores keep the order they came in.
    const a = fake('a', { name: 'Same' })
    const b = fake('b', { name: 'Same' })
    expect(order([b, a], 'same')).toEqual(['b', 'a'])
    expect(order([a, b], 'same')).toEqual(['a', 'b'])
  })
})

describe('a query of very many words', () => {
  it('still ranks by the worst tier first (the sum cannot spill into it)', () => {
    const a = fake('a', { name: 'RulZ Alphabeta' }) // "pha" and "bet": tier 1 each
    const b = fake('b', { name: 'RulZ Pha Thing', keywords: ['bet'] }) // "pha" tier 0, "bet" tier 2
    const query = `${'pha '.repeat(1100)}bet`
    expect(order([b, a], query)).toEqual(['a', 'b'])
    expect(searchScore(a, query)!).toBeLessThan(searchScore(b, query)!)
  })
})

describe('rankBySearch', () => {
  it('drops what does not match, and a blank query keeps every item in order', () => {
    const list = [fake('b', { name: 'Beta' }), fake('a', { name: 'Alpha' }), fake('c', { name: 'Gamma' })]
    // Alpha starts with "a" (tier 0); Beta and Gamma only contain it (tier 1) and keep their order.
    expect(order(list, 'a')).toEqual(['a', 'b', 'c'])
    expect(order(list, 'alp')).toEqual(['a'])
    expect(order(list, 'zzz')).toEqual([])
    expect(order(list, '')).toEqual(['b', 'a', 'c'])
    expect(order(list, '   ')).toEqual(['b', 'a', 'c'])
    expect(rankBySearch(list, '', (x) => x)).not.toBe(list)
  })

  it('works on wrappers through appOf', () => {
    const items = [{ app: fake('a', { name: 'Zed' }) }, { app: fake('b', { name: 'Alpha' }) }]
    expect(rankBySearch(items, 'alpha', (i) => i.app).map((i) => i.app.id)).toEqual(['b'])
  })
})

describe('the real catalog', () => {
  it('"hf" puts RulZ HF Manager first, above the Model Library', () => {
    const r = rank('hf')
    expect(r[0]).toBe('hf-manager')
    expect(r.indexOf('hf-manager')).toBeLessThan(r.indexOf('model-library'))
  })

  it('"lora" puts the three trainers first, above the apps that only mention LoRAs', () => {
    const r = rank('lora')
    expect(r.slice(0, 3)).toEqual(['rulz-trainer', 'music-trainer', 'llm-trainer'])
    for (const other of ['trainer-optimizer', 'model-library', 'model-merger']) {
      expect(r, other).toContain(other)
      for (const t of ['rulz-trainer', 'music-trainer', 'llm-trainer']) expect(r.indexOf(t)).toBeLessThan(r.indexOf(other))
    }
  })

  it('"lora" needs the trainers\' keywords to put them clearly above trainer-optimizer', () => {
    const trainers = ['rulz-trainer', 'music-trainer', 'llm-trainer']
    const bare = CATALOG.map((a) => (trainers.includes(a.id) ? { ...a, keywords: undefined } : a))
    const optimizer = searchScore(bare.find((a) => a.id === 'trainer-optimizer')!, 'lora')
    expect(optimizer).not.toBeNull()
    const scores = trainers.map((id) => searchScore(bare.find((a) => a.id === id)!, 'lora'))
    // Without the keyword, not all three are strictly better than the optimizer.
    expect(scores.every((s) => s !== null && s < optimizer!)).toBe(false)
    // With it they are.
    const real = trainers.map((id) => searchScore(byId(id), 'lora')!)
    expect(real.every((s) => s < searchScore(byId('trainer-optimizer'), 'lora')!)).toBe(true)
  })

  it('"rulz" matches all 19 apps and keeps the catalog order', () => {
    expect(CATALOG).toHaveLength(19)
    expect(rank('rulz')).toEqual(CATALOG.map((a) => a.id))
  })

  it('still finds words anywhere in the app text, in any order and case', () => {
    const trainer = byId('rulz-trainer')
    expect(matchesQuery(trainer, '')).toBe(true)
    expect(matchesQuery(trainer, 'LORA')).toBe(true)
    expect(matchesQuery(trainer, 'wizard lora')).toBe(true)
    expect(matchesQuery(trainer, 'lora spreadsheet')).toBe(false)
    expect(matchesQuery(trainer, 'ai training')).toBe(true)
    expect(matchesQuery(trainer, 'fleet')).toBe(true)
    expect(matchesQuery(trainer, '  wizard \t  lora  ')).toBe(true)
    // A word that is only in the tagline.
    expect(trainer.description).not.toContain('guided')
    expect(matchesQuery(trainer, 'guided')).toBe(true)
  })
})

describe('enterAction', () => {
  const INSTALLED: InstalledInfo = {
    dir: 'C:\\Apps\\x',
    launchPath: 'C:\\Apps\\x\\x.exe',
    launchArgs: [],
    version: 'v1.0.0',
    method: 'zip',
    managed: true,
    installedAt: '2026-11-01T00:00:00Z',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false
  }
  const job = (phase: JobState['phase']): JobState => ({ appId: 'x', action: 'update', phase, label: '', progress: null })
  const view = (over: Partial<AppView> = {}): AppView => ({
    app: CATALOG[0],
    icon: '',
    screenshots: [],
    installed: INSTALLED,
    missing: false,
    latest: null,
    latestError: null,
    updateAvailable: false,
    running: false,
    job: null,
    isNew: false,
    lastUsed: null,
    ...over
  })

  it('launches an installed app that is ready', () => {
    expect(enterAction(view())).toBe('launch')
  })

  it('opens the page when it is not installed, needs setup or its files are missing', () => {
    expect(enterAction(view({ installed: null }))).toBe('open')
    expect(enterAction(view({ installed: { ...INSTALLED, needsSetup: true } }))).toBe('open')
    expect(enterAction(view({ missing: true }))).toBe('open')
  })

  it('opens the page while a job is active, from the live job or the one in the view', () => {
    expect(enterAction(view(), job('downloading'))).toBe('open')
    expect(enterAction(view({ job: job('installing') }))).toBe('open')
    expect(enterAction(view({ job: job('installing') }), null)).toBe('open')
  })

  it('launches when the job is finished; the live job wins over the view\'s', () => {
    for (const phase of ['done', 'error', 'cancelled'] as const) {
      expect(enterAction(view(), job(phase))).toBe('launch')
      expect(enterAction(view({ job: job(phase) }))).toBe('launch')
    }
    expect(enterAction(view({ job: job('installing') }), job('done'))).toBe('launch')
    expect(enterAction(view({ job: job('done') }), job('setup'))).toBe('open')
  })
})
