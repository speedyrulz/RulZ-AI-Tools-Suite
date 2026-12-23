// The guided pairs of an export keep the full prompt only for the chosen version of a scene's newest choice and compare
// prompts by their hash. The pairs, their order and the drop counts must be those of the plain rule: keep every prompt and
// compare the prompts themselves.
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { NovelAction, RecordAlt, RecordChoiceLine, RecordMessage, RecordRequestLine } from '@shared/novel'
import { GuidedPairs, MIN_TRAIN_CHARS, type PairRow } from '../src/main/novel/records'
import { NovelStore } from '../src/main/novel/store'

afterEach(() => {
  vi.restoreAllMocks()
})

type Mode = 'strict' | 'samePlan'
type Req = [line: RecordRequestLine, hasOutcome: boolean]
interface Result {
  pairs: { row: PairRow; action: NovelAction }[]
  dropped: Record<string, number>
  choices: number
}

const AT = '2026-12-01T00:00:00.000Z'
const LATER = '2026-12-02T00:00:00.000Z'
const S1 = 's-aaaaaaaaa'
const S2 = 's-bbbbbbbbb'
const V1 = 'v-0000000001'
const V2 = 'v-0000000002'
const V3 = 'v-0000000003'
const PLAN = 'p-0000000001'
const TASK: RecordMessage[] = [
  { role: 'system', content: 'You write fiction.' },
  { role: 'user', content: 'Write the scene in the bay.' }
]
const NOTE: RecordMessage[] = [...TASK, { role: 'user', content: 'Slower, please.' }]
const T1 = 'Mara rowed into the grey water of the bay.'
const T2 = 'Mara rowed into the dark water of the bay at once.'
const T3 = 'The bay was dark, and Mara rowed without a word.'

const hex = (n: number): string => n.toString(16).padStart(16, '0')
const alt = (generated: string, finish: RecordAlt['finish'] = 'stop', index = 0): RecordAlt => ({ index, seed: 100 + index, generated, finish })
const copy = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T

const choice = (n: number, over: Partial<RecordChoiceLine> = {}): RecordChoiceLine => ({
  format: 1,
  type: 'choice',
  id: hex(0xc000 + n),
  at: AT,
  sceneId: S1,
  approvalId: `a-${n}`,
  chosenVersionId: V1,
  rejectedVersionIds: [V2],
  ...over
})

/** A guided draft request. Its prompt is a copy of its own, as it is for lines read from a file. */
function request(n: number, sceneId: string, versionId: string | null, text: string, over: Partial<RecordRequestLine> = {}, guided: Partial<NonNullable<RecordRequestLine['guided']>> = {}): RecordRequestLine {
  return copy({
    format: 1,
    type: 'request',
    id: hex(n),
    at: AT,
    app: '0.56.0',
    action: 'draftScene',
    variant: 'guided',
    sceneId,
    chapterId: 'c-1',
    model: { id: 'm1', name: 'Model One' },
    sampling: { temperature: 0.8 } as RecordRequestLine['sampling'],
    adapters: [],
    messages: TASK,
    alts: [alt(text)],
    guided: { sceneId, versionId, planId: PLAN, beat: null, changeId: null, ...guided },
    ...over
  })
}

/** The plain rule: every named request is kept whole, and two prompts are the same when their JSON is. */
function reference(choices: RecordChoiceLine[], reqs: Req[], mode: Mode): Result {
  const dropped: Record<string, number> = {}
  const drop = (key: string, by = 1): void => {
    dropped[key] = (dropped[key] ?? 0) + by
  }
  const ids = new Set<string>()
  const newest = new Map<string, RecordChoiceLine>()
  let older = 0
  for (const c of choices) {
    if (ids.has(c.id)) continue
    ids.add(c.id)
    const cur = newest.get(c.sceneId)
    if (cur) older++
    // Lines come in file order, so an equal time is a newer line. An invalid date is never newer, nor is anything newer than it.
    if (!cur || Date.parse(c.at) >= Date.parse(cur.at)) newest.set(c.sceneId, c)
  }
  if (older) drop('guidedSuperseded', older)
  // The rule joins the two ids into one key, with a NUL between them.
  const key = (sceneId: string, versionId: string | null): string => [sceneId, versionId].join(String.fromCharCode(0))
  const of = (sceneId: string, versionId: string): Req[] =>
    reqs.filter(([r]) => r.guided && r.guided.changeId === null && r.guided.versionId !== null && key(r.guided.sceneId, r.guided.versionId) === key(sceneId, versionId) && (r.action === 'draftScene' || r.action === 'continue'))
  const textOf = (r: RecordRequestLine): RecordAlt => r.alts.find((a) => a.index === 0) ?? r.alts[0]
  const pairs: Result['pairs'] = []
  for (const line of newest.values()) {
    const chosen = of(line.sceneId, line.chosenVersionId).filter(([, hasOutcome]) => hasOutcome)
    if (!chosen.length) {
      drop('guidedNoChosen')
      continue
    }
    for (const versionId of line.rejectedVersionIds) {
      if (versionId === line.chosenVersionId) continue
      const rejected = of(line.sceneId, versionId)
      if (!rejected.length) drop('guidedNoRejected')
      for (const [r] of rejected) {
        const c = chosen.find(([x]) => x.guided?.beat === r.guided?.beat)?.[0]
        const samePrompt = !!c && JSON.stringify(c.messages) === JSON.stringify(r.messages)
        const samePlan = !!c && c.guided?.planId !== null && c.guided?.planId === r.guided?.planId
        if (!c || !(samePrompt || (mode === 'samePlan' && samePlan))) {
          drop('guidedNoMatch')
          continue
        }
        const a = textOf(c)
        const b = textOf(r)
        if (a.finish !== 'stop' || b.finish !== 'stop') drop('guidedCut')
        else if (a.generated.trim() === b.generated.trim()) drop('guidedSame')
        else if (a.generated.trim().length < MIN_TRAIN_CHARS || b.generated.trim().length < MIN_TRAIN_CHARS) drop('guidedShort')
        else pairs.push({ row: { prompt: c.messages, chosen: a.generated, rejected: b.generated, meta: { id: c.id, source: 'guided', rejectedId: r.id } }, action: c.action })
      }
    }
  }
  return { pairs, dropped, choices: newest.size }
}

function run(choices: RecordChoiceLine[], reqs: Req[], mode: Mode): Result {
  const g = new GuidedPairs()
  for (const c of choices) g.addChoice(c)
  g.seal()
  for (const [r, hasOutcome] of reqs) g.addRequest(r, hasOutcome)
  const dropped: Record<string, number> = {}
  return { pairs: g.pairs(mode, dropped), dropped, choices: g.choices }
}

/** Both modes give what the plain rule gives, down to the bytes of each row and the order of the drop counts. */
function check(choices: RecordChoiceLine[], reqs: Req[]): Record<Mode, Result> {
  const out = {} as Record<Mode, Result>
  for (const mode of ['strict', 'samePlan'] as const) {
    out[mode] = run(choices, reqs, mode)
    expect(JSON.stringify(out[mode])).toBe(JSON.stringify(reference(choices, reqs, mode)))
  }
  return out
}
const texts = (r: Result): [string, string][] => r.pairs.map((p) => [p.row.chosen, p.row.rejected])

describe('guided pairs: the same rows as with every prompt kept', () => {
  const two: Req[] = [
    [request(1, S1, V1, T1), true],
    [request(2, S1, V2, T2), true]
  ]

  it('the row carries the whole prompt of the chosen request', () => {
    const r = check([choice(1)], two)
    expect(r.strict.pairs).toEqual([{ row: { prompt: TASK, chosen: T1, rejected: T2, meta: { id: hex(1), source: 'guided', rejectedId: hex(2) } }, action: 'draftScene' }])
    // The order of the request lines does not matter.
    expect(texts(check([choice(1)], [two[1], two[0]]).strict)).toEqual([[T1, T2]])
  })

  it('a scene chosen twice: the prompt of the newer choice is written, wherever the older line is', () => {
    const older = choice(1)
    const newer = choice(2, { at: LATER, chosenVersionId: V2, rejectedVersionIds: [V1] })
    for (const lines of [[older, newer], [newer, older]]) {
      const r = check(lines, two).strict
      expect(texts(r)).toEqual([[T2, T1]])
      expect(r.pairs[0].row.prompt).toEqual(TASK)
      expect(r.dropped).toEqual({ guidedSuperseded: 1 })
    }
    // The same time: the later line wins.
    const tie = { ...newer, at: AT }
    expect(texts(check([older, tie], two).strict)).toEqual([[T2, T1]])
    expect(texts(check([tie, older], two).strict)).toEqual([[T1, T2]])
    // The same choice id again counts once.
    expect(check([older, { ...newer, id: older.id }], two).strict.dropped).toEqual({})
  })

  it('a date that cannot be read is never newer, and nothing is newer than it', () => {
    const bad = choice(1, { at: 'not a date' })
    const good = choice(2, { at: LATER, chosenVersionId: V2, rejectedVersionIds: [V1] })
    expect(texts(check([bad, good], two).strict)).toEqual([[T1, T2]])
    expect(texts(check([good, bad], two).strict)).toEqual([[T2, T1]])
    expect(texts(check([bad, { ...good, at: 'nor this' }], two).strict)).toEqual([[T1, T2]])
  })

  it('a version id chosen in one scene and rejected in another', () => {
    const r = check(
      [choice(1), choice(2, { sceneId: S2, chosenVersionId: V2, rejectedVersionIds: [V1] })],
      [...two, [request(3, S2, V1, T1, { messages: NOTE }), true], [request(4, S2, V2, T3, { messages: NOTE }), true]]
    ).strict
    expect(texts(r)).toEqual([[T1, T2], [T3, T1]])
    expect(r.pairs.map((p) => p.row.prompt)).toEqual([TASK, NOTE])
  })

  it('a chosen version that is also in the rejected list, and a rejected version listed twice', () => {
    expect(texts(check([choice(1, { rejectedVersionIds: [V1, V2, V2] })], two).strict)).toEqual([[T1, T2], [T1, T2]])
  })

  it('several requests per version: each beat is paired with its own prompt', () => {
    const reqs = [0, 1, 2].flatMap((beat): Req[] => {
      const over: Partial<RecordRequestLine> = { action: beat ? 'continue' : 'draftScene', messages: [...TASK, { role: 'user', content: `Beat ${beat}.` }] }
      return [
        [request(20 + beat, S1, V2, `${T2} ${beat}`, over, { beat }), true],
        [request(10 + beat, S1, V1, `${T1} ${beat}`, over, { beat }), true]
      ]
    })
    const r = check([choice(1)], [...reqs, [request(30, S1, V2, T3, {}, { beat: 3 }), true]]).strict
    expect(r.pairs.map((p) => p.row.prompt.at(-1)?.content)).toEqual(['Beat 0.', 'Beat 1.', 'Beat 2.'])
    expect(r.dropped).toEqual({ guidedNoMatch: 1 })
  })

  it('a chosen request without an outcome is passed over for one that has it', () => {
    const orphan: Req = [request(3, S1, V1, T3, { messages: NOTE }), false]
    const r = check([choice(1)], [orphan, ...two]).strict
    expect(r.pairs.map((p) => [p.row.meta.id, p.row.prompt])).toEqual([[hex(1), TASK]])
    expect(check([choice(1)], [orphan, two[1]]).strict.dropped).toEqual({ guidedNoChosen: 1 })
  })

  it('another prompt with the same plan: no pair in strict, the prompt of the chosen one in samePlan', () => {
    const r = check([choice(1)], [two[0], [request(2, S1, V2, T2, { messages: NOTE }), true]])
    expect(r.strict).toMatchObject({ pairs: [], dropped: { guidedNoMatch: 1 } })
    expect(r.samePlan.pairs.map((p) => p.row.prompt)).toEqual([TASK])
  })

  it('prompts that differ only in how the text is split, in a role, in one character or at the end are not the same', () => {
    const high = String.fromCharCode(0xd800)
    const higher = String.fromCharCode(0xd801)
    const prompts: RecordMessage[][] = [
      [{ role: 'user', content: 'ab' }],
      [{ role: 'user', content: 'a' }, { role: 'user', content: 'b' }],
      [{ role: 'system', content: 'ab' }],
      [{ role: 'user', content: high }],
      [{ role: 'user', content: higher }],
      [{ role: 'user', content: '\\ud800' }],
      [{ role: 'user', content: String.fromCharCode(0xfffd) }],
      // The same low byte, and long texts that differ only at the end.
      [{ role: 'user', content: 'A' }],
      [{ role: 'user', content: String.fromCharCode(0x141) }],
      [{ role: 'user', content: 'x'.repeat(5000) + 'a' }],
      [{ role: 'user', content: 'x'.repeat(5000) + 'b' }]
    ]
    for (const [i, a] of prompts.entries())
      for (const [j, b] of prompts.entries()) {
        const r = check([choice(1)], [[request(1, S1, V1, T1, { messages: a }), true], [request(2, S1, V2, T2, { messages: b }), true]])
        expect(r.strict.pairs, `${i} and ${j}`).toHaveLength(i === j ? 1 : 0)
      }
  })

  it('ids that hold the character the join puts between them: the request is still found with its prompt', () => {
    const nul = String.fromCharCode(0)
    // Scene "s<nul>a" with version "v1" and scene "s" with version "a<nul>v1" join to the same key.
    const line = choice(1, { sceneId: `s${nul}a`, chosenVersionId: 'v1', rejectedVersionIds: ['v2'] })
    const r = check([line], [[request(1, 's', `a${nul}v1`, T1), true], [request(2, `s${nul}a`, 'v2', T2), true]]).strict
    expect(r.pairs.map((p) => [p.row.meta.id, p.row.prompt])).toEqual([[hex(1), TASK]])
  })

  it('the same request line twice', () => {
    expect(check([choice(1)], [...two, ...two]).strict.pairs).toHaveLength(2)
  })

  it('random choices and requests', () => {
    // mulberry32 with a fixed seed: every run sees the same cases.
    let state = 20261223
    const random = (): number => {
      state = (state + 0x6d2b79f5) | 0
      let t = Math.imul(state ^ (state >>> 15), 1 | state)
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    }
    const below = (n: number): number => Math.floor(random() * n)
    const pick = <T>(list: readonly T[]): T => list[below(list.length)]
    const often = <T>(usual: T, p: number, others: readonly T[]): T => (random() < p ? usual : pick(others))
    const reached: Record<string, number> = {}
    for (let round = 0; round < 1500; round++) {
      const scenes = [S1, S2, 's-ccccccccc'].slice(0, 1 + below(3))
      const versions = [V1, V2, V3, 'v-0000000004']
      const choices = Array.from({ length: 1 + below(5) }, (_, i) =>
        choice(often(i, 0.9, [0, 1]), {
          sceneId: pick(scenes),
          at: pick([AT, AT, LATER, '2026-11-30T00:00:00.000Z', 'not a date']),
          chosenVersionId: pick(versions),
          rejectedVersionIds: Array.from({ length: below(4) }, () => pick(versions))
        })
      )
      const reqs = Array.from({ length: below(16) }, (_, i): Req => {
        const sceneId = pick(scenes)
        const text = pick([T1, T2, T3, ` ${T1}\n`, 'Too short.'])
        const alts = often([alt(text, often('stop', 0.9, ['length', 'stopped', 'error']))], 0.8, [[alt(T3, 'stop', 1), alt(text)], [alt(text, 'stop', 2), alt(T3, 'stop', 1)]])
        const over: Partial<RecordRequestLine> = { action: often('draftScene', 0.6, ['continue', 'continue', 'rewrite']), messages: often(TASK, 0.7, [NOTE, [TASK[1]]]), alts }
        const line = request(i, sceneId, often<string | null>(pick(versions), 0.95, [null]), text, over, {
          planId: often<string | null>(PLAN, 0.6, ['p-0000000002', null]),
          beat: often<number | null>(null, 0.6, [0, 1]),
          changeId: often<string | null>(null, 0.95, ['x-0000000001'])
        })
        if (random() < 0.03) delete line.guided
        return [line, random() < 0.8]
      })
      if (reqs.length && random() < 0.2) reqs.push(copy(pick(reqs)))
      const r = check(choices, reqs)
      for (const mode of ['strict', 'samePlan'] as const) {
        for (const [key, n] of Object.entries(r[mode].dropped)) reached[key] = (reached[key] ?? 0) + n
        reached[mode] = (reached[mode] ?? 0) + r[mode].pairs.length
      }
    }
    // The cases reach every way out of the rule, not only the easy ones.
    for (const key of ['strict', 'samePlan', 'guidedSuperseded', 'guidedNoChosen', 'guidedNoRejected', 'guidedNoMatch', 'guidedCut', 'guidedSame', 'guidedShort']) expect(reached[key], key).toBeGreaterThan(50)
  })
})

describe('guided pairs: what is kept', () => {
  it('only the chosen version of the newest choice keeps its prompt', () => {
    const g = new GuidedPairs()
    g.addChoice(choice(1, { chosenVersionId: V3, rejectedVersionIds: [V1] }))
    g.addChoice(choice(2, { at: LATER, rejectedVersionIds: [V2, V3] }))
    g.seal()
    for (const [i, v] of [V1, V2, V3].entries()) g.addRequest(request(i, S1, v, T1), true)
    const kept = [...(g as unknown as { kept: Map<string, { id: string; messages: RecordMessage[] | null }[]> }).kept.values()].flat()
    expect(kept.map((k) => [k.id, k.messages])).toEqual([[hex(0), TASK], [hex(1), null], [hex(2), null]])
  })

  it('a chosen prompt that was not kept is an error, never an empty prompt', () => {
    const g = new GuidedPairs()
    g.addChoice(choice(1))
    g.seal()
    g.addRequest(request(1, S1, V1, T1), true)
    g.addRequest(request(2, S1, V2, T2), true)
    // Out of order on purpose: after the requests, the version without a prompt becomes the chosen one.
    g.addChoice(choice(2, { at: LATER, chosenVersionId: V2, rejectedVersionIds: [V1] }))
    expect(() => g.pairs('strict', {})).toThrow(/prompt of the chosen version of scene s-aaaaaaaaa was not kept/)
  })
})

describe('guided pairs in an export', () => {
  async function project() {
    const base = mkdtempSync(join(tmpdir(), 'rulz-guided-pairs-'))
    const store = new NovelStore({ rootSetting: () => '', documents: () => join(base, 'Documents'), trashItem: async () => undefined, emit: () => undefined, watch: false, now: () => new Date(2026, 11, 2, 9, 30, 15), appVersion: () => '9.9.9' })
    const { folder } = await store.createProject('Pairs')
    const records = join(folder, '.rulz', 'records')
    const out = join(base, 'out')
    mkdirSync(records, { recursive: true })
    mkdirSync(out)
    const outcome = (n: number): object => ({ format: 1, type: 'outcome', id: hex(n), at: AT, kind: 'accepted', alt: 0, region: null, replaced: '' })
    // The newer choice is in the later file, so the first file's requests are read before the second file's in pass 2.
    const files: Record<string, object[]> = {
      '2026-12-01.jsonl': [request(1, S1, V1, T1), outcome(1), choice(1, { rejectedVersionIds: [] }), request(2, S1, V2, T2), outcome(2)],
      '2026-12-02.jsonl': [request(2, S1, V2, T3), choice(2, { at: LATER, chosenVersionId: V2, rejectedVersionIds: [V1] })]
    }
    for (const [name, lines] of Object.entries(files)) writeFileSync(join(records, name), lines.map((l) => `${JSON.stringify(l)}\n`).join(''))
    return { store, folder, out }
  }

  it('writes the pair of the newest choice with its whole prompt', async () => {
    const p = await project()
    const r = await p.store.exportRecords(p.folder, p.out, { editPairs: false })
    expect(readFileSync(join(r.outDir, 'pairs.jsonl'), 'utf8')).toBe(`${JSON.stringify({ prompt: TASK, chosen: T2, rejected: T1, meta: { id: hex(2), source: 'guided', rejectedId: hex(1) } })}\n`)
    expect(r.dropped).toEqual({ duplicate: 1, guidedSuperseded: 1 })
  })

  it('a prompt that was not kept fails the export and leaves nothing behind', async () => {
    const p = await project()
    const pairs = GuidedPairs.prototype.pairs
    vi.spyOn(GuidedPairs.prototype, 'pairs').mockImplementation(function (this: GuidedPairs, mode, dropped) {
      this.addChoice(choice(3, { at: '2026-12-03T00:00:00.000Z', chosenVersionId: V1, rejectedVersionIds: [V2] }))
      return pairs.call(this, mode, dropped)
    })
    await expect(p.store.exportRecords(p.folder, p.out, { editPairs: false })).rejects.toThrow(/The export failed: The prompt of the chosen version/)
    expect(readdirSync(p.out)).toEqual([])
  })
})
