// The rental ledger and the one rule that says a rented machine is gone (src/main/quant/rentals.ts).
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  keepAlive,
  newRentalLabel,
  parseDestroy,
  parseEntry,
  parseRentals,
  RentalLedger,
  rentalText,
  rentalVerdict,
  type RentalAnswer,
  type RentalEntry
} from '../src/main/quant/rentals'

const entry = (over: Partial<RentalEntry> = {}): RentalEntry => ({
  version: 1,
  id: 'q-1',
  label: 'mqo-rmm-q-1-0a1b2c3d',
  startedAt: 5,
  runDir: 'C:\\base\\quant\\q-1',
  name: 'x.safetensors',
  capUsd: 3,
  maxHours: 2,
  offer: null,
  account: '42',
  instances: [555],
  state: 'open',
  closedAt: null,
  seenAlive: null,
  ...over
})
const answer = (o: { listed?: number[]; known?: Record<number, 'gone' | 'alive' | 'unknown'>; complete?: boolean; error?: string | null; account?: string | null; row?: boolean } = {}): RentalAnswer => ({
  account: o.account === undefined ? '42' : o.account,
  complete: o.complete ?? true,
  error: o.error ?? null,
  entries: new Map(
    o.row === false
      ? []
      : [['q-1', { listed: (o.listed ?? []).map((id) => ({ id, status: 'running', dph: 0.5 })), known: new Map(Object.entries(o.known ?? { 555: 'gone' as const }).map(([k, v]) => [Number(k), v] as const)) }]]
  ),
  strangers: []
})

describe('rentalVerdict: the table', () => {
  const rows: Array<[string, RentalEntry, RentalAnswer | null, boolean, string]> = [
    ['every known id gone, complete list, same account', entry(), answer(), false, 'gone'],
    ['two known ids, both gone', entry({ instances: [555, 556] }), answer({ known: { 555: 'gone', 556: 'gone' } }), false, 'gone'],
    ['the run asked with its own key: the account number is not needed', entry({ account: null }), answer({ account: null }), true, 'gone'],
    ['listed under the label', entry(), answer({ listed: [555], known: { 555: 'alive' } }), false, 'alive'],
    ['another machine of the same label', entry(), answer({ listed: [777] }), false, 'alive'],
    ['a known id is alive although the list does not name it', entry(), answer({ known: { 555: 'alive' } }), false, 'alive'],
    ['found alive by a partial answer', entry(), answer({ listed: [555], complete: false, error: 'HTTP 500' }), false, 'alive'],
    ['found alive with a key of another account', entry(), answer({ listed: [555], account: '43' }), false, 'alive'],
    ['no answer at all', entry(), null, false, 'unknown:no-answer'],
    ['an answer without this run', entry(), answer({ row: false }), false, 'unknown:no-answer'],
    ['the list failed', entry(), answer({ complete: false, error: 'HTTP 500' }), false, 'unknown:no-answer'],
    ['only a part of the list', entry(), answer({ complete: false }), false, 'unknown:partial-list'],
    ['a whole list, but the account was not told: not enough by itself', entry(), answer({ error: 'no account', account: null }), false, 'unknown:no-account'],
    ['the same with the key of the run', entry(), answer({ error: 'no account', account: null }), true, 'gone'],
    ['a key of another account (its 404 means nothing)', entry(), answer({ account: '43' }), false, 'unknown:other-account'],
    ['the asked account is not known', entry(), answer({ account: null }), false, 'unknown:no-account'],
    ['the renting account is not known', entry({ account: null }), answer(), false, 'unknown:no-account'],
    ['no id was ever known and the list is empty', entry({ instances: [] }), answer({ known: {} }), false, 'unknown:no-id'],
    ['no id was ever known, asked with the key of the run', entry({ instances: [] }), answer({ known: {} }), true, 'unknown:no-id'],
    ['a known id could not be looked up', entry(), answer({ known: { 555: 'unknown' } }), false, 'unknown:id-unknown'],
    ['a known id is missing from the answer', entry({ instances: [555, 556] }), answer(), false, 'unknown:id-unknown'],
    ['one of two ids is gone, the other unknown', entry({ instances: [555, 556] }), answer({ known: { 555: 'gone', 556: 'unknown' } }), false, 'unknown:id-unknown']
  ]
  it.each(rows)('%s', (_name, e, a, sameKey, want) => {
    const v = rentalVerdict(e, a, sameKey)
    expect(v.state === 'unknown' ? `unknown:${v.why}` : v.state).toBe(want)
  })

  it('every verdict has a plain text; what is not gone names the console, and only "gone" says destroyed', () => {
    for (const [, e, a, sameKey] of rows) {
      const v = rentalVerdict(e, a, sameKey)
      const text = rentalText(v, e.label)
      if (v.state === 'gone') expect(text).toMatch(/is destroyed/)
      else {
        expect(text).toContain('https://cloud.vast.ai/instances/')
        expect(text).toContain(e.label)
        expect(text).not.toMatch(/is destroyed:/)
      }
    }
  })
})

describe('keepAlive: a machine seen alive stays alive until an answer shows the opposite', () => {
  const m = (id: number) => ({ id, status: 'running', dph: 0.5 })
  const seen = (over: Partial<RentalEntry> = {}): RentalEntry => entry({ seenAlive: { at: 1000, machines: [m(555)] }, ...over })
  const judge = (e: RentalEntry, a: RentalAnswer | null, sameKey = false) => keepAlive(e, rentalVerdict(e, a, sameKey), a, sameKey)
  const stays: Array<[string, RentalAnswer | null]> = [
    ['no answer', null],
    ['an error', answer({ complete: false, error: 'HTTP 500' })],
    ['a part of the list, its number gone', answer({ complete: false })],
    ['a whole list without it, but its number could not be looked up', answer({ known: { 555: 'unknown' } })],
    ['a whole list and its number gone, of another account', answer({ account: '43' })],
    ['the same, the account not told', answer({ account: null })]
  ]
  it.each(stays)('%s', (_name, a) => {
    const v = judge(seen(), a)
    expect(v).toEqual({ state: 'alive', machines: [m(555)], lastSeen: 1000 })
    const text = rentalText(v, 'mqo-rmm-q-1-0a1b2c3d')
    expect(text).toMatch(/still listed instance 555 \(mqo-rmm-q-1-0a1b2c3d\) when it last answered \(\d{4}-\d\d-\d\d \d\d:\d\d\)\. vast\.ai could not be asked about it just now, so it may still cost money\./)
    expect(text).toContain('https://cloud.vast.ai/instances/')
  })

  it('ends with the opposite: gone by the rule, or this machine proved gone while another one is not known', () => {
    expect(judge(seen(), answer())).toEqual({ state: 'gone' })
    expect(judge(seen({ account: null }), answer({ account: null }), true)).toEqual({ state: 'gone' })
    expect(judge(seen({ instances: [555, 556] }), answer({ known: { 555: 'gone', 556: 'unknown' } }))).toEqual({ state: 'unknown', why: 'id-unknown' })
    // never seen alive: nothing to keep
    expect(judge(entry(), null)).toEqual({ state: 'unknown', why: 'no-answer' })
  })

  it('a new sighting replaces the old one, and a partial one does not lose the other machine', () => {
    expect(judge(seen(), answer({ listed: [555] }))).toEqual({ state: 'alive', machines: [m(555)] })
    const two = seen({ instances: [555, 556], seenAlive: { at: 1000, machines: [m(555), m(556)] } })
    const v = judge(two, answer({ listed: [556], known: { 555: 'unknown', 556: 'alive' }, complete: false }))
    expect(v).toEqual({ state: 'alive', machines: [m(556), m(555)] })
  })
})

describe('what rental_check.py answers', () => {
  const good = { account: 42, complete: true, error: null, entries: [{ id: 'q-1', listed: [{ id: 9, status: 'running', dph: 0.6 }], known: [{ id: 555, state: 'gone' }] }], strangers: [{ id: 8, label: 'mqo-rmm-other-1', status: null, dph: null }] }
  const line = (o: unknown): string => `RULZ_RENTALS ${JSON.stringify(o)}`

  it('reads the last line', () => {
    const a = parseRentals(`noise\r\n${line(good)}\r\n\r\n`)!
    expect(a).toMatchObject({ account: '42', complete: true, error: null, strangers: [{ id: 8, label: 'mqo-rmm-other-1', status: null, dph: null }] })
    expect(a.entries.get('q-1')).toEqual({ listed: [{ id: 9, status: 'running', dph: 0.6 }], known: new Map([[555, 'gone']]) })
  })

  it('is no answer when the line is missing, not last, or odd anywhere', () => {
    expect(parseRentals('')).toBeNull()
    expect(parseRentals('RULZ_RENTALS {"account":1')).toBeNull()
    expect(parseRentals(`${line(good)}\nTraceback`)).toBeNull()
    for (const bad of [
      { ...good, complete: 'yes' },
      { ...good, error: 5 },
      { ...good, entries: {} },
      { ...good, strangers: null },
      { ...good, entries: [{ id: 'q-1', listed: [{ id: 'x' }], known: [] }] },
      { ...good, entries: [{ id: 'q-1', listed: [], known: [{ id: 555, state: 'maybe' }] }] },
      { ...good, entries: [good.entries[0], good.entries[0]] },
      { ...good, strangers: [{ id: 3 }] }
    ]) {
      expect(parseRentals(line(bad)), JSON.stringify(bad)).toBeNull()
    }
  })

  it('two rows for one id: the worse one counts', () => {
    const two = (a: string, b: string): unknown => parseRentals(line({ ...good, entries: [{ id: 'q-1', listed: [], known: [{ id: 5, state: a }, { id: 5, state: b }] }] }))!.entries.get('q-1')!.known.get(5)
    expect(two('gone', 'alive')).toBe('alive')
    expect(two('gone', 'unknown')).toBe('unknown')
    expect(two('gone', 'gone')).toBe('gone')
  })

  it('reads a destroy answer, and an odd one is none', () => {
    expect(parseDestroy('x\nRULZ_DESTROY {"ok": true, "error": null}\n')).toEqual({ ok: true, error: null })
    expect(parseDestroy('RULZ_DESTROY {"ok": false, "error": "another label"}')).toEqual({ ok: false, error: 'another label' })
    expect(parseDestroy('RULZ_DESTROY {"ok": "true"}')).toBeNull()
    expect(parseDestroy('')).toBeNull()
  })
})

describe('the ledger files', () => {
  const folder = (): string => join(mkdtempSync(join(tmpdir(), 'rulz-ledger-')), 'quant', 'rentals')

  it('labels are the engine’s form, one per run', () => {
    expect(newRentalLabel('q-abc-1', () => '0a1b2c3d')).toBe('mqo-rmm-q-abc-1-0a1b2c3d')
    expect(newRentalLabel('q-abc-1')).toMatch(/^mqo-rmm-q-abc-1-[0-9a-f]{8}$/)
    expect(newRentalLabel('q-abc-1')).not.toBe(newRentalLabel('q-abc-1'))
    expect(newRentalLabel('a'.repeat(64))).toMatch(/^mqo-[A-Za-z0-9._-]{1,80}$/)
    expect(() => newRentalLabel('../x')).toThrow(/job id/)
  })

  it('create resolves only when the file is there, and another ledger on the folder reads the same', async () => {
    const dir = folder()
    const a = new RentalLedger(dir)
    await a.load()
    await a.create(entry())
    expect(JSON.parse(readFileSync(join(dir, 'q-1.json'), 'utf8'))).toEqual(entry())
    await a.update('q-1', { addInstances: [556, 555], account: '43' })
    await expect(a.create(entry())).rejects.toThrow(/already/)
    const b = new RentalLedger(dir)
    await b.load()
    expect(b.all()).toEqual([entry({ instances: [555, 556], account: '43' })])
    expect(readdirSync(dir)).toEqual(['q-1.json']) // no temp file left
  })

  it('create refuses when the file cannot be written, and nothing is kept', async () => {
    const l = new RentalLedger(folder(), async () => {
      throw new Error('disk full')
    })
    await expect(l.create(entry())).rejects.toThrow('disk full')
    expect(l.all()).toEqual([])
  })

  it('an update that cannot be written still counts in this session', async () => {
    let fail = false
    const l = new RentalLedger(folder(), async () => {
      if (fail) throw new Error('disk full')
    })
    await l.create(entry())
    fail = true
    await expect(l.update('q-1', { addInstances: [9] })).rejects.toThrow('disk full')
    expect(l.get('q-1')!.instances).toEqual([555, 9])
  })

  it('a record that cannot be read is a problem to show, not "no rental"', async () => {
    const dir = folder()
    mkdirSync(dir, { recursive: true })
    writeFileSync(join(dir, 'q-2.json'), '{"version":1,')
    writeFileSync(join(dir, 'q-3.json'), JSON.stringify(entry())) // another id than its name
    writeFileSync(join(dir, 'notes.txt'), 'x')
    writeFileSync(join(dir, '.check-1.json'), '{}')
    const l = new RentalLedger(dir)
    await l.load()
    expect(l.all()).toEqual([])
    expect(l.problems()).toHaveLength(2)
    expect(l.problems()[0]).toContain('q-2.json')
    expect(existsSync(join(dir, 'q-2.json'))).toBe(true)
    // A run that happened to get the same id does not write over it: it may be all that is known about that machine.
    await expect(l.create(entry({ id: 'q-2' }))).rejects.toThrow(/a rental record of that run already/)
    expect(readFileSync(join(dir, 'q-2.json'), 'utf8')).toBe('{"version":1,')
  })

  it('remembers over a restart which machines were seen alive; a record of before, or an odd value, has none', async () => {
    const dir = folder()
    const a = new RentalLedger(dir)
    await a.create(entry())
    const seenAlive = { at: 77, machines: [{ id: 555, status: null, dph: 0.6 }] }
    await a.update('q-1', { seenAlive })
    const b = new RentalLedger(dir)
    await b.load()
    expect(b.get('q-1')!.seenAlive).toEqual(seenAlive)
    const { seenAlive: _none, ...old } = entry()
    expect(parseEntry(JSON.stringify(old), 'q-1').seenAlive).toBeNull()
    expect(parseEntry(JSON.stringify({ ...old, seenAlive: { at: 'x', machines: [] } }), 'q-1').seenAlive).toBeNull()
  })

  it('saveAgain writes what an earlier save could not', async () => {
    let fail = false
    const written: string[] = []
    const l = new RentalLedger(folder(), async (_p, text) => {
      if (fail) throw new Error('disk full')
      written.push(text)
    })
    await l.create(entry())
    fail = true
    await expect(l.update('q-1', { addInstances: [9] })).rejects.toThrow('disk full')
    expect(await l.saveAgain()).toEqual([])
    fail = false
    expect(await l.saveAgain()).toEqual(['q-1'])
    expect(JSON.parse(written[written.length - 1]).instances).toEqual([555, 9])
    expect(await l.saveAgain()).toEqual([])
  })

  it('saveAgain does not call a record saved when a change made meanwhile could not be written', async () => {
    let mode: 'ok' | 'fail' | 'change' = 'ok'
    let later: Promise<unknown> = Promise.resolve()
    const l: RentalLedger = new RentalLedger(folder(), async () => {
      if (mode === 'fail') throw new Error('disk full')
      if (mode === 'change') {
        // While the retry is being written, the record changes again and that write fails.
        mode = 'fail'
        later = l.update('q-1', { addInstances: [77] }).catch(() => undefined)
      }
    })
    await l.create(entry())
    mode = 'fail'
    await expect(l.update('q-1', { addInstances: [9] })).rejects.toThrow('disk full')
    mode = 'change'
    expect(await l.saveAgain()).toEqual([])
    await later
    mode = 'ok'
    expect(await l.saveAgain()).toEqual(['q-1'])
    expect(l.get('q-1')!.instances).toEqual([555, 9, 77])
  })

  it('checks every field that decides something', () => {
    for (const bad of [{ label: 'other-1' }, { state: 'closed' }, { instances: ['5'] }, { instances: null }, { version: 2 }]) {
      expect(() => parseEntry(JSON.stringify({ ...entry(), ...bad }), 'q-1'), JSON.stringify(bad)).toThrow()
    }
    expect(parseEntry(JSON.stringify(entry()), 'q-1')).toEqual(entry())
  })
})
