import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { realDisk } from '../../src/runner/files'
import { machineOf, VastList, type Get } from '../../src/runner/vastList'

// The runner's own client for vast.ai. No test here reaches a network: the client only ever gets the pretend `get` below.

const KEY = 'a-secret-key-0123456789'
let dir: string
let asked: { url: string; init: Parameters<Get>[1] }[]
let key: string | null
/** What vast.ai answers, by the part of the address after /api. */
let answers: Record<string, unknown>
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-flow-vast-'))
  asked = []
  key = KEY
  answers = {}
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

const row = (id: number, more: object = {}): object => ({ id, label: `rulz-trainer-${id}`, actual_status: 'running', intended_status: 'running', gpu_name: 'RTX 4090', dph_total: 0.7, storage_total_cost: 0.02, ...more })
const file = (): string => join(dir, 'flow', 'vast-seen.json')
function client(more: Partial<ConstructorParameters<typeof VastList>[0]> = {}): VastList {
  return new VastList({
    get: (url, init) => {
      asked.push({ url, init })
      const a = answers[url.replace('https://console.vast.ai/api', '')]
      if (a instanceof Error) return Promise.reject(a)
      const [status, body] = Array.isArray(a) ? (a as [number, unknown]) : [200, a]
      return Promise.resolve({ status, text: () => Promise.resolve(typeof body === 'string' ? body : JSON.stringify(body)) })
    },
    readKey: () => Promise.resolve(key), file: file(), disk: realDisk, wait: () => Promise.resolve(), timeoutMs: 50, ...more
  })
}
const FIRST = '/v1/instances/?limit=25'

describe('the list of the machines', () => {
  it('is asked with GET and the key in its header, page by page', async () => {
    answers = { [FIRST]: { instances: [row(1)], next_token: 'a/b', total_instances: 2 }, [`${FIRST}&after_token=a%2Fb`]: { instances: [row(2, { actual_status: 'exited', intended_status: 'stopped' })], next_token: null, total_instances: 2 } }
    expect(await client().list()).toEqual({
      ok: [
        { id: 1, label: 'rulz-trainer-1', status: 'running', billing: true, gpu: 'RTX 4090', pricePerHour: 0.7, diskPerDay: 0.48 },
        { id: 2, label: 'rulz-trainer-2', status: 'exited', billing: false, gpu: 'RTX 4090', pricePerHour: 0.7, diskPerDay: 0.48 }
      ]
    })
    for (const a of asked) {
      expect(a.init).toMatchObject({ method: 'GET', redirect: 'error', headers: { Authorization: `Bearer ${KEY}` } })
      expect(a.url).not.toContain(KEY)
    }
  })

  it('that is not whole is no list, and no reason ever holds the key', async () => {
    const cases: [string, Record<string, unknown>, RegExp][] = [
      ['refused', { [FIRST]: [401, { msg: `bad key ${KEY}` }] }, /refused the API key/],
      ['down', { [FIRST]: [503, 'x'] }, /could not be reached/],
      ['too many', { [FIRST]: [429, 'x'] }, /could not be reached/],
      ['no connection', { [FIRST]: new Error(`Bearer ${KEY}`) }, /could not be reached/],
      ['not JSON', { [FIRST]: [200, '<html>'] }, /could not be read whole/],
      ['no success', { [FIRST]: { success: false, instances: [] } }, /could not be read whole/],
      ['no rows', { [FIRST]: {} }, /could not be read whole/],
      ['a row without an id', { [FIRST]: { instances: [row(1), { label: 'x' }] } }, /could not be read whole/],
      ['one twice', { [FIRST]: { instances: [row(1), row(1)] } }, /could not be read whole/],
      ['fewer than it says', { [FIRST]: { instances: [row(1)], total_instances: 2 } }, /could not be read whole/],
      ['an empty page in the middle', { [FIRST]: { instances: [], next_token: 'a' } }, /could not be read whole/],
      ['the same page again', { [FIRST]: { instances: [row(1)], next_token: 'a' }, [`${FIRST}&after_token=a`]: { instances: [row(2)], next_token: 'a' } }, /could not be read whole/],
      ['the second page missing', { [FIRST]: { instances: [row(1)], next_token: 'a' }, [`${FIRST}&after_token=a`]: [500, 'x'] }, /could not be reached/]
    ]
    for (const [name, what, why] of cases) {
      answers = what
      const a = await client().list()
      expect(a, name).toEqual({ error: expect.stringMatching(why) as string })
      expect(JSON.stringify(a), name).not.toContain(KEY)
    }
    expect(await client({ get: () => new Promise(() => undefined) }).list()).toEqual({ error: 'vast.ai could not be reached.' })
    key = null
    asked = []
    expect(await client().list()).toEqual({ error: 'There is no vast.ai API key on this PC.' })
    expect(asked).toEqual([])
  })

  it('says of a machine only what is needed, and unknown for what is not said', () => {
    expect(machineOf(row(3, { dph_total: undefined, storage_total_cost: null, actual_status: null }))).toMatchObject({ status: 'unknown', billing: true, pricePerHour: null, diskPerDay: null })
    // only a state that is known to rest costs nothing but the disk
    const billing = (actual_status: unknown, intended_status: unknown): unknown => machineOf(row(3, { actual_status, intended_status }))!.billing
    expect([billing('running', 'stopped'), billing('loading', 'running')]).toEqual([true, true])
    for (const s of ['exited', 'stopped', 'offline', 'inactive']) expect(billing(s, 'stopped'), s).toBe(false)
    for (const [is, wants] of [['paused', 'stopped'], ['exited', 'running'], ['loading', 'stopped'], [null, null], ['something new', 'running']]) expect(billing(is, wants), String(is)).toBeNull()
    for (const bad of [null, 1, {}, { id: 0 }, { id: 'x' }, { id: 1.5 }]) expect(machineOf(bad)).toBeNull()
  })
})

describe('a machine that is not in the list', () => {
  it('is gone only by the word of vast.ai itself', async () => {
    const at = '/v0/instances/7/'
    const cases: [unknown, boolean | null][] = [
      [[404, { success: false }], true], [[404, '<html>not found'], null], [{ instances: row(7) }, false], [{ instances: null }, true], [{ instances: [] }, true], [{}, null], [[401, {}], null], [[500, {}], null], [new Error('x'), null]
    ]
    for (const [a, want] of cases) {
      answers = { [at]: a }
      expect(await client().gone(7), JSON.stringify(a)).toBe(want)
    }
    asked = []
    for (const bad of [0, -1, 1.5, NaN]) expect(await client().gone(bad)).toBeNull()
    expect(asked).toEqual([])
  })

  it('counts as known only for the key that saw it', async () => {
    answers = { [FIRST]: { instances: [row(7)] } }
    const one = client()
    expect(one.seen(7)).toBe(false)
    await one.list()
    expect([one.seen(7), one.seen(8)]).toEqual([true, false])
    // the next runner, with an account that lists nothing any more
    answers = { [FIRST]: { instances: [] } }
    const two = client()
    await two.list()
    expect(two.seen(7)).toBe(true)
    // another key
    key = 'another-key-9876543210'
    const three = client()
    await three.list()
    expect(three.seen(7)).toBe(false)
    const text = readFileSync(file(), 'utf8')
    expect(text).not.toContain(KEY)
    expect(text).not.toContain('another-key')
    // a damaged note means that nothing was seen
    key = KEY
    writeFileSync(file(), '{')
    const four = client()
    await four.list()
    expect(four.seen(7)).toBe(false)
  })
})
