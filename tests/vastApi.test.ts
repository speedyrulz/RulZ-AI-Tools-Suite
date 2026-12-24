// The vast.ai calls of the Rentals page (src/main/vastApi.ts). No network: the only fetch is a stand-in that throws on
// any request it was not told to answer, and the key is a made-up one.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { demoRentals, labelHash, parseInstance, VAST_TEXT, VAST_TIMEOUT_MS, VastApi, VastApiError, type VastFetch, type VastRequest } from '../src/main/vastApi'

const KEY = 'FaKe-vast-key-Zq9x8w7v6u5t4s3r'
const ENV_TOKEN = 'hf_FaKeEnvTokenNeverShown123'
const LIST = 'https://console.vast.ai/api/v1/instances/?limit=25'
const ONE = 'https://console.vast.ai/api/v0/instances/101/'

const row = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
  id: 101,
  machine_id: 555,
  label: 'rulz-trainer-0123abcd',
  actual_status: 'running',
  intended_status: 'running',
  gpu_name: 'RTX 4090',
  num_gpus: 2,
  gpu_util: 42.5,
  dph_total: 0.8,
  storage_total_cost: 0.01,
  start_date: 1_765_000_000.5,
  extra_env: [['HF_TOKEN', ENV_TOKEN]],
  jupyter_token: ENV_TOKEN,
  ssh_host: 'ssh5.vast.ai',
  public_ipaddr: '203.0.113.9',
  status_msg: ENV_TOKEN,
  ...over
})

type Answer = { status?: number; body?: unknown; text?: string } | Error | 'hang' | 'hang-body'
interface Sent {
  url: string
  init: VastRequest
}

/** Answers the given requests in order; anything else throws and fails the test (see afterEach). */
let unexpected: string[]
function api(script: Array<[method: string, url: string, answer: Answer]>): { api: VastApi; sent: Sent[] } {
  const sent: Sent[] = []
  const fetch: VastFetch = async (url, init) => {
    sent.push({ url, init })
    const next = script.shift()
    if (!next || next[0] !== init.method || next[1] !== url) {
      unexpected.push(`${init.method} ${url}`)
      throw new Error('a request the test did not expect')
    }
    const a = next[2]
    if (a instanceof Error) throw a
    if (a === 'hang') return new Promise(() => undefined)
    if (a === 'hang-body') return { status: 200, text: () => new Promise(() => undefined) }
    return { status: a.status ?? 200, text: async () => a.text ?? JSON.stringify(a.body) }
  }
  const timers = { set: (fn: () => void, ms: number) => setTimeout(fn, ms), clear: (h: unknown) => clearTimeout(h as NodeJS.Timeout) }
  return { api: new VastApi({ fetch, timers }), sent }
}

/** The error of a failing call; its text must be the fixed sentence of its kind. */
async function failure(p: Promise<unknown>): Promise<string> {
  const e = await p.then(
    () => null,
    (x: unknown) => x
  )
  expect(e).toBeInstanceOf(VastApiError)
  const err = e as VastApiError
  expect(err.message).toBe(VAST_TEXT[err.kind])
  expect(err.cause).toBeUndefined()
  return err.kind
}

beforeEach(() => {
  unexpected = []
  vi.useFakeTimers()
})
afterEach(() => {
  expect(unexpected).toEqual([])
  expect(vi.getTimerCount()).toBe(0)
  vi.useRealTimers()
})

describe('parseInstance', () => {
  it('takes the fields of a rental and nothing else', () => {
    const inst = parseInstance(row())
    expect(inst).toEqual({
      id: 101,
      machineId: 555,
      label: 'rulz-trainer-0123abcd',
      labelHash: labelHash('rulz-trainer-0123abcd'),
      status: 'running',
      billing: true,
      gpuName: 'RTX 4090',
      numGpus: 2,
      dollarsPerHour: 0.8,
      storagePerHour: 0.01,
      startedAt: 1_765_000_000_500,
      gpuUtil: 42.5
    })
    expect(JSON.stringify(inst)).not.toContain(ENV_TOKEN)
  })

  it('never even reads the environment, token, ssh and ip fields', () => {
    const raw = row()
    for (const name of ['extra_env', 'jupyter_token', 'ssh_host', 'ssh_port', 'public_ipaddr', 'status_msg']) {
      Object.defineProperty(raw, name, {
        enumerable: true,
        get: () => {
          throw new Error(`read ${name}`)
        }
      })
    }
    expect(parseInstance(raw)?.id).toBe(101)
  })

  it('is null without a readable id', () => {
    for (const bad of [null, 5, 'x', [], {}, row({ id: 0 }), row({ id: -3 }), row({ id: 1.5 }), row({ id: 'abc' })]) {
      expect(parseInstance(bad)).toBeNull()
    }
  })

  it('GPU use: a percentage up to 100; missing, not a number or negative is not reported', () => {
    const util = (gpu_util: unknown): number | null => parseInstance(row({ gpu_util }))!.gpuUtil
    expect(util(0)).toBe(0)
    expect(util(100)).toBe(100)
    expect(util(250)).toBe(100)
    for (const none of [null, undefined, 'n/a', '', NaN, {}, -1]) expect(util(none)).toBeNull()
  })

  it('is billed in full while running or on its way to it', () => {
    const billing = (actual_status: unknown, intended_status: unknown): boolean => parseInstance(row({ actual_status, intended_status }))!.billing
    expect(billing('running', 'stopped')).toBe(true)
    expect(billing('loading', 'running')).toBe(true)
    expect(billing('created', 'running')).toBe(true)
    expect(billing(null, 'running')).toBe(true)
    expect(billing('exited', 'running')).toBe(false)
    expect(billing('offline', 'running')).toBe(false)
    expect(billing('loading', 'stopped')).toBe(false)
    expect(billing(null, null)).toBe(false)
  })

  it('says unknown, 0 or null for what is missing', () => {
    expect(parseInstance({ id: 7 })).toEqual({
      id: 7,
      machineId: 0,
      label: '',
      labelHash: labelHash(null),
      status: 'unknown',
      billing: false,
      gpuName: '',
      numGpus: 1,
      dollarsPerHour: null,
      storagePerHour: null,
      startedAt: null,
      gpuUtil: null
    })
  })

  it('works the disk price out from $/GB/month when the total is missing', () => {
    expect(parseInstance(row({ storage_total_cost: null, storage_cost: 0.146, disk_space: 100 }))!.storagePerHour).toBeCloseTo(0.02, 6)
    expect(parseInstance(row({ storage_total_cost: null, storage_cost: 0.146 }))!.storagePerHour).toBeNull()
  })

  it('puts texts on one line', () => {
    expect(parseInstance(row({ label: ' a\r\nb\tc ' }))!.label).toBe('a b c')
  })

  it('tells labels apart that look the same, by a hash of the exact text', () => {
    const long = 'x'.repeat(120)
    const labels = ['a', ' a', 'a ', 'a\n', 'a\u200b', `${long}1`, `${long}2`, '', null]
    const hashes = labels.map((label) => parseInstance(row({ label }))!.labelHash)
    expect(new Set(hashes).size).toBe(labels.length)
    expect(parseInstance(row({ label: ' a' }))!.labelHash).toBe(hashes[1])
    for (const h of hashes) expect(h).toMatch(/^[0-9a-f]{64}$/)
  })
})

describe('every request', () => {
  it('goes to console.vast.ai with the key in the header only, no redirects and no cache', async () => {
    const t = api([
      ['GET', LIST, { body: { instances: [] } }],
      ['GET', ONE, { body: { instances: row() } }],
      ['DELETE', ONE, { body: { success: true } }]
    ])
    await t.api.list(KEY)
    await t.api.show(KEY, 101)
    await t.api.destroy(KEY, 101)
    expect(t.sent).toHaveLength(3)
    for (const { url, init } of t.sent) {
      expect(url).not.toContain(KEY)
      expect(init.headers).toEqual({ Authorization: `Bearer ${KEY}`, Accept: 'application/json', 'User-Agent': 'rulz-ai-tools-suite' })
      expect(init.redirect).toBe('error')
      expect(init.cache).toBe('no-store')
    }
  })

  it('ends after 20 seconds, also when only the body hangs, and is aborted', async () => {
    for (const a of ['hang', 'hang-body'] as const) {
      const t = api([['GET', LIST, a]])
      const kind = failure(t.api.list(KEY))
      await vi.advanceTimersByTimeAsync(VAST_TIMEOUT_MS - 1)
      expect(t.sent[0].init.signal.aborted).toBe(false)
      await vi.advanceTimersByTimeAsync(1)
      expect(await kind).toBe('timeout')
      expect(t.sent[0].init.signal.aborted).toBe(true)
    }
  })

  it('never passes on an error or message that quotes the key or the answer', async () => {
    const leak = { success: false, msg: `bad key ${KEY} ${ENV_TOKEN}`, error: KEY }
    const cases: Array<[Answer, string]> = [
      [new Error(`failed: Bearer ${KEY}`), 'network'],
      [{ status: 400, body: leak }, 'no'],
      [{ status: 401, body: leak }, 'auth'],
      [{ status: 403, text: KEY }, 'auth'],
      [{ status: 500, body: leak }, 'server'],
      [{ status: 200, body: leak }, 'unreadable'],
      [{ status: 200, text: `<html>${KEY}` }, 'unreadable']
    ]
    for (const [answer, kind] of cases) {
      expect(await failure(api([['GET', LIST, answer]]).api.list(KEY))).toBe(kind)
      expect(await failure(api([['GET', ONE, answer]]).api.show(KEY, 101))).toBe(kind)
    }
  })

  it('reads are asked again on 429 only, after 1, 2, 4 and 8 seconds', async () => {
    const busy: [string, string, Answer] = ['GET', LIST, { status: 429, body: {} }]
    const ok = api([busy, busy, ['GET', LIST, { body: { instances: [row()] } }]])
    const list = ok.api.list(KEY)
    await vi.advanceTimersByTimeAsync(999)
    expect(ok.sent).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(1)
    expect(ok.sent).toHaveLength(2)
    await vi.advanceTimersByTimeAsync(2000)
    expect((await list).map((i) => i.id)).toEqual([101])

    const never = api([busy, busy, busy, busy, busy])
    const kind = failure(never.api.list(KEY))
    await vi.advanceTimersByTimeAsync(15_000)
    expect(await kind).toBe('rate')
    expect(never.sent).toHaveLength(5)

    const server = api([['GET', LIST, { status: 503, text: '' }]])
    expect(await failure(server.api.list(KEY))).toBe('server')
    expect(server.sent).toHaveLength(1)
  })
})

describe('list', () => {
  const page2 = `${LIST}&after_token=a%2Bb%3D`

  it('reads every page', async () => {
    const t = api([
      ['GET', LIST, { body: { instances: [row()], next_token: 'a+b=', total_instances: 2 } }],
      ['GET', page2, { body: { instances: [row({ id: 102 })], next_token: null, total_instances: 2 } }]
    ])
    expect((await t.api.list(KEY)).map((i) => i.id)).toEqual([101, 102])
  })

  it('throws when a page is missing: a failed, unreadable or endless next page', async () => {
    const first: [string, string, Answer] = ['GET', LIST, { body: { instances: [row()], next_token: 'a+b=' } }]
    expect(await failure(api([first, ['GET', page2, new Error('down')]]).api.list(KEY))).toBe('network')
    expect(await failure(api([first, ['GET', page2, { text: 'oops' }]]).api.list(KEY))).toBe('unreadable')
    expect(await failure(api([first, ['GET', page2, { body: { instances: [row({ id: 102 })], next_token: 'a+b=' } }]]).api.list(KEY))).toBe('unreadable')
    expect(await failure(api([['GET', LIST, { body: { instances: [], next_token: 5 } }]]).api.list(KEY))).toBe('unreadable')
  })

  it('throws on a row without a readable id, instead of leaving it out', async () => {
    for (const bad of [null, {}, row({ id: 'x' })]) {
      expect(await failure(api([['GET', LIST, { body: { instances: [row(), bad] } }]]).api.list(KEY))).toBe('unreadable')
    }
  })

  it("throws when vast.ai's own count differs from the list", async () => {
    for (const total_instances of [0, 2, 'many', {}]) {
      expect(await failure(api([['GET', LIST, { body: { instances: [row()], total_instances } }]]).api.list(KEY))).toBe('unreadable')
    }
    expect(await failure(api([['GET', LIST, { body: { instances: [], total_instances: 1 } }]]).api.list(KEY))).toBe('unreadable')
    expect(await api([['GET', LIST, { body: { instances: [], total_instances: 0 } }]]).api.list(KEY)).toEqual([])
  })

  it('checks the count of every page that gives one, not only the last', async () => {
    const pages = (first: Record<string, unknown>, second: Record<string, unknown>): VastApi =>
      api([
        ['GET', LIST, { body: { instances: [row()], next_token: 'a+b=', ...first } }],
        ['GET', page2, { body: { instances: [row({ id: 102 })], ...second } }]
      ]).api
    // (only the first page has one, and it is right; then wrong; then they differ, the last one being right)
    expect(await pages({ total_instances: 2 }, {}).list(KEY)).toHaveLength(2)
    expect(await failure(pages({ total_instances: 3 }, {}).list(KEY))).toBe('unreadable')
    expect(await failure(pages({ total_instances: 3 }, { total_instances: 2 }).list(KEY))).toBe('unreadable')
    // A row that came twice does not make up for a missing one, nor the other way round.
    expect(await failure(pages({ total_instances: 2 }, { instances: [row()] }).list(KEY))).toBe('unreadable')
    expect(await failure(pages({ total_instances: 1 }, { instances: [row()] }).list(KEY))).toBe('unreadable')
  })

  it('throws when the same instance is listed twice, on one page or two, with or without a count', async () => {
    for (const count of [{}, { total_instances: 1 }, { total_instances: 2 }]) {
      expect(await failure(api([['GET', LIST, { body: { instances: [row(), row()], ...count } }]]).api.list(KEY))).toBe('unreadable')
      const twice = api([
        ['GET', LIST, { body: { instances: [row()], next_token: 'a+b=', ...count } }],
        ['GET', page2, { body: { instances: [row({ gpu_util: 1 })], ...count } }]
      ])
      expect(await failure(twice.api.list(KEY)), JSON.stringify(count)).toBe('unreadable')
    }
  })

  it('throws on an empty page, or one without a list, when there is more than one page', async () => {
    const first: [string, string, Answer] = ['GET', LIST, { body: { instances: [row()], next_token: 'a+b=' } }]
    for (const body of [{ instances: [] }, { instances: [], total_instances: 2 }, {}, { instances: null }, { total_instances: 1 }]) {
      expect(await failure(api([first, ['GET', page2, { body }]]).api.list(KEY)), JSON.stringify(body)).toBe('unreadable')
    }
    expect(await failure(api([['GET', LIST, { body: { instances: [], next_token: 'a+b=' } }]]).api.list(KEY))).toBe('unreadable')
  })

  it('takes an empty last page when vast.ai counts exactly the rows before it', async () => {
    const first: [string, string, Answer] = ['GET', LIST, { body: { instances: [row()], next_token: 'a+b=', total_instances: 1 } }]
    for (const body of [{ instances: [] }, { instances: [], total_instances: 1 }]) {
      expect(await api([first, ['GET', page2, { body }]]).api.list(KEY), JSON.stringify(body)).toHaveLength(1)
    }
  })

  it('throws when the answer is not a list of instances', async () => {
    for (const body of [[], [row()], {}, { instances: null }, { instances: {} }, { success: false, instances: [] }, null, 'x']) {
      expect(await failure(api([['GET', LIST, { body }]]).api.list(KEY)), JSON.stringify(body)).toBe('unreadable')
    }
  })
})

describe('show', () => {
  it('tells an instance, a 404 and an unreadable answer apart', async () => {
    expect((await api([['GET', ONE, { body: { instances: row() } }]]).api.show(KEY, 101))?.id).toBe(101)
    expect((await api([['GET', ONE, { body: { instances: [row()] } }]]).api.show(KEY, 101))?.id).toBe(101)
    expect(await api([['GET', ONE, { status: 404, body: { success: false } }]]).api.show(KEY, 101)).toBeNull()
    // (a proxy's page is not vast.ai saying that the instance is gone)
    expect(await failure(api([['GET', ONE, { status: 404, text: '<html>Not found</html>' }]]).api.show(KEY, 101))).toBe('unreadable')
    for (const body of [{}, { instances: null }, { instances: [] }, { instances: row({ id: 999 }) }, null, []]) {
      expect(await failure(api([['GET', ONE, { body }]]).api.show(KEY, 101)), JSON.stringify(body)).toBe('unreadable')
    }
  })

  it('sends nothing for an id that is none', async () => {
    const t = api([])
    for (const id of [0, -1, 1.5, NaN, '101/../5' as never]) expect(await failure(t.api.show(KEY, id))).toBe('no')
    expect(t.sent).toEqual([])
  })
})

describe('destroy', () => {
  const cases: Array<[string, Answer, unknown]> = [
    ['accepted', { body: { success: true } }, { kind: 'accepted' }],
    ['success false', { body: { success: false, msg: KEY } }, { kind: 'refused', reason: 'no' }],
    ['a 400 with JSON', { status: 400, body: { msg: KEY } }, { kind: 'refused', reason: 'no' }],
    ['401', { status: 401, text: '' }, { kind: 'refused', reason: 'auth' }],
    ['403', { status: 403, body: {} }, { kind: 'refused', reason: 'auth' }],
    ['429', { status: 429, body: {} }, { kind: 'refused', reason: 'rate' }],
    ['404', { status: 404, body: {} }, { kind: 'gone' }],
    ['a 400 without JSON', { status: 400, text: '<html>' }, { kind: 'unknown' }],
    ['500', { status: 500, body: { success: false } }, { kind: 'unknown' }],
    ['502', { status: 502, text: '' }, { kind: 'unknown' }],
    ['an unreadable 200', { text: 'ok' }, { kind: 'unknown' }],
    ['a 200 that does not say', { body: {} }, { kind: 'unknown' }],
    ['a redirect', { status: 302, body: {} }, { kind: 'unknown' }],
    ['no connection', new Error(`reset ${KEY}`), { kind: 'unknown' }]
  ]
  it.each(cases)('%s: one DELETE, the right answer', async (_name, answer, want) => {
    const t = api([['DELETE', ONE, answer]])
    expect(await t.api.destroy(KEY, 101)).toEqual(want)
    await vi.advanceTimersByTimeAsync(120_000)
    expect(t.sent).toHaveLength(1)
  })

  it('a timeout is unknown, and is not sent again', async () => {
    const t = api([['DELETE', ONE, 'hang']])
    const p = t.api.destroy(KEY, 101)
    await vi.advanceTimersByTimeAsync(120_000)
    expect(await p).toEqual({ kind: 'unknown' })
    expect(t.sent).toHaveLength(1)
  })

  it('sends nothing for an id that is none', async () => {
    const t = api([])
    expect(await t.api.destroy(KEY, 0)).toEqual({ kind: 'refused', reason: 'no' })
    expect(t.sent).toEqual([])
  })
})

describe('credit', () => {
  const USER = 'https://console.vast.ai/api/v0/users/current/'
  const credit = (answer: Answer): Promise<number | null> => api([['GET', USER, answer]]).api.credit(KEY)

  it('is the credit, plus a positive balance', async () => {
    expect(await credit({ body: { credit: 12.4, balance: 0 } })).toBe(12.4)
    expect(await credit({ body: { credit: 12.4, balance: 1.1 } })).toBeCloseTo(13.5)
    expect(await credit({ body: { credit: 12.4, balance: -1 } })).toBe(12.4)
    expect(await credit({ body: { credit: -0.2 } })).toBe(-0.2)
    expect(await credit({ body: { balance: 2 } })).toBe(2)
  })

  it('is not known from an answer without a readable amount', async () => {
    for (const body of [{}, { credit: null, balance: 0 }, { credit: 'n/a', balance: -1 }]) expect(await credit({ body })).toBeNull()
    expect(await failure(credit({ text: '<html>' }))).toBe('unreadable')
    expect(await failure(credit({ status: 401, body: {} }))).toBe('auth')
  })

  it('reads nothing else of the answer', async () => {
    const body = { credit: 1, balance: 0, email: ENV_TOKEN, username: 'x', billaddress_line1: 'y' }
    const t = api([['GET', USER, { body }]])
    expect(await t.api.credit(KEY)).toBe(1)
  })
})

describe('demoRentals', () => {
  it('lists the rows of the file; a destroy takes one away in memory', async () => {
    const rows = [row(), row({ id: 102 })]
    const d = demoRentals(async () => rows)
    expect(await d.readKey()).toBe('demo')
    expect(await d.api.credit('demo')).toBe(12.4)
    expect((await d.api.list('demo')).map((i) => i.id)).toEqual([101, 102])
    expect((await d.api.show('demo', 102))?.id).toBe(102)
    expect(await d.api.destroy('demo', 102)).toEqual({ kind: 'accepted' })
    expect((await d.api.list('demo')).map((i) => i.id)).toEqual([101])
    expect(await d.api.show('demo', 102)).toBeNull()
    expect(rows).toHaveLength(2)
  })

  it('is a PC without a key when there is no file or it is not a list', async () => {
    expect(await demoRentals(() => Promise.reject(new Error('ENOENT'))).readKey()).toBeNull()
    expect(await demoRentals(async () => ({ a: 1 })).readKey()).toBeNull()
  })
})
