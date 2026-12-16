// src/main/rental/vastApi.ts with a fake fetch: nothing touches the network. Adapted from
// apps/rulz-llm-suite/tests/remote-api.test.ts.
import { describe, expect, it } from 'vitest'
import { DEFAULT_RENTAL_OFFER_FILTER, RENTAL_GPUS } from '@shared/rental'
import { VastApi, VastApiError, cleanOfferFilter, offerSearchBody, parseInstance, parseOffer, type FetchLike } from '../src/main/rental/vastApi'

interface Call {
  method: string
  url: string
  headers: Record<string, string>
  body: unknown
}
type Reply = { status: number; body?: unknown; raw?: string } | Error

/** A fetch that answers from a script and records every request. Nothing touches the network. */
function fakeFetch(script: (call: Call, n: number) => Reply): { fetch: FetchLike; calls: Call[] } {
  const calls: Call[] = []
  const fetch: FetchLike = async (url, init) => {
    const call: Call = { method: init.method, url, headers: init.headers, body: init.body ? JSON.parse(init.body) : undefined }
    calls.push(call)
    const r = script(call, calls.length)
    if (r instanceof Error) throw r
    const text = r.raw ?? (r.body === undefined ? '' : JSON.stringify(r.body))
    return { status: r.status, text: async () => text }
  }
  return { fetch, calls }
}

function api(script: (call: Call, n: number) => Reply, key: string | null = 'sk-test-key-12345'): { api: VastApi; calls: Call[]; sleeps: number[] } {
  const f = fakeFetch(script)
  const sleeps: number[] = []
  return { api: new VastApi({ key: async () => key, fetch: f.fetch, sleep: async (ms) => void sleeps.push(ms) }), calls: f.calls, sleeps }
}

const rentArgs = { offerId: 42, image: 'img', diskGb: 60, label: 'rulz-studio-aabbccdd', onstart: 'echo hi' }

describe('VastApi basics', () => {
  it('sends the key as a bearer token with a plain user agent, and never puts it in an error', async () => {
    const t = api(() => ({ status: 500 }))
    await expect(t.api.currentUser()).rejects.toThrow(VastApiError)
    expect(t.calls[0].headers.Authorization).toBe('Bearer sk-test-key-12345')
    expect(t.calls[0].headers['User-Agent']).toBe('rulz-studio')
    const err = await t.api.currentUser().catch((e: Error) => e)
    expect((err as Error).message).not.toContain('sk-test-key')
  })

  it('takes the key out of an answer that repeats it', async () => {
    const replies = [
      { status: 400, body: { msg: 'bad key sk-test-key-12345 here' } },
      { status: 200, body: { success: false, msg: 'sk-test-key-12345' } }
    ]
    for (const reply of replies) {
      const err = await api(() => reply).api.rent(rentArgs).catch((e: VastApiError) => e)
      expect(err).toMatchObject({ definite: true })
      expect((err as Error).message).toContain('***')
      expect((err as Error).message).not.toContain('sk-test-key')
    }
  })

  it('makes no request without a key', async () => {
    const t = api(() => ({ status: 200, body: {} }), null)
    await expect(t.api.sshKeys()).rejects.toMatchObject({ kind: 'no-key' })
    expect(t.calls).toHaveLength(0)
  })

  it('reads the balance from credit or balance', async () => {
    expect((await api(() => ({ status: 200, body: { credit: '12.5' } })).api.currentUser()).credit).toBe(12.5)
    expect((await api(() => ({ status: 200, body: { balance: 3 } })).api.currentUser()).credit).toBe(3)
    expect((await api(() => ({ status: 200, body: { credit: 'abc' } })).api.currentUser()).credit).toBeNull()
  })
})

describe('offer search', () => {
  /** An offer as vast.ai lists it: one RTX 5070 Ti of a machine with four. */
  const offer = (id: number, extra: object = {}): Record<string, unknown> => ({
    id,
    machine_id: 157,
    host_id: 9,
    gpu_name: 'RTX 5070 Ti',
    num_gpus: 1,
    gpu_ram: 16303,
    gpu_frac: 0.25,
    cpu_ram: 257_000,
    cpu_cores: 48,
    cpu_cores_effective: 12,
    cuda_max_good: 13.2,
    dph_total: 0.267,
    storage_total_cost: 0.03,
    inet_down: 4000,
    inet_up: 900,
    inet_down_cost: 0.002,
    inet_up_cost: 0.004,
    reliability2: 0.995,
    dlperf: 120,
    duration: 86400 * 3,
    geolocation: 'Sweden, SE',
    ...extra
  })

  it('asks for one RTX 50 card with enough memory, RAM and CUDA, and the disk size', () => {
    const body = offerSearchBody({ ...DEFAULT_RENTAL_OFFER_FILTER, diskGb: 80 })
    expect(body).toEqual({
      limit: 64,
      type: 'ondemand',
      order: [['dph_total', 'asc']],
      allocated_storage: 80,
      rentable: { eq: true },
      rented: { eq: false },
      verified: { eq: true },
      cpu_arch: { eq: 'amd64' },
      num_gpus: { eq: 1 },
      gpu_name: { in: ['RTX 5060 Ti', 'RTX 5070 Ti', 'RTX 5080', 'RTX 5090'] },
      gpu_ram: { gte: 15_872 },
      cuda_max_good: { gte: 13.2 },
      cpu_ram: { gte: 60_000 },
      reliability: { gte: 0.98 },
      inet_down: { gte: 500 },
      disk_space: { gte: 80 },
      dph_total: { lte: 1 }
    })
    expect(offerSearchBody({ ...DEFAULT_RENTAL_OFFER_FILTER, gpus: ['RTX 5090'] })).toMatchObject({ gpu_name: { in: ['RTX 5090'] } })
    expect(offerSearchBody({ ...DEFAULT_RENTAL_OFFER_FILTER, maxDollarsPerHour: null })).not.toHaveProperty('dph_total')
  })

  it('gives every price and size of an offer', async () => {
    const t = api(() => ({ status: 200, body: { offers: [offer(1)] } }))
    const found = (await t.api.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)).offers
    expect(t.calls[0]).toMatchObject({ method: 'POST', url: 'https://console.vast.ai/api/v0/bundles/' })
    expect(found).toEqual([
      {
        id: 1,
        machineId: 157,
        hostId: 9,
        gpuName: 'RTX 5070 Ti',
        gpuRamMiB: 16303,
        cpuCores: 12,
        ramMB: 64_250,
        hostRamMB: 257_000,
        dollarsPerHour: 0.267,
        storageDollarsPerHour: 0.03,
        dlperf: 120,
        reliability: 0.995,
        inetDownMbps: 4000,
        inetUpMbps: 900,
        downloadPerGb: 0.002,
        uploadPerGb: 0.004,
        cudaVersion: 13.2,
        geolocation: 'Sweden, SE',
        maxDays: 3
      }
    ])
  })

  it('computes the storage price from $/GB/month when the total is not given, and says unknown as null', () => {
    const o = parseOffer(offer(1, { storage_total_cost: undefined, storage_cost: 0.15 }), 146)
    expect(o?.storageDollarsPerHour).toBeCloseTo(0.03)
    const bare = parseOffer(offer(1, { storage_total_cost: undefined, inet_down_cost: undefined, inet_up_cost: 'x', dlperf: null, duration: undefined, machine_id: undefined }), 146)
    expect(bare).toMatchObject({ storageDollarsPerHour: null, downloadPerGb: null, uploadPerGb: null, dlperf: null, maxDays: null, machineId: 0 })
    expect(parseOffer(offer(1, { gpu_frac: undefined }), 100)?.ramMB).toBe(257_000)
    expect(parseOffer(offer(1, { gpu_frac: 1 }), 100)?.ramMB).toBe(257_000)
  })

  it('checks the hard requirements again on the answer', async () => {
    const bad: Record<string, object> = {
      'two cards': { num_gpus: 2 },
      'another card': { gpu_name: 'RTX 4090', gpu_ram: 24564 },
      'a name that only starts alike': { gpu_name: 'RTX 5090 D' },
      'the 8 GB 5060 Ti': { gpu_name: 'RTX 5060 Ti', gpu_ram: 8151 },
      'old CUDA': { cuda_max_good: 12.8 },
      'CUDA not reported': { cuda_max_good: undefined },
      'too little RAM in its share': { gpu_frac: 0.125 },
      'RAM not reported': { cpu_ram: undefined },
      'over the price': { dph_total: 1.01 },
      'no price': { dph_total: 'x' },
      'a negative price': { dph_total: -1 },
      'no id': { id: 0 }
    }
    const t = api(() => ({ status: 200, body: { offers: [...Object.values(bad).map((x, i) => offer(100 + i, x)), offer(1), offer(2, { gpu_name: 'RTX 5060 Ti', gpu_ram: 16311 })] } }))
    expect((await t.api.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)).offers.map((o) => o.id)).toEqual([1, 2])
    expect((await t.api.searchOffers({ ...DEFAULT_RENTAL_OFFER_FILTER, gpus: ['RTX 5060 Ti'] })).offers.map((o) => o.id)).toEqual([2])
  })

  it('asks vast.ai for the best offers by the chosen column', () => {
    const order = (sort: unknown): unknown => offerSearchBody(cleanOfferFilter({ ...DEFAULT_RENTAL_OFFER_FILTER, sort })).order
    expect(order('value')).toEqual([['dlperf_per_dphtotal', 'desc']])
    expect(order('reliability')).toEqual([['reliability', 'desc']])
    expect(order('down')).toEqual([['inet_down', 'desc']])
    expect(order('constructor')).toEqual([['dph_total', 'asc']])
  })

  it('finds one offer by its id, with the same filter, and tries twice', async () => {
    const t = api((_c, n) => ({ status: 200, body: { offers: n < 2 ? [] : [offer(8), offer(7)] } }))
    const filter = { ...DEFAULT_RENTAL_OFFER_FILTER, diskGb: 90, sort: 'value' as const }
    expect(await t.api.findOffer(7, filter)).toMatchObject({ id: 7, dollarsPerHour: 0.267, dlperf: 120 })
    expect(t.calls).toHaveLength(2)
    expect(t.calls[1].body).toEqual({ ...offerSearchBody(filter), ask_contract_id: { eq: 7 } })
    const gone = api(() => ({ status: 200, body: { offers: [offer(8)] } }))
    expect(await gone.api.findOffer(7, filter)).toBeNull()
    expect(gone.calls).toHaveLength(2)
  })

  it('rents nothing while the ignored list cannot be read', async () => {
    const broken = async (): Promise<never> => ({ ignored: [], favorites: [], error: 'The vast.ai machine list is damaged.' }) as never
    for (const ignored of [broken, async () => Promise.reject(new Error('locked'))]) {
      const v = new VastApi({ key: async () => 'k', ignored, fetch: (async () => ({ ok: true, status: 200, headers: { get: () => null }, text: async () => JSON.stringify({ offers: [offer(7)] }) })) as never })
      await expect(v.findOffer(7, DEFAULT_RENTAL_OFFER_FILTER)).rejects.toThrow(/not certain.*ignored list/)
    }
  })

  it('accepts a single offer object and forces filter values into range', async () => {
    const t = api(() => ({ status: 200, body: { offers: offer(9) } }))
    expect((await t.api.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)).offers).toHaveLength(1)
    expect(cleanOfferFilter(undefined)).toEqual({ ...DEFAULT_RENTAL_OFFER_FILTER, maxDollarsPerHour: null })
    expect(cleanOfferFilter(DEFAULT_RENTAL_OFFER_FILTER)).toEqual(DEFAULT_RENTAL_OFFER_FILTER)
    expect(cleanOfferFilter({ diskGb: 1e12, minReliability: 7, maxDollarsPerHour: 1e9, gpus: ['RTX 5090', 'RTX 5090', 'x"; drop', 4] })).toMatchObject({
      diskGb: 4000,
      minReliability: 1,
      maxDollarsPerHour: 100,
      gpus: ['RTX 5090']
    })
    expect(cleanOfferFilter({ gpus: 'RTX 5090' }).gpus).toEqual([])
    expect(RENTAL_GPUS).toHaveLength(4)
  })

  it('backs off 1, 2, 4, 8 seconds on 429 for reads, then gives up', async () => {
    const t = api(() => ({ status: 429 }))
    await expect(t.api.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)).rejects.toMatchObject({ kind: 'rate' })
    expect(t.sleeps).toEqual([1000, 2000, 4000, 8000])
    expect(t.calls).toHaveLength(5)
  })

  it('recovers when a 429 clears', async () => {
    const t = api((_c, n) => (n < 3 ? { status: 429 } : { status: 200, body: { offers: [] } }))
    expect(await t.api.searchOffers(DEFAULT_RENTAL_OFFER_FILTER)).toEqual({ offers: [], hidden: [], ignoreError: null })
    expect(t.sleeps).toEqual([1000, 2000])
  })
})

describe('rent', () => {
  it('sends the documented body and returns the contract id', async () => {
    const t = api(() => ({ status: 200, body: { success: true, new_contract: 777 } }))
    expect(await t.api.rent(rentArgs)).toEqual({ contractId: 777 })
    expect(t.calls[0].method).toBe('PUT')
    expect(t.calls[0].url).toBe('https://console.vast.ai/api/v0/asks/42/')
    expect(t.calls[0].body).toEqual({ image: 'img', disk: 60, label: 'rulz-studio-aabbccdd', runtype: 'ssh_direct', target_state: 'running', cancel_unavail: true, onstart: 'echo hi', env: {} })
  })

  it('treats a 429 as refused and never retries the PUT', async () => {
    const t = api(() => ({ status: 429 }))
    await expect(t.api.rent(rentArgs)).rejects.toMatchObject({ definite: true, kind: 'rate' })
    expect(t.calls).toHaveLength(1)
    expect(t.sleeps).toEqual([])
  })

  it('does not retry after a timeout or network error and calls it ambiguous', async () => {
    const t = api(() => new Error('socket hang up'))
    await expect(t.api.rent(rentArgs)).rejects.toMatchObject({ definite: false, kind: 'network' })
    expect(t.calls).toHaveLength(1)
  })

  it('times out and reports it as ambiguous', async () => {
    const f: FetchLike = () => new Promise(() => undefined)
    const a = new VastApi({ key: async () => 'k', fetch: f })
    const original = global.setTimeout
    // Make the 30 s timer fire at once without waiting.
    global.setTimeout = ((fn: () => void, _ms?: number) => original(fn, 0)) as typeof setTimeout
    try {
      await expect(a.rent(rentArgs)).rejects.toMatchObject({ definite: false, kind: 'network' })
    } finally {
      global.setTimeout = original
    }
  })

  it('splits answers into refused and ambiguous', async () => {
    const cases: [Reply, boolean][] = [
      [{ status: 400, body: { msg: 'bad offer' } }, true],
      [{ status: 200, body: { success: false, msg: 'no longer available' } }, true],
      [{ status: 401, body: {} }, true],
      [{ status: 500, body: { x: 1 } }, false],
      [{ status: 502, raw: '<html>' }, false],
      [{ status: 200, raw: 'not json' }, false],
      [{ status: 200, body: { success: true } }, false],
      [{ status: 404, raw: 'nope' }, false]
    ]
    for (const [reply, definite] of cases) {
      const err = (await api(() => reply).api.rent(rentArgs).catch((e: unknown) => e)) as VastApiError
      expect(err).toBeInstanceOf(VastApiError)
      expect(err.definite, JSON.stringify(reply)).toBe(definite)
    }
  })
})

describe('instances', () => {
  const raw = {
    id: 5,
    label: ' mine ',
    actual_status: 'running',
    gpu_name: 'RTX 4090',
    num_gpus: 2,
    gpu_ram: 24564,
    dph_total: 0.8,
    disk_space: 100,
    storage_cost: 0.292,
    inet_down_cost: 0.002,
    inet_up_cost: 0.004,
    start_date: 1_700_000_000.5,
    public_ipaddr: ' 1.2.3.4\n',
    ports: { '22/tcp': [{ HostIp: '0.0.0.0', HostPort: '41022' }] },
    ssh_host: 'ssh4.vast.ai',
    ssh_port: 12345,
    status_msg: 'ok'
  }

  it('parses routes, cost while stopped and the start time', () => {
    const i = parseInstance(raw)!
    expect(i.routes).toEqual([
      { route: 'direct', host: '1.2.3.4', port: 41022 },
      { route: 'proxy', host: 'ssh4.vast.ai', port: 12345 }
    ])
    expect(i.storageDollarsPerHour).toBeCloseTo((0.292 * 100) / 730)
    expect(i.startedAt).toBe(1_700_000_000_500)
    expect(i.label).toBe('mine')
    expect(i).toMatchObject({ downloadPerGb: 0.002, uploadPerGb: 0.004 })
    expect(parseInstance({ ...raw, storage_total_cost: 0.5 })!.storageDollarsPerHour).toBe(0.5)
  })

  it('has no direct route for the array-of-int form of ports and rejects odd hosts and ports', () => {
    expect(parseInstance({ ...raw, ports: [22, 80] })!.routes.map((r) => r.route)).toEqual(['proxy'])
    expect(parseInstance({ ...raw, ssh_host: 'a b;rm', ssh_port: 70000, ports: {} })!.routes).toEqual([])
    expect(parseInstance({ ...raw, id: -1 })).toBeNull()
    expect(parseInstance({ ...raw, storage_cost: undefined })!.storageDollarsPerHour).toBeNull()
  })

  it('shows one instance and treats a 404 as none', async () => {
    expect((await api(() => ({ status: 200, body: { instances: raw } })).api.showInstance(5))!.id).toBe(5)
    expect(await api(() => ({ status: 404, body: { error: 'no' } })).api.showInstance(5)).toBeNull()
    expect(await api(() => ({ status: 200, body: { instances: { ...raw, id: 6 } } })).api.showInstance(5)).toBeNull()
  })

  it('pages through the whole list and fails when a page fails', async () => {
    const t = api((c) => {
      if (!c.url.includes('after_token')) return { status: 200, body: { instances: [{ ...raw, id: 1 }, { ...raw, id: 2 }], next_token: 'abc' } }
      return { status: 200, body: { instances: [{ ...raw, id: 3 }] } }
    })
    expect((await t.api.listInstances()).map((i) => i.id)).toEqual([1, 2, 3])
    expect(t.calls[0].url).toBe('https://console.vast.ai/api/v1/instances/?limit=25')
    expect(t.calls[1].url).toContain('after_token=abc')
    const bad = api((c) => (c.url.includes('after_token') ? { status: 500 } : { status: 200, body: { instances: [{ ...raw, id: 1 }], next_token: 'abc' } }))
    await expect(bad.api.listInstances()).rejects.toThrow(VastApiError)
  })

  it('never takes an instance list it cannot read for an empty one', async () => {
    for (const body of [{ instances: null }, { instances: {} }, { instances: 'x' }, {}, { instances: [{ ...raw, id: 1 }, { label: 'no number' }] }]) {
      await expect(api(() => ({ status: 200, body })).api.listInstances(), JSON.stringify(body)).rejects.toThrow(/could not read/)
    }
    expect(await api(() => ({ status: 200, body: { instances: [] } })).api.listInstances()).toEqual([])
  })

  it('retries start, stop and destroy on 429 and sends the documented bodies', async () => {
    const t = api((_c, n) => (n === 1 ? { status: 429 } : { status: 200, body: { success: true } }))
    await t.api.startInstance(5)
    expect(t.calls[1]).toMatchObject({ method: 'PUT', url: 'https://console.vast.ai/api/v0/instances/5/', body: { state: 'running' } })
    const s = api(() => ({ status: 200, body: { success: true } }))
    await s.api.stopInstance(5)
    await s.api.destroyInstance(5)
    expect(s.calls[0].body).toEqual({ state: 'stopped' })
    expect(s.calls[1].method).toBe('DELETE')
    await expect(api(() => ({ status: 200, body: { success: false, msg: 'busy' } })).api.stopInstance(5)).rejects.toThrow(/busy/)
  })

  it('reads ssh keys under key or public_key and posts a new one', async () => {
    const t = api(() => ({ status: 200, body: [{ key: 'ssh-ed25519 AAA a' }, { public_key: 'ssh-rsa BBB b' }, { id: 3 }] }))
    expect(await t.api.sshKeys()).toEqual(['ssh-ed25519 AAA a', 'ssh-rsa BBB b'])
    const p = api(() => ({ status: 200, body: { success: true } }))
    await p.api.addSshKey(' ssh-ed25519 AAA a \n')
    expect(p.calls[0]).toMatchObject({ method: 'POST', url: 'https://console.vast.ai/api/v0/ssh/', body: { ssh_key: 'ssh-ed25519 AAA a' } })
  })
})
