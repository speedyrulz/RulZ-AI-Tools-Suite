// Regressions of the vast.ai part: rentals that could stay billed without the app acting or saying so, the saved key
// when it cannot be used, and a long upload over a line that drops. Nothing is rented, no ssh, no network.
import { createHash } from 'node:crypto'
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { Readable } from 'node:stream'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { AutoStop } from '@shared/remote'
import type { RentalOps, Secrets } from '../src/main/remote/contract'
import { quitQuestion } from '../src/main/remote/quitQuestion'
import { RentalManager } from '../src/main/remote/rentals'
import { SecretStore } from '../src/main/remote/secrets'
import { SshError, type RunOptions, type RunResult, type ScriptRunner } from '../src/main/remote/ssh'
import { memoryHashCache, uploadFile } from '../src/main/remote/transfer'
import { VastApi, type VastApiClient, type VastInstanceDetail } from '../src/main/remote/vastApi'
import { rentalActions } from '../src/renderer/src/lib/remote'

const ID = 5
const LABEL = 'rulz-llm-deadbeef'
const T0 = 1_700_000_000_000
const AUTO: AutoStop = { enabled: true, idleMinutes: 30, capHours: 2, apiCountsAsUse: false }

let dir = ''
beforeEach(() => void (dir = mkdtempSync(join(tmpdir(), 'rulz-audit-remote-'))))
afterEach(() => rmSync(dir, { recursive: true, force: true }))

/** An instance as it stands in remote.json. */
const make0 = () => ({ id: ID, label: LABEL, status: 'running', statusMessage: '', gpuName: 'g', numGpus: 1, gpuRamMiB: 24000, dollarsPerHour: 2, storageDollarsPerHour: null, diskGb: 60, startedAt: null, image: 'i' })

/** A manager over a fake account with one instance. `file` = what remote.json holds at the start. */
function make(file: unknown) {
  const h = {
    t: T0,
    calls: [] as string[],
    listed: true,
    keyError: '',
    keyGate: null as Promise<void> | null,
    inst: { id: ID, label: LABEL, status: 'loading', statusMessage: '', gpuName: 'g', numGpus: 1, gpuRamMiB: 24000, dollarsPerHour: 2, storageDollarsPerHour: null, diskGb: 60, startedAt: null, image: 'i', intended: 'running', routes: [] } as VastInstanceDetail
  }
  const statePath = join(dir, 'remote.json')
  writeFileSync(statePath, typeof file === 'string' ? file : JSON.stringify(file))
  const api = {
    listInstances: async () => (h.listed ? [{ ...h.inst }] : []),
    showInstance: async () => (h.listed ? { ...h.inst } : null),
    stopInstance: async () => void h.calls.push('stop'),
    currentUser: async () => ({ credit: 1 })
  } as unknown as VastApiClient
  const ops = {
    probe: async () => ({ gpus: [], diskFreeBytes: 1, foreignProcesses: false, engines: [], watchdog: { armed: true }, models: [] }),
    armWatchdog: async () => ({ armed: true }),
    touch: async () => undefined,
    setInUse: () => undefined,
    disconnect: () => undefined
  } as unknown as RentalOps
  const secrets = {
    setVastKey: async () => undefined,
    vastKey: async () => {
      if (h.keyGate) await h.keyGate
      if (h.keyError) throw new Error(h.keyError)
      return { value: 'k', source: 't' }
    },
    hfToken: async () => null,
    scrub: (s: string) => s
  } as unknown as Secrets
  const start = (): RentalManager =>
    new RentalManager({ api, ops, secrets, models: { list: () => [] }, statePath, localEngineBuild: async () => null, sshKey: async () => ({ available: false, publicKeyPath: null, publicKey: null }), now: () => h.t })
  const m = start()
  const step = async (ms: number, on = m): Promise<void> => {
    h.t += ms
    await on.tick()
    await on.idle()
  }
  return Object.assign(h, { m, start, step, statePath, rental: () => m.state().rentals[0] })
}
const intent = (state = 'checking') => ({ label: LABEL, offerId: 1, dollarsPerHour: 2, createdAt: T0, state, message: '', modelId: '', diskGb: 60, autoStop: AUTO })
const withIntent = (state?: string) => ({ version: 1, rentals: [], settings: {}, intents: [intent(state)] })

/** A rental of the app that is still loading. */
async function loading() {
  const h = make(withIntent())
  await h.m.load()
  await h.step(10_000)
  expect(h.rental()).toMatchObject({ id: ID, rentalStatus: 'starting', origin: 'app' })
  return h
}

describe('a rental that never gets past loading', () => {
  it('says that a stop was ignored, can be stopped again, and is named when the app closes', async () => {
    const h = await loading()
    await h.m.stop(ID, false)
    await h.step(60_000)
    // Two minutes to act on it.
    expect(h.rental().rentalStatus).toBe('stopping')
    for (let i = 0; i < 5; i++) await h.step(60_000)
    expect(h.rental().error).toMatch(/still starting although a stop was sent/)
    expect(rentalActions(h.rental())).toMatchObject({ stop: true, destroy: true })
    expect(quitQuestion(h.m.quitSummary())?.detail).toContain(LABEL)
    await h.m.stop(ID, true)
    expect(h.calls).toEqual(['stop', 'stop'])
  })

  it('keeps the ignored stop on the card when it runs after all, until it has stopped', async () => {
    const h = await loading()
    await h.m.stop(ID, false)
    for (let i = 0; i < 5; i++) await h.step(60_000)
    h.inst.status = 'running'
    for (let i = 0; i < 3; i++) await h.step(60_000)
    expect(h.rental()).toMatchObject({ rentalStatus: 'running', error: expect.stringMatching(/still running although a stop was sent/) })
    h.inst.status = 'exited'
    await h.step(60_000)
    expect(h.rental().rentalStatus).toBe('stopped')
    expect(h.rental().error).toBeUndefined()
  })

  it('is stopped at its time limit, after the usual countdown, but not for being idle', async () => {
    const h = await loading()
    const cap = h.rental().capAt!
    while (h.t + 60_000 < cap) await h.step(60_000)
    expect(h.calls).toEqual([])
    expect(h.rental().countdown).toBeNull()
    await h.step(60_000)
    expect(h.rental().countdown?.reason).toMatch(/time limit/)
    await h.step(61_000)
    expect(h.calls).toEqual(['stop'])
  })
})

describe('a rental that starts again with a time limit that has passed', () => {
  const saved = (rentalStatus: string, capAt: number) => ({ version: 1, settings: {}, intents: [], rentals: [{ inst: make('').inst, origin: 'app', rentalStatus, autoStop: AUTO, periodStart: capAt - 7_200_000, capAt, lastUsedAt: T0, spentAt: T0 }] })
  /** It loads: nothing is stopped for a quarter of an hour, as the first look at it can change the limits. Then they count. */
  const waits = async (h: ReturnType<typeof make>): Promise<void> => {
    h.inst.status = 'loading'
    for (let i = 0; i < 15; i++) await h.step(60_000)
    expect(h.rental().rentalStatus).toBe('starting')
    expect(h.calls).toEqual([])
    for (let i = 0; i < 10; i++) await h.step(60_000)
    expect(h.calls).toContain('stop')
  }

  it('waits for the first look at it, but not for ever, after a short stop', async () => {
    const h = make(saved('running', T0 + 100_000))
    h.inst.status = 'running'
    await h.m.load()
    await h.step(10_000)
    await h.step(10_000)
    expect(h.rental().rentalStatus).toBe('running')
    h.inst.status = 'exited'
    for (let i = 0; i < 3; i++) await h.step(20_000)
    expect(h.rental().rentalStatus).toBe('stopped')
    await waits(h)
  })

  it('does so too when the account had not listed it for a while', async () => {
    const h = make(saved('stopped', T0 - 25_200_000))
    h.listed = false
    await h.m.load()
    for (let i = 0; i < 3; i++) await h.step(60_000)
    expect(h.rental().rentalStatus).toBe('gone')
    h.listed = true
    await waits(h)
  })
})

describe('a rental that was running and now loads, with its time limit passed meanwhile', () => {
  const running = async (h: ReturnType<typeof make>): Promise<void> => {
    h.inst.status = 'running'
    await h.m.load()
    await h.step(10_000)
    await h.step(10_000)
    expect(h.rental()).toMatchObject({ rentalStatus: 'running', ssh: { state: 'ok' } })
  }
  const list = { version: 1, settings: {}, intents: [], rentals: [{ inst: make0(), origin: 'app', rentalStatus: 'running', autoStop: AUTO, periodStart: T0 - 3_600_000, capAt: T0 + 3_600_000, lastUsedAt: T0, spentAt: T0 }] }

  it.each(['slept', 'offline', 'no status'])('is not stopped while it starts again (%s)', async (how) => {
    const h = make(list)
    await running(h)
    if (how !== 'slept') {
      h.inst.status = how === 'offline' ? 'offline' : 'unknown'
      await h.step(61_000)
      expect(h.rental().rentalStatus).toBe('unknown')
    }
    h.t += 2 * 3_600_000
    h.inst.status = 'loading'
    for (let i = 0; i < 10; i++) await h.step(60_000)
    expect(h.rental().rentalStatus).toBe('starting')
    expect(h.calls).toEqual([])
    for (let i = 0; i < 15; i++) await h.step(60_000)
    expect(h.calls).toContain('stop')
  })
})

describe('a rental that vast.ai says nothing about', () => {
  it('is stopped at its time limit, can be stopped by hand, and an ignored stop is told', async () => {
    const h = await loading()
    const cap = h.rental().capAt!
    h.inst.status = 'unknown'
    for (let i = 0; i < 3; i++) await h.step(60_000)
    expect(h.rental().rentalStatus).toBe('unknown')
    expect(rentalActions(h.rental())).toMatchObject({ stop: true, destroy: true })
    h.t = cap
    for (let i = 0; i < 30 && !h.calls.length; i++) await h.step(60_000)
    expect(h.calls).toEqual(['stop'])
    for (let i = 0; i < 3; i++) await h.step(60_000)
    expect(h.rental().error).toMatch(/does not say whether it stopped, although a stop was sent/)
  })

  it('an offline one is left alone', async () => {
    const h = await loading()
    const cap = h.rental().capAt!
    h.inst.status = 'offline'
    for (let i = 0; i < 3; i++) await h.step(60_000)
    expect(rentalActions(h.rental())).toMatchObject({ stop: false })
    h.t = cap
    for (let i = 0; i < 30; i++) await h.step(60_000)
    expect(h.calls).toEqual([])
  })
})

it('"Stop and quit" also stops one that vast.ai says nothing about', async () => {
  const h = await loading()
  h.inst.status = 'unknown'
  for (let i = 0; i < 3; i++) await h.step(60_000)
  expect(h.rental().rentalStatus).toBe('unknown')
  expect(await h.m.stopAllForQuit()).toEqual([])
  expect(h.calls).toEqual(['stop'])
})

it('a rental that was sent a stop before the app closed, and was started again since, is given time to load', async () => {
  const h = make({ version: 1, settings: {}, intents: [], rentals: [{ inst: make0(), origin: 'app', rentalStatus: 'stopping', autoStop: AUTO, periodStart: T0 - 9 * 3_600_000, capAt: T0 - 7 * 3_600_000, lastUsedAt: T0 - 8 * 3_600_000, spentAt: T0 - 7 * 3_600_000, stopRequestedAt: T0 - 7 * 3_600_000 }] })
  await h.m.load()
  for (let i = 0; i < 15; i++) await h.step(60_000)
  expect(h.calls).toEqual([])
  for (let i = 0; i < 10; i++) await h.step(60_000)
  expect(h.calls).toContain('stop')
})

it('a rental without a time limit that keeps loading says so on its card, until it runs', async () => {
  const h = await loading()
  await h.m.setAutoStop(ID, { ...AUTO, capHours: null })
  for (let i = 0; i < 28; i++) await h.step(60_000)
  expect(h.rental().error).toBeUndefined()
  for (let i = 0; i < 4; i++) await h.step(60_000)
  expect(h.rental().error).toMatch(/has been starting for 30 minutes/)
  h.inst.status = 'running'
  await h.step(60_000)
  expect(h.rental().error).toBeUndefined()
})

it('a stop that vast.ai ignored is still told when the app was closed right after it', async () => {
  const h = make(withIntent())
  h.inst.status = 'running'
  await h.m.load()
  await h.step(10_000)
  await h.m.stop(ID, false)
  await h.m.idle()
  const again = h.start()
  await again.load()
  for (let i = 0; i < 3; i++) await h.step(61_000, again)
  expect(again.state().rentals[0].error).toMatch(/still running although a stop was sent/)
  // Kept over a status that changes for a moment.
  h.inst.status = 'loading'
  await h.step(61_000, again)
  h.inst.status = 'running'
  await h.step(61_000, again)
  expect(again.state().rentals[0].error).toMatch(/still running although a stop was sent/)
})

it('a rental of the app that was removed while it was not listed keeps limits when it is attached again', async () => {
  const h = make(withIntent())
  h.inst.status = 'running'
  await h.m.load()
  await h.step(10_000)
  h.listed = false
  for (let i = 0; i < 4; i++) await h.step(61_000)
  expect(h.rental().rentalStatus).toBe('gone')
  await h.m.detach(ID)
  h.listed = true
  const again = h.start()
  await again.load()
  await again.attach(ID)
  expect(again.state().rentals[0]).toMatchObject({ origin: 'app', autoStop: { enabled: true, capHours: 12 } })
})

it('a lost rent that ran for days without limits gets its time limit from now', async () => {
  const attached = { inst: make0(), origin: 'attached', rentalStatus: 'running', autoStop: { enabled: false, idleMinutes: 30, capHours: null, apiCountsAsUse: false }, periodStart: T0 - 50 * 3_600_000, spentAt: T0 }
  const h = make({ ...withIntent(), rentals: [attached] })
  h.inst.status = 'running'
  await h.m.load()
  for (let i = 0; i < 3; i++) await h.step(10_000)
  expect(h.rental().origin).toBe('app')
  expect(h.rental().capAt!).toBeGreaterThan(h.t + 3_600_000)
})

describe('a damaged list of rentals', () => {
  it('is said, names the rental on the account, and is asked about at quit until it is attached', async () => {
    const h = make('{"version":1,"rentals":[{"inst":')
    h.inst.status = 'running'
    await h.m.load()
    expect(readdirSync(dir).some((f) => f.includes('.corrupt-'))).toBe(true)
    expect(h.m.state().error).toMatch(/list of rentals was damaged.*may still run and cost money/)
    expect(quitQuestion(h.m.quitSummary())).not.toBeNull()
    await h.step(61_000)
    expect(h.m.state().error).toContain(LABEL)
    // Not forgotten by closing the app.
    const again = h.start()
    await again.load()
    expect(quitQuestion(again.quitSummary())?.detail).toMatch(/was damaged/)
    await h.step(61_000, again)
    await again.attach(ID)
    expect(again.quitSummary()).toMatchObject({ running: [{ label: LABEL }], unsure: [] })
    expect(JSON.parse(readFileSync(h.statePath, 'utf8'))).not.toHaveProperty('lost')
  })

  it('a rental of the app that is attached again is stopped for being idle and at its time limit, both from now', async () => {
    const h = make('{"version":1,"rentals":[{"inst":')
    h.inst.status = 'running'
    h.inst.startedAt = T0 - 30 * 3_600_000
    await h.m.load()
    await h.step(61_000)
    await h.m.attach(ID)
    expect(h.rental()).toMatchObject({ origin: 'app', autoStop: { enabled: true, idleMinutes: 30, capHours: 12 }, capAt: h.t + 12 * 3_600_000 })
    for (let i = 0; i < 28; i++) await h.step(60_000)
    expect(h.calls).toEqual([])
    for (let i = 0; i < 6; i++) await h.step(60_000)
    expect(h.calls).toContain('stop')
  })

  it('an instance that is not one of the app is attached without limits, as before', async () => {
    const h = make('{"version":1,"rentals":[{"inst":')
    h.inst.status = 'running'
    h.inst.label = 'mine'
    await h.m.load()
    await h.m.attach(ID)
    expect(h.rental()).toMatchObject({ origin: 'attached', autoStop: { enabled: false } })
  })

  it('is saved before anything else is read, so an app that ends right then still tells', async () => {
    const h = make('{"version":1,"rentals":[{"inst":')
    h.keyGate = new Promise(() => undefined)
    void h.m.load()
    await expect.poll(() => readdirSync(dir).includes('remote.json') && readFileSync(h.statePath, 'utf8')).toMatch(/was damaged/)
  })

  it('is looked for again when the key of another account is given', async () => {
    const h = make('{"version":1,')
    h.inst.status = 'running'
    h.listed = false
    await h.m.load()
    await h.step(61_000)
    expect(h.m.state().error).toMatch(/on the account of the key in use/)
    h.listed = true
    await h.m.setVastKey('other')
    await h.step(61_000)
    expect(h.m.state().error).toContain(LABEL)
    expect(quitQuestion(h.m.quitSummary())).not.toBeNull()
  })

  it('still names a rental that only the account of the earlier key shows', async () => {
    const h = make('{"version":1,')
    h.inst.status = 'running'
    await h.m.load()
    await h.step(61_000)
    expect(h.m.state().error).toContain(LABEL)
    h.listed = false
    await h.m.setVastKey('other')
    await h.step(61_000)
    expect(h.m.state().error).toContain(LABEL)
    h.listed = true
    await h.m.attach(ID)
    expect(h.m.quitSummary().unsure).toEqual([])
  })

  it('asks nothing at quit once the account shows no missing rental', async () => {
    const h = make('{"version":1,')
    h.listed = false
    await h.m.load()
    await h.step(61_000)
    expect(h.m.state().error).toMatch(/No rental made by the app is missing/)
    expect(quitQuestion(h.m.quitSummary())).toBeNull()
  })

  it('also says when only some entries could not be used, and keeps the file', async () => {
    const good = { inst: { ...make('').inst, id: 9, label: 'rulz-llm-00000009' }, origin: 'app', rentalStatus: 'stopped', autoStop: AUTO }
    const text = JSON.stringify({ version: 1, settings: {}, intents: [], rentals: [good, { inst: { id: 'x' }, origin: 'app' }] })
    const h = make(text)
    await h.m.load()
    expect(h.m.state().rentals.map((r) => r.id)).toEqual([9])
    expect(h.m.state().error).toMatch(/Part of the list of rentals was damaged/)
    expect(quitQuestion(h.m.quitSummary())).not.toBeNull()
    const copy = readdirSync(dir).filter((f) => f.startsWith('remote.json.corrupt-')).map((f) => readFileSync(join(dir, f), 'utf8'))
    expect(copy).toContain(text)
  })
})

describe('attaching a lost rent by hand', () => {
  it('makes it the rental of that request at once, and its use goes on', async () => {
    const h = make(withIntent('unresolved'))
    h.inst.status = 'running'
    await h.m.load()
    await h.m.attach(ID)
    expect(h.m.state().intents).toEqual([])
    expect(h.rental()).toMatchObject({ origin: 'app', autoStop: AUTO })
    h.m.use(ID, 'batch run', 'window')
    await h.step(10_000)
    expect(h.rental().inUse).toEqual(['batch run'])
  })

  it('keeps the use of one that was attached before the request was settled', async () => {
    const attached = { inst: make('').inst, origin: 'attached', rentalStatus: 'running', autoStop: { enabled: false, idleMinutes: 30, capHours: null, apiCountsAsUse: false }, periodStart: T0, spentAt: T0 }
    const h = make({ ...withIntent(), rentals: [attached] })
    h.inst.status = 'running'
    await h.m.load()
    h.m.use(ID, 'batch run', 'window')
    await h.step(10_000)
    expect(h.m.state().intents).toEqual([])
    expect(h.rental()).toMatchObject({ origin: 'app', inUse: ['batch run'], autoStop: AUTO, capAt: T0 + 2 * 3_600_000 })
  })
})

describe('a rental the account does not list', () => {
  it('is still asked about at quit, and goes on with its old limit when it is listed again', async () => {
    const h = await loading()
    h.inst.status = 'running'
    await h.step(10_000)
    const cap = h.rental().capAt
    h.listed = false
    for (let i = 0; i < 4; i++) await h.step(61_000)
    expect(h.rental()).toMatchObject({ rentalStatus: 'gone', error: expect.stringMatching(/account of the key in use/) })
    expect(quitQuestion(h.m.quitSummary())?.detail).toContain(LABEL)
    h.listed = true
    for (let i = 0; i < 12; i++) await h.step(61_000)
    expect(h.rental()).toMatchObject({ rentalStatus: 'running', capAt: cap })
    expect(h.rental().error).toBeUndefined()
  })
})

describe('the saved vast.ai key', () => {
  const store = (over: { text?: string | null; locked?: () => boolean; decrypt?: (d: Buffer) => string }): SecretStore =>
    new SecretStore({
      available: () => true,
      encrypt: (t) => Buffer.from(t),
      decrypt: over.decrypt ?? ((d) => d.toString()),
      readFile: async (p) => {
        if (p !== 'keys.json') return null
        if (over.locked?.()) throw Object.assign(new Error('EBUSY'), { code: 'EBUSY' })
        return over.text ?? null
      },
      writeFile: async (_p, data) => void (over.text = JSON.stringify(data)),
      env: { VAST_API_KEY: 'another-account-key', HF_TOKEN: 'hf_environment' },
      homedir: 'home',
      join: (...p) => p.join('/'),
      filePath: 'keys.json'
    })
  const saved = JSON.stringify({ vast: Buffer.from('saved-key-123').toString('base64') })

  it('is never replaced by another key when it cannot be read, decrypted or parsed', async () => {
    let locked = true
    const s = store({ text: saved, locked: () => locked })
    await expect(s.vastKey()).rejects.toThrow(/could not be read/)
    locked = false
    expect((await s.vastKey())?.value).toBe('saved-key-123')
    const bad = store({ text: saved, decrypt: () => { throw new Error('bad') } })
    await expect(bad.vastKey()).rejects.toThrow(/could not be decrypted/)
    // The token only says what may be downloaded: another one does no harm.
    expect((await bad.hfToken())?.value).toBe('hf_environment')
    await expect(store({ text: '{"vast":' }).vastKey()).rejects.toThrow(/damaged/)
    await expect(store({ text: '' }).vastKey()).rejects.toThrow(/damaged/)
  })

  it('gives way to another key once it is forgotten', async () => {
    const s = store({ text: '{"vast":' })
    await s.setVastKey('')
    expect((await s.vastKey())?.source).toMatch(/environment/)
  })

  it('sends nothing while it cannot be read, and a rent counts as not made', async () => {
    const api = new VastApi({
      key: () => Promise.reject(new Error('The saved key could not be read.')),
      fetch: async () => {
        throw new Error('must not be sent')
      }
    })
    await expect(api.listInstances()).rejects.toMatchObject({ message: 'The saved key could not be read.', definite: true })
  })

  it('is said on the page, and the message goes when it can be read again', async () => {
    const h = make({ version: 1, rentals: [], settings: {}, intents: [] })
    h.keyError = 'The saved vast.ai API key could not be read.'
    await h.m.load()
    expect(h.m.state()).toMatchObject({ vastKeySource: '', error: h.keyError })
    h.keyError = ''
    await h.step(10_000)
    expect(h.m.state()).toMatchObject({ vastKeySource: 't', error: null })
  })
})

describe('an upload over a line that drops', () => {
  const MB = 1 << 20
  /** An instance that drops the connection after every `per` bytes. */
  const upload = async (size: number, per: number): Promise<{ result: unknown; drops: number }> => {
    const data = Buffer.alloc(size, 7)
    const sha = createHash('sha256').update(data).digest('hex')
    const path = join(dir, 'm.gguf')
    writeFileSync(path, data)
    let part = Buffer.alloc(0)
    let drops = 0
    const out = (stdout: string): RunResult => ({ code: 0, stdout, stderr: '' })
    const ssh: ScriptRunner = {
      run: async (_id, script, opts: RunOptions = {}) => {
        if (script.includes('cat >>')) {
          const input = opts.stdin as Readable
          input.on('error', () => undefined)
          let got = 0
          for await (const c of input) {
            const chunk = (c as Buffer).subarray(0, per - got)
            part = Buffer.concat([part, chunk])
            got += chunk.length
            if (got >= per && part.length < size) {
              drops++
              throw new SshError('transport', 'Connection reset')
            }
          }
          return out('@rz PART=1\n')
        }
        if (script.includes('RESULT')) return out(`@rz RESULT=${createHash('sha256').update(part).digest('hex') === sha ? 'ok' : 'short'}\n`)
        return out(`@rz FINAL=-1\n@rz PART=${part.length || -1}\n`)
      }
    }
    const result = await uploadFile({ ssh, rentalId: 1, slug: 'm', remoteName: 'm.gguf', localPath: path, onProgress: () => undefined, cache: memoryHashCache(), sleep: async () => undefined }).catch((e: Error) => e.message)
    return { result, drops }
  }

  it('goes on as long as each connection brings the file further', async () => {
    const { result, drops } = await upload(10 * MB, MB)
    expect(result).toMatchObject({ size: 10 * MB })
    expect(drops).toBe(9)
  })

  it('still gives up when the connections bring nothing', async () => {
    expect(await upload(2 * MB, 10)).toEqual({ result: 'Connection reset', drops: 6 })
  })
})
