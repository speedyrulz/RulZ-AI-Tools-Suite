// Regressions of the OpenRouter part: files that another program has open at the start, and a failed add.
import { mkdirSync, mkdtempSync, rmdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { cloudModelId, type CloudModelInfo } from '@shared/cloud'
import { CloudKeyStore } from '../src/main/cloud/keyStore'
import { CloudLedger, localDay } from '../src/main/cloud/ledger'
import { CloudModelStore } from '../src/main/cloud/models'
import { createCloudService, type CloudServiceHandle } from '../src/main/cloud/service'
import fixture from './fixtures/openrouter-models.json'
import { fakeSafeStorage, jsonResponse, TEST_KEY } from './helpers/cloudKit'

const NOW = 1_700_000_000_000
const SLUG = 'anthropic/claude-fable-5.2'

let dir = ''
let svc: CloudServiceHandle | null = null
beforeEach(() => void (dir = mkdtempSync(join(tmpdir(), 'rulz-audit-cloud-'))))
afterEach(() => {
  svc?.dispose()
  svc = null
  rmSync(dir, { recursive: true, force: true })
})

const keyOk = (): Response => jsonResponse({ data: { label: 'k', limit_remaining: 1, usage_daily: 0, is_free_tier: false } })
const service = (): CloudServiceHandle =>
  (svc = createCloudService({
    userData: dir,
    safeStorage: fakeSafeStorage(true),
    onChange: () => undefined,
    onModels: () => undefined,
    eject: async () => undefined,
    usersOf: () => 0,
    forgetDefaults: async () => undefined,
    appVersion: '1',
    fetch: (async (u: string) => (u.endsWith('/models') ? jsonResponse(fixture) : keyOk())) as unknown as typeof fetch
  }))

// A folder in place of a file fails to read on every system, as a locked file does on Windows.

describe('the model list', () => {
  it('that could not be read stays said while it is unread', async () => {
    mkdirSync(join(dir, 'cloud.json'))
    const s = service()
    await s.load()
    await s.handlers['cloud:catalog'](false)
    await s.handlers['cloud:setKey'](TEST_KEY)
    expect(await s.handlers['cloud:state']()).toMatchObject({ models: [], error: expect.stringMatching(/model list could not be read/) })
  })

  it('takes back the model whose save failed, not one added meanwhile', async () => {
    const info = (slug: string): CloudModelInfo => ({ slug, name: slug, description: '', contextLength: 8192, maxReply: null, prices: { promptMax: 0, completionMax: 0, request: 0, image: 0, prompt: 0, completion: 0 }, free: true, vision: false, tools: false, reasoning: null, supported: [], created: 0, expires: null })
    const writes: Array<{ ok: () => void; fail: () => void }> = []
    const store = new CloudModelStore({ path: join(dir, 'x.json'), now: () => 1, write: () => new Promise<void>((r, j) => writes.push({ ok: () => r(), fail: () => j(new Error('disk')) })) })
    await store.load()
    const a = store.add(info('a/a')).catch((e: Error) => e.message)
    const b = store.add(info('b/b'))
    await new Promise((r) => setTimeout(r, 5))
    writes[0].fail()
    expect(await a).toBe('disk')
    writes[1].ok()
    await b
    expect(store.list().map((d) => d.slug)).toEqual(['b/b'])
  })
})

describe('the spending record', () => {
  const ledger = (onLateRead?: () => void): CloudLedger => new CloudLedger({ path: join(dir, 'spend.json'), now: () => NOW, sleep: async () => undefined, limitMicro: () => 1000, onLateRead })

  it('that could not be read at the start is read again at the next request, and counts', async () => {
    const path = join(dir, 'spend.json')
    mkdirSync(path)
    const seen: string[][] = []
    const l = ledger(() => seen.push(l.reservations().map((r) => r.id)))
    await l.load()
    expect(await l.reserve('a/b', 1)).toMatchObject({ ok: false, kind: 'error' })
    rmdirSync(path)
    writeFileSync(path, JSON.stringify({ version: 1, days: { [localDay(NOW)]: { spent: 900, models: { 'a/b': 900 } } }, reservations: [{ id: 'old', slug: 'a/b', day: localDay(NOW), amount: 10, at: NOW }] }))
    // What was spent before still counts against the limit.
    expect(await l.reserve('a/b', 200)).toMatchObject({ ok: false, kind: 'limit' })
    expect(l.spendError).toBeNull()
    expect((await l.reserve('a/b', 50)).ok).toBe(true)
    // Told once, before the new request was booked.
    expect(seen).toEqual([['old']])
  })

  it('that is damaged is not read again by itself', async () => {
    const path = join(dir, 'spend.json')
    writeFileSync(path, '{"version":1,')
    const l = ledger()
    await l.load()
    writeFileSync(path, JSON.stringify({ version: 1, days: {}, reservations: [] }))
    expect(await l.reserve('a/b', 1)).toMatchObject({ ok: false, kind: 'error' })
  })
})

describe('the saved OpenRouter key', () => {
  const path = (): string => join(dir, 'cloud-secrets.json')

  it('that could not be read is not called missing, and is used as soon as it can be read', async () => {
    mkdirSync(path())
    const s = service()
    await s.load()
    await s.handlers['cloud:addModel'](SLUG)
    expect(await s.handlers['cloud:state']()).toMatchObject({ keySaved: false, error: expect.stringMatching(/saved OpenRouter key could not be read/) })
    expect(() => s.check(cloudModelId(SLUG))).toThrow(/could not be read/)
    // Waits for the read that began there.
    await s.handlers['cloud:state']()
    rmdirSync(path())
    await new CloudKeyStore({ path: path(), safeStorage: fakeSafeStorage(true) }).save(TEST_KEY)
    expect(await s.handlers['cloud:state']()).toMatchObject({ keySaved: true, error: null })
    expect(() => s.check(cloudModelId(SLUG))).not.toThrow()
  }, 15_000)

  it('tells a missing file, a damaged one and one from another PC apart', async () => {
    const safe = fakeSafeStorage(true)
    const problem = async (decryptString = safe.decryptString): Promise<string | null> => {
      const k = new CloudKeyStore({ path: path(), safeStorage: { ...safe, decryptString } })
      await k.load()
      expect(k.get()).toBeNull()
      return k.problem
    }
    expect(await problem()).toBeNull()
    writeFileSync(path(), '{"key":')
    expect(await problem()).toMatch(/damaged/)
    const k = new CloudKeyStore({ path: path(), safeStorage: safe })
    await k.load()
    await k.save(TEST_KEY)
    expect(k.problem).toBeNull()
    expect(await problem(() => { throw new Error('bad') })).toMatch(/could not be decrypted/)
  })
})
