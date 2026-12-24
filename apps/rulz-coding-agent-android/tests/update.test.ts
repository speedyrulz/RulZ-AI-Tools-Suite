import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { checkDue, findUpdate, isNewer, releasePage, versionOfTag } from '../src/lib/update'

// The "new version available" notice. No test here reaches the network: the fetch is a stand-in.

const prefs = new Map<string, unknown>()
let unreadable = false
vi.mock('../src/lib/native', () => ({
  loadPrefKept: async (key: string, fallback: unknown) => {
    if (unreadable) throw new Error('storage is busy')
    return prefs.has(key) ? prefs.get(key) : fallback
  },
  savePref: async (key: string, value: unknown) => void prefs.set(key, structuredClone(value))
}))

const P = 'coding-agent-android-v'
const apk = (name = 'RulZ-Agent-9.0.0.apk', over: object = {}): object => ({ assets: [{ name, state: 'uploaded' }], draft: false, prerelease: false, ...over })
const reply = (status: number, body: unknown): Response => ({ status, ok: status < 300, json: async () => body }) as Response

/** GitHub with these tags, and these releases by version (a missing one is a 404). */
function github(tags: string[], releases: Record<string, object> = {}) {
  return vi.fn(async (url: string | URL | Request, _init?: RequestInit) => {
    const u = String(url)
    if (u.includes('/git/matching-refs/')) return reply(200, tags.map((t) => ({ ref: `refs/tags/${t}` })))
    const found = releases[u.split(`/releases/tags/${P}`)[1]]
    return found ? reply(200, found) : reply(404, {})
  })
}

describe('versions', () => {
  it('are compared number by number', () => {
    expect(isNewer('0.24.10', '0.24.5')).toBe(true)
    for (const other of ['0.24.5', '0.24.4', '0.9.9', 'next', '']) expect(isNewer(other, '0.24.5')).toBe(false)
    expect(isNewer('1.0.0', 'garbled')).toBe(false)
  })
  it('come only from this app’s own, well-formed tags', () => {
    expect(versionOfTag(`${P}0.25.0`)).toBe('0.25.0')
    for (const tag of ['coding-agent-v9.0.0', `${P}next`, `${P}9.0.0-beta`, `${P}9.0.0/../x`, `${P}9.0.0?a=1`, `${P}`, 'v9.0.0']) expect(versionOfTag(tag)).toBeNull()
  })
  it('have their release page at a fixed https address', () => {
    expect(releasePage('0.25.0')).toBe('https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases/tag/coding-agent-android-v0.25.0')
  })
  it('are asked for once a day, and again when the clock was moved back', () => {
    const now = 1_000_000_000
    const hour = 3_600_000
    expect(checkDue(null, now)).toBe(true)
    expect(checkDue(now - 23 * hour, now)).toBe(false)
    expect(checkDue(now - 24 * hour, now)).toBe(true)
    expect(checkDue(now + hour, now)).toBe(true)
  })
})

describe('looking for a newer release', () => {
  it('makes one plain request when up to date', async () => {
    const fetchFn = github([`${P}0.24.5`, `${P}0.9.0`, 'coding-agent-v9.0.0'])
    expect(await findUpdate('0.24.5', fetchFn)).toBeNull()
    expect(fetchFn).toHaveBeenCalledTimes(1)
    const [url, init] = fetchFn.mock.calls[0]
    expect(url).toBe('https://api.github.com/repos/speedyrulz/RulZ-AI-Tools-Suite/git/matching-refs/tags/coding-agent-android-v')
    expect(init).toEqual({ credentials: 'omit', referrerPolicy: 'no-referrer', signal: expect.any(AbortSignal) })
  })

  it('takes the newest full release with its APK', async () => {
    const fetchFn = github([`${P}0.24.10`, `${P}0.25.0`, `${P}0.24.6`], { '0.25.0': apk(), '0.24.10': apk() })
    expect(await findUpdate('0.24.5', fetchFn)).toBe('0.25.0')
    expect(fetchFn).toHaveBeenCalledTimes(2)
  })

  it.each([
    ['without an APK', { assets: [] }],
    ['with another app’s APK', apk('RulZ-Trainer-1.0.apk')],
    ['with an APK still uploading', { assets: [{ name: 'RulZ-Agent-1.apk', state: 'starter' }] }],
    ['marked a pre-release', apk(undefined, { prerelease: true })],
    ['a draft', apk(undefined, { draft: true })],
    ['missing', null]
  ])('passes over a release %s', async (_, newest) => {
    const fetchFn = github([`${P}0.26.0`, `${P}0.25.0`], { '0.25.0': apk(), ...(newest ? { '0.26.0': newest } : {}) })
    expect(await findUpdate('0.24.5', fetchFn)).toBe('0.25.0')
  })

  it('looks at three releases at most', async () => {
    const fetchFn = github([5, 6, 7, 8, 9].map((n) => `${P}0.${n}0.0`))
    expect(await findUpdate('0.24.5', fetchFn)).toBeNull()
    expect(fetchFn).toHaveBeenCalledTimes(4)
  })

  it('stops asking once it is no longer wanted', async () => {
    const fetchFn = github([`${P}0.25.0`], { '0.25.0': apk() })
    let asked = 0
    expect(await findUpdate('0.24.5', fetchFn, () => asked++ < 1)).toBeNull()
    expect(fetchFn).toHaveBeenCalledTimes(1)
  })

  it('fails on a refusal or an odd answer, and gives up after 10 seconds', async () => {
    await expect(findUpdate('1.0', async () => reply(403, {}))).rejects.toThrow()
    await expect(findUpdate('1.0', async () => reply(200, { message: 'no' }))).rejects.toThrow()
    await expect(findUpdate('1.0', async () => ({ status: 200, ok: true, json: async () => JSON.parse('<html>') }) as unknown as Response)).rejects.toThrow()
    vi.useFakeTimers()
    const hangs = (_: unknown, init?: RequestInit): Promise<Response> => new Promise((_r, fail) => init!.signal!.addEventListener('abort', () => fail(new Error('aborted'))))
    const result = expect(findUpdate('1.0', hangs)).rejects.toThrow('aborted')
    await vi.advanceTimersByTimeAsync(10_000)
    await result
    vi.useRealTimers()
  })
})

describe('the notice', () => {
  const newer = github([`${P}999.0.0`], { '999.0.0': apk() })

  async function start(fetchFn = newer) {
    vi.resetModules()
    vi.stubGlobal('fetch', fetchFn)
    const { useUpdate, selectAvailable } = await import('../src/stores/update')
    await useUpdate.getState().load()
    return { s: () => useUpdate.getState(), available: () => selectAvailable(useUpdate.getState()) }
  }

  beforeEach(() => {
    prefs.clear()
    newer.mockClear()
    vi.useFakeTimers()
    vi.setSystemTime(2_000_000_000_000)
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('is on at first, asks once a day and remembers what it found', async () => {
    const one = await start()
    await one.s().check()
    expect(one.available()).toBe('999.0.0')
    await one.s().check()
    const two = await start()
    await two.s().check()
    expect(two.available()).toBe('999.0.0')
    expect(newer).toHaveBeenCalledTimes(2)
    vi.advanceTimersByTime(24 * 3_600_000)
    await two.s().check()
    expect(newer).toHaveBeenCalledTimes(4)
  })

  it('makes no request while switched off, and shows nothing', async () => {
    prefs.set('updateNotice', { on: false, lastCheck: null, latest: '999.0.0', dismissed: null })
    const one = await start()
    await one.s().check()
    expect(newer).not.toHaveBeenCalled()
    expect(one.available()).toBeNull()
    await one.s().setOn(true)
    expect(one.available()).toBe('999.0.0')
    await one.s().setOn(false)
    expect(one.available()).toBeNull()
    expect(prefs.get('updateNotice')).toMatchObject({ on: false })
  })

  it('ignores an answer that arrives after it was switched off', async () => {
    let answer = (_: Response): void => undefined
    const slow = vi.fn(() => new Promise<Response>((r) => (answer = r)))
    const one = await start(slow)
    const checking = one.s().check()
    await one.s().setOn(false)
    answer(reply(200, [{ ref: `refs/tags/${P}999.0.0` }]))
    await checking
    expect(one.s()).toMatchObject({ latest: null, lastCheck: null })
    expect(slow).toHaveBeenCalledTimes(1)
  })

  it('asks anew when it was switched off and on again while a check ran', async () => {
    let answer = (_: Response): void => undefined
    const slow = vi.fn(() => new Promise<Response>((r) => (answer = r)))
    const one = await start(slow)
    const checking = one.s().check()
    await one.s().setOn(false)
    await one.s().setOn(true)
    expect(slow).toHaveBeenCalledTimes(1)
    answer(reply(200, []))
    await checking
    expect(slow).toHaveBeenCalledTimes(2)
  })

  it('does not ask, or write, when the switch could not be read', async () => {
    const off = { on: false, lastCheck: null, latest: null, dismissed: null }
    prefs.set('updateNotice', off)
    unreadable = true
    const one = await start()
    unreadable = false
    await one.s().check()
    expect(newer).not.toHaveBeenCalled()
    expect(prefs.get('updateNotice')).toEqual(off)
  })

  it('hides only the version "Not now" was tapped for', async () => {
    const one = await start()
    await one.s().check()
    one.s().dismiss()
    const two = await start()
    expect(two.s().dismissed).toBe('999.0.0')
    expect(two.available()).toBe('999.0.0') // still told in Settings
  })

  it('no longer shows a version once the app has it, or one that is not a version', async () => {
    prefs.set('updateNotice', { on: true, lastCheck: Date.now(), latest: '0.0.1' })
    expect((await start()).available()).toBeNull()
    prefs.set('updateNotice', { on: true, lastCheck: Date.now(), latest: '999/../x' })
    expect((await start()).available()).toBeNull()
  })

  it('stays silent when GitHub can’t be asked, and tries again no sooner than an hour later', async () => {
    const down = vi.fn(async () => reply(403, {}))
    const one = await start(down)
    await expect(one.s().check()).resolves.toBeUndefined()
    expect(one.s().lastCheck).toBeNull()
    vi.advanceTimersByTime(3_599_000)
    await one.s().check()
    expect(down).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(1000)
    await one.s().check()
    expect(down).toHaveBeenCalledTimes(2)
  })
})

describe('the built app’s security policy', () => {
  it('lets through GitHub’s API and no other https address', () => {
    const config = readFileSync(resolve(__dirname, '../vite.config.ts'), 'utf8')
    const connect = /"connect-src ([^"]*)"/.exec(config)![1].split(' ')
    expect(connect).toEqual(["'self'", 'ws:', 'wss:', 'https://api.github.com'])
  })
})
