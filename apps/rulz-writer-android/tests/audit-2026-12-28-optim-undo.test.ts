import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Mods, World } from './searchHarness'

// Optimization audit of 2026-12-28: the texts Undo of a "Replace all" puts back are files of their own on the phone. In the
// settings, which Android writes whole on every change, they were written again with every draft. They are the only way
// back to the owner's words: they are found wherever they are, at every moment of the move, and whatever fails.

const h = vi.hoisted(() => ({}) as World)
type Call = { method: string; name?: string }
const phone = vi.hoisted(() => ({
  /** The settings as the running app sees them. */
  settings: {} as Record<string, string>,
  files: new Map<string, string>(),
  /** The app was built with the plugin. */
  plugin: true,
  calls: [] as { method: string; name?: string }[],
  /** What the phone does instead of a call of the plugin (undefined: the call goes on). */
  instead: (_c: { method: string; name?: string }): Promise<unknown> | undefined => undefined,
  settingsFail: (_method: string, _key: string): boolean => false
}))

vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('@capacitor/app', () => ({ App: { addListener: async () => ({ remove: async () => undefined }) } }))
vi.mock('@capacitor/core', () => ({
  Capacitor: { isNativePlatform: () => true },
  registerPlugin: (plugin: string) =>
    new Proxy(
      {},
      {
        get: (_t, method: string) => async (o: { name?: string; text?: string; key?: string; value?: string } = {}) => {
          // The settings are written with SafePrefsPlugin.java and read with Preferences.
          if (plugin === 'SafePrefs' && method === 'set') {
            if (phone.settingsFail('set', o.key!)) throw new Error('The phone could not write it.')
            return void (phone.settings[o.key!] = o.value!)
          }
          if (plugin !== 'UndoTexts' || !phone.plugin) throw new Error(`"${plugin}" plugin is not implemented on android`)
          const { name = '' } = o
          phone.calls.push({ method, name })
          const other = phone.instead({ method, name })
          if (other) return other
          if (method === 'put') return void phone.files.set(name, o.text!)
          if (method === 'get') return phone.files.has(name) ? { text: phone.files.get(name) } : {}
          if (method === 'names') return { names: [...phone.files.keys()] }
          if (method === 'remove') return void phone.files.delete(name)
          throw new Error(`unexpected ${method}`)
        }
      }
    )
}))
vi.mock('@capacitor/preferences', () => {
  const call = <T>(method: string, key: string, fn: () => T) => {
    if (phone.settingsFail(method, key)) throw new Error('The storage did not answer.')
    return fn()
  }
  return {
    Preferences: {
      get: async ({ key }: { key: string }) => call('get', key, () => ({ value: phone.settings[key] ?? null })),
      set: async ({ key, value }: { key: string; value: string }) => call('set', key, () => void (phone.settings[key] = value)),
      remove: async ({ key }: { key: string }) => call('remove', key, () => void delete phone.settings[key])
    }
  }
})
vi.mock('../src/stores/link', async () => (await import('./searchHarness')).linkStoreMock(h))
vi.mock('../src/lib/remote', async () => (await import('./searchHarness')).remoteMock(h))

const { boot, diskText, emptyWorld, file, P, settle } = await import('./searchHarness')

const START = { 'a.md': 'The cat sat.\n', 'b.md': 'No match here.\n', 'c.md': 'A cat and a CAT.\n', 'd.md': 'Cats, cat. \u201cÅ\u201d \u{1F408}\n' }
const DONE = { 'a.md': 'The dog sat.\n', 'b.md': 'No match here.\n', 'c.md': 'A dog and a dog.\n', 'd.md': 'dogs, dog. \u201cÅ\u201d \u{1F408}\n' }
const TEXTS = ['a.md', 'c.md', 'd.md'].map((f) => ({ textBefore: START[f as keyof typeof START], textAfter: DONE[f as keyof typeof DONE] }))

beforeEach(() => {
  Object.assign(h, emptyWorld())
  h.files = new Map(Object.entries(START).map(([name, text]) => [P(name), file(text)]))
  Object.assign(phone, { settings: {}, files: new Map(), plugin: true, calls: [], instead: () => undefined, settingsFail: () => false })
})
afterEach(() => vi.useRealTimers())

/** The app starts, and has read its undo record. */
async function start(): Promise<Mods> {
  const m = await boot(h)
  await m.search.useSearch.getState().loadRecord()
  await settle()
  return m
}
async function replace(m: Mods, from = 'cat', to = 'dog'): Promise<void> {
  const s = m.search.useSearch.getState()
  s.setQuery(from)
  s.setReplacement(to)
  await s.buildPreview()
  await m.search.useSearch.getState().replace()
  await settle()
}
const undo = async (m: Mods): Promise<string[]> => {
  await m.search.useSearch.getState().undo()
  await settle()
  return m.search.useSearch.getState().outcomes!.list.map((o) => o.status)
}
const canUndo = (m: Mods): boolean => m.search.canUndoReplace(m.search.useSearch.getState().record)
const holds = (texts: Record<string, string>): void => {
  for (const [name, text] of Object.entries(texts)) expect(diskText(h, name)).toBe(text)
}
const inSettings = (): string[] => Object.keys(phone.settings).filter((k) => k.startsWith('searchReplace.'))
const values = (of: Iterable<string>): unknown[] => [...of].map((t) => JSON.parse(t) as unknown)

/** A replace as the app made it before: every text in the settings. */
async function replacedBefore(): Promise<void> {
  phone.plugin = false
  await replace(await start())
  phone.plugin = true
  phone.calls = []
  holds(DONE)
  expect(phone.files.size).toBe(0)
  // (What the older version wrote, word for word.)
  const { id } = Object.values(JSON.parse(phone.settings.searchReplace) as Record<string, { id: string }>)[0]
  expect(inSettings()).toEqual([1, 2, 3].map((n) => `searchReplace.${id}.${n}`))
  expect(inSettings().map((k) => phone.settings[k])).toEqual(TEXTS.map((t) => JSON.stringify(t)))
}

describe('the texts of a replace', () => {
  it('are files, not settings, and undo puts them back after a restart', async () => {
    await replace(await start())
    holds(DONE)
    expect(values(phone.files.values())).toEqual(TEXTS)
    // Nothing of the scenes is in what Android writes with every draft.
    expect(inSettings()).toEqual([])
    expect(JSON.stringify(phone.settings)).not.toContain('sat.')
    const m = await start()
    expect(await undo(m)).toEqual(['undone', 'undone', 'undone'])
    holds(START)
  })

  it('are kept before anything of the scene is sent', async () => {
    const kept: number[] = []
    h.before['novel:saveFile'] = () => void kept.push(phone.files.size)
    await replace(await start())
    expect(kept).toEqual([1, 2, 3])
  })

  it('stay until a start finds that nothing needs them', async () => {
    await replace(await start())
    const before = { ...phone.settings }
    await undo(await start())
    // Android keeps the settings a moment later than it says: closed before that, the app starts with the record as it was.
    phone.settings = before
    h.files = new Map(Object.entries(DONE).map(([name, text]) => [P(name), file(text)]))
    const m = await start()
    expect(phone.files.size).toBe(3)
    expect(await undo(m)).toEqual(['undone', 'undone', 'undone'])
    holds(START)
    await start()
    expect(phone.files.size).toBe(0)
  })

  it('of the replace before stay with it until the next one has changed a scene', async () => {
    await replace(await start())
    const first = [...phone.files.keys()]
    h.before['novel:saveFile'] = () => {
      throw new Error('The disk is full.')
    }
    await replace(await start(), 'dog', 'owl')
    h.before = {}
    const m = await start()
    expect([...phone.files.keys()]).toEqual(first)
    expect(await undo(m)).toEqual(['undone', 'undone', 'undone'])
    holds(START)
  })

  it('that no record names are left alone when the record is not there or damaged', async () => {
    await replace(await start())
    for (const record of [undefined, '{"broken']) {
      if (record) phone.settings.searchReplace = record
      else delete phone.settings.searchReplace
      await start()
      expect(phone.files.size).toBe(3)
    }
    await replace(await start(), 'dog', 'owl')
    expect(phone.files.size).toBe(6)
    // The record of the new one is there: now it is known which are needed.
    await start()
    expect(phone.files.size).toBe(3)
  })
})

describe('when the files can’t be used', () => {
  const FAILS: { name: string; set: () => void }[] = [
    { name: 'the plugin is missing', set: () => void (phone.plugin = false) },
    { name: 'every call fails', set: () => void (phone.instead = async () => Promise.reject(new Error('No space left.'))) }
  ]
  it.each(FAILS)('$name: the texts go into the settings as before, and undo works', async ({ set }) => {
    set()
    await replace(await start())
    holds(DONE)
    expect(inSettings().map((k) => JSON.parse(phone.settings[k]) as unknown)).toEqual(TEXTS)
    const m = await start()
    expect(inSettings()).toHaveLength(3)
    expect(await undo(m)).toEqual(['undone', 'undone', 'undone'])
    holds(START)
    expect(inSettings()).toEqual([])
  })

  it('one text can’t be written: that one is in the settings, the others are files', async () => {
    let puts = 0
    phone.instead = ({ method }) => (method === 'put' && ++puts === 2 ? Promise.reject(new Error('No space left.')) : undefined)
    await replace(await start())
    expect(values(inSettings().map((k) => phone.settings[k]))).toEqual([TEXTS[1]])
    expect(values(phone.files.values())).toEqual([TEXTS[0], TEXTS[2]])
    expect(await undo(await start())).toEqual(['undone', 'undone', 'undone'])
    holds(START)
  })

  it('and the settings can’t be written either: nothing is sent', async () => {
    phone.plugin = false
    phone.settingsFail = (method, key) => method === 'set' && key.startsWith('searchReplace.')
    await replace(await start())
    holds(START)
    expect(h.calls.filter((c) => c.channel === 'novel:saveFile')).toEqual([])
  })

  it('the phone never answers: waited for once, then the settings are used', async () => {
    const m = await start()
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    phone.instead = () => new Promise(() => undefined)
    const done = replace(m)
    await settle()
    expect(phone.calls.filter((c) => c.method === 'put')).toHaveLength(1)
    holds(START)
    await vi.advanceTimersByTimeAsync(10_000)
    await done
    holds(DONE)
    expect(phone.calls.filter((c) => c.method === 'put')).toHaveLength(1)
    expect(values(inSettings().map((k) => phone.settings[k]))).toEqual(TEXTS)
    expect(await undo(m)).toEqual(['undone', 'undone', 'undone'])
    holds(START)
  })

  it('a text that can’t be read now is not given up: its scene can be undone later', async () => {
    await replace(await start())
    const m = await start()
    let gets = 0
    phone.instead = ({ method }) => (method === 'get' && ++gets === 2 ? Promise.reject(new Error('Not now.')) : undefined)
    expect(await undo(m)).toEqual(['undone', 'notUndone', 'undone'])
    expect(m.search.useSearch.getState().outcomes!.list[1].reason).toBe(m.search.MESSAGES.unreadText)
    holds({ ...START, 'c.md': DONE['c.md'] })
    expect(canUndo(m)).toBe(true)
    expect(await undo(m)).toEqual(['undone'])
    holds(START)
  })

  it('a text that is gone is told, and nothing is written', async () => {
    await replace(await start())
    phone.files.delete([...phone.files.keys()][0])
    const m = await start()
    expect(await undo(m)).toEqual(['notUndone', 'undone', 'undone'])
    expect(m.search.useSearch.getState().outcomes!.list[0].reason).toBe(m.search.MESSAGES.lostText)
    holds({ ...START, 'a.md': DONE['a.md'] })
  })
})

describe('a replace made before the update', () => {
  it('is moved at the first start: each text is read back from its file before it leaves the settings', async () => {
    await replacedBefore()
    const keys = inSettings()
    const order: string[] = []
    phone.instead = ({ method, name }) => void (name && order.push(`${method} ${keys.indexOf(name)}`))
    phone.settingsFail = (method, key) => {
      if (method === 'remove') order.push(`leaves ${keys.indexOf(key)}`)
      return false
    }
    const m = await start()
    expect(order).toEqual([0, 1, 2].flatMap((i) => [`put ${i}`, `get ${i}`, `leaves ${i}`]))
    expect(inSettings()).toEqual([])
    expect(values(phone.files.values())).toEqual(TEXTS)
    expect(await undo(m)).toEqual(['undone', 'undone', 'undone'])
    holds(START)
  })

  it('can be undone at once, while its texts are still being moved', async () => {
    await replacedBefore()
    let open: (() => void) | null = null
    phone.instead = ({ method, name }) => {
      if (method !== 'put' || open) return undefined
      return new Promise<void>((r) => (open = r)).then(() => void phone.files.set(name!, phone.settings[name!]))
    }
    const m = await start()
    const undone = undo(m)
    await settle()
    expect(inSettings()).toHaveLength(3)
    open!()
    expect(await undone).toEqual(['undone', 'undone', 'undone'])
    holds(START)
  })

  // Every call the move makes, and the app is closed right before it: the settings and the files are as they are then.
  it('can be undone after the app was closed at any moment of the move', async () => {
    await replacedBefore()
    const settings = { ...phone.settings }
    const files = new Map(h.files)
    let ended = false
    for (let at = 0; !ended; at++) {
      phone.settings = { ...settings }
      phone.files = new Map()
      h.files = new Map(files)
      let n = 0
      let kept: { settings: Record<string, string>; files: Map<string, string> } | null = null
      const step = (): void => {
        if (n++ === at) kept = { settings: { ...phone.settings }, files: new Map(phone.files) }
      }
      phone.instead = () => void step()
      phone.settingsFail = (method) => {
        if (method !== 'get') step()
        return false
      }
      await start()
      phone.instead = () => undefined
      phone.settingsFail = () => false
      if (!kept) ended = true
      else {
        phone.settings = (kept as { settings: Record<string, string> }).settings
        phone.files = (kept as { files: Map<string, string> }).files
      }
      const m = await start()
      // The move went on where it was.
      expect(inSettings(), `closed at ${at}`).toEqual([])
      expect(phone.files.size, `closed at ${at}`).toBe(3)
      expect(await undo(m), `closed at ${at}`).toEqual(['undone', 'undone', 'undone'])
      holds(START)
      if (ended) expect(at).toBeGreaterThan(9)
    }
  })

  const BAD: { name: string; instead: (c: Call) => Promise<unknown> | undefined }[] = [
    { name: 'the file can’t be written', instead: ({ method }) => (method === 'put' ? Promise.reject(new Error('No space left.')) : undefined) },
    { name: 'the file is not there afterwards', instead: ({ method }) => (method === 'get' ? Promise.resolve({}) : undefined) },
    { name: 'the file gives another text', instead: ({ method }) => (method === 'get' ? Promise.resolve({ text: '{"textBefore":"The c' }) : undefined) },
    { name: 'the file can’t be read', instead: ({ method }) => (method === 'get' ? Promise.reject(new Error('Not now.')) : undefined) },
    { name: 'the list of files can’t be read', instead: ({ method }) => (method === 'names' ? Promise.reject(new Error('Not now.')) : undefined) }
  ]
  it.each(BAD)('stays in the settings when $name, and can be undone', async ({ instead }) => {
    await replacedBefore()
    const texts = { ...phone.settings }
    phone.instead = instead
    const m = await start()
    expect(phone.settings).toEqual(texts)
    expect(await undo(m)).toEqual(['undone', 'undone', 'undone'])
    holds(START)
  })
})
