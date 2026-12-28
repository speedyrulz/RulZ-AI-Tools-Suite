// Optimization audit of 2026-12-28: after a save of a scene, a phone that can take them is sent the word counts instead of
// the project's whole state (src/main/phone/projectStates.ts). With the real store, the real phone handlers and the real
// phone server, over real sockets. The phone's own end is tested in apps/rulz-writer-android.
import { mkdtempSync, promises as fs, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { WebSocket } from 'ws'
import type { NovelChange, NovelProjectState, NovelSaveResult, NovelStatePatchResult, NovelTextFile } from '@shared/novel'
import { PHONE_FEATURE_WORDS, PHONE_PATH, PHONE_PROTOCOL, type PhoneProjectState, type PhoneWordsChange } from '@shared/phone'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import { NovelStore, runAs, WINDOW_OWNER } from '../src/main/novel/store'
import { createPhoneService, type PhoneService } from '../src/main/phone/host'
import { markAnswer, stateMark } from '../src/main/phone/projectStates'
import { PhoneServer } from '../src/main/phone/server'

const TOKEN = 'right-code'
type Msg = { t: string; id?: string; ok?: boolean; value?: unknown; error?: string; channel?: string; payload?: unknown }

/** A phone, as far as the project states go: it keeps the last one it was sent, as the app does. */
class Phone {
  /** Every event as it came, and its channel (and kind). */
  events: { what: string; raw: string }[] = []
  state: PhoneProjectState | null = null
  private readonly answers = new Map<string, (m: Msg) => void>()
  private nextId = 0
  private constructor(private readonly ws: WebSocket) {}

  static async connect(port: number, device: string, more: object): Promise<Phone> {
    const ws = new WebSocket(`ws://127.0.0.1:${port}${PHONE_PATH}`)
    const phone = new Phone(ws)
    await new Promise((r, j) => ws.once('open', r).once('error', j))
    const welcome = new Promise((r) => ws.once('message', r))
    ws.send(JSON.stringify({ t: 'hello', token: TOKEN, device, protocol: PHONE_PROTOCOL, ...more }))
    await welcome
    ws.on('message', (d) => phone.receive(d.toString()))
    return phone
  }
  private receive(raw: string): void {
    const m = JSON.parse(raw) as Msg
    if (m.t === 'result') return void this.answers.get(m.id!)?.(m)
    const p = m.payload as NovelChange
    this.events.push({ what: m.channel === 'novel:changed' ? p.kind : m.channel!, raw })
    if (m.channel === 'novel:changed' && p.kind === 'state') this.state = p.state
    if (m.channel === 'novel:words') {
      const { folder, mark, words } = m.payload as PhoneWordsChange
      // The computer sends them only over the state they belong to.
      expect(this.state).toMatchObject({ folder, mark })
      this.state = { ...this.state!, words }
    }
  }
  async invoke<T>(channel: string, ...args: unknown[]): Promise<T> {
    const id = String(this.nextId++)
    const answer = new Promise<Msg>((r) => this.answers.set(id, r))
    this.ws.send(JSON.stringify({ t: 'invoke', id, channel, args }))
    const m = await answer
    if (!m.ok) throw new Error(m.error)
    return m.value as T
  }
  /** For a request that answers with the project's state (or with one in its `state`). */
  async change(channel: string, ...args: unknown[]): Promise<PhoneProjectState> {
    const value = await this.invoke<PhoneProjectState | NovelStatePatchResult>(channel, ...args)
    return (this.state = 'rejected' in value ? value.state : value)
  }
  async save(path: string, text: string): Promise<void> {
    const file = await this.invoke<NovelTextFile>('novel:readFile', this.state!.folder, path)
    expect(await this.invoke<NovelSaveResult>('novel:saveFile', { folder: this.state!.folder, path, text, baseHash: file.hash })).toMatchObject({ ok: true })
  }
  /** What has come since the last look. */
  news(): string[] {
    return this.events.splice(0).map((e) => e.what)
  }
  close(): void {
    this.ws.terminate()
  }
}

let root: string
let store: NovelStore
let service: PhoneService
let server: PhoneServer
let folder: string
let phones: Phone[]
/** What the desktop's window is sent, and what every phone was sent until now. */
let toWindow: string[]
let asBefore: string[]

const phone = async (device: string, more: object = { features: [PHONE_FEATURE_WORDS] }): Promise<Phone> => {
  const p = await Phone.connect(server.port!, device, more)
  phones.push(p)
  await p.change('novel:openProject', folder)
  p.news()
  return p
}
const now = (): Promise<NovelProjectState> => store.projectState(folder)
/** A save by the desktop's window; the state that follows it goes to the phones a moment later. */
const windowSave = async (path: string, text: string): Promise<void> => {
  const { hash } = await store.readFile(folder, path)
  expect(await runAs(WINDOW_OWNER, () => store.saveFile({ folder, path, text, baseHash: hash }))).toMatchObject({ ok: true })
  await settled()
}
/** Everything the store has begun is announced (its next step on the project comes after it). */
const settled = async (): Promise<void> => void (await runAs(WINDOW_OWNER, () => store.openProject(folder)))
/** What was announced has arrived: an answer comes after it. */
const arrived = async (): Promise<void> => void (await Promise.all(phones.map((p) => p.invoke('novel:listProjects'))))
const scenePaths = (s: NovelProjectState): string[] => s.outline.chapters.flatMap((c) => c.scenes.map((x) => `manuscript/${x.file}`))
const plain = ({ mark, ...state }: PhoneProjectState): NovelProjectState => state

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), 'rulz-phone-words-'))
  toWindow = []
  asBefore = []
  phones = []
  store = new NovelStore({
    rootSetting: () => '',
    documents: () => join(root, 'Documents'),
    trashItem: async () => undefined,
    // As in src/main/index.ts.
    emit: (change, origin) => {
      if (origin !== WINDOW_OWNER) toWindow.push(JSON.stringify(change))
      asBefore.push(JSON.stringify({ t: 'event', channel: 'novel:changed', payload: change }))
      service.emit('novel:changed', change)
    },
    watch: false
  })
  service = createPhoneService({ settings: { get: () => ({ ...DEFAULT_SETTINGS }), update: async () => ({ ...DEFAULT_SETTINGS }) }, novel: store, version: '1', name: 'pc', emitStatus: () => undefined })
  server = new PhoneServer(service.host, () => undefined)
  await server.listen(['127.0.0.1'], 0, TOKEN)
  let state = await runAs(WINDOW_OWNER, () => store.createProject('Book'))
  folder = state.folder
  const chapterId = state.outline.chapters[0].id
  state = await store.outlinePatch(folder, Array.from({ length: 11 }, (_, i) => ({ op: 'addScene' as const, chapterId, sceneId: `s-${i}`, title: `Scene ${i + 2}`, index: null, beats: `She rows to island ${i}, and nobody is there. `.repeat(8) })))
  for (const [i, path] of scenePaths(state).entries()) await windowSave(path, `Scene ${i + 1} begins at the ferry.\n`)
  for (const name of ['Mara', 'Ferryman', 'Gull']) await store.createEntry(folder, name, 'character')
})
afterEach(async () => {
  for (const p of phones) p.close()
  await server.close()
  await store.closeProject(folder)
  rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
})

describe('a save that changes nothing but a word count', () => {
  it('sends the phone that can take them the word counts, and not the state again', async () => {
    const p = await phone('Pixel')
    const [path] = scenePaths(p.state!)
    const before = p.state!
    for (const text of ['One two three.\n', 'One two three four.\n', 'One two three five.\n']) await p.save(path, text)
    const sent = p.events.map((e) => e.raw.length)
    expect(p.news()).toEqual(['text', 'novel:words', 'text', 'novel:words', 'text', 'novel:words'])
    expect(p.state!.words[path]).toBe(4)
    // The rest of the state is the very one it had, and it is what the computer has.
    expect(p.state!.outline).toBe(before.outline)
    expect(plain(p.state!)).toEqual(await now())
    expect(Math.max(...sent)).toBeLessThan(JSON.stringify(before).length / 5)
  })

  it('also when the desktop or another phone saves, or the file is changed outside', async () => {
    const [a, b] = [await phone('A'), await phone('B')]
    const [first, second] = scenePaths(a.state!)
    await b.save(first, 'From the other phone.\n')
    await arrived()
    expect(a.news()).toEqual(['text', 'novel:words'])
    expect(b.news()).toEqual(['text', 'novel:words'])
    await windowSave(second, 'From the desktop, at last.\n')
    await arrived()
    expect(a.news()).toEqual(['text', 'novel:words'])
    await fs.writeFile(join(folder, ...second.split('/')), 'From another editor.\n')
    await store.onExternalChange(folder, second)
    await arrived()
    expect(a.news()).toEqual(['text', 'novel:words'])
    expect(plain(a.state!)).toEqual(await now())
    expect(a.state).toEqual(b.state)
  })

  it('goes to an older phone and to the desktop’s window as it always did', async () => {
    const fresh = await phone('New')
    // (The features of a phone that names none, others, or something that is no list.)
    const old = await Promise.all([{}, { features: ['other'] }, { features: PHONE_FEATURE_WORDS }, { features: null }].map((more, i) => phone(`Old ${i}`, more)))
    for (const p of phones) p.news()
    toWindow.length = asBefore.length = 0
    const [path] = scenePaths(fresh.state!)
    await fresh.save(path, 'One two three.\n')
    await old[0].save(path, 'One two three four five.\n')
    await old[1].change('novel:outlinePatch', folder, [{ op: 'setScene', sceneId: 's-1', field: 'title', value: 'Gone' }])
    await arrived()
    expect(asBefore.map((m) => JSON.parse(m).payload.kind)).toEqual(['text', 'state', 'text', 'state', 'state'])
    for (const p of old) {
      expect(p.events.map((e) => e.raw)).toEqual(asBefore)
      expect(p.state).toEqual(await now())
    }
    expect(toWindow.map((m) => JSON.parse(m).kind)).toEqual(['text', 'state', 'text', 'state', 'state'])
    expect(JSON.parse(toWindow.at(-1)!).state).toEqual(await now())
    expect(plain(fresh.state!)).toEqual(await now())
  })
})

describe('anything else that changes', () => {
  /** What the phone is sent for a change, which must leave it with the computer's state. */
  const sentFor = async (p: Phone, change: () => Promise<unknown>): Promise<string[]> => {
    await change()
    await settled()
    await arrived()
    expect(plain(p.state!)).toEqual(await now())
    return p.news()
  }

  it('brings the whole state, and a save after it only the word counts again', async () => {
    const p = await phone('Pixel')
    const [first, second] = scenePaths(p.state!)
    const gone = `manuscript/${p.state!.outline.chapters[0].scenes[3].file}`
    const fact = { id: 'f1', entity: 'mara', kind: 'condition' as const, value: 'tired', about: null, from: 's-1', until: null }
    const changes: [string[], () => Promise<unknown>][] = [
      [['state'], () => p.change('novel:outlinePatch', folder, [{ op: 'setScene', sceneId: 's-1', field: 'title', value: 'Opening' }])],
      [['state'], () => store.outlinePatch(folder, [{ op: 'setScene', sceneId: 's-1', field: 'summary', value: 'She leaves.' }])],
      [['state'], () => p.invoke('novel:projectPatch', folder, { povTense: 'third, past' })],
      [['state'], () => p.invoke('novel:createEntry', folder, 'Bo', 'character')],
      [['text', 'state'], () => p.save('bible/mara.md', '---\nname: Mara\naliases: [Mar]\n---\nShe sails.\n')],
      [['text', 'state'], () => p.save('style.md', 'Short sentences.\n')],
      [['state'], () => p.change('novel:statePatch', folder, [{ op: 'add', fact }])],
      [['state'], () => p.change('novel:dismissFinding', folder, 's-1', 'abc', true)],
      [['deleted', 'state'], () => p.change('novel:deleteEntry', folder, 'bo')],
      [['deleted', 'state'], () => p.change('novel:deleteScene', folder, 's-5')],
      [['text', 'state'], async () => p.change('novel:restoreTrash', folder, (await store.trash(folder))[0].id)],
      // A file of a scene that goes, and one that does not belong to the outline: `missing` and `orphans`.
      [['deleted', 'state'], async () => fs.rm(join(folder, ...gone.split('/'))).then(() => store.onExternalChange(folder, gone))],
      [['text', 'state'], async () => fs.writeFile(join(folder, 'manuscript', 'stray.md'), 'Stray.\n').then(() => store.onExternalChange(folder, 'manuscript/stray.md'))]
    ]
    for (const [i, [sent, change]] of changes.entries()) {
      expect(await sentFor(p, change), `change ${i}`).toEqual(sent)
      expect(await sentFor(p, () => p.save(i % 2 ? first : second, `${'word '.repeat(i + 2)}\n`)), `save after change ${i}`).toEqual(['text', 'novel:words'])
    }
  })

  it('comes to a phone that connects again with the first change, whatever the connection before had', async () => {
    const before = await phone('Pixel')
    const [path] = scenePaths(before.state!)
    await before.save(path, 'One two.\n')
    before.close()
    phones = []
    const p = await Phone.connect(server.port!, 'Pixel', { features: [PHONE_FEATURE_WORDS] })
    phones.push(p)
    await windowSave(path, 'One two three.\n')
    // (The window alone has it open: no phone is told. Then this one opens it.)
    await p.change('novel:openProject', folder)
    expect(plain(p.state!)).toEqual(await now())
    p.news()
    await p.save(path, 'One two three four.\n')
    expect(p.news()).toEqual(['text', 'novel:words'])

    // An event before the answer to opening it, on another new connection: the whole state.
    const q = await Phone.connect(server.port!, 'Tablet', { features: [PHONE_FEATURE_WORDS] })
    phones.push(q)
    await p.save(path, 'One two three four five.\n')
    await arrived()
    expect(q.news()).toEqual(['text', 'state'])
    expect(p.news()).toEqual(['text', 'novel:words'])
    expect(plain(q.state!)).toEqual(await now())
  })

  it('in any order, from anywhere, leaves every phone with the computer’s state', async () => {
    // A fixed series that looks random, the same on every machine.
    let seed = 20261228
    const pick = (n: number): number => (seed = (Math.imul(seed, 1103515245) + 12345) & 0x7fffffff) % n
    const [a, b, old] = [await phone('A'), await phone('B'), await phone('Old', {})]
    let made = 0
    let small = 0
    for (let step = 0; step < 60; step++) {
      const state = await now()
      const paths = scenePaths(state)
      const path = paths[pick(paths.length)]
      const scene = state.outline.chapters[0].scenes[pick(state.outline.chapters[0].scenes.length)]
      const by = [a, b, old][pick(3)]
      const text = `${'word '.repeat(pick(6))}step ${step}\n`
      const act = pick(10)
      if (act < 4) await by.save(path, text)
      else if (act === 4) await windowSave(path, text)
      else if (act === 5) await by.change('novel:outlinePatch', folder, [{ op: 'setScene', sceneId: scene.id, field: 'title', value: `Title ${pick(3)}` }])
      else if (act === 6) await by.save(`bible/${state.bible[pick(state.bible.length)].id}.md`, `---\nname: N${pick(3)}\n---\n${text}`)
      else if (act === 7) await fs.writeFile(join(folder, ...path.split('/')), text).then(() => store.onExternalChange(folder, path))
      else if (act === 8) await by.change('novel:outlinePatch', folder, [{ op: 'addScene', chapterId: state.outline.chapters[0].id, sceneId: `n-${made++}`, title: 'New', index: pick(4) }])
      else if (paths.length > 3) await by.change('novel:deleteScene', folder, scene.id)
      await settled()
      await arrived()
      const is = await now()
      for (const p of [a, b]) {
        expect(p.state!.mark, `step ${step}`).toBe(stateMark(is))
        expect(plain(p.state!), `step ${step}`).toEqual(is)
        small += p.news().filter((n) => n === 'novel:words').length
      }
      expect(old.state, `step ${step}`).toEqual(is)
      expect(old.news()).not.toContain('novel:words')
    }
    expect(small).toBeGreaterThan(20)
  })
})

describe('the mark of a state', () => {
  it('changes with every part but the word counts', async () => {
    const state = await now()
    const mark = stateMark(state)
    expect(stateMark({ ...state, words: { 'manuscript/x.md': 1 } })).toBe(mark)
    const others = Object.keys(state).filter((k) => k !== 'words')
    expect(others.length).toBeGreaterThan(9)
    for (const key of others) expect(stateMark({ ...state, [key]: 'other' } as unknown as NovelProjectState), key).not.toBe(mark)
  })

  it('goes only into answers that hold a state, and changes neither the answer nor the state it was given', async () => {
    const sent = new Map<string, string>()
    for (const other of [null, undefined, 'x', 3, [], { state: null }, { state: { facts: [] } }, { path: 'a', text: '' }]) expect(markAnswer(sent, other)).toBe(other)
    expect(sent.size).toBe(0)
    const state = await now()
    const result = { state, rejected: [] }
    expect(markAnswer(sent, result)).toEqual({ state: { ...state, mark: stateMark(state) }, rejected: [] })
    expect(markAnswer(sent, state)).toEqual({ ...state, mark: stateMark(state) })
    expect(state).not.toHaveProperty('mark')
    expect([...sent]).toEqual([[folder, stateMark(state)]])
  })
})
