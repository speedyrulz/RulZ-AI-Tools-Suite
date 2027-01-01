// The helper's panel as React draws it: setting it up, the agreement, the key, the talk, the card and its keys.
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { HelperCard, HelperEntry, HelperState } from '@shared/helper'
import { HELPER_MOST } from '@shared/helper'
import type { Answer, AppState } from '@shared/types'
import type { Store as StoreType } from '@renderer/store'
import { finished, newestChange, placeText } from '@renderer/helper/text'
import { app, box, fakeApi, helper, project, settle, source, type FakeApi } from './make'
import { focused, miniDom, type MiniNode } from './miniDom'

let root: MiniNode
let fake: FakeApi
let store: StoreType
let done: () => void = () => undefined
let seq = 1
let width = 1440
let resized: (() => void)[] = []

const resize = (to: number): Promise<void> => act(async () => { width = to; resized.forEach((l) => l()) })

async function open(first: AppState): Promise<void> {
  seq = 1
  resized = []
  root = miniDom({
    devicePixelRatio: 1,
    matchMedia: (query: string) => ({
      get matches() { return width >= Number(/min-width: (\d+)px/.exec(query)?.[1] ?? Infinity) },
      addEventListener: (_type: string, l: () => void) => resized.push(l),
      removeEventListener: (_type: string, l: () => void) => (resized = resized.filter((x) => x !== l))
    })
  })
  vi.stubGlobal('requestAnimationFrame', () => 1)
  vi.stubGlobal('cancelAnimationFrame', () => undefined)
  const { createRoot } = await import('react-dom/client')
  const { Store } = await import('@renderer/store')
  const { App } = await import('@renderer/App')
  fake = fakeApi(first)
  store = new Store(fake.api, first)
  const react = createRoot(root as unknown as Element)
  await act(async () => react.render(<App store={store} />))
  done = () => act(() => react.unmount())
}
/** The app with the helper open. */
async function talk(more: Partial<HelperState> = {}, rest: Partial<AppState> = {}): Promise<void> {
  await open(app({ helper: helper(more), ...rest }))
  await key('k', { ctrlKey: true })
}
/** Main's next state of the helper. */
const now = (more: Partial<HelperState>): Promise<void> => act(async () => { fake.push(app({ seq: ++seq, helper: helper(more), source: store.getState().app.source })); await settle() })
const panel = (): MiniNode => root.querySelector('.vu-helper')!
const text = (selector: string): string => root.querySelector(selector)?.textContent ?? ''
const field = (): MiniNode & { value: string } => root.querySelector('.vu-write__text') as MiniNode & { value: string }
const type = (words: string): Promise<void> => act(async () => field().fill(words))
const key = (name: string, more: object = {}, at: MiniNode = focused() ?? root): Promise<void> => act(async () => { at.key(name, { nativeEvent: {}, ...more }); await settle() })
const press = (name: string): Promise<void> => act(async () => { panel().named(name)!.click(); await settle() })
const asked = (name: string): unknown[][] => fake.calls.filter((c) => c[0] === name).map((c) => c.slice(1))
const change = (id: number, more: object = {}): HelperEntry => ({ id, kind: 'step', cmd: 'set', state: 'done', text: `Changed ${id}.`, change: true, ...more }) as HelperEntry
const card: HelperCard = { id: 7, cmd: 'start', title: 'Start this render?', lines: ['It is made 2K.'], yes: 'Start the render', no: 'Not now' }
const ONLINE = { server: 'openrouter', url: 'https://openrouter.ai/api/v1', model: '', sharesCard: false, agreed: null } as const

beforeEach(() => {
  vi.resetModules()
  width = 1440
})
afterEach(() => {
  done()
  done = () => undefined
  vi.unstubAllGlobals()
})

describe('the first run', () => {
  it('says what it is and asks for a server, and nothing is looked up by itself', async () => {
    await open(app())
    const button = root.querySelector('.vu-head [data-helper-button]')!
    expect([button.textContent, button.getAttribute('aria-pressed')]).toEqual(['Helper', 'false'])
    await act(async () => button.click())
    expect(button.getAttribute('aria-pressed')).toBe('true')
    expect(text('.vu-helper__place')).toBe('Not set up yet')
    expect(text('.vu-helper__setup')).toContain('nothing is sent before that')
    expect(panel().querySelectorAll('[role="radio"]').map((r) => r.getAttribute('aria-checked'))).toEqual(Array(5).fill('false'))
    expect(panel().querySelectorAll('input')).toHaveLength(0)
    await act(async () => panel().querySelector('[data-value="ollama"]')!.click())
    expect(asked('helperSetup')).toEqual([[{ server: 'ollama' }]])
    expect(fake.names()).not.toContain('helperModels')
  })

  it('changes the server only with a click, Space or Enter, not with the arrow keys', async () => {
    await talk({ setup: { ...helper().setup, server: 'other', model: '' } })
    const at = panel().querySelector('[data-value="other"]')!
    await act(async () => at.focus())
    await key('ArrowUp')
    expect([focused(), asked('helperSetup')]).toEqual([panel().querySelector('[data-value="openrouter"]'), []])
    // The chosen one has a sign, because the ring of the focus looks much like its border.
    expect(panel().querySelectorAll('.vu-option__on').map((e) => e.closest('[role="radio"]'))).toEqual([at])
    await act(async () => focused()!.click())
    expect(asked('helperSetup')).toEqual([[{ server: 'openrouter' }]])
  })

  it('takes a model from the list or a typed one, and then goes to the talk', async () => {
    const setup = { ...helper().setup, model: '' }
    await talk({ setup, models: ['qwen3:8b', 'gemma4:12b'] })
    expect(text('.vu-helper__setup')).toContain('can use tools')
    expect(panel().querySelector('input[type="password"]')).toBeNull()
    const input = panel().querySelectorAll('input').at(-1)!
    await act(async () => input.fill('gem'))
    expect(panel().querySelectorAll('.vu-model').map((b) => b.textContent)).toEqual(['gemma4:12b'])
    await press('gemma4:12b')
    expect(asked('helperSetup')).toEqual([])
    await press('Use this model')
    expect(asked('helperSetup')).toEqual([[{ model: 'gemma4:12b' }]])
    await now({ setup: { ...setup, model: 'gemma4:12b' } })
    expect(focused()).toBe(field())
  })

  it('keeps a typed model, and shows why one is refused', async () => {
    await talk({ setup: { ...helper().setup, model: '' } })
    fake.answers.helperSetup = () => Promise.resolve({ ok: false, message: 'This name is too long.' } as Answer<unknown>)
    const input = panel().querySelectorAll('input').at(-1)!
    await act(async () => input.fill(' my-model '))
    await key('Enter', {}, input)
    expect(asked('helperSetup')).toEqual([[{ model: 'my-model' }]])
    expect(text('.vu-helper__setup [role="alert"]')).toContain('too long')
  })

  it('offers the graphics card for this PC and the network, not for an online server', async () => {
    await talk({ setup: { ...helper().setup, url: 'http://192.168.1.5:1234/v1', model: '' }, place: 'network' })
    expect(text('.vu-helper__place')).toBe('In your network')
    await act(async () => panel().querySelector('[role="switch"]')!.click())
    expect(asked('helperSetup')).toEqual([[{ sharesCard: false }]])
    await now({ setup: { ...ONLINE, agreed: 'https://openrouter.ai' }, place: 'online' })
    expect(panel().querySelector('[role="switch"]')).toBeNull()
  })
})

describe('an online server', () => {
  it('needs an agreement that names it and says what is sent, before a key or a model', async () => {
    await talk({ setup: ONLINE, place: 'online' })
    expect(text('.vu-helper__place')).toBe('Online: openrouter.ai')
    for (const words of ['openrouter.ai is online', 'This is sent', 'boxes with their names and words, also those you took from someone remembered, and whether they have a photo', 'how many photos it has', 'whether the engine and its models are ready', 'why it failed', 'This is never sent', 'Pictures, sound and photos', 'Names of files, folders and paths', 'The list of remembered people']) expect(text('.vu-agree')).toContain(words)
    expect(panel().querySelectorAll('input[type="password"], input[type="checkbox"], .vu-models')).toHaveLength(0)
    expect(asked('helperAgree')).toEqual([])
    panel().named('Agree and use it')!.focus()
    await press('Agree and use it')
    expect(asked('helperAgree')).toEqual([['https://openrouter.ai']])
    await now({ setup: { ...ONLINE, agreed: 'https://openrouter.ai' }, place: 'online' })
    expect(panel().querySelectorAll('.vu-agree')).toHaveLength(0)
    // It goes on with the next thing and does not fall back to the top.
    expect((focused() as unknown as { type: string }).type).toBe('password')
  })
  it('asks again when the agreement was for another one', async () => {
    await talk({ setup: { ...ONLINE, url: 'https://example.org/v1', model: 'm', agreed: 'https://openrouter.ai' }, place: 'online' })
    expect(text('.vu-agree')).toContain('example.org is online')
  })
  it('hands the key over and forgets it', async () => {
    const setup = { ...ONLINE, agreed: 'https://openrouter.ai' }
    await talk({ setup, place: 'online' })
    const input = (): MiniNode & { value: string } => panel().querySelectorAll('input').find((i) => i.getAttribute('type') === 'password' || (i as unknown as { type: string }).type === 'password') as MiniNode & { value: string }
    await act(async () => input().fill('made-up-key'))
    await press('Save the key')
    expect(asked('helperKey')).toEqual([['made-up-key']])
    expect(input().value).toBe('')
    expect(panel().textContent).not.toContain('made-up-key')
    expect(JSON.stringify(store.getState())).not.toContain('made-up-key')
    expect(panel().named('Forget the key')).toBeUndefined()
    await now({ setup, place: 'online', hasKey: true })
    await press('Forget the key')
    expect(asked('helperKey').at(-1)).toEqual([null])
  })
})

describe('writing to it', () => {
  it('sends with Enter, makes a line with Shift+Enter and waits while it works', async () => {
    await talk()
    expect([focused(), field().getAttribute('maxlength') ?? field().getAttribute('maxLength')]).toEqual([field(), String(HELPER_MOST)])
    await key('Enter')
    await type('Make it 2K')
    await key('Enter', { shiftKey: true })
    await key('Enter', { isComposing: true })
    expect(asked('helperSend')).toEqual([])
    await key('Enter')
    expect(asked('helperSend')).toEqual([['Make it 2K']])
    expect(field().value).toBe('')
    await now({ busy: 'thinking', talk: [{ id: 1, kind: 'person', text: 'Make it 2K' }] })
    await type('And more')
    await key('Enter')
    expect(asked('helperSend')).toHaveLength(1)
    expect(field().value).toBe('And more')
    const stop = panel().named('Stop the helper')!
    await act(async () => stop.focus())
    await press('Stop the helper')
    expect(fake.names()).toContain('helperStop')
    await now({ talk: [{ id: 1, kind: 'person', text: 'Make it 2K' }] })
    // The next letters are words and not keys of the app.
    expect(focused()).toBe(field())
  })
  it('keeps the words when main does not take them, and says why', async () => {
    await talk()
    fake.answers.helperSend = () => Promise.resolve({ ok: false, message: 'A render is running.' } as Answer<unknown>)
    await type('Make it 2K')
    await key('Enter')
    expect([field().value, text('.vu-helper__foot [role="alert"]')]).toEqual(['Make it 2K', 'A render is running.'])
  })
  it('puts an example into the field without sending it', async () => {
    await talk()
    await press('Make it 2K and keep the faces like they are')
    expect([field().value, focused(), asked('helperSend')]).toEqual(['Make it 2K and keep the faces like they are', field(), []])
  })
  it('says what is in the way and offers the way out', async () => {
    await talk({ problem: { text: 'The server wants a key.', fix: 'key' } })
    await type('Hello')
    await key('Enter')
    expect(asked('helperSend')).toEqual([])
    await press('Give the key')
    expect(panel().querySelectorAll('.vu-helper__setup label').map((l) => l.textContent)).toContain('Key for 127.0.0.1:11434')
  })
  it('asks for a file first when none is open', async () => {
    await talk({}, { source: null })
    expect(text('.vu-helper__hello h3')).toBe('Open a file first')
    await type('Hello')
    await key('Enter')
    expect(asked('helperSend')).toEqual([])
    await press('Open file')
    expect(fake.names()).toContain('openDialog')
  })
  it('keeps what was typed over a visit to another page, and does not take the keyboard when it comes back', async () => {
    await talk()
    await type('Half a')
    await act(async () => store.go('results'))
    await act(async () => store.go('upscale'))
    // React gives a new field its words as the default.
    expect([(field() as unknown as { defaultValue: string }).defaultValue, focused()]).toEqual(['Half a', null])
  })
})

describe('Remove everything', () => {
  it('leaves nothing of what was written but not sent', async () => {
    await talk()
    await act(() => fake.send({ cmd: 'add-box', args: { x: 25, y: 25, name: 'Anna' } }))
    await type('A box on Anna')
    expect(store.outsideSaid).toContain('Anna')
    await act(async () => store.forgetEverything())
    expect([store.draft, store.outsideSaid, (field() as unknown as { defaultValue: string }).defaultValue]).toEqual(['', null, ''])
  })
})

describe('a new talk', () => {
  it('asks main and goes back to the field', async () => {
    await talk({ talk: [change(1)] })
    const button = panel().named('New talk')!
    button.focus()
    await press('New talk')
    expect([fake.names().includes('helperNew'), focused()]).toEqual([true, field()])
    await now({})
    expect(button.hasAttribute('disabled')).toBe(true)
  })
})

describe('what it did', () => {
  it('shows what the model writes as plain text', async () => {
    await talk({ talk: [{ id: 1, kind: 'helper', text: '<b>Done</b> https://example.com' }] })
    expect(text('.vu-say--helper')).toContain('<b>Done</b> https://example.com')
    expect(panel().querySelectorAll('.vu-talk a, .vu-talk b')).toHaveLength(0)
  })
  it('offers Undo on the newest change only, as long as it is the last thing that was changed', async () => {
    await talk()
    const undo = (): MiniNode[] => panel().querySelectorAll('.vu-step button')
    await act(() => fake.send({ cmd: 'set', args: { size: '2k' } }))
    await act(() => fake.send({ cmd: 'set', args: { speed: 'full' } }))
    const entries = [change(1, { text: 'Changed: size is 2k.' }), change(2, { text: 'Changed: speed is full.' }), change(3, { cmd: 'show', change: false }), change(4, { state: 'refused', change: false })]
    await now({ talk: entries })
    expect(undo().map((b) => b.parentNode!.textContent)).toEqual(['Changed: speed is full.Undo'])
    undo()[0]!.focus()
    await act(async () => undo()[0]!.click())
    expect(store.getState().project).toMatchObject({ speed: 'fast', size: '2k' })
    expect([undo().length, text('.vu-step__back'), focused()]).toEqual([0, 'Taken back', field()])
    await act(async () => store.redo())
    expect(undo()).toHaveLength(1)
    // By hand something came on top: Undo would take that back and not what stands here.
    await act(async () => store.addBoxAt([300, 300]))
    expect(undo()).toHaveLength(0)
  })
  it('offers no Undo when the command line changed something after it', async () => {
    await talk()
    await act(() => fake.send({ cmd: 'set', args: { size: '2k' } }))
    await now({ talk: [change(1, { text: 'Changed: size is 2k.' })] })
    expect(panel().querySelectorAll('.vu-step button')).toHaveLength(1)
    await act(() => fake.send({ cmd: 'set', args: { speed: 'full' } }))
    expect(panel().querySelectorAll('.vu-step button')).toHaveLength(0)
  })
  it('reads an answer out when it is finished, not letter by letter', () => {
    const growing: HelperEntry[] = [{ id: 1, kind: 'person', text: 'Hi' }, { id: 2, kind: 'helper', text: 'It is' }]
    expect(finished({ talk: growing, busy: 'thinking' })).toBe('')
    expect(finished({ talk: growing, busy: null })).toBe('Helper: It is')
    expect(finished({ talk: [...growing, { id: 3, kind: 'note', tone: 'info', text: 'Nothing was changed.' }], busy: null })).toBe('Helper: It is Nothing was changed.')
    expect(finished({ talk: [change(1, { state: 'running' })], busy: 'working' })).toBe('')
    expect(finished({ talk: [change(1)], busy: 'thinking' })).toBe('Changed 1.')
  })
  it('knows the newest change and where the model runs', () => {
    expect(newestChange([change(1), change(2, { cmd: 'undo' })])).toBe(1)
    expect(newestChange([])).toBeNull()
    expect(placeText('online', 'https://a.example:8443/v1')).toBe('Online: a.example:8443')
  })
  it('scrolls along at the end, but not for someone who reads further up', async () => {
    await talk({ talk: [change(1)] })
    const list = panel().querySelector('.vu-helper__scroll')!
    list.scrollHeight = 1000
    await now({ talk: [change(1), change(2)] })
    expect(list.scrollTop).toBe(1000)
    list.scrollTop = 100
    await act(async () => void list.fire('scroll'))
    await now({ talk: [change(1), change(2), change(3)] })
    expect(list.scrollTop).toBe(100)
  })
})

describe('a question before a render', () => {
  it('takes the keyboard to its heading, and no key answers it there', async () => {
    await talk({ busy: 'working' })
    await now({ busy: 'asking', card })
    expect([focused()!.textContent, text('.vu-ask__lines')]).toEqual(['Start this render?', 'It is made 2K.'])
    for (const k of ['Enter', ' ', 'Delete']) await key(k)
    await key('Enter', { ctrlKey: true })
    expect([asked('helperAnswer'), asked('start')]).toEqual([[], []])
    await press('Start the render')
    // The second click of a double click.
    expect(panel().named('Start the render')!.hasAttribute('disabled')).toBe(true)
    expect(asked('helperAnswer')).toEqual([[7, true]])
    await now({})
    expect(focused()).toBe(field())
  })
  it('is read out to someone who works elsewhere, and only then', async () => {
    const live = (): string => root.querySelector('.vu-helper [aria-live="polite"]')!.textContent
    await talk({ busy: 'working', talk: [change(1)] })
    await type('And then')
    await now({ busy: 'asking', card, talk: [change(1)] })
    expect(live()).toBe('The helper has a question: Start this render? It is made 2K. The buttons are "Start the render" and "Not now".')
    await now({ talk: [change(1)] })
    expect(live()).toBe('Changed 1.')
    await type('')
    await now({ busy: 'asking', card: { ...card, id: 8 }, talk: [change(1)] })
    expect([live(), focused()!.textContent]).toEqual(['Changed 1.', 'Start this render?'])
  })
  it('leaves someone alone who is writing, and Enter there answers nothing', async () => {
    await talk({ busy: 'working' })
    await type('And then')
    await now({ busy: 'asking', card })
    expect(focused()).toBe(field())
    await key('Enter')
    expect([asked('helperAnswer'), asked('helperSend'), field().value]).toEqual([[], [], 'And then'])
    await press('Not now')
    expect(asked('helperAnswer')).toEqual([[7, false]])
  })
  it('is told when the helper is closed', async () => {
    await open(app({ helper: helper() }))
    await act(async () => store.take(app({ seq: 2, helper: helper({ busy: 'asking', card }) })))
    expect(text('.vu-toasts')).toContain('The helper has a question')
    expect(text('[data-helper-button]')).toContain('it has a question')
  })
})

describe('the keyboard', () => {
  it('opens it with Ctrl+K, goes into it from elsewhere and closes it from inside', async () => {
    await open(app({ helper: helper() }))
    await key('k', { ctrlKey: true })
    expect(focused()).toBe(field())
    await act(async () => root.named('Undo')?.blur())
    await act(async () => field().blur())
    await key('k', { ctrlKey: true }, root)
    expect(focused()).toBe(field())
    await key('k', { ctrlKey: true })
    expect([root.querySelector('.vu-helper'), focused()]).toEqual([null, root.querySelector('[data-helper-button]')])
  })
  it('takes the change back with Ctrl+Z from the empty field, and leaves words to the one who typed them', async () => {
    await talk()
    const size = (): string => store.getState().project!.size
    await type('Make it 2K')
    await act(() => fake.send({ cmd: 'set', args: { size: '2k' } }))
    await key('z', { ctrlKey: true })
    expect(size()).toBe('2k')
    await key('Enter')
    expect([focused(), field().value]).toEqual([field(), ''])
    await key('z', { ctrlKey: true })
    expect(size()).toBe('fullhd')
    await key('y', { ctrlKey: true })
    expect(size()).toBe('2k')
    // Typed and deleted by hand: Ctrl+Z brings the words back.
    await type('Oh')
    await type('')
    await key('z', { ctrlKey: true })
    expect(size()).toBe('2k')
  })
  it('does nothing to the picture and starts no render from inside', async () => {
    await open(app({ helper: helper(), source: source({ project: project({ boxes: [box()] }) }) }))
    await act(async () => store.chooseBox('b1'))
    await key('k', { ctrlKey: true })
    const settings = panel().named('Settings of the helper')!
    for (const at of [field(), settings]) {
      await act(async () => at.focus())
      for (const k of ['Delete', 'ArrowLeft', 'b', 'c', 'Escape', 'o']) await key(k)
      await key('Enter', { ctrlKey: true })
    }
    expect([store.getState().project!.boxes, store.getState().boxId, store.getState().adding]).toEqual([[box()], 'b1', false])
    expect(fake.names().filter((n) => n === 'start' || n === 'openDialog')).toEqual([])
  })
  it('stays in the field while a command chooses a box', async () => {
    await talk()
    await type('Next')
    await act(() => fake.send({ cmd: 'add-box', args: { x: 25, y: 25 } }))
    expect([focused(), store.getState().boxId, field().value]).toEqual([field(), 'b1', 'Next'])
  })
})

describe('its place', () => {
  const covered = (): boolean => root.querySelector('.vu-panel__scroll')!.hasAttribute('inert')
  it('lies over the settings in a narrow window, with a way back and Start in view', async () => {
    await talk()
    expect([covered(), root.querySelector('.vu-panel__foot [inert]')]).toEqual([true, null])
    expect(root.named('Start')!.closest('[inert]')).toBeNull()
    await press('Back to the settings of the file')
    expect([root.querySelector('.vu-helper'), covered(), focused()]).toEqual([null, false, root.querySelector('[data-helper-button]')])
  })
  it('stands beside them in a wide one, and nothing is lost when that changes', async () => {
    width = 1920
    await talk()
    expect(covered()).toBe(false)
    expect(panel().named('Back to the settings of the file')).toBeUndefined()
    await type('Half a')
    const old = field()
    await resize(1200)
    expect([covered(), field() === old, field().value]).toEqual([true, true, 'Half a'])
    await resize(1500)
    await press('Close the helper')
    expect(root.querySelector('.vu-helper')).toBeNull()
  })
  it('has the same width in the styles as in the page', async () => {
    const { readFileSync } = await import('node:fs')
    const { join } = await import('node:path')
    const at = (...p: string[]): string => readFileSync(join(__dirname, '..', '..', 'src', 'renderer', 'src', ...p), 'utf-8')
    const wide = /const WIDE = (\d+)/.exec(at('upscale', 'UpscalePage.tsx'))![1]
    expect(at('app.css')).toMatch(new RegExp(`@media \\(min-width: ${wide}px\\) \\{\\s*\\.vu-work\\.has-helper`))
  })
})
