// Remembered people and things in the window: using one, being asked before one is kept, and forgetting.
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MAX_TAOMATE_TEXT, NO_TAOMATE, type AppState, type Known, type Project } from '@shared/types'
import { withoutPhoto } from '@shared/photos'
import { labelOf, nameToRemember, sameName } from '@renderer/lib/known'
import type { Store as StoreType } from '@renderer/store'
import { app, box, fakeApi, job, known, project, settle, source, type FakeApi } from './make'
import { focused, miniDom, type MiniNode } from './miniDom'

let root: MiniNode
let fake: FakeApi
let store: StoreType
let done: () => void = () => undefined

async function open(first: AppState): Promise<void> {
  root = miniDom({ devicePixelRatio: 1 })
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
const dialogs = (): MiniNode[] => root.querySelectorAll('[role="dialog"]')
const dialog = (): MiniNode => dialogs().at(-1)!
const button = (name: string, at: MiniNode = root): MiniNode => at.querySelectorAll('button').find((b) => (b.getAttribute('aria-label') ?? b.textContent) === name)!
const press = (name: string, at: MiniNode = root): Promise<void> => act(async () => { button(name, at).click(); await settle() })
/** The list under this label. */
const used = (label: string): MiniNode | undefined => root.querySelectorAll('.vu-field').filter((f) => f.querySelector('label')?.textContent === label)[0]?.querySelector('select') ?? undefined
const tick = (): Promise<void> => act(async () => dialog().querySelector('.vu-choice input')!.click())
const off = (name: string): boolean => button(name, dialog()).hasAttribute('disabled')
const asked = (name: string): unknown[][] => fake.calls.filter((c) => c[0] === name).map((c) => c.slice(1))
const photo = known().photo!
const withBox = (more: Partial<Project> = {}, of: Partial<AppState> = {}): AppState => app({ source: source({ project: project({ boxes: [box()], ...more }) }), ...of })

beforeEach(() => vi.resetModules())
afterEach(() => {
  done()
  vi.unstubAllGlobals()
})

describe('names', () => {
  it('of several with one name get a number, whatever is shown', () => {
    const all = [known(), known({ id: 'k2', name: 'ana' }), known({ id: 'k3', name: 'Boat' })]
    expect(all.map((k) => labelOf(all, k))).toEqual(['Ana', 'ana (2)', 'Boat'])
    expect(sameName(all, ' ANA')).toHaveLength(2)
  })
  it('that the app made up are not kept', () => {
    expect(['Box 1', 'box 12 ', ' Ana ', 'Box of nails'].map(nameToRemember)).toEqual(['', '', 'Ana', 'Box of nails'])
  })
})

describe('using one', () => {
  it('fills the box in one step that can be taken back, as a copy', async () => {
    await open(withBox({}, { known: [known(), known({ id: 'k2', text: 'a girl', photo: null }), known({ id: 'k3', text: '', photo: null })] }))
    await act(async () => store.chooseBox('b1'))
    const select = used('Use a remembered one')!
    expect(select.querySelectorAll('option').map((o) => o.textContent)).toEqual(['Ana', 'Ana (2)']) // the third has nothing to give
    await press('Use it')
    expect(store.getState().project!.boxes[0]).toMatchObject({ name: 'Ana', text: 'a woman in red', photo, keys: box().keys })
    await act(async () => store.undo())
    expect(store.getState()).toMatchObject({ canUndo: false, project: { boxes: [box()] } })
  })
  it('is one step each, also right after another', async () => {
    await open(withBox())
    await act(async () => { store.useKnown('b1', known()); store.useKnown('b1', known({ name: 'Zoe' })); store.undo() })
    expect(store.getState().project!.boxes[0]!.name).toBe('Ana')
  })
  it('is not offered while nothing is remembered', async () => {
    await open(withBox())
    await act(async () => store.chooseBox('b1'))
    expect(used('Use a remembered one')).toBeUndefined()
  })
  it('adds a photo to TaoMate with words that fit there, or the name', async () => {
    const long = known({ id: 'k2', name: 'Zoe', text: 'x'.repeat(2000) })
    await open(withBox({ mode: 'taomate' }, { known: [known({ text: '' }), known({ id: 'k3', name: 'Sign', photo: null }), long] }))
    expect(used('Add a remembered one')!.querySelectorAll('option').map((o) => o.textContent)).toEqual(['Ana', 'Zoe'])
    await press('Add')
    await act(async () => store.addKnownPhoto(long))
    expect(store.getState().project!.taomate.photos).toEqual([{ id: 't1', photo, text: 'Ana', shot: null }, { id: 't2', photo, text: 'x'.repeat(MAX_TAOMATE_TEXT), shot: null }])
  })
})

describe('remembering', () => {
  it('needs words or a photo in the box', async () => {
    await open(withBox())
    await act(async () => store.chooseBox('b1'))
    expect(button('Remember it for other videos').hasAttribute('disabled')).toBe(true)
    await act(async () => store.patchBox('b1', { text: 'a boat' }))
    expect(button('Remember it for other videos').hasAttribute('disabled')).toBe(false)
    expect(root.querySelector('.vu-panel')!.textContent).toContain('Use a photo of a person only if they agreed.')
  })
  it('of a person with a photo needs a yes, of a thing it does not', async () => {
    await open(withBox({ boxes: [box({ text: 'a woman', photo })] }))
    await act(async () => store.chooseBox('b1'))
    await press('Remember it for other videos')
    expect(dialog().textContent).toContain('kept only on this PC')
    expect(off('Remember')).toBe(true)
    await press('A thing')
    expect([off('Remember'), dialog().querySelector('.vu-choice input')]).toEqual([false, null])
    await press('A person')
    expect(off('Remember')).toBe(true)
    await tick()
    await press('Remember')
    expect(asked('remember')).toEqual([[{ kind: 'person', name: 'Boat', text: 'a woman', photo }, true, null]])
    expect(dialogs()).toHaveLength(0)
    expect(store.getState().toasts.at(-1)!.text).toBe('Boat is remembered. You can use it in other videos too.')
  })
  it('asks what to do with one of the same name', async () => {
    await open(withBox({}, { known: [known({ id: 'k7', name: 'boat' })] }))
    const given = { name: 'Boat', text: 'a boat', photo: null }
    await act(async () => store.openDialog({ kind: 'remember', given }))
    expect(dialog().textContent).toContain('You already have an entry with this name.')
    await press('Replace it')
    await act(async () => store.openDialog({ kind: 'remember', given }))
    await press('Keep both')
    expect(asked('remember').map((c) => c[2])).toEqual(['k7', null])
    await act(async () => store.take(app({ seq: 2, known: [known({ name: 'Boat' }), known({ id: 'k2', name: 'Boat' })] })))
    await act(async () => store.openDialog({ kind: 'remember', given }))
    expect([button('Replace it', dialog()), button('Keep all', dialog()).textContent]).toEqual([undefined, 'Keep all'])
  })
  it('stays open when it did not work', async () => {
    await open(withBox())
    fake.answers['remember'] = () => Promise.resolve({ ok: false, message: 'The drive is full.' })
    await act(async () => store.openDialog({ kind: 'remember', given: { name: 'Boat', text: 'a boat', photo: null } }))
    await press('Remember')
    expect([dialogs().length, off('Remember'), store.getState().toasts.at(-1)!.text]).toEqual([1, false, 'The drive is full.'])
  })
})

describe('the keyboard', () => {
  it('keeps its place when the button that was pressed goes away', async () => {
    const photos = Array.from({ length: 5 }, (_, i) => ({ id: `t${i + 1}`, photo, text: `photo ${i}`, shot: null }))
    await open(withBox({ mode: 'taomate', taomate: { ...NO_TAOMATE, photos } }, { known: [known()] }))
    button('Add').focus()
    await press('Add')
    expect(button('Add')).toBeUndefined()
    expect(focused()!.getAttribute('aria-label')).toBe('Who or what is on photo 6')
  })
})

describe('forgetting', () => {
  const two: Known[] = [known(), known({ id: 'k2', name: 'Sign', kind: 'thing', photo: null })]
  /** As main does it: the entry goes, and everywhere its photo too. */
  const main = (state: AppState, everywhere: boolean): void => {
    fake.answers['forget'] = () => {
      const s = state.source!
      fake.push({ ...state, seq: 9, known: state.known.slice(1), source: everywhere ? { ...s, revision: 2, project: withoutPhoto(store.getState().project!, ['p1']) } : s })
      return Promise.resolve({ ok: true, value: everywhere ? ['p1'] : [] })
    }
  }
  it('lies over the settings and gives the focus back to them', async () => {
    const first = withBox({}, { known: two })
    await open(first)
    await act(async () => store.listen())
    main(first, false)
    await act(async () => store.openDialog({ kind: 'settings' }))
    expect(dialog().querySelectorAll('.vu-known').map((k) => k.textContent)).toEqual(['AnaPersonForget', 'SignThing, no photoForget'])
    button('Forget Ana').focus()
    await press('Forget Ana')
    expect(dialogs()).toHaveLength(2)
    expect(focused()!.textContent).toBe('Cancel')
    await act(async () => void focused()!.key('Escape'))
    expect(dialogs()).toHaveLength(1)
    expect(focused()!.getAttribute('aria-label')).toBe('Forget Ana')
    await press('Forget Ana')
    await press('Forget', dialog())
    expect(asked('forget')).toEqual([['k1', false]])
    expect(dialogs()).toHaveLength(1)
    expect(dialog().textContent).not.toContain('Ana')
    expect(focused()!.textContent).toBe('Done') // its own button is gone
  })
  it('everywhere leaves no undo step that shows the photo, and saves what was just typed', async () => {
    const first = withBox({ boxes: [box({ photo })], taomate: { ...NO_TAOMATE, photos: [{ id: 't1', photo, text: 'Ana', shot: null }] } }, { known: two })
    await open(first)
    await act(async () => store.listen())
    main(first, true)
    await act(async () => store.patchBox('b1', { name: 'Sail' }))
    await act(async () => store.openDialog({ kind: 'forget', id: 'k1' }))
    await tick()
    await press('Forget', dialog())
    expect(fake.names().filter((n) => n !== 'thumbs')).toEqual(['saveProject', 'forget'])
    expect(asked('forget')).toEqual([['k1', true]])
    expect(store.getState().project).toMatchObject({ boxes: [{ name: 'Sail', photo: null }], taomate: { photos: [] } })
    await act(async () => store.undo())
    expect(store.getState().project).toMatchObject({ boxes: [{ name: 'Boat', photo: null }], taomate: { photos: [] } })
  })
  it('only the entry lets Undo bring the photo back', async () => {
    const first = withBox({ boxes: [box({ photo })] }, { known: two })
    await open(first)
    await act(async () => store.listen())
    main(first, false)
    await act(async () => store.patchBox('b1', { photo: null }))
    await act(async () => store.forget('k1', false))
    await act(async () => store.undo())
    expect(store.getState().project!.boxes[0]!.photo).toEqual(photo)
  })
  it('everywhere waits for a render, the entry alone does not', async () => {
    await open(withBox({}, { known: two, job: job() }))
    await act(async () => store.openDialog({ kind: 'forget', id: 'k1' }))
    expect(off('Forget')).toBe(false)
    await tick()
    expect(off('Forget')).toBe(true)
    expect(dialog().textContent).toContain('A render is running.')
    await act(async () => store.openDialog({ kind: 'forget-all' }))
    expect(off('Remove everything')).toBe(true)
  })
  it('does not ask about a photo where there is none', async () => {
    await open(withBox({}, { known: two }))
    await act(async () => store.openDialog({ kind: 'forget', id: 'k2' }))
    expect(dialog().querySelector('.vu-choice input')).toBeNull()
  })
  it('everything says what stays', async () => {
    await open(withBox({}, { known: two }))
    await act(async () => store.openDialog({ kind: 'settings' }))
    await press('Remove everything')
    for (const text of ['It cannot be undone', 'the results and your project files stay', 'Finished parts stay too, and they can show faces']) expect(dialog().textContent).toContain(text)
    await press('Remove everything', dialog())
    expect(asked('forgetEverything')).toHaveLength(1)
    expect(dialogs()).toHaveLength(0)
  })
})
