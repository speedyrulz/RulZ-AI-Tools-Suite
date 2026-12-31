// The dialogs as React draws them: the license step and where the focus goes.
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AppState } from '@shared/types'
import type { Store as StoreType } from '@renderer/store'
import { app, fakeApi, project, result, settle, source, type FakeApi } from './make'
import { focused, miniDom, type MiniNode } from './miniDom'

let root: MiniNode
let fake: FakeApi
let store: StoreType
let done: () => void

async function open(first: AppState): Promise<void> {
  root = miniDom()
  // React looks at window when it is loaded, so everything that loads it comes after miniDom.
  const { createRoot } = await import('react-dom/client')
  const { Store } = await import('@renderer/store')
  const { Dialogs } = await import('@renderer/dialogs/Dialogs')
  const { useSyncExternalStore } = await import('react')
  fake = fakeApi(first)
  store = new Store(fake.api, first)
  function Page(): React.JSX.Element {
    const s = useSyncExternalStore(store.subscribe, store.getState)
    return <><main id="vu-page" tabIndex={-1}><button type="button">Start</button>{s.app.results.map((r) => <button key={r.id} type="button">{r.name}</button>)}</main><Dialogs store={store} s={s} /></>
  }
  const react = createRoot(root as unknown as Element)
  await act(async () => react.render(<Page />))
  done = () => act(() => react.unmount())
}
const dialog = (): MiniNode | null => root.querySelector('[role="dialog"]')
const press = (name: string): Promise<void> => act(async () => { root.named(name)!.click(); await settle() })

beforeEach(() => vi.resetModules())
afterEach(() => {
  done()
  vi.unstubAllGlobals()
})

describe('the license of the models', () => {
  const unread = app({ settings: { ...app().settings, licences: { ltx: null, wangp: null } } })
  it('is shown before the first render and Start goes on after "I agree"', async () => {
    await open(unread)
    await act(async () => store.start())
    expect(dialog()!.textContent).toContain('less than $10 million')
    expect(dialog()!.textContent).toContain('43 GB')
    await press('I agree, start')
    expect(dialog()).toBeNull()
    expect(fake.calls.filter((c) => c[0] !== 'thumbs')).toEqual([['agree', 'ltx'], ['start']])
  })
  it('starts nothing when it is closed', async () => {
    await open(unread)
    await act(async () => store.start())
    await press('Not now')
    expect(dialog()).toBeNull()
    expect(fake.names()).not.toContain('agree')
    expect(fake.names()).not.toContain('start')
  })
  it('opens the full text', async () => {
    await open(unread)
    await act(async () => store.start())
    const link = dialog()!.querySelectorAll('button').find((b) => b.textContent.includes('LTX-2.x Community License'))!
    await act(async () => link.click())
    expect(fake.calls.at(-1)).toEqual(['openLink', 'ltx-licence'])
    expect(dialog()).not.toBeNull()
  })
})

describe('the license of MiniMax H3', () => {
  const agree = (): MiniNode => root.named('I agree, start')!
  it('needs a reason why it covers the person before "I agree"', async () => {
    await open(app())
    await act(async () => store.openDialog({ kind: 'h3', busy: false }))
    for (const text of ['MiniMax H3', 'personal, non-commercial purposes only', 'the EU, the UK and South Korea', 'research and demonstration only', 'made with AI']) expect(dialog()!.textContent).toContain(text)
    expect(agree().hasAttribute('disabled')).toBe(true)
    const permission = dialog()!.querySelectorAll('input').find((i) => (i as unknown as { value: string }).value === 'permission')!
    await act(async () => permission.click())
    expect(agree().hasAttribute('disabled')).toBe(false)
    await press('I agree, start')
    expect(fake.calls.at(-1)).toEqual(['agreeH3', 'permission'])
    expect(dialog()).toBeNull()
  })
  it('comes before the first render with TaoMate, which then goes on by itself', async () => {
    const first = app({ source: source({ project: project({ mode: 'taomate' }) }) })
    first.settings.licences.ltx = null // it does not need the other models
    await open(first)
    await act(async () => store.start())
    expect(dialog()!.textContent).toContain('MiniMax H3')
    expect(fake.names()).not.toContain('start')
    await act(async () => dialog()!.querySelectorAll('input')[0]!.click())
    await press('I agree, start')
    expect(fake.names()).toContain('start')
  })
})

describe('the focus', () => {
  it('goes into the dialog, stays there and comes back', async () => {
    await open(app({ results: [result()] }))
    const start = root.named('Start')!
    start.focus()
    await act(async () => store.openDialog({ kind: 'remove', id: 'r1' }))
    expect(focused()!.textContent).toBe('Cancel')
    const last = root.named('Also delete the file')!
    last.focus()
    last.key('Tab')
    expect(focused()!.getAttribute('aria-label')).toBe('Close')
    focused()!.key('Tab', { shiftKey: true })
    expect(focused()).toBe(last)
    expect(start.closest('[inert]')).not.toBeNull()
    await act(async () => void last.key('Escape'))
    expect(dialog()).toBeNull()
    expect(focused()).toBe(start)
    expect(start.closest('[inert]')).toBeNull()
  })
})

describe('removing a result', () => {
  it('gives the focus to the page when the button that asked is gone', async () => {
    await open(app({ results: [result()] }))
    root.named('clip_fullhd.mp4')!.focus()
    await act(async () => store.openDialog({ kind: 'remove', id: 'r1' }))
    await act(async () => {
      store.take(app({ seq: 2, results: [] }))
      store.openDialog(null)
    })
    expect(focused()!.getAttribute('id')).toBe('vu-page')
  })
  it('keeps the file unless its own button is pressed', async () => {
    await open(app({ results: [result()] }))
    await act(async () => store.openDialog({ kind: 'remove', id: 'r1' }))
    await press('Only from this list')
    expect(fake.calls.at(-1)).toEqual(['removeResult', 'r1', false])
  })
  it('offers only the list when the file is gone', async () => {
    const gone = result()
    gone.files[0]!.exists = false
    await open(app({ results: [gone] }))
    await act(async () => store.openDialog({ kind: 'remove', id: 'r1' }))
    expect(root.named('Also delete the file')).toBeUndefined()
    expect(dialog()!.textContent).toContain('not there any more')
  })
})

it('names the makers of the engine in the credits', async () => {
  await open(app())
  await act(async () => store.openDialog({ kind: 'settings' }))
  for (const name of ['Morpho', 'crisalida-studio', 'Crisálida Pictures', 'DeepBeepMeep', 'does not endorse', 'LTX-2.5 by Lightricks', 'TaoMate-RefVSR by TaoLiveAIGC', 'MiniMax H3']) expect(dialog()!.textContent).toContain(name)
})
