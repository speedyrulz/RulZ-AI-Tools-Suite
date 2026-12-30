import { describe, expect, it, vi } from 'vitest'

// Open points of the 2026-12-30 UI audit: where the keyboard's place goes when a project is opened and left, and the
// computer's sentences about its "Editor" tab, which on the phone is the Write tab.

vi.hoisted(() => {
  const none = (): undefined => undefined
  ;(globalThis as any).window = { matchMedia: () => ({ matches: false, addEventListener: none }), addEventListener: none, removeEventListener: none }
  ;(globalThis as any).document = { visibilityState: 'visible', addEventListener: none, removeEventListener: none, createElement: () => ({}), documentElement: { classList: { toggle: none, add: none, remove: none } } }
})
vi.mock('sonner', () => ({ toast: Object.assign(() => undefined, { error: () => undefined, success: () => undefined, info: () => undefined, warning: () => undefined }) }))

import { PHONE_PROTOCOL } from '../src/shared/phone'
import { GUIDED_APPROVE_FILE_MESSAGE, GUIDED_APPROVE_JOURNAL_MESSAGE, GUIDED_SCENE_BAD_ID_MESSAGE } from '../src/shared/guidedScene'
import { SceneSheet } from '../src/components/guided/SceneSheet'
import { IconButton } from '../src/components/ui'
import { RemoteLink } from '../src/lib/remote'
import { Projects } from '../src/pages/Projects'
import { Workspace } from '../src/pages/Workspace'
import { useScene } from '../src/stores/editor'
import { useGuided } from '../src/stores/guided'
import { useGuidedScene } from '../src/stores/guidedScene'
import { useProject } from '../src/stores/project'
import { useResume } from '../src/stores/resume'
import { useUi } from '../src/stores/ui'
import { mini, type Shown } from './miniRender'

const PROJECTS = [
  { id: 'p1', title: 'Harbour', folder: 'harbour', updatedAt: '2026-12-01T00:00:00Z', words: 10 },
  { id: 'p2', title: 'Orchard', folder: 'orchard', updatedAt: '2026-12-02T00:00:00Z', words: 20 }
]
const open = (folder: string): any => ({ folder, project: { id: folder === 'orchard' ? 'p2' : 'p1', title: folder, modelId: '' }, outline: { acts: [], chapters: [] }, words: {}, bible: [] })

useProject.setState({
  projects: PROJECTS,
  open: async (folder: string) => {
    useProject.setState({ state: open(folder) })
    return true
  },
  close: async () => useProject.setState({ state: null })
} as any)
useGuided.setState({ askLeave: async () => true, reset: () => undefined } as any)
useScene.setState({ leave: async () => true } as any)

const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const ref = (el: Shown): void => void (el.props.ref as ((node: unknown) => void) | undefined)?.(node)
const node = { focus: vi.fn() }
/** Whether a control takes the keyboard's place when it is drawn. */
const takes = (el: Shown): boolean => {
  node.focus.mockClear()
  ref(el)
  return node.focus.mock.calls.length > 0
}
const words = (n: any): string => (Array.isArray(n) ? n.map(words).join('') : n && typeof n === 'object' ? words(n.props?.children) : typeof n === 'string' ? n : '')
const row = (screen: ReturnType<typeof mini>, title: string): Shown => screen.find((el) => el.type === 'button' && words(el.props.children).startsWith(title))
const list = (): ReturnType<typeof mini> => mini(Projects, {})
const workspace = (): ReturnType<typeof mini> => mini(Workspace, {})
const back = (screen: ReturnType<typeof mini>): Shown => screen.find((el) => el.type === IconButton && el.props.label === 'Back to projects')
const press = async (el: Shown, detail: number): Promise<void> => {
  ;(el.props.onClick as (e: unknown) => void)({ detail })
  await tick()
}

describe('the keyboard’s place when a project is opened and left', () => {
  it('goes to Back to projects when a row is opened with Enter, once, and nowhere for a tap', async () => {
    useProject.setState({ state: null })
    await press(row(list(), 'Orchard'), 1)
    expect(useUi.getState().view).toBe('workspace')
    expect(takes(back(workspace()))).toBe(false)

    useProject.setState({ state: null })
    useUi.setState({ view: 'projects' })
    await press(row(list(), 'Orchard'), 0)
    const page = workspace()
    expect(takes(back(page))).toBe(true)
    // Drawn again (a tab change, a reconnection): the focus stays where the owner has moved it since.
    expect(takes(back(page))).toBe(false)
  })

  it('does the same for the Continue card', async () => {
    useProject.setState({ state: null })
    useUi.setState({ view: 'projects' })
    useResume.setState({ data: { last: { c1: { folder: 'harbour', projectId: 'p1', sceneId: 's', sceneTitle: 'Dawn' } } } } as any)
    const { useLink } = await import('../src/stores/link')
    useLink.setState({ computers: [{ id: 'c1', name: 'pc' }] as any, currentId: 'c1' })
    await press(row(list(), 'Continue'), 0)
    expect(takes(back(workspace()))).toBe(true)
  })

  it('lands on the project that was open when the list is gone back to with Enter, and on nothing after a tap', async () => {
    const leave = async (detail: number): Promise<ReturnType<typeof mini>> => {
      useProject.setState({ state: open('orchard') })
      useUi.setState({ view: 'workspace' })
      await press(back(workspace()), detail)
      expect(useUi.getState().view).toBe('projects')
      return list()
    }
    expect(takes(row(await leave(1), 'Orchard'))).toBe(false)
    const page = await leave(0)
    expect(takes(row(page, 'Harbour'))).toBe(false)
    expect(takes(row(page, 'Orchard'))).toBe(true)

    // The list came late, and the owner is in another field by now.
    const late = await leave(0)
    ;(document as any).activeElement = {}
    expect(takes(row(late, 'Orchard'))).toBe(false)
    ;(document as any).activeElement = null
    expect(takes(row(late, 'Orchard'))).toBe(false)
  })
})

/** Stands in for the browser's WebSocket; the test plays the computer. */
class FakeSocket {
  static last: FakeSocket
  readyState = 0
  sent: { id?: string; channel?: string }[] = []
  onopen: ((ev: Event) => void) | null = null
  onmessage: ((ev: MessageEvent) => void) | null = null
  onclose: ((ev: CloseEvent) => void) | null = null
  onerror: ((ev: Event) => void) | null = null
  constructor() {
    FakeSocket.last = this
  }
  send(data: string): void {
    this.sent.push(JSON.parse(data))
  }
  close(): void {
    this.readyState = 3
  }
  reply(msg: object): void {
    this.onmessage?.({ data: JSON.stringify(msg) } as MessageEvent)
  }
}

describe('the computer’s sentences about its Editor tab', () => {
  const link = new RemoteLink(() => new FakeSocket() as never)
  /** What the phone's screens get for the computer's `reply` to a request. */
  const answer = (reply: object): Promise<any> => {
    const asked = link.invoke('guided:scene', 'orchard', 's1')
    FakeSocket.last.reply({ t: 'result', id: FakeSocket.last.sent.at(-1)!.id, ...reply })
    return asked
  }
  const connect = (): void => {
    link.connect({ id: '1', name: 'pc', host: '100.1.1.1', port: 7421, token: 't' }, 'phone')
    FakeSocket.last.readyState = 1
    FakeSocket.last.onopen?.({} as Event)
    FakeSocket.last.reply({ t: 'welcome', protocol: PHONE_PROTOCOL, version: '1', name: 'pc' })
  }

  it('name the Write tab, in refusals and in errors, and nothing else is changed', async () => {
    connect()
    const scenes = 'Chapter 3 already has written scenes; plan the rest in the Editor.'
    expect(await answer({ ok: true, value: { ok: false, reason: 'conflict', message: scenes, canForce: false } })).toEqual({
      ok: false,
      reason: 'conflict',
      message: 'Chapter 3 already has written scenes; plan the rest on the Write tab.',
      canForce: false
    })
    expect((await answer({ ok: true, value: { ok: false, reason: 'error', error: GUIDED_SCENE_BAD_ID_MESSAGE } })).error).toBe(
      "This scene's id cannot be used for guided writing. Write it on the Write tab."
    )
    expect((await answer({ ok: true, value: { ok: false, reason: 'conflict', cause: 'file', message: GUIDED_APPROVE_FILE_MESSAGE } })).message).toBe(
      'The scene file was changed on the Write tab after this draft began.'
    )
    await expect(answer({ ok: false, error: GUIDED_SCENE_BAD_ID_MESSAGE })).rejects.toThrow('Write it on the Write tab.')
    // The Editor on the computer stays the Editor, and the author's own words are never changed, whatever they say.
    const journal = { ok: false, reason: 'conflict', cause: 'journal', message: GUIDED_APPROVE_JOURNAL_MESSAGE }
    expect(await answer({ ok: true, value: journal })).toEqual(journal)
    const text = { text: 'She sat down in the Editor.', message: 'Write it in the Editor, she said.' }
    expect(await answer({ ok: true, value: text })).toEqual(text)
    expect(await answer({ ok: true, value: ['in the Editor.'] })).toEqual(['in the Editor.'])
  })

  it('names the Write tab in the line the phone itself shows for a scene it cannot plan', () => {
    useProject.setState({ state: open('orchard') })
    useGuidedScene.setState({ supported: true, openId: 'not a usable id!', folder: 'orchard', notSent: [], view: { sceneId: 'not a usable id!', index: null, damaged: null, change: null, continuity: null, staleBasis: [], damagedParts: [], job: null, rounds: [], file: { words: 0, hash: '' } } } as any)
    const said = mini(SceneSheet, {}, ['SceneBody'])
      .all()
      .map((el) => (typeof el.props.children === 'string' ? el.props.children : ''))
    expect(said).toContain("This scene's id cannot be used for guided writing. Write it on the Write tab.")
  })
})
