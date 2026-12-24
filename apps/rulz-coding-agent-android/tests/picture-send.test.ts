// The message box with a picture attached, run with the real component and stores and a stand-in for React's hooks.
import { beforeEach, describe, expect, it, vi } from 'vitest'

/* eslint-disable @typescript-eslint/no-explicit-any */
const h = vi.hoisted(() => {
  const none = (): undefined => undefined
  ;(globalThis as any).window = { matchMedia: () => ({ matches: false, addEventListener: none }), addEventListener: none, removeEventListener: none }
  return { invoke: vi.fn(), toasts: [] as string[], slots: [] as any[], at: 0 }
})
vi.mock('react', async (orig) => {
  const r: any = await orig()
  const slot = (init: () => any): any => {
    if (h.at === h.slots.length) h.slots.push(init())
    return h.slots[h.at++]
  }
  const o = {
    ...r,
    useState: (init: any) => {
      const s = slot(() => ({ v: typeof init === 'function' ? init() : init }))
      return [s.v, (v: any) => void (s.v = typeof v === 'function' ? v(s.v) : v)]
    },
    useRef: (init: any) => slot(() => ({ current: init })),
    useMemo: (fn: any) => fn(),
    useCallback: (fn: any) => fn,
    useEffect: () => undefined,
    useLayoutEffect: () => undefined
  }
  return { ...o, default: o }
})
vi.mock('zustand', async () => {
  const { createStore } = await import('zustand/vanilla')
  return { create: (init: any) => { const s = createStore(init); return Object.assign((sel?: any) => (sel ? sel(s.getState()) : s.getState()), s) } }
})
vi.mock('sonner', () => ({ toast: Object.assign(() => undefined, { error: (m: string) => h.toasts.push(m), success: () => undefined }) }))
vi.mock('../src/lib/api', () => ({ invoke: (...a: unknown[]) => h.invoke(...a), on: () => () => undefined, errorMessage: (e: any) => String(e?.message ?? e) }))
vi.mock('../src/lib/pictureShrink', async (orig) => ({ ...(await orig<object>()), shrinkPicture: async () => ({ bytes: new Uint8Array([1, 2, 3]), ext: 'png' }) }))

import { PdfChips } from '../src/components/PdfChips'
import { Workspace } from '../src/pages/Workspace'
import { useApp } from '../src/stores/app'
import { draftOf, useComposer } from '../src/stores/composer'
import { useLink } from '../src/stores/link'
import { sourceOf, usePdf } from '../src/stores/pdf'
import { useWorkspace } from '../src/stores/workspace'
import { NO_VISION_SENTENCE } from '../src/shared/pdf'

const P = 'C:\\P'
function elements(n: any, out: any[] = []): any[] {
  if (Array.isArray(n)) n.forEach((x) => elements(x, out))
  else if (n && typeof n === 'object' && 'props' in n) {
    out.push(n)
    elements(n.props.children, out)
  }
  return out
}
const draw = (component: any): any[] => {
  Object.assign(h, { slots: [], at: 0 })
  return elements(component({}))
}
const composer = (): any[] => draw(draw(Workspace).find((e) => e.type?.name === 'Composer').type)
const labelled = (label: string): any => composer().find((e) => e.props['aria-label'] === label || e.props.label === label)
const picker = (): any => composer().find((e) => e.type === 'input' && e.props.type === 'file')
const connect = (version: string): void => useLink.setState({ currentId: 'pc', state: { kind: 'connected', version, name: 'pc' } } as any)
const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3])
const picked = (): File => new File([PNG], 'shot.png', { type: 'image/png' })

beforeEach(() => {
  h.toasts.length = 0
  h.invoke.mockReset()
  h.invoke.mockImplementation(async (channel: string) => {
    if (channel === 'pdf:uploadBegin') return { uploadId: 'u', chunkBytes: 100 }
    if (channel === 'pdf:uploadEnd') return { id: 'a'.repeat(16), name: 'shot.png', pages: 0, bytes: 3, kind: 'image', width: 1, height: 1 }
    if (channel === 'task:start') throw new Error(NO_VISION_SENTENCE)
    return null
  })
  connect('0.37.0')
  useApp.setState({ connection: { status: 'connected', url: '', models: [] } } as any)
  useWorkspace.setState({ project: null, running: false, prompt: null, timeline: [], tasks: [], notes: [] } as any)
  useWorkspace.setState({ project: { path: P, name: 'P', lastOpened: 0 } } as any)
  useComposer.setState({ drafts: {}, draftFor: {} })
})

describe('a message with a picture', () => {
  it('stays in the box, picture and all, when the model can not see pictures', async () => {
    usePdf.getState().add([sourceOf(picked())])
    await vi.waitFor(() => expect(usePdf.getState().chips).toMatchObject([{ state: 'ready', kind: 'image' }]))
    useComposer.getState().setDraft(P, 'What is wrong here?')
    labelled('Send').props.onClick()
    await vi.waitFor(() => expect(h.toasts).toEqual([NO_VISION_SENTENCE]))
    expect(h.invoke).toHaveBeenCalledWith('task:start', P, 'What is wrong here?', ['a'.repeat(16)])
    expect(draftOf(P)).toBe('What is wrong here?')
    expect(usePdf.getState().chips.length).toBe(1)
    expect(labelled('Send').props.disabled).toBe(false)
    // Not with the queue: it takes no files.
    expect(labelled('Add to queue')).toBeUndefined()
    // Sent now, both are done with.
    h.invoke.mockImplementation(async () => null)
    labelled('Send').props.onClick()
    await vi.waitFor(() => expect(usePdf.getState().chips).toEqual([]))
    expect(draftOf(P)).toBe('')
  })
  it('shows that it is on its way, and is sent once, however often Send is tapped', async () => {
    usePdf.getState().add([sourceOf(picked())])
    await vi.waitFor(() => expect(usePdf.getState().chips).toMatchObject([{ state: 'ready' }]))
    useComposer.getState().setDraft(P, 'Look')
    let refuse: (e: Error) => void = () => undefined
    h.invoke.mockImplementation((channel: string) => (channel === 'task:start' ? new Promise((_, no) => (refuse = no)) : Promise.resolve(null)))
    const send = labelled('Send')
    send.props.onClick()
    send.props.onClick()
    expect(h.invoke.mock.calls.filter((c) => c[0] === 'task:start')).toHaveLength(1)
    expect(labelled('Send').props.disabled).toBe(true)
    // The file with it can't be taken out; one picked meanwhile can.
    const other = { id: 'c'.repeat(16), name: 'other.pdf', pages: 1, bytes: 3 }
    usePdf.setState((s) => ({ chips: [...s.chips, { key: 'x', name: other.name, bytes: 3, sent: 3, state: 'ready', kind: 'pdf', attachment: other }] }) as any)
    const removable = (): boolean[] => draw(PdfChips).filter((e) => /^Remove /.test(e.props.label ?? '')).map((e) => !e.props.disabled)
    expect(removable()).toEqual([false, true])
    refuse(new Error('No.'))
    await vi.waitFor(() => expect(labelled('Send').props.disabled).toBe(false))
    expect(removable()).toEqual([true, true])
    usePdf.setState({ chips: [] })
  })
  it('goes from the box when its task turns out to have started, though the answer was lost', async () => {
    usePdf.getState().add([sourceOf(picked())])
    await vi.waitFor(() => expect(usePdf.getState().chips).toMatchObject([{ state: 'ready' }]))
    useComposer.getState().setDraft(P, 'Look ')
    const user = (text: string, id: string): any => ({ id: 'u', kind: 'user', text, taskId: 't', attachments: [{ id, name: 'shot.png', pages: 0, bytes: 3, kind: 'image' }] })
    useWorkspace.setState({ timeline: [user('Look', 'b'.repeat(16))] })
    expect(usePdf.getState().chips).toHaveLength(1)
    expect(draftOf(P)).toBe('Look ')
    useWorkspace.setState({ timeline: [user('Look', 'a'.repeat(16))] })
    expect(usePdf.getState().chips).toEqual([])
    expect(draftOf(P)).toBe('')
    // What was typed since stays.
    usePdf.getState().add([sourceOf(picked())])
    await vi.waitFor(() => expect(usePdf.getState().chips).toMatchObject([{ state: 'ready' }]))
    useComposer.getState().setDraft(P, 'Look, and more')
    useWorkspace.setState({ timeline: [user('Look', 'a'.repeat(16))] })
    expect(usePdf.getState().chips).toEqual([])
    expect(draftOf(P)).toBe('Look, and more')
  })
  it('can be picked with a computer that takes pictures, and only PDFs with an older one', () => {
    expect(picker().props.accept).toBe('application/pdf,image/png,image/jpeg,image/webp')
    expect(labelled('Attach PDF or picture')).toBeDefined()
    connect('0.36.4')
    expect(picker().props.accept).toBe('application/pdf')
    expect(labelled('Attach PDF')).toBeDefined()
  })
  it('is refused in one sentence when an older computer gets one anyway, as a picker can give any file', async () => {
    connect('0.36.4')
    picker().props.onChange({ target: { files: [picked(), picked()], value: 'x' } })
    await vi.waitFor(() => expect(h.toasts).toEqual(['RulZ Coding Agent on your computer is too old to take pictures from this phone. Update it there.']))
    expect(usePdf.getState().chips).toEqual([])
    expect(h.invoke.mock.calls.some((c) => c[0] === 'pdf:uploadBegin')).toBe(false)
  })
})
