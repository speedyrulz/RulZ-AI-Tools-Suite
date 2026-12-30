import { beforeEach, describe, expect, it, vi } from 'vitest'

// UI audit of 2026-12-30: what the rendered screens showed. The real components are run by a small stand-in for React's
// hooks (no DOM needed); what needs a layout or colours was measured in a browser.

const h = vi.hoisted(() => {
  const listeners = new Map<string, (e: any) => void>()
  const listen = (name: string, f: any): void => void listeners.set(name, f)
  const none = (): undefined => undefined
  ;(globalThis as any).window = { matchMedia: () => ({ matches: false, addEventListener: none }), addEventListener: listen, removeEventListener: none }
  ;(globalThis as any).document = { visibilityState: 'visible', addEventListener: none, removeEventListener: none, createElement: () => ({}), documentElement: { classList: { toggle: none, add: none, remove: none } } }
  return { listeners, frame: null as null | { slots: any[]; at: number; effects: (() => void)[] } }
})

vi.mock('react', async (orig) => {
  const r: any = await orig()
  const slot = (init: () => any): any => {
    const f = h.frame!
    if (f.at === f.slots.length) f.slots.push(init())
    return f.slots[f.at++]
  }
  const same = (a: any[] | undefined, b: any[] | undefined): boolean => !!a && !!b && a.length === b.length && a.every((x, i) => Object.is(x, b[i]))
  const useEffect = (fn: any, deps?: any[]): void => {
    const s = slot(() => ({}))
    if (s.ran && same(s.deps, deps)) return
    Object.assign(s, { ran: true, deps })
    h.frame!.effects.push(() => {
      s.off?.()
      s.off = fn()
    })
  }
  const useMemo = (fn: any, deps?: any[]): any => {
    const s = slot(() => ({}))
    if (!('v' in s) || !same(s.deps, deps)) Object.assign(s, { v: fn(), deps })
    return s.v
  }
  const o = {
    ...r,
    useState: (init: any) => {
      const s = slot(() => ({ v: typeof init === 'function' ? init() : init }))
      return [s.v, (v: any) => { s.v = typeof v === 'function' ? v(s.v) : v }]
    },
    useRef: (init: any) => slot(() => ({ current: init })),
    useMemo,
    useCallback: (fn: any, deps?: any[]) => useMemo(() => fn, deps),
    useEffect,
    useLayoutEffect: useEffect
  }
  return { ...o, default: o }
})
vi.mock('zustand', async () => {
  const { createStore } = await import('zustand/vanilla')
  const made = (init: any): any => { const s = createStore(init); return Object.assign((sel?: any) => (sel ? sel(s.getState()) : s.getState()), s) }
  return { create: (init?: any) => (init ? made(init) : made) }
})
const t = vi.hoisted(() => ({
  toasts: [] as { kind: string; text: string; opts?: any }[],
  dismissed: [] as string[],
  invoke: null as unknown as (channel: string, ...args: any[]) => Promise<any>
}))
vi.mock('sonner', () => {
  const add = (kind: string) => (text: string, opts?: any): void => void t.toasts.push({ kind, text, opts })
  const dismiss = (id: string): void => void t.dismissed.push(id)
  return { toast: Object.assign(add('plain'), { dismiss, error: add('error'), success: add('success'), info: add('info'), warning: add('warning') }) }
})
vi.mock('../src/lib/remote', () => ({
  link: { invoke: (channel: string, ...args: any[]) => t.invoke(channel, ...args), on: () => () => undefined, onState: () => () => undefined, retryNow: () => undefined, check: async () => undefined }
}))
import { ItemSheet } from '../src/components/ItemSheet'
import { LinkBanner } from '../src/components/LinkStatus'
import { GalleryGrid } from '../src/components/Pictures'
import { Badge, Button, IconButton, Input, Select, Sheet, Textarea } from '../src/components/ui'
import { Chip, ProgressBar } from '../src/components/controls'
import { Computers, Connecting } from '../src/pages/Computers'
import { Gallery } from '../src/pages/Gallery'
import { Queue } from '../src/pages/Queue'
import { Settings } from '../src/pages/Settings'
import { Video } from '../src/pages/Video'
import { useApp } from '../src/stores/app'
import { useCatalog } from '../src/stores/catalog'
import { useCreate } from '../src/stores/create'
import { useGallery, usePicker } from '../src/stores/gallery'
import { useJobs } from '../src/stores/jobs'
import { useLink } from '../src/stores/link'
import { useUi } from '../src/stores/ui'
import { useVideo } from '../src/stores/video'
/** Every element of a drawn tree, props that hold elements (a sheet's footer) included. */
function elements(n: any, out: any[] = []): any[] {
  if (Array.isArray(n)) n.forEach((x) => elements(x, out))
  else if (n && typeof n === 'object' && 'props' in n) {
    out.push(n)
    elements(n.props.children, out)
    elements(n.props.footer, out)
  }
  return out
}
const text = (n: any): string => (Array.isArray(n) ? n.map(text).join('') : n && typeof n === 'object' ? text(n.props?.children) : typeof n === 'string' || typeof n === 'number' ? String(n) : '')
const typeName = (e: any): string | undefined => e.type?.name || e.type?.type?.name
const named = (tree: any, name: string): any => elements(tree).find((e) => typeName(e) === name)
const button = (tree: any, label: string): any => elements(tree).find((e) => (e.type === 'button' || e.type === Button) && text(e).trim().startsWith(label))

function mount(component: any, props: any = {}): { draw: (props?: any) => any } {
  const slots: any[] = []
  let last = props
  const draw = (next: any = last): any => {
    last = next
    let tree: any
    // Again until no effect ran: an effect may have set state.
    for (let i = 0; i < 5; i++) {
      const frame = { slots, at: 0, effects: [] as (() => void)[] }
      h.frame = frame
      try {
        tree = (component.type ?? component)(last)
      } finally {
        h.frame = null
      }
      if (!frame.effects.length) break
      frame.effects.forEach((run) => run())
    }
    return tree
  }
  return { draw }
}
const PC = { id: 'pc', name: 'Office', host: '100.1.1.1', port: 7422, token: 't' }
const slot = (s: string, label: string) => ({ slot: s, label, folder: 'vae', target: { node: '1', input: 'x' } })
const recipe = (id: string, task: string, extra: any = {}): any => ({
  id,
  version: 1,
  family: 'krea2',
  label: 'Krea 2 Turbo',
  task,
  params: [],
  modelSlots: [slot('diffusion', 'Diffusion model'), slot('textEncoder', 'Text encoder')],
  variants: [{ id: 'int8', label: 'int8', models: {}, defaults: {} }, { id: 'nv', label: 'nvfp4 (RTX 50 series)', models: {}, defaults: {} }],
  sizes: [[1024, 1024]],
  ...extra
})
const item = (extra: any = {}): any => ({
  id: 'i1',
  kind: 'image',
  width: 1024,
  height: 1024,
  createdAt: 1,
  family: 'krea2',
  recipeLabel: 'Krea 2 Turbo',
  settings: { recipeId: 'r-t2i', variantId: 'nv', models: { diffusion: 'a.safetensors', textEncoder: 'b.safetensors' }, values: { prompt: 'a lighthouse on a cliff at dusk, waves breaking below, long exposure' }, loras: [] },
  sentPrompt: 'a lighthouse',
  serverName: 'PC',
  rating: 3,
  tags: [],
  bytes: 1000,
  mime: 'image/png',
  ...extra
})
const job = (index: number, state: string, extra: any = {}): any => ({ id: 'j' + index, batchId: 'b1', index, state, recipeId: 'r-t2i', prompt: 'p', createdAt: 1, resultIds: [], ...extra })

/** A component of the tree drawn on its own. */
const sub = (tree: any, name: string): any => {
  const e = named(tree, name)
  return mount(e.type, e.props)
}

beforeEach(() => {
  t.toasts.length = 0
  t.invoke = async () => new Promise(() => undefined)
  useLink.setState({ loaded: true, computers: [PC], currentId: 'pc', device: 'Phone', state: { kind: 'connected' } } as any)
  useCatalog.setState({ loaded: true, recipes: [recipe('r-t2i', 'text-to-image')], files: {}, loras: [], servers: [], statuses: [], ensureFolder: async () => undefined } as any)
  useGallery.setState({ items: [], total: 0, loading: false, done: true, error: '' } as any)
  usePicker.setState({ items: [], total: 0, loading: false, done: true, error: '' } as any)
  useJobs.setState({ jobs: [], loaded: true, error: '' })
  useUi.setState({ view: 'main', tab: 'create', detailId: null })
})

describe('S1: the reconnecting banner', () => {
  it('takes its own room instead of lying over the Start button', () => {
    useLink.setState({ state: { kind: 'connecting', attempt: 2, error: '' } } as any)
    const banner = mount(LinkBanner).draw()
    expect(banner.props.className).not.toMatch(/(^| )(fixed|absolute)( |$)/)
  })
})

describe('S2: badges', () => {
  // a LoRA's row is panel-2, where the accent wash alone leaves the red word at 4.4:1: it lies over panel
  it('keep the accent wash over panel, on a badge and on a chosen chip', () => {
    expect(Badge({ children: '', tone: 'accent' }).props.className).toContain('bg-panel ')
    expect(Chip({ active: true, toggle: true, children: 'x' }).props.className).toContain('bg-panel ')
  })

  it('take the readable green for Done', () => {
    expect(Badge({ children: '', tone: 'ok' }).props.className).toContain('text-ok-text')
  })
})

const openDetail = async (it_: any): Promise<any> => {
  t.invoke = async (channel) => (channel === 'phone.item' ? it_ : new Promise(() => undefined))
  useGallery.setState({ items: [it_] } as any)
  useUi.setState({ detailId: it_.id })
  const detail = sub(mount(ItemSheet).draw(), 'Detail')
  return detail
}

describe('S3: the details of a picture', () => {
  it('name the models and the variant as Create does', async () => {
    const tree = (await openDetail(item())).draw()
    const shown = text(tree)
    expect(shown).toContain('Diffusion model: ')
    expect(shown).toContain('Text encoder: ')
    expect(shown).not.toContain('textEncoder')
    expect(shown).toContain('Krea 2 Turbo (nvfp4 (RTX 50 series))')
  })

  it('keep the names when the recipe is gone but another recipe has the slot', async () => {
    useCatalog.setState({ recipes: [recipe('other', 'text-to-image')] })
    const shown = text((await openDetail(item())).draw())
    expect(shown).toContain('Text encoder: ')
    expect(shown).not.toContain('(nv)')
  })

  it('never put the recipe id in a message', () => {
    useCatalog.setState({ recipes: [recipe('krea2-edit', 'edit')] })
    const edited = item()
    edited.settings.recipeId = 'krea2-edit'
    useCreate.getState().applyItem(edited)
    useVideo.getState().applyItem(edited)
    expect(t.toasts).toHaveLength(2)
    for (const shown of t.toasts) {
      expect(shown.text).toContain('Krea 2 Turbo')
      expect(shown.text).not.toContain('krea2-edit')
    }
  })

  it('announces a failure', async () => {
    const detail = await openDetail(item())
    t.invoke = async () => {
      throw new Error('No.')
    }
    named(detail.draw(), 'Stars').props.onChange(5)
    await vi.waitFor(() => expect(text(detail.draw())).toContain('No.'))
    expect(elements(detail.draw()).find((e) => e.props.role === 'alert' && text(e) === 'No.')).toBeTruthy()
  })
})

const queueRows = (jobs: any[]): { page: any; rows: () => any[] } => {
  useJobs.setState({ jobs, loaded: true })
  const page = mount(Queue)
  const rows = (): any[] => elements(sub(page.draw(), 'BatchCard').draw()).filter((e) => typeName(e) === 'JobRow').map((e) => mount(e.type, e.props).draw())
  return { page, rows }
}
const cancelButton = (row: any): any => elements(row).find((e) => e.type === IconButton)
const sheetOf = (page: any, title: RegExp): any => elements(page.draw()).find((e) => typeof e.props.title === 'string' && title.test(e.props.title))

describe('S4: a waiting job', () => {
  it('says why only once', () => {
    const [row] = queueRows([job(0, 'waiting', { waitReason: 'Waiting: not enough free RAM' })]).rows()
    expect(text(row).split('not enough free RAM')).toHaveLength(2)
  })
})

describe('R2: the X of a job', () => {
  it.each(['running', 'collecting'])('asks before it stops a %s job', (state) => {
    const cancel = vi.fn(async () => null)
    useJobs.setState({ cancel } as any)
    const { page, rows } = queueRows([job(0, state), job(1, 'queued')])
    cancelButton(rows()[0]).props.onClick()
    expect(cancel).not.toHaveBeenCalled()
    const sheet = sheetOf(page, /^Cancel this job/)
    expect(sheet.props.open).toBe(true)
    button(sheet.props.footer, 'Keep it').props.onClick()
    expect(sheetOf(page, /^Cancel this job/).props.open).toBe(false)
    expect(cancel).not.toHaveBeenCalled()
    cancelButton(rows()[0]).props.onClick()
    button(sheetOf(page, /^Cancel this job/).props.footer, 'Cancel job').props.onClick()
    expect(cancel).toHaveBeenCalledWith('j0')
  })

  it('cancels a job that has not started at once', () => {
    const cancel = vi.fn(async () => null)
    useJobs.setState({ cancel } as any)
    cancelButton(queueRows([job(0, 'queued')]).rows()[0]).props.onClick()
    expect(cancel).toHaveBeenCalledWith('j0')
  })

  it('closes the question when the job finishes meanwhile', () => {
    const { page, rows } = queueRows([job(0, 'running')])
    cancelButton(rows()[0]).props.onClick()
    useJobs.setState({ jobs: [job(0, 'done')] })
    expect(sheetOf(page, /^Cancel this job/).props.open).toBe(false)
  })

  it('names the job of each button', () => {
    const rows = queueRows([job(0, 'running'), job(1, 'queued')]).rows()
    expect(rows.map((r) => cancelButton(r).props.label)).toEqual(['Cancel job #1', 'Cancel job #2'])
  })
})

describe('S5: the computer that cannot be reached', () => {
  it('says so once, and not in the first person', () => {
    useLink.setState({ state: { kind: 'connecting', attempt: 2, error: "Can't reach Office." } } as any)
    const shown = text(mount(Connecting).draw())
    expect(shown.split("Can't reach Office")).toHaveLength(2)
    expect(shown).not.toContain('I keep trying')
    expect(shown).toContain('The app keeps trying.')
  })

  it('still shows another reason', () => {
    useLink.setState({ state: { kind: 'connecting', attempt: 2, error: 'The connection dropped.' } } as any)
    expect(text(mount(Connecting).draw())).toContain('The connection dropped.')
  })
})

describe('S6: progress bars', () => {
  it('have a name, and read 100% only when done', () => {
    const bar = ProgressBar({ value: 0.996, label: 'Download' } as any)
    expect(bar.props['aria-label']).toBe('Download')
    expect(bar.props['aria-valuenow']).toBe(99)
    expect(ProgressBar({ value: 1, label: 'x' } as any).props['aria-valuenow']).toBe(99)
    expect(ProgressBar({ value: 0.29, label: 'x' } as any).props['aria-valuenow']).toBe(29)
  })

  it('name the job in the Queue', () => {
    const [row] = queueRows([job(1, 'running')]).rows()
    expect(named(row, 'ProgressBar').props.label).toBe('Progress of job #2')
  })

  it('sending a photo does not read 100% early', () => {
    useCatalog.setState({ recipes: [recipe('v', 'text-to-video')] })
    useVideo.setState({ ready: true, uploading: 0.998, form: { mode: 'text', prompt: '', seconds: 5, gpu: 'both', loras: [], knots: '', adapter: '', seedMode: 'random', seed: 1, width: 1, height: 1, frames: 1, reference: null, lastSeed: null } } as any)
    expect(named(mount(Video).draw(), 'TabPage').props.bottom.props.busyText).toContain('99%')
  })
})

describe('S7, S8: state that was only seen', () => {
  it('the chosen look is pressed', () => {
    useApp.setState({ theme: 'light' })
    const tree = mount(Settings).draw()
    expect(button(tree, 'Light').props['aria-pressed']).toBe(true)
    expect(button(tree, 'Dark').props['aria-pressed']).toBe(false)
  })

  it('Filters says whether it is open', () => {
    const page = mount(Gallery)
    const toggle = (): any => elements(named(page.draw(), 'TabPage').props.actions).find((e) => e.props.label === 'Filters')
    expect(toggle().props['aria-expanded']).toBe(false)
    toggle().props.onClick()
    expect(toggle().props['aria-expanded']).toBe(true)
  })

  it('the typed fields of Add computer say so too, and its error is announced', () => {
    const page = mount(Computers)
    button(page.draw(), 'Add computer').props.onClick()
    const add = sub(page.draw(), 'AddComputer')
    expect(button(add.draw(), 'No camera').props['aria-expanded']).toBe(false)
    button(add.draw(), 'No camera').props.onClick()
    expect(button(add.draw(), 'No camera').props['aria-expanded']).toBe(true)
    button(add.draw(), 'Connect').props.onClick()
    expect(elements(add.draw()).find((e) => e.props.role === 'alert')?.props.className).toContain('text-danger-text')
  })
})

describe('S10: gallery tiles', () => {
  it('are told apart by prompt, kind and rating', () => {
    useGallery.setState({ items: [item(), item({ id: 'i2', kind: 'video', rating: 0, settings: { values: {}, loras: [], models: {} } }), item({ id: 'i3', rating: 1 })] } as any)
    const names = elements(mount(GalleryGrid, { store: useGallery, onOpen: () => undefined }).draw())
      .filter((e) => e.type === 'button')
      .map((e) => e.props['aria-label'])
    expect(names).toEqual([
      'Open Krea 2 Turbo, a lighthouse on a cliff at dusk, waves…, rated 3 stars',
      'Open clip, Krea 2 Turbo',
      'Open Krea 2 Turbo, a lighthouse on a cliff at dusk, waves…, rated 1 star'
    ])
  })
})

describe('S11: the picture picker', () => {
  it.each([
    [1, '1 picture'],
    [2, '2 pictures']
  ])('counts %i', (total, words) => {
    usePicker.setState({ total })
    useVideo.setState({ form: { mode: 'reference', reference: null } } as any)
    useCatalog.setState({ recipes: [recipe('v', 'reference-to-video')] })
    const page = mount(Video)
    useVideo.setState({ ready: true } as any)
    useVideo.setState({ form: { mode: 'reference', reference: null, prompt: '', seconds: 5, gpu: 'both', loras: [], knots: '', adapter: '', seedMode: 'random', seed: 1, width: 1, height: 1, frames: 1, lastSeed: null } } as any)
    const picker = sub(sub(page.draw(), 'StartFrameCard').draw(), 'GalleryPicker')
    expect(elements(picker.draw()).find((e) => e.props.full).props.description).toBe(words)
  })
})

describe('R1: Use these settings', () => {
  beforeEach(() => useCatalog.setState({ recipes: [recipe('r-t2i', 'text-to-image', { params: [{ key: 'prompt', label: 'Prompt', kind: 'text', default: '' }], modelSlots: [] })] }))
  const undo = (): any => t.toasts.filter((x) => x.opts?.action?.label === 'Undo').at(-1)
  const typed = (): any => ({ recipeId: 'r-t2i', variantId: 'int8', models: {}, values: { prompt: 'typed, not run yet' }, loras: [], seed: 1, seedMode: 'random', count: 1, gpu: 'both' })

  it('can be undone in Create, also after a second use', () => {
    useCreate.setState({ form: typed(), ready: true, note: 'old note', runCheck: async () => null } as any)
    useCreate.getState().applyItem(item())
    const second = item({ id: 'i2' })
    second.settings.values = { prompt: 'another' }
    useCreate.getState().applyItem(second)
    expect(useCreate.getState().form!.values.prompt).toBe('another')
    undo().opts.action.onClick()
    expect(useCreate.getState().form!.values.prompt).toBe('typed, not run yet')
    expect(useCreate.getState().note).toBe('old note')
  })

  it('keeps what was typed after the first use when it is used again', () => {
    useCreate.setState({ form: typed(), ready: true, runCheck: async () => null } as any)
    useCreate.getState().applyItem(item())
    useCreate.getState().setValue('prompt', 'edited afterwards')
    const second = item({ id: 'i2' })
    second.settings.values = { prompt: 'another' }
    useCreate.getState().applyItem(second)
    undo().opts.action.onClick()
    expect(useCreate.getState().form!.values.prompt).toBe('edited afterwards')
  })

  it('takes Undo away once the form is changed: it would lose that change', () => {
    useCreate.setState({ form: typed(), ready: true, runCheck: async () => null } as any)
    useCreate.getState().applyItem(item())
    t.dismissed.length = 0
    useCreate.setState({ note: null })
    expect(t.dismissed).toEqual([])
    useCreate.getState().setValue('prompt', 'edited afterwards')
    expect(t.dismissed).toEqual(['undo-create'])
    undo().opts.action.onClick() // pressed while it fades away
    expect(useCreate.getState().form!.values.prompt).toBe('edited afterwards')
  })

  it('leaves another computer alone', () => {
    useCreate.setState({ form: typed(), ready: true, runCheck: async () => null } as any)
    useCreate.getState().applyItem(item())
    const act = undo().opts.action
    useLink.setState({ currentId: 'other', computers: [PC, { ...PC, id: 'other' }] } as any)
    useCreate.setState({ form: { ...typed(), values: { prompt: 'on the other one' } } } as any)
    act.onClick()
    expect(useCreate.getState().form!.values.prompt).toBe('on the other one')
  })

  it('can be undone in Video', () => {
    useCatalog.setState({ recipes: [recipe('v', 'text-to-video', { modelSlots: [] })] })
    const form = { mode: 'text', prompt: 'typed, not run yet', seconds: 5, gpu: 'both', loras: [], knots: '', adapter: '', seedMode: 'random', seed: 1, width: 1, height: 1, frames: 1, reference: null, lastSeed: null }
    useVideo.setState({ form, ready: true, referencePreview: 'data:x', runCheck: async () => null } as any)
    const clip = item({ kind: 'video' })
    clip.settings.recipeId = 'v'
    useVideo.getState().applyItem(clip)
    expect(useVideo.getState().form!.prompt).not.toBe('typed, not run yet')
    undo().opts.action.onClick()
    expect(useVideo.getState().form!.prompt).toBe('typed, not run yet')
    expect(useVideo.getState().referencePreview).toBe('data:x')

    useVideo.getState().applyItem(clip)
    t.dismissed.length = 0
    useVideo.setState({ form: { ...useVideo.getState().form!, prompt: 'edited afterwards' } })
    expect(t.dismissed).toEqual(['undo-video'])
    undo().opts.action.onClick()
    expect(useVideo.getState().form!.prompt).toBe('edited afterwards')
  })
})

describe('M: text boxes and errors', () => {
  it('show focus 2px wide', () => {
    for (const box of [Input, Textarea]) expect((box as any).render({}, null).props.className).toContain('focus:ring-1')
    expect(Select({}).props.className).toContain('focus:ring-1')
  })
})

describe('M: a sheet that closes', () => {
  it('gives the focus back to what opened it', () => {
    const opener = { isConnected: true, focus: vi.fn() }
    const content = elements(mount(Sheet, { open: true, onOpenChange: () => undefined, title: 'x' }).draw()).find((e) => e.props.className?.startsWith?.('sheet'))
    ;(document as any).activeElement = opener
    content.props.onOpenAutoFocus?.({ preventDefault: () => undefined })
    const closing = { preventDefault: vi.fn() }
    content.props.onCloseAutoFocus?.(closing)
    expect(closing.preventDefault).toHaveBeenCalled()
    expect(opener.focus).toHaveBeenCalled()
  })
})
