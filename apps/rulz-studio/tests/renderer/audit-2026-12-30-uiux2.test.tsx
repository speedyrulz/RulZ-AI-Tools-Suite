// Fixes of the second interface audit (2026-12-30), found by rendering the screens: words under 4.5:1, a mask or a typed
// form lost without a question, focus dropped on the page body, internal ids shown as labels, unnamed progress bars.
import { act, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MaskBuffer } from '@renderer/components/edit/maskBuffer'
import { MaskPainter } from '@renderer/components/edit/MaskPainter'
import { EditLoraStack } from '@renderer/components/edit/EditPanels'
import { SourceCard } from '@renderer/components/edit/TabSettings'
import { LookDialogs } from '@renderer/components/create/LookDialogs'
import { LooksBar } from '@renderer/components/create/LooksBar'
import { LoraStack } from '@renderer/components/create/LoraStack'
import { LivePreview } from '@renderer/components/create/PreviewPane'
import { Actions, DetailDialog, RatingStars } from '@renderer/components/gallery/Detail'
import { StatusView, type StatusHandlers } from '@renderer/components/rental/StatusCard'
import { BasePanel } from '@renderer/components/test/BasePanel'
import { LikenessRow } from '@renderer/components/test/LikenessRow'
import { Badge, ConfirmDialog, Input, ProgressBar, Select, StatusChip, Textarea } from '@renderer/components/ui'
import { VideoLoraStack } from '@renderer/components/video/VideoPanels'
import { fakeRef } from '@renderer/dev/fakeStudio'
import { QueuePage } from '@renderer/pages/QueuePage'
import { SettingsPage } from '@renderer/pages/SettingsPage'
import { WorkflowsPage } from '@renderer/pages/WorkflowsPage'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { resetEditModule, setMaskExporter, useEdit } from '@renderer/stores/edit'
import { startEvents } from '@renderer/stores/events'
import { useGallery } from '@renderer/stores/gallery'
import { useJobs } from '@renderer/stores/jobs'
import { useLikeness } from '@renderer/stores/likeness'
import { usePresets } from '@renderer/stores/presets'
import { useRental } from '@renderer/stores/rental'
import { useTests } from '@renderer/stores/tests'
import { useVideo } from '@renderer/stores/video'
import { useWorkflows } from '@renderer/stores/workflows'
import { focused, miniDom, MiniNode } from './miniDom'
import { boot, teardown, type Harness } from './helpers'

vi.mock('@radix-ui/react-tooltip', () => {
  const pass = ({ children }: { children?: ReactNode }): ReactNode => children
  return { Root: pass, Trigger: pass, Portal: () => null, Content: () => null, Provider: pass }
})
/** Radix's dialog as far as the focus goes: the window takes the focus when nothing in it has it already (a field with
 *  autoFocus keeps it), and once it is gone Radix asks onCloseAutoFocus where the focus should go. */
vi.mock('@radix-ui/react-dialog', async () => {
  const { createContext, createElement: h, useContext, useEffect, useRef } = await import('react')
  type Key = { key: string; stopPropagation: () => void }
  type P = { children?: ReactNode; open?: boolean; onOpenChange?: (o: boolean) => void; onCloseAutoFocus?: (e: unknown) => void; onKeyDown?: (e: Key) => void }
  const Ctx = createContext<P>({})
  const Content = ({ children, onCloseAutoFocus, onKeyDown }: P): ReactNode => {
    const { onOpenChange } = useContext(Ctx)
    const el = useRef<{ focus: () => void; contains: (n: unknown) => boolean }>(null)
    useEffect(() => {
      if (!el.current?.contains(document.activeElement)) el.current?.focus()
      return () => void setTimeout(() => onCloseAutoFocus?.({ preventDefault: () => undefined }), 0)
    }, [])
    const keys = (e: Key): void => {
      if (e.key !== 'Escape') return onKeyDown?.(e)
      e.stopPropagation()
      onOpenChange?.(false)
    }
    return h('div', { ref: el, role: 'dialog', onKeyDown: keys } as never, children)
  }
  const plain = ({ children }: P): ReactNode => h('div', null, children)
  return {
    Root: (p: P) => (p.open ? h(Ctx.Provider, { value: p }, p.children) : null),
    Portal: ({ children }: P) => children,
    Overlay: () => null,
    Title: plain,
    Description: plain,
    Close: () => null,
    Content
  }
})

const keyListeners = new Set<(e: unknown) => void>()
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('HTMLFormElement', class {})
vi.stubGlobal('window', {
  addEventListener: (type: string, f: (e: unknown) => void) => type === 'keydown' && keyListeners.add(f),
  removeEventListener: (type: string, f: (e: unknown) => void) => type === 'keydown' && keyListeners.delete(f),
  clearTimeout,
  setTimeout
})
vi.stubGlobal('requestAnimationFrame', () => 0)
vi.stubGlobal('cancelAnimationFrame', () => undefined)
vi.stubGlobal('getComputedStyle', () => ({ getPropertyValue: () => '#ed000d' }))
Object.assign(MiniNode.prototype, { getContext: () => null })

let h: Harness
let box: MiniNode
let root: Root
let stopEvents: () => void = () => undefined
const show = (ui: ReactNode): Promise<void> => act(async () => root.render(ui))
const go = async (what: () => unknown): Promise<void> => {
  await act(async () => void what())
  await act(async () => new Promise((r) => setTimeout(r, 5)))
}
const buttons = (text: string): MiniNode[] => box.all((n) => n.nodeName === 'BUTTON' && (n.getAttribute('aria-label') === text || n.textContent === text))
const press = async (b: MiniNode | undefined, what: string): Promise<void> => {
  if (!b) throw new Error(`No button "${what}"`)
  b.focus()
  await go(() => b.click())
}
const click = (label: string): Promise<void> => press(box.button(label), label)
const named = (label: string): MiniNode => box.querySelectorAll(`[aria-label="${label}"]`)[0]
const type = (label: string, value: string): Promise<void> => go(() => named(label).props.onChange({ target: { value } }))
const esc = (): Promise<void> => go(() => box.querySelectorAll('[role="dialog"]').at(-1)!.press('Escape'))
const dialogs = (): number => box.querySelectorAll('[role="dialog"]').length
const text = (): string => box.textContent
const QUESTION = 'Discard your changes?'

async function start(o: Parameters<typeof boot>[0] = {}): Promise<void> {
  stopEvents()
  teardown()
  h = await boot(o)
  stopEvents = startEvents()
}

beforeEach(async () => {
  keyListeners.clear()
  h = await boot()
  stopEvents = startEvents()
  useEdit.setState(useEdit.getInitialState(), true)
  useWorkflows.setState(useWorkflows.getInitialState(), true)
  resetEditModule()
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
})
afterEach(async () => {
  await act(async () => root.unmount())
  stopEvents()
  stopEvents = () => undefined
  setMaskExporter(null)
  resetEditModule()
  teardown()
})

// ---------------------------------------------------------------------------------------------
// Colours (their contrast is measured in ../audit-2026-12-30-uiux2.test.ts)
// ---------------------------------------------------------------------------------------------
describe('green status words', () => {
  it('take the text colour on a badge and on a chip', async () => {
    await show(
      <>
        <Badge tone="ok">Done</Badge>
        <StatusChip tone="ok" label="Online" />
      </>
    )
    const colored = box.all((n) => n.nodeType === 1 && /(^| )text-ok/.test(n.getAttribute('class') ?? '') && n.nodeName !== 'SVG')
    // the badge and the chip's word both take the text colour; the chip's icon keeps the plain green
    expect(colored.map((n) => n.textContent)).toEqual(['Done', 'Online'])
    for (const n of colored) expect(n.getAttribute('class')).toMatch(/(^| )text-ok-text( |$)/)
  })
})

// ---------------------------------------------------------------------------------------------
// Forms and dialogs
// ---------------------------------------------------------------------------------------------
describe('adding a server', () => {
  const addServer = (): MiniNode => buttons('Add server')[0]

  it('says how an address looks while it is not one', async () => {
    await show(<SettingsPage />)
    await press(addServer(), 'Add server')
    expect(text()).not.toContain('Use an address like')
    await type('Server name', 'Other PC')
    await type('Server address', '127.0.0.1:8190')
    expect(text()).toContain('Use an address like http://127.0.0.1:8188')
    await type('Server address', 'http://127.0.0.1:8190')
    expect(text()).not.toContain('Use an address like')
  })

  it('puts the focus in the name box, and back on the button after Cancel', async () => {
    await show(<SettingsPage />)
    await press(addServer(), 'Add server')
    expect(focused()).toBe(named('Server name'))
    await click('Cancel')
    expect(focused()).toBe(addServer())
  })
})

describe('the Save look window', () => {
  const open = async (): Promise<void> => {
    await show(<LookDialogs />)
    await go(() => usePresets.getState().setSaveOpen(true))
  }

  it('starts in the name box', async () => {
    await open()
    expect(focused()).toBe(named('Look name'))
  })

  it('closes without a question when nothing was typed', async () => {
    await open()
    await esc()
    expect(dialogs()).toBe(0)
  })

  it('asks before Esc or Cancel throws typed text away', async () => {
    await open()
    await type('Look name', 'My look')
    await esc()
    expect(text()).toContain(QUESTION)
    expect(focused()).toBe(box.button('Keep editing'))
    await esc()
    expect(text()).not.toContain(QUESTION)
    expect(named('Look name').getAttribute('value') ?? (named('Look name') as unknown as { value: string }).value).toBe('My look')
    await click('Cancel')
    expect(text()).toContain(QUESTION)
    await click('Discard')
    expect(dialogs()).toBe(0)
  })

  it('Enter in the name box saves, and saving does not ask', async () => {
    await open()
    await type('Look name', 'My look')
    const form = box.all((n) => n.nodeName === 'FORM')[0]
    expect(form, 'the name box is in a form').toBeDefined()
    expect(box.button('Save look')!.getAttribute('type')).toBe('submit')
    await go(() => form.props.onSubmit({ preventDefault: () => undefined }))
    expect(usePresets.getState().looks.map((l) => l.name)).toEqual(['My look'])
    expect(dialogs()).toBe(0)
  })
})

describe('a focused text box', () => {
  // no layout here: the classes are all there is to check (measured in a browser: 1px border plus 1px ring, no shift)
  it('gets a 2px accent mark, not only another 1px border colour', async () => {
    await show(
      <>
        <Input />
        <Textarea />
        <Select />
      </>
    )
    const fields = box.all((n) => ['INPUT', 'TEXTAREA', 'SELECT'].includes(n.nodeName))
    expect(fields).toHaveLength(3)
    for (const f of fields) expect(f.getAttribute('class')).toContain('focus:ring-1 focus:ring-accent')
  })
})

describe('saving the first look', () => {
  it('gives the focus back to Save look, which is not a new button by then', async () => {
    await show(
      <>
        <LooksBar />
        <LookDialogs />
      </>
    )
    await click('Save look')
    await type('Look name', 'My look')
    await go(() => box.all((n) => n.nodeName === 'FORM')[0].props.onSubmit({ preventDefault: () => undefined }))
    expect(usePresets.getState().looks).toHaveLength(1)
    expect(focused()).toBe(box.button('Save look'))
  })
})

describe('a question box', () => {
  it('starts on the button that changes nothing', async () => {
    await show(
      <ConfirmDialog open onOpenChange={() => undefined} title="Sure?" confirmLabel="Remove" cancelLabel="Keep it" danger onConfirm={() => undefined}>
        Text
      </ConfirmDialog>
    )
    expect(focused()).toBe(box.button('Keep it'))
  })
})

// ---------------------------------------------------------------------------------------------
// The mask
// ---------------------------------------------------------------------------------------------
const picture = (ref: string) => ({ ref: fakeRef(ref), kind: 'image' as const, width: 64, height: 64, bytes: 1 })
const OTHER = picture('ee')

async function paintedMask(): Promise<MaskBuffer> {
  useEdit.getState().setSource(picture('aa'))
  useEdit.setState({ tab: 'inpaint' })
  const mask = useEdit.getState().mask!
  mask.beginStroke()
  mask.line(10, 10, 20, 20, 5, false)
  mask.endStroke()
  useEdit.getState().markMask()
  return mask
}

describe('a painted mask and another picture', () => {
  const open = (): Promise<void> => click('Open a picture...')

  it('asks first; Keep editing keeps the picture and the mask', async () => {
    const mask = await paintedMask()
    h.fake.fake.state.nextPick = OTHER
    await show(<SourceCard />)
    await open()
    expect(text()).toContain(QUESTION)
    expect(text()).toContain('mask')
    await click('Keep editing')
    expect(useEdit.getState().source!.ref).toBe(fakeRef('aa'))
    expect(useEdit.getState().mask).toBe(mask)
    await open()
    await click('Discard')
    expect(useEdit.getState().source!.ref).toBe(OTHER.ref)
    expect(useEdit.getState().maskPainted).toBe(false)
  })

  it('does not ask without a mask, or for the same picture', async () => {
    await paintedMask()
    h.fake.fake.state.nextPick = picture('aa')
    await show(<SourceCard />)
    await open()
    expect(dialogs()).toBe(0)
    useEdit.setState({ maskPainted: false })
    h.fake.fake.state.nextPick = OTHER
    await open()
    expect(dialogs()).toBe(0)
    expect(useEdit.getState().source!.ref).toBe(OTHER.ref)
  })

  it('does not ask for a mask that was sent and not painted on since', async () => {
    const mask = await paintedMask()
    setMaskExporter(async () => new Uint8Array([1]))
    useEdit.getState().ensureRecipe()
    expect(await useEdit.getState().start(), h.errors.join()).toBe(true)
    h.fake.fake.state.nextPick = OTHER
    await show(<SourceCard />)
    await open()
    expect(dialogs()).toBe(0)
    expect(useEdit.getState().source!.ref).toBe(OTHER.ref)
    expect(mask).not.toBe(useEdit.getState().mask)
    // the old mask (its pixels and undo steps) is not held on to
    expect(useEdit.getState().maskSent).toBeNull()
  })

  it('forgets a mask that was sent once another picture is open', async () => {
    await paintedMask()
    setMaskExporter(async () => new Uint8Array([1]))
    useEdit.getState().ensureRecipe()
    const submit = h.fake.queue.submit
    h.fake.queue.submit = async (request) => {
      useEdit.getState().setSource(OTHER) // the picture changes while the job is on its way
      return submit(request)
    }
    expect(await useEdit.getState().start(), h.errors.join()).toBe(true)
    expect(useEdit.getState().maskSent).toBeNull()
  })

  it('asks from the Gallery too', async () => {
    const mask = await paintedMask()
    await useGallery.getState().load()
    const item = useGallery.getState().items.find((i) => i.kind === 'image' && !i.settings.workflow)!
    await show(<Actions item={item} onClose={() => undefined} />)
    await click('Edit')
    await click('Inpaint')
    expect(text()).toContain(QUESTION)
    await click('Keep editing')
    expect(useEdit.getState().mask).toBe(mask)
    expect(useEdit.getState().source!.ref).toBe(fakeRef('aa'))
  })

  it('Ctrl+Z behind a dialog leaves the mask alone', async () => {
    const mask = await paintedMask()
    await show(
      <>
        <MaskPainter />
        <ConfirmDialog open onOpenChange={() => undefined} title="Sure?" confirmLabel="Yes" onConfirm={() => undefined}>
          Text
        </ConfirmDialog>
      </>
    )
    // the mini document has no selector lists: answer dialogOpen's own query
    const doc = document as unknown as { querySelector: (s: string) => unknown }
    doc.querySelector = () => box.querySelectorAll('[role="dialog"]')[0] ?? null
    const z = (): Promise<void> => go(() => keyListeners.forEach((f) => f({ ctrlKey: true, shiftKey: false, key: 'z', target: null, preventDefault: () => undefined })))
    await z()
    expect(mask.isEmpty()).toBe(false)
    doc.querySelector = () => null
    await z()
    expect(mask.isEmpty()).toBe(true)
  })
})

// ---------------------------------------------------------------------------------------------
// Focus
// ---------------------------------------------------------------------------------------------
describe('removing a LoRA', () => {
  const stacks: [string, () => ReactNode, () => void][] = [
    ['Create', () => <LoraStack />, () => useCreate.getState().addLora(useCatalog.getState().loras[0])],
    ['Edit', () => <EditLoraStack />, () => useEdit.getState().addLora(useCatalog.getState().loras[0])],
    ['Video', () => <VideoLoraStack />, () => useVideo.getState().addLora(useCatalog.getState().loras[0])]
  ]
  for (const [page, ui, add] of stacks) {
    it(`leaves the focus on Add LoRA (${page})`, async () => {
      add()
      await show(ui())
      await click('Remove LoRA')
      expect(box.button('Remove LoRA')).toBeUndefined()
      expect(focused()).toBe(box.button('Add LoRA'))
    })
  }
})

describe('the Queue page', () => {
  it('after Cancel on a picture the focus is on its Retry', async () => {
    await show(<QueuePage />)
    await click('Cancel picture 1')
    expect(box.button('Cancel picture 1')?.textContent).not.toBe('Cancel')
    expect(focused()?.getAttribute('aria-label')).toBe('Retry: picture 1')
  })

  it('after Cancel batch the focus stays in that batch', async () => {
    await show(<QueuePage />)
    await click('Cancel batch')
    expect(focused()?.getAttribute('aria-label')).toBe('Retry cancelled: jobs of this batch')
  })

  it('after Clear finished and after Cancel all the focus is on the jobs heading', async () => {
    await show(<QueuePage />)
    const heading = (): MiniNode => box.all((n) => n.nodeName === 'H2' && n.textContent.includes('jobs'))[0]
    await click('Cancel all')
    await click('Cancel all jobs')
    expect(focused()).toBe(heading())
    await click('Clear finished')
    expect(useJobs.getState().jobs).toEqual([])
    expect(focused()).toBe(heading())
  })

  it('names each progress bar after its picture', async () => {
    await show(<QueuePage />)
    const bars = box.querySelectorAll('[role="progressbar"]')
    expect(bars.length).toBeGreaterThan(0)
    for (const bar of bars) expect(bar.getAttribute('aria-label')).toMatch(/^Picture \d+ progress$/)
  })
})

describe('the Workflows page', () => {
  it('names the progress bar of a run as the line above it does', async () => {
    const job = useJobs.getState().jobs[0]
    await show(<LivePreview batchId={job.batchId} noun="Run" />)
    expect(box.querySelectorAll('[role="progressbar"]')[0].getAttribute('aria-label')).toMatch(/^Run \d+ progress$/)
  })

  it('moves the focus to Back when a workflow opens, and to its row again on Back', async () => {
    await show(<WorkflowsPage />)
    await go(() => undefined)
    const row = (): MiniNode => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.includes('Harbour at dusk'))[0]
    await press(row(), 'Harbour at dusk')
    await go(() => undefined)
    expect(useWorkflows.getState().open).not.toBeNull()
    expect(focused()).toBe(box.button('Back'))
    await click('Back')
    expect(focused()).toBe(row())
  })

  it('leaves the focus alone when the page is only shown again', async () => {
    await show(<WorkflowsPage />)
    await go(() => undefined)
    await go(() => useWorkflows.getState().openWorkflow(useWorkflows.getState().list.entries[0].path))
    await show(null)
    await show(<WorkflowsPage />)
    expect(focused()).toBeNull()
  })
})

// ---------------------------------------------------------------------------------------------
// Words and names
// ---------------------------------------------------------------------------------------------
describe('model rows', () => {
  const item = async () => {
    await useGallery.getState().load()
    return useGallery.getState().items.find((i) => i.kind === 'image' && !i.settings.workflow && Object.keys(i.settings.models).length > 0)!
  }

  it('the Gallery detail window names the models in words', async () => {
    const it_ = await item()
    await show(<DetailDialog />)
    await go(() => useGallery.getState().openDetail(it_.id))
    expect(text()).toContain('Diffusion model: ')
    expect(text()).not.toContain('textEncoder:')
    expect(text()).not.toContain('diffusion:')
  })

  it('so does the Test page', async () => {
    const it_ = await item()
    useTests.getState().openWithItem(it_)
    await show(<BasePanel />)
    expect(text()).toContain('Diffusion model: ')
    expect(text()).not.toContain('textEncoder:')
  })
})

describe('the rating stars', () => {
  it('are buttons that are pressed or not, not radios whose arrows do nothing', async () => {
    await show(<RatingStars value={3} onChange={() => undefined} />)
    expect(box.querySelectorAll('[role="radio"]')).toHaveLength(0)
    expect(box.querySelectorAll('[role="radiogroup"]')).toHaveLength(0)
    expect(box.querySelectorAll('[aria-pressed="true"]').map((n) => n.getAttribute('aria-label'))).toEqual(['3 stars'])
    expect(box.querySelectorAll('[role="group"]')[0].getAttribute('aria-label')).toBe('Rating')
  })
})

describe('a rent that was not found', () => {
  const noop = (): void => {}
  const handlers: StatusHandlers = {
    stop: noop, destroy: noop, start: noop, retry: noop, forget: noop, limits: noop, models: noop, ignore: noop, openVast: noop, log: noop, checkAgain: noop, dismiss: noop
  }
  it('says so once, and still says that it may be costing money', async () => {
    await start({ rental: 'unresolved' })
    const r = { ...useRental.getState().state!.rental!, label: 'rulz-1', error: 'No rental named rulz-1 was found in 10 minutes, but one may still exist.' }
    await show(<StatusView r={r} now={Date.now()} busy={null} actionError={null} handlers={handlers} />)
    expect(text().split('rulz-1')).toHaveLength(2)
    expect(text()).toContain('costing money')
    await show(<StatusView r={{ ...r, error: null }} now={Date.now()} busy={null} actionError={null} handlers={handlers} />)
    expect(text()).toContain('found nothing named rulz-1')
  })
})

describe('progress', () => {
  it('does not read 100% before it is done', async () => {
    await show(<ProgressBar value={0.997} label="Scoring progress" />)
    const bar = box.querySelectorAll('[role="progressbar"]')[0]
    expect(bar.getAttribute('aria-valuenow')).toBe('99')
    expect(bar.getAttribute('aria-label')).toBe('Scoring progress')
    await show(<ProgressBar value={1} label="Scoring progress" />)
    expect(box.querySelectorAll('[role="progressbar"]')[0].getAttribute('aria-valuenow')).toBe('100')
    await show(<ProgressBar value={0.29} label="Scoring progress" />)
    expect(box.querySelectorAll('[role="progressbar"]')[0].getAttribute('aria-valuenow')).toBe('29')
  })

  it('a score that is nearly done reads 99%', async () => {
    const id = 'test-1'
    useLikeness.setState({ records: { [id]: { testId: id, phase: 'scoring', progress: 0.999 } as never } })
    await show(<LikenessRow status={{ run: { id, spec: { name: 'Grid' }, cells: [] }, cells: [] } as never} />)
    expect(text()).toContain('99%')
    expect(text()).not.toContain('100%')
  })
})
