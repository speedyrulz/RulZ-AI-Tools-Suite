// Fixes of the second interface audit (2026-12-30): names for screen readers, progress of a running job, quiet texts on an
// untouched form, reasons on screen for buttons that are off, where the focus goes when a list row goes, and colours.
// Needs DOM types, so it is typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { act, createElement, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { QueueEntry } from '../src/shared/queue'
import { miniDom, type MiniNode } from './miniDom'

vi.setConfig({ testTimeout: 30_000 })
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), info: vi.fn() } }))
vi.mock('@radix-ui/react-tooltip', () => {
  const pass = ({ children }: { children?: ReactNode }): ReactNode => children
  return { Root: pass, Trigger: pass, Portal: () => null, Content: () => null, Provider: pass }
})

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('HTMLFormElement', class {})
vi.stubGlobal('window', {
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  clearTimeout,
  setTimeout,
  rulz: { invoke: async () => ({ favorites: [], ignored: [], error: null }), on: () => () => undefined }
})

let box: MiniNode
let root: Root
const show = (ui: ReactNode): Promise<void> => act(async () => root.render(ui))
const all = (name: string): MiniNode[] => box.all((n) => n.nodeName === name)
const buttonNames = (): string[] => all('BUTTON').map((b) => b.getAttribute('aria-label') ?? b.textContent)

beforeEach(async () => {
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
})
afterEach(() => act(async () => root.unmount()))

describe('progress of a running job', () => {
  it('is rounded down and never says 100', async () => {
    const { runningPercent } = await import('../src/renderer/src/lib/format')
    expect([0, 0.29, 0.499, 0.996, 1].map(runningPercent)).toEqual([0, 29, 49, 99, 99])
    const { LayerProgress } = await import('../src/renderer/src/components/loraMerge/LayerProgress')
    await show(createElement(LayerProgress, { progress: { done: 399, total: 400 } }))
    expect(box.all((n) => n.getAttribute('role') === 'progressbar')[0].getAttribute('aria-valuenow')).toBe('99')
  })
})

describe('names for screen readers', () => {
  it('the model picker says which file is picked', async () => {
    const { ModelSelect } = await import('../src/renderer/src/components/merge/controls')
    const props = { options: ['flux/base.safetensors'], onChange: () => undefined, placeholder: 'Choose', label: 'Model A' }
    await show(createElement(ModelSelect, { ...props, value: 'flux/base.safetensors' }))
    expect(buttonNames()).toEqual(['Model A: flux/base.safetensors'])
    await show(createElement(ModelSelect, { ...props, value: '' }))
    expect(buttonNames()).toEqual(['Model A: none chosen'])
  })

  it('the range of the first setting of a sweep', async () => {
    const { AxisValuesEditor } = await import('../src/renderer/src/components/grid/AxisEditor')
    await show(createElement(AxisValuesEditor, { side: 'x', kind: 'ratio' }))
    expect(all('INPUT').map((n) => n.getAttribute('aria-label'))).toEqual(['From', 'To', 'Steps', 'Values'])
  })

  it('the buttons and the position of a queue row name their job', async () => {
    const { QueueRow } = await import('../src/renderer/src/components/queue/QueueRows')
    const entry = { id: 'q1', kind: 'merge', title: 'fox mix', status: 'error', jobId: null, error: 'x', note: null, recipe: { a: 'a', b: 'b', loras: [], mode: 'weighted' } } as unknown as QueueEntry
    await show(createElement(QueueRow, { entry, entries: [entry] }))
    expect(buttonNames()).toEqual(['Try again, fox mix', 'Remove fox mix'])
    // The words are in the page, not in a label on a plain span (which is not read).
    expect(box.textContent).toContain('Ended')
    expect(all('SPAN').filter((s) => s.getAttribute('aria-label') !== null)).toEqual([])
  })

  it('the buttons of the machine lists name their machine', async () => {
    const { IgnoredMachinesCard } = await import('../src/renderer/src/components/settings/IgnoredMachinesCard')
    const { useMachines } = await import('../src/renderer/src/stores/ignored')
    const machine = (machineId: number) => ({ machineId, gpu: '', dph: null, added: '2026-12-01', app: '', note: '' })
    useMachines.setState({ list: { favorites: [machine(11)], ignored: [machine(22)], error: null } as never, load: async () => undefined })
    await show(createElement(IgnoredMachinesCard))
    expect(buttonNames()).toEqual(['Remove favorite machine 11', 'Un-ignore machine 22'])
  })
})

describe('an untouched form', () => {
  it('Quantize asks for a name instead of naming bad characters', async () => {
    const { QuickCard } = await import('../src/renderer/src/components/quant/QuickCard')
    await show(createElement(QuickCard))
    expect(box.textContent).toContain('Type a name for the new file, or pick a source to get one filled in.')
    expect(box.textContent).not.toContain('Use letters, digits')
  })

  it.each(['MeasureCards CalibrationCard', 'VerifyCards VerifySettingsCard'])('%s shows no red line before a prompt is typed', async (which) => {
    const card =
      which.startsWith('Measure')
        ? (await import('../src/renderer/src/components/quant/MeasureCards')).CalibrationCard
        : (await import('../src/renderer/src/components/quant/VerifyCards')).VerifySettingsCard
    await show(createElement(card))
    expect(box.textContent).toContain('Type a prompt to start.')
    expect(box.textContent).not.toContain('Fill in every prompt')
  })
})

describe('buttons that are off on the Results page', () => {
  it('get a line for each reason', async () => {
    const { offNotes } = await import('../src/renderer/src/lib/results')
    expect(
      offNotes([
        ['Zoom in', 'Pick exactly one cell'],
        ['Add to this sweep', null],
        ['Save this mix', 'Pick exactly one cell']
      ])
    ).toEqual(['Zoom in and Save this mix are off: Pick exactly one cell.'])
    expect(offNotes([['Save grid image', 'Turn off Starred only.']])).toEqual(['Save grid image is off: Turn off Starred only.'])
  })
})

describe('the focus after a row moved or went', () => {
  const rows = [
    { key: 'a', acts: ['down', 'remove'] },
    { key: 'b', acts: ['up', 'remove'] }
  ]
  it('stays with the moved row, on the other arrow at the end of the list', async () => {
    const { rowFocusTarget } = await import('../src/renderer/src/lib/rowFocus')
    expect(rowFocusTarget(rows, { key: 'b', index: 0, act: 'down' })).toEqual({ row: 1, act: 'up' })
  })
  it('goes to the row that took the place of a removed one', async () => {
    const { rowFocusTarget } = await import('../src/renderer/src/lib/rowFocus')
    expect(rowFocusTarget(rows, { key: 'gone', index: 0, act: 'remove' })).toEqual({ row: 0, act: 'remove' })
    expect(rowFocusTarget(rows, { key: 'gone', index: 2, act: 'remove' })).toEqual({ row: 1, act: 'remove' })
    expect(rowFocusTarget([], { key: 'gone', index: 0, act: 'remove' })).toBeNull()
  })
})

describe('colours (design guide, text 4.5:1)', () => {
  it('the words of an ok badge and status use that colour', async () => {
    const { Badge, StatusChip } = await import('../src/renderer/src/components/ui')
    await show(createElement('div', null, createElement(Badge, { tone: 'ok', children: 'found' }), createElement(StatusChip, { tone: 'ok', label: 'Done' })))
    const classes = all('SPAN').map((s) => s.getAttribute('class') ?? '')
    expect(classes).toHaveLength(2)
    for (const c of classes) expect(c).toContain('text-ok-text')
  })
})
