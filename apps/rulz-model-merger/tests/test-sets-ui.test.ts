import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridTemplateInfo } from '@shared/grid'
import type { TestSet } from '@shared/testSets'
import { testSetContent, testSetFormProblem, testSetMessage, testSetReasons, type TestSetForm } from '../src/renderer/src/lib/testSets'

const template = (over: Partial<GridTemplateInfo> = {}): GridTemplateInfo => ({
  path: 'C:\\w\\flow.json',
  name: 'flow.json',
  error: null,
  warnings: [],
  modelLoader: { id: '1', classType: 'UNETLoader' },
  promptInput: { id: '2', input: 'text', classType: 'CLIPTextEncode' },
  seedInputs: [],
  imageOutputs: ['9'],
  defaultPrompt: 'the workflow prompt',
  ...over
})
const form = (over: Partial<TestSetForm> = {}): TestSetForm => ({ template: template(), loadingTemplate: false, rowKind: 'prompts', prompts: [' a ', ''], seed: 7, seeds: [1, 2], ...over })
const testSet = (over: Partial<TestSet> = {}): TestSet => ({ id: 's1', name: 'Faces', workflowPath: 'C:\\w\\set.json', rowKind: 'prompts', prompts: ['x', 'y'], seed: 11, seeds: [3, 4], workflowSha256: 'h', ...over })

describe('what a test set takes from the form', () => {
  it('keeps the active prompts and both seeds', () => {
    expect(testSetContent(form())).toEqual({ workflowPath: 'C:\\w\\flow.json', rowKind: 'prompts', prompts: ['a'], seed: 7, seeds: [1, 2] })
    // Seeds that prompt rows do not use and that would not pass are left out.
    expect(testSetContent(form({ seeds: [1, 1] })).seeds).toEqual([])
  })
  it('keeps one prompt for seed rows', () => {
    expect(testSetContent(form({ rowKind: 'seeds', prompts: [' p ', 'q'] }))).toMatchObject({ prompts: ['p'], seeds: [1, 2] })
  })
  it('needs valid rows and a workflow without an error', () => {
    expect(testSetFormProblem(form())).toBeNull()
    expect(testSetFormProblem(form({ template: null }))).toBe('Choose a workflow first.')
    expect(testSetFormProblem(form({ template: template({ error: 'bad' }) }))).toContain('problem')
    expect(testSetFormProblem(form({ loadingTemplate: true }))).toContain('loading')
    expect(testSetFormProblem(form({ prompts: [''] }))).toBe('Write at least one prompt.')
    expect(testSetFormProblem(form({ rowKind: 'seeds', seeds: [1, 1] }))).toBe('Every seed must be different.')
  })
})

describe('why a button is off', () => {
  const state = { count: 1, selected: true, locked: null, busy: false }
  it('turns all on for a good form and a chosen set', () => {
    expect(testSetReasons(form(), state)).toEqual({ load: null, saveAs: null, update: null, rename: null, delete: null })
  })
  it('gives each blocked button its reason', () => {
    const none = testSetReasons(form({ template: null }), { ...state, count: 0, selected: false })
    expect(none.load).toBe('No test sets are saved yet.')
    expect(none.saveAs).toBe('Choose a workflow first.')
    expect(testSetReasons(form(), { ...state, selected: false }).delete).toBe('Choose a test set.')
    // A bad form blocks saving only.
    expect(testSetReasons(form({ prompts: [''] }), state)).toMatchObject({ load: null, update: 'Write at least one prompt.', rename: null })
    expect(testSetReasons(form(), { ...state, count: 50 }).saveAs).toContain('Delete one first')
    expect(Object.values(testSetReasons(form(), { ...state, locked: 'newer' }))).toEqual(Array(5).fill('newer'))
  })
})

describe('the message after Load', () => {
  it('asks for a workflow until one is chosen, and reports a changed one only while it is shown', () => {
    const missing = { workflow: 'missing' as const, path: 'C:\\w\\set.json' }
    expect(testSetMessage(missing, null)).toContain('Choose a workflow.')
    expect(testSetMessage(missing, template())).toBeNull()
    const changed = { workflow: 'changed' as const, path: 'C:\\w\\flow.json' }
    expect(testSetMessage(changed, template())).toBe('The workflow changed since this set was saved.')
    expect(testSetMessage(changed, template({ path: 'C:\\w\\other.json' }))).toBeNull()
    expect(testSetMessage(null, null)).toBeNull()
  })
})

const GRID_STORE = '../src/renderer/src/stores/grid'
const MERGE_STORE = '../src/renderer/src/stores/merge'
const SET_STORE = '../src/renderer/src/stores/testSets'

describe('test set store', () => {
  const invoke = vi.fn()
  let remembered: string | null = null
  let sets: TestSet[] = []
  let workflow: 'same' | 'changed' | 'missing' = 'same'
  let loadTemplate: (path: string) => unknown

  beforeEach(() => {
    vi.resetModules()
    invoke.mockReset()
    remembered = 'C:\\w\\old.json'
    sets = [testSet()]
    workflow = 'same'
    loadTemplate = (path) => template({ path })
    ;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke, on: () => () => undefined }, setTimeout, clearTimeout }
    ;(globalThis as unknown as { localStorage: unknown }).localStorage = {
      getItem: () => remembered,
      setItem: (k: string, v: string) => void (k.includes('emplate') && (remembered = v)),
      removeItem: (k: string) => void (k.includes('emplate') && (remembered = null))
    }
    invoke.mockImplementation(async (ch: string, a: unknown, b: unknown) => {
      if (ch === 'testSets:list') return { sets, notice: null, locked: null }
      if (ch === 'testSets:open') return { set: sets.find((s) => s.id === a), workflow }
      if (ch === 'testSets:save') return { sets: (sets = [...sets, { ...testSet(), ...(b as object), id: 's2', name: (a as string).trim() }]), notice: null, locked: null }
      if (ch === 'testSets:delete') return { sets: (sets = []), notice: null, locked: null }
      if (ch === 'grid:loadTemplate') return loadTemplate(a as string)
      throw new Error(`unexpected ${ch}`)
    })
  })

  const fresh = async () => {
    const { useGrid } = await import(/* @vite-ignore */ GRID_STORE)
    const { useMerge } = await import(/* @vite-ignore */ MERGE_STORE)
    const { useTestSets } = await import(/* @vite-ignore */ SET_STORE)
    await useTestSets.getState().refresh()
    useTestSets.getState().select('s1')
    return { useGrid, useMerge, useTestSets }
  }
  const settled = (useGrid: { getState: () => { loadingTemplate: boolean } }) => vi.waitFor(() => expect(useGrid.getState().loadingTemplate).toBe(false))

  it('Load writes only the rows and the workflow, and never touches the Merge page', async () => {
    const { useGrid, useMerge, useTestSets } = await fresh()
    useGrid.setState({ axisKey: 'multiplier', valuesText: '1, 2', models: ['m'], prompts: [''], pendingStart: { req: {}, cells: 99, estimate: null } as never })
    const before = useGrid.getState()
    const merge = useMerge.getState()
    await useTestSets.getState().load()
    await settled(useGrid)
    const after = useGrid.getState()
    expect(after).toMatchObject({ rowKind: 'prompts', prompts: ['x', 'y'], seed: 11, seeds: [3, 4], pendingStart: null })
    expect(after).toMatchObject({ axisKey: before.axisKey, valuesText: before.valuesText, models: before.models, from: before.from })
    expect(after.template?.path).toBe('C:\\w\\set.json')
    expect(remembered).toBe('C:\\w\\set.json')
    expect(useMerge.getState()).toBe(merge)
    expect(useTestSets.getState().mark).toBeNull()
  })

  it('keeps the form seeds when a prompt set holds none', async () => {
    sets = [testSet({ seeds: [] })]
    const { useGrid, useTestSets } = await fresh()
    useGrid.setState({ seeds: [8, 9] })
    await useTestSets.getState().load()
    expect(useGrid.getState().seeds).toEqual([8, 9])
  })

  it('loads the rows and clears the workflow when the file is missing', async () => {
    workflow = 'missing'
    const { useGrid, useTestSets } = await fresh()
    useGrid.setState({ template: template(), loadingTemplate: true })
    await useTestSets.getState().load()
    expect(useGrid.getState()).toMatchObject({ template: null, loadingTemplate: false, prompts: ['x', 'y'] })
    expect(remembered).toBeNull()
    expect(useTestSets.getState().mark).toEqual({ workflow: 'missing', path: 'C:\\w\\set.json' })
    expect(invoke.mock.calls.map((c) => c[0])).not.toContain('grid:loadTemplate')
  })

  it('marks a changed workflow', async () => {
    workflow = 'changed'
    const { useGrid, useTestSets } = await fresh()
    await useTestSets.getState().load()
    await settled(useGrid)
    expect(useTestSets.getState().mark).toEqual({ workflow: 'changed', path: 'C:\\w\\set.json' })
    useTestSets.getState().select('s1')
    expect(useTestSets.getState().mark).toBeNull()
  })

  it('a workflow chosen after Load wins over the one of the set', async () => {
    const pending: Array<(v: unknown) => void> = []
    loadTemplate = () => new Promise((r) => pending.push(r))
    const { useGrid, useTestSets } = await fresh()
    await useTestSets.getState().load()
    const chosen = useGrid.getState().chooseTemplate
    loadTemplate = () => template({ path: 'C:\\w\\chosen.json' })
    invoke.mockImplementationOnce(async () => template({ path: 'C:\\w\\chosen.json' }))
    await chosen()
    pending[0](template({ path: 'C:\\w\\set.json' }))
    await settled(useGrid)
    expect(useGrid.getState().template?.path).toBe('C:\\w\\chosen.json')
  })

  it('saves the form, chooses the new set, and does nothing for a form that cannot be saved', async () => {
    const { useGrid, useTestSets } = await fresh()
    expect(await useTestSets.getState().saveAs('New')).toBe(false)
    expect(invoke.mock.calls.map((c) => c[0])).not.toContain('testSets:save')
    useGrid.setState({ template: template(), prompts: ['p'], seed: 5, seeds: [1, 2] })
    expect(await useTestSets.getState().saveAs(' New ')).toBe(true)
    expect(invoke).toHaveBeenCalledWith('testSets:save', ' New ', { workflowPath: 'C:\\w\\flow.json', rowKind: 'prompts', prompts: ['p'], seed: 5, seeds: [1, 2] })
    expect(useTestSets.getState().selectedId).toBe('s2')
    await useTestSets.getState().remove()
    expect(useTestSets.getState()).toMatchObject({ sets: [], selectedId: null, busy: false })
  })
})

const BAR = '../src/renderer/src/components/grid/TestSetBar'

describe('a button of the bar', () => {
  type El = { type: unknown; props: Record<string, unknown> & { children?: unknown } }
  it('is the same tree on and off, and stays focusable while off', async () => {
    const { BarButton } = await import(/* @vite-ignore */ BAR)
    const onClick = vi.fn()
    const make = (reason: string | null): El => BarButton({ reason, hint: 'What it does', onClick, children: 'Load' }) as El
    const [on, off] = [make(null), make('Choose a test set.')]
    const button = (el: El): El => el.props.children as El
    // Same elements in the same places, so nothing is mounted again when the reason comes or goes.
    expect(off.type).toBe(on.type)
    expect(button(off).type).toBe(button(on).type)
    expect([on.props.content, off.props.content]).toEqual(['What it does', 'Choose a test set.'])
    expect(button(off).props.disabled).toBeUndefined()
    expect([button(on).props['aria-disabled'], button(off).props['aria-disabled']]).toEqual([undefined, true])
    ;(button(off).props.onClick as () => void)()
    expect(onClick).not.toHaveBeenCalled()
    ;(button(on).props.onClick as () => void)()
    expect(onClick).toHaveBeenCalledTimes(1)
  })
})
