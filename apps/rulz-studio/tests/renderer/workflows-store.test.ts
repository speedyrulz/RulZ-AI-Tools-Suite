import type { WorkflowOpenResult } from '@shared/workflows'
import { makeWorkflowItem } from '@renderer/dev/fakeStudio'
import { useApp } from '@renderer/stores/app'
import { useCreate } from '@renderer/stores/create'
import { useEdit } from '@renderer/stores/edit'
import { useServers } from '@renderer/stores/servers'
import { useTests } from '@renderer/stores/tests'
import { resetWorkflowsModule, snapshotForm, useWorkflows } from '@renderer/stores/workflows'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
beforeEach(async () => {
  resetWorkflowsModule()
  useWorkflows.setState(useWorkflows.getInitialState(), true)
  h = await boot()
})
afterEach(() => {
  teardown()
  resetWorkflowsModule()
})

const w = () => useWorkflows.getState()
const S1 = 'launcher:test-5060'
const HARBOUR = 'Harbour at dusk.json'
const PORTRAIT = 'portraits/Portrait from a picture.json'
const PROMPT = '|6|text|WIDGET'
const SEED = '|3|seed|WIDGET'
const STEPS = '|3|steps|WIDGET'

async function openHarbour(): Promise<void> {
  w().syncServer([S1])
  await w().loadList()
  await w().openWorkflow(HARBOUR)
}

/** An answer that arrives only when the test lets it. */
function held<T>(): { promise: Promise<T>; release: (v: T) => void } {
  let release!: (v: T) => void
  const promise = new Promise<T>((r) => (release = r))
  return { promise, release }
}

describe('the list', () => {
  it('picks the first online server and lists its workflows', async () => {
    w().syncServer([S1, 'launcher:test-4060'])
    expect(w().serverId).toBe(S1)
    await w().loadList()
    expect(w().list.status).toBe('ready')
    expect(w().list.entries.map((e) => e.name)).toContain('Harbour at dusk')
  })

  it('says what went wrong in place, and tries again', async () => {
    h.fake.fake.state.workflows.failList = 'The server did not answer.'
    w().syncServer([S1])
    await w().loadList()
    expect(w().list).toMatchObject({ status: 'error', error: 'The server did not answer.' })
    h.fake.fake.state.workflows.failList = null
    await w().loadList()
    expect(w().list.status).toBe('ready')
  })

  it('goes back to no server when none is online, and ignores a list that arrives for a server that was left', async () => {
    const slow = held<{ path: string; name: string }[]>()
    h.fake.workflows.list = () => slow.promise
    w().syncServer([S1])
    const loading = w().loadList()
    w().syncServer([])
    expect(w().serverId).toBe('')
    slow.release([{ path: 'late.json', name: 'Late' }])
    await loading
    expect(w().list.entries).toEqual([])
    expect(w().list.status).toBe('idle')
  })
})

describe('opening a workflow', () => {
  it('opens the form with its saved values and says it was changed in ComfyUI', async () => {
    await openHarbour()
    const o = w().open!
    expect(o.form.name).toBe('Harbour at dusk')
    expect(o.changed).toBe(true)
    expect(w().values[PROMPT]).toContain('a harbour at dusk')
    // the seed lives apart, with the mode the workflow itself uses
    expect(w().seeds[SEED]).toMatchObject({ mode: 'random' })
    expect(w().values[SEED]).toBeUndefined()
    expect(w().count).toBe(1)
  })

  it('shows the reasons in place for a workflow that is refused', async () => {
    w().syncServer([S1])
    await w().loadList()
    await w().openWorkflow('Describe with OpenRouter.json')
    expect(w().open).toBeNull()
    expect(w().refused).toMatchObject({ reason: 'key', name: 'Describe with OpenRouter' })
    expect(w().refused!.problems[0]).toContain('OpenRouter Vision')
    w().back()
    expect(w().refused).toBeNull()
  })

  it('a slow open that returns after another workflow was chosen does not replace it', async () => {
    w().syncServer([S1])
    await w().loadList()
    const real = h.fake.workflows.open
    const slow = held<WorkflowOpenResult>()
    h.fake.workflows.open = (serverId, path, update) => (path === HARBOUR ? slow.promise : real(serverId, path, update))
    const first = w().openWorkflow(HARBOUR)
    await w().openWorkflow(PORTRAIT)
    expect(w().open?.form.name).toBe('Portrait from a picture')
    slow.release(await real(S1, HARBOUR))
    await first
    expect(w().open?.form.name).toBe('Portrait from a picture')
    expect(w().opening).toBeNull()
  })

  it('a slow open that returns after Back does not open the form again', async () => {
    w().syncServer([S1])
    await w().loadList()
    const real = h.fake.workflows.open
    const slow = held<WorkflowOpenResult>()
    h.fake.workflows.open = () => slow.promise
    const first = w().openWorkflow(HARBOUR)
    w().back()
    slow.release(await real(S1, HARBOUR))
    await first
    expect(w().open).toBeNull()
  })

  it('brings back what the last run used', async () => {
    await openHarbour()
    w().setValue(STEPS, 33)
    w().setCount(3)
    w().setSeedMode(SEED, 'fixed')
    w().setSeed(SEED, 77)
    expect(await w().generate()).toBe(true)
    w().back()
    await w().openWorkflow(HARBOUR)
    expect(w().values[STEPS]).toBe(33)
    expect(w().seeds[SEED]).toEqual({ seed: 77, mode: 'fixed' })
    expect(w().count).toBe(3)
  })
})

describe('Update the form', () => {
  it('keeps the values of fields that are still there and says which are gone and new', async () => {
    await openHarbour()
    w().setValue(PROMPT, 'my own prompt')
    w().setValue(STEPS, 40)
    w().setSeedMode(SEED, 'fixed')
    w().setSeed(SEED, 123)
    await w().update()
    const o = w().open!
    expect(o.changed).toBe(false)
    expect(w().values[PROMPT]).toBe('my own prompt')
    expect(w().values[STEPS]).toBe(40)
    expect(w().seeds[SEED]).toEqual({ seed: 123, mode: 'fixed' })
    // a new field starts as the workflow has it
    expect(w().values['|14|scale_by|WIDGET']).toBe(1.5)
    expect(w().updateNote).toBe('The form was updated. New: Scale by. Gone: Strength clip.')
    expect(h.fake.fake.state.calls.some((c) => c.endsWith(':update'))).toBe(true)
  })

  it('ignores an update answer that arrives after Back', async () => {
    await openHarbour()
    const real = h.fake.workflows.open
    const slow = held<WorkflowOpenResult>()
    h.fake.workflows.open = () => slow.promise
    const pending = w().update()
    w().back()
    slow.release(await real(S1, HARBOUR, true))
    await pending
    expect(w().open).toBeNull()
  })
})

describe('Generate', () => {
  it('sends the values that differ from the saved ones, every seed with its mode, the runs and the card', async () => {
    await openHarbour()
    w().setValue(STEPS, 30)
    w().setValue(PROMPT, w().open!.form.fields.find((f) => f.id === PROMPT)!.value as string)
    w().setSeedMode(SEED, 'fixed')
    w().setSeed(SEED, 9)
    w().setCount(4)
    expect(await w().generate()).toBe(true)
    const req = h.fake.fake.state.workflows.runs[0]
    expect(req.values).toEqual({ [STEPS]: 30, [SEED]: 9 })
    expect(req.seedModes).toEqual({ [SEED]: 'fixed' })
    expect(req.count).toBe(4)
    expect(req.gpu).toBe('both')
    expect(req.snapshot).toBe(w().open!.form.id)
    expect(w().batchId).not.toBeNull()
    expect(h.infos.at(-1)).toBe('Queued 4 runs. They are in the Queue.')
    const jobs = h.fake.fake.state.jobs.filter((j) => j.batchId === w().batchId)
    expect(jobs).toHaveLength(4)
    expect(jobs[0].settings.recipeId).toBe('workflow')
  })

  it('rolls a fresh seed in Random mode, and moves past the batch in One higher', async () => {
    await openHarbour()
    const before = w().seeds[SEED].seed
    await w().generate()
    const sent = h.fake.fake.state.workflows.runs[0].values[SEED] as number
    expect(sent).not.toBe(before)
    expect(w().seeds[SEED].seed).toBe(sent)
    w().setSeedMode(SEED, 'increment')
    w().setSeed(SEED, 100)
    w().setCount(5)
    await w().generate()
    expect(h.fake.fake.state.workflows.runs[1].values[SEED]).toBe(100)
    expect(w().seeds[SEED].seed).toBe(105)
  })

  it('queues one batch when the button is pressed twice at once', async () => {
    await openHarbour()
    const pressed = await Promise.all([w().generate(), w().generate()])
    expect(pressed).toEqual([true, false])
    expect(h.fake.fake.state.workflows.runs).toHaveLength(1)
    expect(w().submitting).toBe(false)
  })

  it('hiding a field changes what is drawn, not what is sent', async () => {
    await openHarbour()
    w().setValue(STEPS, 77)
    w().hide(STEPS, true)
    await Promise.resolve()
    await w().generate()
    expect(h.fake.fake.state.workflows.runs[0].values[STEPS]).toBe(77)
  })

  it('an update that lost its turn to another workflow does not leave the button off', async () => {
    await openHarbour()
    const slow = w().update()
    expect(w().updating).toBe(true)
    await w().openWorkflow(PORTRAIT)
    await slow
    expect(w().updating).toBe(false)
    expect(w().open!.form.path).toBe(PORTRAIT)
  })

  it('says why nothing was sent when no running server has the nodes, and sends nothing', async () => {
    w().syncServer([S1])
    await w().loadList()
    await w().openWorkflow(PORTRAIT)
    // the only server that has every node goes offline
    h.fake.fake.setOnline(S1, false)
    useServers.getState().setStatuses(structuredClone(h.fake.fake.state.statuses))
    expect(await w().generate()).toBe(false)
    expect(h.errors.at(-1)).toContain('No server that is running has every node')
    expect(h.fake.fake.state.workflows.runs).toHaveLength(0)
    expect(w().submitting).toBe(false)
  })

  it('shows the error of a refused run and keeps the form', async () => {
    await openHarbour()
    h.fake.workflows.run = async () => {
      throw new Error('A key is typed into the Prompt field.')
    }
    expect(await w().generate()).toBe(false)
    expect(h.errors.at(-1)).toBe('A key is typed into the Prompt field.')
    expect(w().open).not.toBeNull()
    expect(w().submitting).toBe(false)
  })

  it('keeps the preview for the same workflow, and shows none for another one', async () => {
    await openHarbour()
    await w().generate()
    const batch = w().batchId
    expect(batch).not.toBeNull()
    await w().update()
    expect(w().batchId).toBe(batch)
    await w().openWorkflow(PORTRAIT)
    expect(w().batchId).toBeNull()
  })

  it('keeps the values when the page is left and opened again', async () => {
    await openHarbour()
    w().setValue(STEPS, 12)
    useApp.getState().setPage('gallery')
    useApp.getState().setPage('workflows')
    expect(w().values[STEPS]).toBe(12)
    expect(w().open?.form.name).toBe('Harbour at dusk')
  })
})

describe('the arrangement', () => {
  it('saves at once and shows what the main process returned', async () => {
    await openHarbour()
    w().rename(STEPS, 'Steps taken')
    w().hide('|3|cfg|WIDGET', true)
    await new Promise((r) => setTimeout(r, 0))
    const stored = h.fake.fake.state.workflows.layouts[HARBOUR]
    expect(stored.labels[STEPS]).toBe('Steps taken')
    expect(stored.hidden).toEqual(['|3|cfg|WIDGET'])
    expect(w().open!.layout).toEqual(stored)
    expect(w().layoutNote).toBeNull()
  })

  it('a failed save says so and shows what is stored', async () => {
    await openHarbour()
    w().rename(STEPS, 'Steps taken')
    await new Promise((r) => setTimeout(r, 0))
    h.fake.fake.state.workflows.failSave = 'The file could not be written.'
    w().hide('|3|cfg|WIDGET', true)
    // shown at once ...
    expect(w().open!.layout.hidden).toEqual(['|3|cfg|WIDGET'])
    await new Promise((r) => setTimeout(r, 0))
    // ... and taken back when the save fails
    expect(w().open!.layout.hidden).toEqual([])
    expect(w().open!.layout.labels[STEPS]).toBe('Steps taken')
    expect(w().layoutNote).toContain('not saved')
    expect(w().layoutNote).toContain('The file could not be written.')
    expect(w().layoutNote).toContain('shows what is stored')
  })

  it('moves a field among its neighbours and moves it to the other part', async () => {
    await openHarbour()
    w().move('|3|cfg|WIDGET', ['|3|steps|WIDGET', '|3|cfg|WIDGET'], -1)
    w().place('|3|steps|WIDGET', 'main')
    await new Promise((r) => setTimeout(r, 0))
    const l = w().open!.layout
    expect(l.place).toEqual({ '|3|steps|WIDGET': 'main' })
    expect(l.order.indexOf('|3|cfg|WIDGET')).toBeLessThan(l.order.indexOf('|3|steps|WIDGET'))
  })

  it('Reset the arrangement clears it', async () => {
    await openHarbour()
    w().rename(STEPS, 'x')
    await new Promise((r) => setTimeout(r, 0))
    w().resetLayout()
    await new Promise((r) => setTimeout(r, 0))
    expect(h.fake.fake.state.workflows.layouts[HARBOUR]).toEqual({ labels: {}, hidden: [], place: {}, order: [] })
  })
})

describe('Use these settings on a workflow picture', () => {
  it('opens the Workflows page with the picture\'s values, Fixed seeds and one run', async () => {
    useApp.getState().setPage('gallery')
    const item = makeWorkflowItem()
    expect(await w().openFromItem(item)).toBe(true)
    expect(useApp.getState().page).toBe('workflows')
    expect(w().open!.form.name).toBe('Harbour at dusk')
    expect(w().open!.changed).toBe(false)
    expect(w().values[STEPS]).toBe(30)
    expect(w().seeds[SEED]).toEqual({ seed: item.settings.values.seed, mode: 'fixed' })
    expect(w().count).toBe(1)
    // the card that made it is online and has every node
    expect(w().gpu).toBe(item.server.id)
  })

  it('keeps a picture reference as it is and warns when the picture is gone', async () => {
    const item = makeWorkflowItem(9, h.fake.fake.state.workflows.entries[1].forms.v1)
    const id = '|10|image|WIDGET'
    const ref = `input:${'c'.repeat(64)}`
    item.settings.workflow!.values[id] = ref
    await w().openFromItem(item)
    expect(w().values[id]).toBe(ref)
    await new Promise((r) => setTimeout(r, 0))
    // Studio's own copies do not have it
    expect(w().missingInputs[id]).toBe(true)
    w().setValue(id, 'scan_0001.png')
    expect(w().missingInputs[id]).toBeUndefined()
  })

  it('shows the error as a notice when the snapshot is gone, and stays where it is', async () => {
    useApp.getState().setPage('gallery')
    const item = makeWorkflowItem()
    item.settings.workflow!.snapshot = 'f'.repeat(64)
    expect(await w().openFromItem(item)).toBe(false)
    expect(h.errors.at(-1)).toBe('The workflow this picture was made with is not stored on this PC any more.')
    expect(useApp.getState().page).toBe('gallery')
    expect(w().open).toBeNull()
  })

  it('is what Create does with a workflow picture: no recipe lookup, no "not installed"', async () => {
    useApp.getState().setPage('gallery')
    useCreate.getState().applyItem(makeWorkflowItem())
    await new Promise((r) => setTimeout(r, 0))
    expect(useApp.getState().page).toBe('workflows')
    expect(h.errors).toEqual([])
    // the other doors a recipe picture has are shut for it
    expect(await useCreate.getState().sameWithNewSeed(makeWorkflowItem())).toBe(false)
    expect(await useCreate.getState().variations(makeWorkflowItem())).toBe(false)
    expect(h.errors.at(-1)).toContain('Workflows page')
    expect(h.fake.fake.state.submitted).toHaveLength(0)
    const before = useTests.getState().base
    useTests.getState().openWithItem(makeWorkflowItem())
    expect(useTests.getState().base).toBe(before)
    expect(await useEdit.getState().openEditItem(makeWorkflowItem())).toBe(false)
    expect(h.errors.join('\n')).not.toContain('not installed')
  })
})

describe('the form behind a picture, for the settings list', () => {
  it('is read once per workflow and not kept when it could not be read', async () => {
    const item = makeWorkflowItem()
    const snapshot = item.settings.workflow!.snapshot
    const a = await snapshotForm(snapshot)
    const b = await snapshotForm(snapshot)
    expect(a?.form.name).toBe('Harbour at dusk')
    expect(b).toBe(a)
    expect(h.fake.fake.state.calls.filter((c) => c.startsWith('workflows.openSnapshot'))).toHaveLength(1)
    expect(await snapshotForm('e'.repeat(64))).toBeNull()
    expect(await snapshotForm('e'.repeat(64))).toBeNull()
    expect(h.fake.fake.state.calls.filter((c) => c.startsWith('workflows.openSnapshot'))).toHaveLength(3)
    // no toast for a form that is simply gone
    expect(h.errors).toEqual([])
  })
})
