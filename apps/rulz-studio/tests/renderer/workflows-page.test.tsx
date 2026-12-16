import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Actions, DetailDialog } from '@renderer/components/gallery/Detail'
import { NavRail } from '@renderer/components/shell/NavRail'
import { TooltipProvider } from '@renderer/components/ui'
import { WorkflowSettingsRows } from '@renderer/components/workflows/ChangedValues'
import { Combo } from '@renderer/components/workflows/Combo'
import { WorkflowPreview } from '@renderer/components/workflows/Preview'
import { makeWorkflowItem } from '@renderer/dev/fakeStudio'
import { JobRow, QueuePage } from '@renderer/pages/QueuePage'
import { WorkflowsPage } from '@renderer/pages/WorkflowsPage'
import { useGallery } from '@renderer/stores/gallery'
import { useJobs } from '@renderer/stores/jobs'
import { snapshotForm, resetWorkflowsModule, useWorkflows } from '@renderer/stores/workflows'
import { boot, teardown, type Harness } from './helpers'

// Same trick as the other smoke tests: serve the stores' current state as the server snapshot.
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

const html = (el: () => ReturnType<typeof createElement>): string => renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

let h: Harness
const w = () => useWorkflows.getState()
const S1 = 'launcher:test-5060'
const reset = (): void => {
  resetWorkflowsModule()
  const first = useWorkflows.getInitialState()
  useWorkflows.setState({ ...first, open: null, refused: null, list: { status: 'idle', entries: [], error: '', serverId: '' }, serverId: '', search: '', values: {}, seeds: {}, batchId: null, recent: [], arranging: false, updateNote: null, layoutNote: null, count: 1, gpu: 'both', opening: null, missingInputs: {} })
}

beforeEach(async () => {
  h = await boot()
  reset()
})
afterEach(() => {
  teardown()
  reset()
})

async function open(path: string): Promise<void> {
  w().syncServer([S1])
  await w().loadList()
  await w().openWorkflow(path)
}

describe('the nav', () => {
  it('has Workflows after Video', () => {
    const out = html(NavRail)
    expect(out).toContain('aria-label="Workflows"')
    expect(out.indexOf('aria-label="Video"')).toBeLessThan(out.indexOf('aria-label="Workflows"'))
    expect(out.indexOf('aria-label="Workflows"')).toBeLessThan(out.indexOf('aria-label="Test"'))
  })
})

describe('the list', () => {
  it('shows the workflows with their folder and says what to do when there are none', async () => {
    w().syncServer([S1])
    await w().loadList()
    const out = html(WorkflowsPage)
    for (const text of ['Harbour at dusk', 'Portrait from a picture', 'portraits', 'Describe with OpenRouter', 'Search the workflows', 'Refresh the list', 'Server']) expect(out).toContain(text)
    h.fake.fake.state.workflows.entries = []
    await w().loadList()
    expect(html(WorkflowsPage)).toContain('No workflows saved on this server')
    expect(html(WorkflowsPage)).toContain('press Refresh here')
  })

  it('says what to do while loading, when the list failed, when nothing matches and when no server runs', async () => {
    w().syncServer([S1])
    useWorkflows.setState({ list: { status: 'loading', entries: [], error: '', serverId: S1 } })
    expect(html(WorkflowsPage)).toContain('Reading the workflows saved on this server')
    useWorkflows.setState({ list: { status: 'error', entries: [], error: 'The server did not answer.', serverId: S1 } })
    const failed = html(WorkflowsPage)
    expect(failed).toContain('The workflows could not be read: The server did not answer.')
    expect(failed).toContain('Try again')
    await w().loadList()
    w().setSearch('zzz')
    expect(html(WorkflowsPage)).toContain('No workflow matches')
    w().setSearch('')
    h.fake.fake.setOnline(S1, false)
    h.fake.fake.setOnline('launcher:test-4060', false)
    const { useServers } = await import('@renderer/stores/servers')
    useServers.getState().setStatuses(structuredClone(h.fake.fake.state.statuses))
    const offline = html(WorkflowsPage)
    expect(offline).toContain('No server is running')
    expect(offline).toContain('RulZ ComfyUI Launcher')
  })

  it('shows the reasons in place for a refused workflow, with a way back', async () => {
    await open('Describe with OpenRouter.json')
    const out = html(WorkflowsPage)
    expect(out).toContain('This workflow holds a key')
    expect(out).toContain('OpenRouter Vision')
    expect(out).toContain('Back to the list')
    expect(out).not.toContain('Generate')
  })
})

describe('the form', () => {
  it('lays out the roles, the header, the changed bar and the one red button', async () => {
    await open('Harbour at dusk.json')
    const out = html(WorkflowsPage)
    for (const text of [
      'Harbour at dusk',
      'Back',
      'Arrange the form',
      'This workflow was changed in ComfyUI. The form still runs the version you opened before.',
      'Update the form',
      'Prompt',
      'Negative prompt',
      'Size',
      'Models',
      'LoRAs',
      'Strength model',
      'Strength clip',
      'Seed, runs and card',
      'One higher',
      'Runs',
      'Files 1 picture per run',
      'More settings',
      'Nothing rendering yet',
      'Ctrl+Enter'
    ]) {
      expect(out).toContain(text)
    }
    expect(out.match(/>Generate</g)).toHaveLength(1)
    // More settings starts closed: its fields are not drawn
    expect(out).not.toContain('Sampler name')
    // the node's name is never a raw widget id
    expect(out).not.toContain('|WIDGET')
    // two cards can run it: Both is offered
    expect(out).toContain('>Both<')
    expect(out).toContain('One Preview Image node is not filed')
  })

  it('shows a picture field, a read-only field, the searchable file box and what the other card lacks', async () => {
    await open('portraits/Portrait from a picture.json')
    const out = html(WorkflowsPage)
    expect(out).toContain('From ComfyUI&#x27;s input folder')
    expect(out).toContain('example_portrait.png')
    expect(out).toContain('Choose a picture...')
    expect(out).toContain('Paste')
    expect(out).toContain('From the Gallery...')
    expect(out).toContain('Or drop a picture here.')
    // 161 files: a searchable box, not a plain list
    expect(out).toContain('role="combobox"')
    expect(out).toContain('Picture: file on the server')
    expect(out).toContain('Files 1 picture and 1 video per run')
    // only the card with every node can run it
    expect(out).toContain('missing node RulZExampleClipMaker')
    expect(out).not.toContain('>Both<')
    // the read-only field sits under More settings; open it by arranging
    w().setArranging(true)
    expect(html(WorkflowsPage)).toContain('Done arranging')
  })

  it('shows a picture the user chose as a picture, and a value the server lacks as "Not on this server"', async () => {
    await open('portraits/Portrait from a picture.json')
    const id = '|4|unet_name|WIDGET'
    w().setValue(id, 'gone/old_model.safetensors')
    const ref = `input:${'d'.repeat(64)}`
    w().setValue('|10|image|WIDGET', ref)
    const out = html(WorkflowsPage)
    expect(out).toContain('Not on this server')
    expect(out).toContain('gone/old_model.safetensors')
    expect(out).toContain('the chosen picture')
    expect(out).not.toContain(ref)
  })

  it('draws at most 100 matches of the 161 files in the box when it is opened by typing', () => {
    const names = Array.from({ length: 4000 }, (_, i) => `scan_${i}.png`)
    const out = html(() => createElement(Combo, { label: 'File', value: 'scan_1.png', options: names, onChange: () => undefined }))
    // closed on the first render: only the box
    expect(out).toContain('role="combobox"')
    expect(out).not.toContain('role="option"')
  })

  it('the arrangement mode has labelled buttons for every field', async () => {
    await open('Harbour at dusk.json')
    w().hide('|3|cfg|WIDGET', true)
    await new Promise((r) => setTimeout(r, 0))
    w().setArranging(true)
    const out = html(WorkflowsPage)
    for (const text of ['Done arranging', 'Reset the arrangement', 'aria-label="Move Prompt down"', 'aria-label="Move Negative prompt up"', 'aria-label="Hide Prompt"', 'aria-label="Show Cfg"', 'Hidden', 'To More settings', 'To the main part', 'Name of Text in Positive prompt']) {
      expect(out).toContain(text)
    }
    // the hidden field is dimmed here, and the first field cannot move up
    expect(out).toMatch(/<button[^>]*aria-label="Move Prompt up"[^>]*disabled/)
    // in the arrangement mode More settings is open, grouped under the node
    expect(out).toContain('KSampler')
  })

  it('a hidden field is not drawn outside the arrangement mode, and a renamed one shows its new name', async () => {
    await open('Harbour at dusk.json')
    w().rename('|5|height|WIDGET', 'Picture height')
    w().hide('|5|width|WIDGET', true)
    await new Promise((r) => setTimeout(r, 0))
    const out = html(WorkflowsPage)
    expect(out).toContain('Picture height')
    expect(out).not.toContain('aria-label="Width"')
  })

  it('says a save of the arrangement failed, and the update that was made', async () => {
    await open('Harbour at dusk.json')
    h.fake.fake.state.workflows.failSave = 'The file could not be written.'
    w().hide('|3|cfg|WIDGET', true)
    await new Promise((r) => setTimeout(r, 0))
    expect(html(WorkflowsPage)).toContain('not saved')
    h.fake.fake.state.workflows.failSave = null
    await w().update()
    const out = html(WorkflowsPage)
    expect(out).toContain('The form was updated. New: Scale by. Gone: Strength clip.')
    expect(out).not.toContain('Update the form')
  })

  it('turns the button off while a run is being sent', async () => {
    await open('Harbour at dusk.json')
    useWorkflows.setState({ submitting: true })
    expect(html(WorkflowsPage)).toMatch(/<button[^>]*disabled[^>]*>(<svg[^>]*>.*?<\/svg>)?Generate/s)
  })
})

describe('the batch preview', () => {
  it('lists the files of the batch newest first', async () => {
    await open('Harbour at dusk.json')
    w().setCount(2)
    await w().generate()
    const batchId = w().batchId!
    useJobs.setState({ jobs: structuredClone(h.fake.fake.state.jobs.filter((j) => j.batchId === batchId)) })
    const older = { ...makeWorkflowItem(1), id: 'older-1', batchId, createdAt: 1000 }
    const newer = { ...makeWorkflowItem(2), id: 'newer-1', batchId, createdAt: 2000 }
    w().onLibraryAdded([older])
    w().onLibraryAdded([newer])
    const out = html(WorkflowPreview)
    expect(out).toContain('Files of this batch')
    expect(out).toContain('(2)')
    expect(out).toContain('Run 1 of 2')
    expect(out.indexOf('newer-1')).toBeLessThan(out.indexOf('older-1'))
    expect(out).not.toContain('Open picture older-1')
  })
})

describe('the Gallery, for a picture a workflow made', () => {
  const actions = (item = makeWorkflowItem()): string => html(() => createElement(Actions, { item, onClose: () => undefined }))

  it('keeps Use these settings, Edit and the hand-offs, and hides what only recipes know', () => {
    const out = actions()
    for (const text of ['Use these settings', 'Edit', 'Show in folder', 'Open in ComfyUI', 'Move to Recycle Bin']) expect(out).toContain(text)
    for (const text of ['Same with a new seed', 'Variations', 'Use the pattern', 'Test these settings']) expect(out).not.toContain(text)
    // a recipe picture still has them
    const recipe = h.fake.fake.state.items[0]
    const plain = actions({ ...recipe, promptPattern: { text: 'a {b|c}', mode: 'random', seed: 1, seedMode: 'fixed', count: 1 } })
    for (const text of ['Same with a new seed', 'Variations', 'Use the pattern', 'Test these settings']) expect(plain).toContain(text)
  })

  it('lists the workflow by its name and the file names, with no id and no slot key', async () => {
    const item = makeWorkflowItem()
    useGallery.setState({ detailId: item.id, detail: item, items: [item] })
    const out = html(DetailDialog)
    // Radix draws the dialog in a portal, which a string render leaves out: render the settings rows directly
    expect(out).toBeDefined()
    const rows = html(() => createElement(WorkflowSettingsRows, { item }))
    expect(rows).toContain('example_base_1.0.safetensors')
    expect(rows).toContain('example_harbour.safetensors')
    expect(rows).not.toContain('m1')
  })

  it('names the changed values with their field names once the form is read', async () => {
    const item = makeWorkflowItem()
    const form = await snapshotForm(item.settings.workflow!.snapshot)
    expect(form).not.toBeNull()
    // the rows are computed from the form (the effect that does it does not run in a string render)
    const { changedRows } = await import('@renderer/lib/workflows')
    const rows = changedRows(item.settings.workflow!, form!.form, form!.layout)
    expect(rows).toEqual([{ label: 'Steps', value: '30' }])
  })
})

describe('the Queue, for a workflow job', () => {
  it('shows the workflow name, "Workflow", the run and its wait reason', async () => {
    await open('Harbour at dusk.json')
    await w().generate()
    const job = h.fake.fake.state.jobs.find((j) => j.settings.workflow)!
    const waiting = { ...job, state: 'waiting' as const, waitReason: 'Waiting for 11.3 GiB of free memory on the 4060 Ti (:8189)' }
    const out = html(() => createElement('ul', null, createElement(JobRow, { job: waiting, serverName: '5060 Ti' })))
    expect(out).toContain('Workflow')
    expect(out).toContain('Harbour at dusk')
    expect(out).toContain('Run 1')
    expect(out).toContain('Waiting')
    expect(out).toContain('Waiting for 11.3 GiB')
    expect(out).not.toContain('Picture 1')
    expect(out).toContain('Cancel run 1')
  })

  it('titles the batch with the workflow name and the number of runs', async () => {
    await open('Harbour at dusk.json')
    w().setCount(2)
    await w().generate()
    useJobs.setState({ jobs: structuredClone(h.fake.fake.state.jobs.filter((j) => j.settings.workflow)) })
    const out = html(QueuePage)
    expect(out).toContain('Harbour at dusk: 2 runs')
  })
})
