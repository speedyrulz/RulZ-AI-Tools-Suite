import type { ServerConfig, ServerStatus } from '@shared/types'
import { EMPTY_WORKFLOW_LAYOUT, type WorkflowField, type WorkflowForm, type WorkflowLayout } from '@shared/workflows'
import { itemTitle, detailRows, scopeOptions } from '@renderer/lib/gallery'
import {
  buildRunRequest,
  buildView,
  carryValues,
  changedRows,
  changedValues,
  diffFields,
  effectiveWorkflowGpu,
  fieldLabel,
  filterChoices,
  filterList,
  folderOf,
  missingNodeLines,
  moveField,
  notOnServer,
  okServerIds,
  outputsLine,
  partOf,
  renameField,
  parseSeedOf,
  rollSeedOf,
  rollSeeds,
  seedsAfterBatch,
  setHidden,
  setPlace,
  sortByOrder,
  startValues,
  updateNoteText,
  valueText,
  workflowGpuOptions
} from '@renderer/lib/workflows'
import { makeWorkflowItem } from '@renderer/dev/fakeStudio'
import { describe, expect, it } from 'vitest'

function field(id: string, role: WorkflowField['role'], extra: Partial<WorkflowField> = {}): WorkflowField {
  return { id, label: id, group: 'Node', kind: 'int', role, value: 1, targets: [{ node: '1', input: id }], ...extra }
}

const seedField = (p: Partial<WorkflowField> & { id: string }): WorkflowField => ({ label: 'seed', group: 'Sampler', kind: 'int', role: 'seed', value: 0, seedMode: 'random', targets: [{ node: '1', input: 'seed' }], ...p })
const layout = (p: Partial<WorkflowLayout> = {}): WorkflowLayout => ({ ...structuredClone(EMPTY_WORKFLOW_LAYOUT), ...p })

function form(fields: WorkflowField[], extra: Partial<WorkflowForm> = {}): WorkflowForm {
  return { id: 'a'.repeat(64), name: 'Flow', path: 'Flow.json', fields, choices: {}, outputs: [{ kind: 'image', title: 'Save Image' }], notes: [], servers: [], ...extra }
}

const SERVERS: ServerConfig[] = [
  { id: 's1', name: 'Card one', url: 'http://127.0.0.1:1', source: 'manual', enabled: true },
  { id: 's2', name: 'Card two', url: 'http://127.0.0.1:2', source: 'manual', enabled: true }
]
const status = (id: string, online: boolean): ServerStatus => ({
  id,
  online,
  checkedAt: 0,
  queueRunning: 0,
  queuePending: 0,
  studioRunning: 0,
  studioPending: 0,
  otherJobs: 0
})

describe('which part of the page a field is in', () => {
  const fields = [
    field('p', 'prompt'),
    field('n', 'negative'),
    field('pic', 'picture'),
    field('w', 'size'),
    field('m', 'model'),
    field('l', 'lora', { group: 'LoRA 1' }),
    field('ls', 'loraStrength', { group: 'LoRA 1' }),
    field('sd', 'seed', { seedMode: 'random' }),
    field('steps', 'other', { group: 'KSampler' }),
    field('cfg', 'other', { group: 'KSampler' }),
    field('x', 'other', { group: 'Upscale' })
  ]

  it('puts every role in its part and the rest under More settings, grouped by node', () => {
    const v = buildView(fields, layout(), false)
    expect(v.prompts.map((f) => f.id)).toEqual(['p', 'n'])
    expect(v.pictures.map((f) => f.id)).toEqual(['pic'])
    expect(v.sizes.map((f) => f.id)).toEqual(['w'])
    expect(v.models.map((f) => f.id)).toEqual(['m'])
    expect(v.loras.map((r) => r.fields.map((f) => f.id))).toEqual([['l', 'ls']])
    expect(v.seeds.map((f) => f.id)).toEqual(['sd'])
    expect(v.more.map((g) => [g.group, g.fields.map((f) => f.id)])).toEqual([
      ['KSampler', ['steps', 'cfg']],
      ['Upscale', ['x']]
    ])
    expect(v.extras).toEqual([])
  })

  it('draws the LoRA before its strength even when the workflow lists the strength first', () => {
    const v = buildView([field('ls', 'loraStrength', { group: 'G' }), field('l', 'lora', { group: 'G' })], layout(), false)
    expect(v.loras[0].fields.map((f) => f.id)).toEqual(['l', 'ls'])
  })

  it('keeps the prompt before the negative prompt, unless the user ordered them', () => {
    const swapped = [field('n', 'negative'), field('p', 'prompt')]
    expect(buildView(swapped, layout(), false).prompts.map((f) => f.id)).toEqual(['p', 'n'])
    expect(buildView(swapped, layout({ order: ['n', 'p'] }), false).prompts.map((f) => f.id)).toEqual(['n', 'p'])
  })

  it('layout.place moves a field to the other part and back to where its role puts it', () => {
    const l = layout({ place: { steps: 'main', p: 'more' } })
    expect(partOf(fields[8], l)).toBe('extra')
    expect(partOf(fields[0], l)).toBe('more')
    const v = buildView(fields, l, false)
    expect(v.extras.map((f) => f.id)).toEqual(['steps'])
    expect(v.prompts.map((f) => f.id)).toEqual(['n'])
    expect(v.more.find((g) => g.group === 'Node')?.fields.map((f) => f.id)).toEqual(['p'])
    // back to the role's own part: the entry goes away
    expect(setPlace(l, fields[8], 'more').place).toEqual({ p: 'more' })
    expect(setPlace(l, fields[0], 'main').place).toEqual({ steps: 'main' })
  })

  it('layout.hidden hides a field unless the page is being arranged', () => {
    const l = layout({ hidden: ['cfg', 'n'] })
    const v = buildView(fields, l, false)
    expect(v.prompts.map((f) => f.id)).toEqual(['p'])
    expect(v.more[0].fields.map((f) => f.id)).toEqual(['steps'])
    expect(buildView(fields, l, true).prompts.map((f) => f.id)).toEqual(['p', 'n'])
    expect(setHidden(l, 'cfg', false).hidden).toEqual(['n'])
    expect(setHidden(l, 'x', true).hidden).toEqual(['cfg', 'n', 'x'])
  })

  it('layout.order sorts inside each part and fields it does not name follow in the workflow order', () => {
    const l = layout({ order: ['cfg', 'steps'] })
    expect(buildView(fields, l, false).more[0].fields.map((f) => f.id)).toEqual(['cfg', 'steps'])
    expect(sortByOrder([{ id: 'a' }, { id: 'b' }, { id: 'c' }], ['c'])).toEqual([{ id: 'c' }, { id: 'a' }, { id: 'b' }])
    expect(sortByOrder([{ id: 'a' }, { id: 'b' }], [])).toEqual([{ id: 'a' }, { id: 'b' }])
  })

  it('moves one step among its neighbours and leaves the other parts where they were', () => {
    const next = moveField(layout(), fields, ['steps', 'cfg'], 'cfg', -1)
    expect(buildView(fields, next, false).more[0].fields.map((f) => f.id)).toEqual(['cfg', 'steps'])
    // the prompt part is untouched
    expect(buildView(fields, next, false).prompts.map((f) => f.id)).toEqual(['p', 'n'])
    // already first: nothing changes (the same object, so no save is made)
    expect(moveField(next, fields, ['cfg', 'steps'], 'cfg', -1)).toBe(next)
    expect(moveField(next, fields, ['cfg', 'steps'], 'steps', 1)).toBe(next)
  })

  it('names: the user label wins, a bare "text" on a prompt is "Prompt", the widget name is made readable', () => {
    expect(fieldLabel(field('a', 'other', { label: 'sampler_name' }), layout())).toBe('Sampler name')
    expect(fieldLabel(field('a', 'prompt', { label: 'text' }), layout())).toBe('Prompt')
    expect(fieldLabel(field('a', 'negative', { label: 'text' }), layout())).toBe('Negative prompt')
    expect(fieldLabel(field('a', 'other', { label: 'cfg' }), layout({ labels: { a: 'Guidance' } }))).toBe('Guidance')
    const f = field('a', 'other', { label: 'cfg' })
    expect(renameField(layout(), f, '  Guidance  ').labels).toEqual({ a: 'Guidance' })
    expect(renameField(layout({ labels: { a: 'Guidance' } }), f, '').labels).toEqual({})
    expect(renameField(layout(), f, 'x'.repeat(200)).labels.a).toHaveLength(80)
  })
})

describe('values and the run request', () => {
  const seed = field('sd', 'seed', { seedMode: 'increment', value: 100 })
  const steps = field('steps', 'other', { value: 20 })
  const prompt = field('p', 'prompt', { kind: 'multiline', value: 'a cat' })
  const f = form([prompt, steps, seed, field('hid', 'other', { value: 5 })])

  it('starts from the saved values, then from what the last run used', () => {
    const fresh = startValues(f)
    expect(fresh.values).toEqual({ p: 'a cat', steps: 20, hid: 5 })
    expect(fresh.seeds).toEqual({ sd: { seed: 100, mode: 'increment' } })
    const last = startValues(f, { values: { steps: 30, sd: 555 }, seedModes: { sd: 'fixed' } })
    expect(last.values.steps).toBe(30)
    expect(last.seeds.sd).toEqual({ seed: 555, mode: 'fixed' })
  })

  it('sends only the values that differ from the saved ones, and every seed with its mode', () => {
    const req = buildRunRequest(f, { p: 'a cat', steps: 30, hid: 5 }, { sd: { seed: 7, mode: 'fixed' } }, 3, 'both')
    expect(req).toEqual({ snapshot: f.id, values: { steps: 30, sd: 7 }, seedModes: { sd: 'fixed' }, count: 3, gpu: 'both' })
  })

  it('counts every field that differs from its saved value', () => {
    expect(changedValues(f, { p: 'a dog', steps: 20, hid: 99 })).toEqual({ p: 'a dog', hid: 99 })
  })

  it('clamps the runs to 1..64 and keeps a picture reference as it is', () => {
    const pic = field('pic', 'picture', { kind: 'image', value: 'old.png' })
    const ref = `input:${'b'.repeat(64)}`
    const g = form([pic])
    expect(buildRunRequest(g, { pic: ref }, {}, 500, 'both')).toMatchObject({ values: { pic: ref }, count: 64 })
    expect(buildRunRequest(g, {}, {}, 0, 'both').count).toBe(1)
  })

  it('rolls a new seed only in Random mode, and One higher moves past the batch', () => {
    const two = [seedField({ id: 'a' }), seedField({ id: 'b' })]
    const rolled = rollSeeds(two, { a: { seed: 1, mode: 'random' }, b: { seed: 2, mode: 'fixed' } }, () => 0.5)
    expect(rolled.a.seed).not.toBe(1)
    expect(rolled.b.seed).toBe(2)
    expect(seedsAfterBatch(two, { a: { seed: 10, mode: 'increment' }, b: { seed: 10, mode: 'fixed' } }, 4)).toEqual({
      a: { seed: 14, mode: 'increment' },
      b: { seed: 10, mode: 'fixed' }
    })
  })

  it('keeps every seed within the limits of its node', () => {
    const small = seedField({ id: 'a', min: 0, max: 4294967295, value: 7 })
    for (const r of [0, 0.5, 0.999999999999]) {
      const { seed } = rollSeeds([small], { a: { seed: 1, mode: 'random' } }, () => r).a
      expect(seed).toBeGreaterThanOrEqual(0)
      expect(seed).toBeLessThanOrEqual(4294967295)
    }
    expect(parseSeedOf(small, '4294967295')).toBe(4294967295)
    expect(parseSeedOf(small, '4294967296')).toBeNull()
    expect(parseSeedOf(small, '-1')).toBeNull()
    expect(parseSeedOf(small, '1.5')).toBeNull()
    // counted on past the top it starts again at the bottom, as the jobs themselves do
    expect(seedsAfterBatch([small], { a: { seed: 4294967295, mode: 'increment' } }, 2).a.seed).toBe(1)
    // a node that takes -1 for "pick one" keeps it; a random one is never negative
    const pick = seedField({ id: 'a', min: -1, max: 100, value: -1 })
    expect(startValues(form([pick])).seeds.a.seed).toBe(-1)
    expect(parseSeedOf(pick, '-1')).toBe(-1)
    expect(rollSeedOf(pick, () => 0)).toBe(0)
  })

  it('"Update the form" keeps what the user set for fields that are still there, and says what is gone and new', () => {
    const next = form([prompt, seed, field('added', 'other', { value: 3, label: 'scale_by' })])
    const kept = carryValues(f, next, { p: 'typed', steps: 50 }, { sd: { seed: 9, mode: 'random' } })
    expect(kept.values).toEqual({ p: 'typed', added: 3 })
    expect(kept.seeds.sd).toEqual({ seed: 9, mode: 'random' })
    const d = diffFields(f, next)
    expect(d).toEqual({ gone: ['Steps', 'Hid'], added: ['Scale by'] })
    expect(updateNoteText(d)).toBe('The form was updated. New: Scale by. Gone: Steps, Hid.')
    expect(updateNoteText({ gone: [], added: [] })).toContain('No field was added or removed')
  })

  it('"Update the form" takes over a value changed in ComfyUI when the user had not touched the field', () => {
    const next = form([{ ...prompt, value: 'a new prompt from ComfyUI' }, seed])
    expect(carryValues(f, next, { p: 'a cat' }, {}).values.p).toBe('a new prompt from ComfyUI')
    expect(carryValues(f, next, { p: 'typed' }, {}).values.p).toBe('typed')
  })
})

describe('choices', () => {
  const names = Array.from({ length: 4000 }, (_, i) => `scan_${String(i).padStart(4, '0')}.png`)

  it('draws at most 100 matches of 4,000 and counts the rest', () => {
    const all = filterChoices(names, '')
    expect(all.shown).toHaveLength(100)
    expect(all.total).toBe(4000)
    const some = filterChoices(names, 'SCAN_00')
    expect(some.total).toBe(100)
    expect(filterChoices(names, '3999').shown).toEqual(['scan_3999.png'])
    expect(filterChoices(names, 'nothing like it')).toEqual({ shown: [], total: 0 })
  })

  it('says "Not on this server" for a saved value the list lacks, never for an empty list', () => {
    expect(notOnServer('gone.safetensors', ['a', 'b'])).toBe(true)
    expect(notOnServer('a', ['a', 'b'])).toBe(false)
    expect(notOnServer(2, [1, 2])).toBe(false)
    expect(notOnServer('anything', [])).toBe(false)
    expect(notOnServer('', ['a'])).toBe(false)
  })
})

describe('the list of workflows', () => {
  const entries = [
    { path: 'old.json', name: 'Old', modified: 100 },
    { path: 'portraits/Face.json', name: 'Face', modified: 300 },
    { path: 'nodate.json', name: 'Zed' },
    { path: 'nodate2.json', name: 'Abe' }
  ]
  it('lists the newest change first and undated ones by name', () => {
    expect(filterList(entries, '').map((e) => e.name)).toEqual(['Face', 'Old', 'Abe', 'Zed'])
  })
  it('searches the name and the folder', () => {
    expect(filterList(entries, 'portr').map((e) => e.name)).toEqual(['Face'])
    expect(filterList(entries, 'OLD').map((e) => e.name)).toEqual(['Old'])
    expect(filterList(entries, 'nope')).toEqual([])
  })
  it('finds the folder', () => {
    expect(folderOf('portraits/Face.json')).toBe('portraits')
    expect(folderOf('a\\b\\c.json')).toBe('a\\b')
    expect(folderOf('Face.json')).toBe('')
  })
})

describe('servers', () => {
  const f = form([], {
    servers: [
      { id: 's1', ok: true, missingNodes: [] },
      { id: 's2', ok: false, missingNodes: ['NodeA', 'NodeB'] }
    ]
  })
  const statuses = [status('s1', true), status('s2', true)]

  it('offers only the cards that have every node, and names what the others lack', () => {
    expect(okServerIds(f, ['s1', 's2'])).toEqual(['s1'])
    expect(workflowGpuOptions(f, SERVERS, statuses).map((o) => o.value)).toEqual(['s1'])
    expect(effectiveWorkflowGpu('both', ['s1'])).toBe('s1')
    expect(missingNodeLines(f, SERVERS, statuses)).toEqual(['Card two: missing nodes NodeA, NodeB'])
  })

  it('offers Both only when two cards can run it, and a card that cannot counts as Both', () => {
    const two = form([], { servers: [{ id: 's1', ok: true, missingNodes: [] }, { id: 's2', ok: true, missingNodes: [] }] })
    expect(workflowGpuOptions(two, SERVERS, statuses).map((o) => o.value)).toEqual(['both', 's1', 's2'])
    expect(effectiveWorkflowGpu('s9', ['s1', 's2'])).toBe('both')
    expect(effectiveWorkflowGpu('s2', ['s1', 's2'])).toBe('s2')
    // an offline card is not offered
    expect(workflowGpuOptions(two, SERVERS, [status('s1', true), status('s2', false)]).map((o) => o.value)).toEqual(['s1'])
  })

  it('writes the output line', () => {
    expect(outputsLine([{ kind: 'image', title: 'a' }, { kind: 'image', title: 'b' }, { kind: 'video', title: 'c' }])).toBe('Files 2 pictures and 1 video per run')
    expect(outputsLine([{ kind: 'image', title: 'a' }])).toBe('Files 1 picture per run')
    expect(outputsLine([{ kind: 'video', title: 'a' }, { kind: 'video', title: 'b' }])).toBe('Files 2 videos per run')
  })
})

describe('what the Gallery shows of a workflow picture', () => {
  const item = makeWorkflowItem()
  const saved = item.settings.workflow!

  it('titles it by the workflow name, never a raw id', () => {
    expect(itemTitle(item)).toBe(String(item.settings.values.prompt))
    expect(itemTitle({ ...item, settings: { ...item.settings, values: {} } })).toBe('Harbour at dusk')
  })

  it('lists the workflow instead of a recipe', () => {
    const rows = detailRows(item)
    expect(rows[0]).toEqual({ label: 'Workflow', value: 'Harbour at dusk' })
    expect(rows.some((r) => r.label === 'Recipe')).toBe(false)
  })

  it('can be filtered as a family', () => {
    expect(scopeOptions([]).some((o) => o.value === 'family:workflow')).toBe(true)
  })

  it('shows the values that differ from the workflow under their field names, not their ids', () => {
    const f = form(
      [
        field('|6|text|WIDGET', 'prompt', { label: 'text', kind: 'multiline', value: 'a harbour at dusk, boats moored along the quay, soft light' }),
        field('|3|steps|WIDGET', 'other', { label: 'steps', value: 24 }),
        field('|3|seed|WIDGET', 'seed', { label: 'seed', seedMode: 'random', value: 1 }),
        field('|4|ckpt_name|WIDGET', 'model', { label: 'ckpt_name', kind: 'choice', value: 'old/model.safetensors' })
      ],
      { id: saved.snapshot }
    )
    const rows = changedRows({ ...saved, values: { ...saved.values, '|4|ckpt_name|WIDGET': 'sdxl/new_model.safetensors' } }, f, layout({ labels: { '|3|steps|WIDGET': 'Steps taken' } }))
    expect(rows).toEqual([
      { label: 'Steps taken', value: '30' },
      { label: 'Ckpt name', value: 'new_model.safetensors' }
    ])
    for (const r of rows) expect(r.label).not.toContain('|')
  })

  it('writes a value in words: a reference is a picture, a boolean On or Off, a long text is cut', () => {
    expect(valueText(`input:${'a'.repeat(64)}`)).not.toContain('input:')
    expect(valueText(true)).toBe('On')
    expect(valueText(false)).toBe('Off')
    expect(valueText('x'.repeat(500))).toHaveLength(240)
    expect(valueText('dir/sub/file.safetensors', 'choice')).toBe('file.safetensors')
  })
})
