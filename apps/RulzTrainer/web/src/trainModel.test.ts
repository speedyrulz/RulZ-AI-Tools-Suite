import { describe, expect, it } from 'vitest'
import {
  addRefPath, buildLayout, changedKeys, expertOptions, gpuLabel, groupSummary, isOn, itemState, moveRow, normPath, numText, newPair, oddText, pairFromValue, pairValue,
  ownerSetting, parseNumberText, parseTrainRoute, raceOffer, raceRowsFromValue, raceSpecs, raceValueFromRows, sameValue, sectionCounts, setRowMember, shownItems,
  sortIssues, tickDataset, toggleDevice, trainHref, untickDataset, controlKind, controlLabel, itemLabel, followsText, levelShows, editorShouldTake, summaryWait, draftKey
} from './trainModel'
import { draftFixture, schemaFixture, setting } from './trainFixtures'

describe('the address', () => {
  it('reads the section and the open cards', () => {
    expect(parseTrainRoute('/app/train', '')).toEqual({ section: null, open: null })
    expect(parseTrainRoute('/app/train/likeness', '?open=probes,controller')).toEqual({ section: 'likeness', open: ['probes', 'controller'] })
    expect(parseTrainRoute('/app/train/nonsense', '')).toEqual({ section: null, open: null })
    expect(parseTrainRoute('/app/train/where', '?open=')).toEqual({ section: 'where', open: [] })
  })
  it('writes it back', () => {
    expect(trainHref(null)).toBe('/app/train')
    expect(trainHref('adapter')).toBe('/app/train/adapter')
    expect(trainHref('adapter', ['type-and-size'])).toBe('/app/train/adapter?open=type-and-size')
    expect(trainHref('adapter', [])).toBe('/app/train/adapter?open=')
  })
})

describe('values', () => {
  it('compares numbers as numbers and ignores absent optional members', () => {
    expect(sameValue(32, 32.0)).toBe(true)
    expect(sameValue(32, 33)).toBe(false)
    expect(sameValue(null, undefined)).toBe(true)
    expect(sameValue('a', 'a')).toBe(true)
    expect(sameValue([{ path: 'a', trigger: '' }], [{ path: 'a' }])).toBe(true)
    expect(sameValue([{ path: 'a', repeats: 1 }], [{ path: 'a', repeats: 2 }])).toBe(false)
    expect(sameValue([1, 2], [2, 1])).toBe(false)
  })
  it('reads a number box', () => {
    expect(parseNumberText('')).toBeNull()
    expect(parseNumberText(' 32 ')).toBe(32)
    expect(parseNumberText('1e-4')).toBe(0.0001)
    expect(parseNumberText('.5')).toBe(0.5)
    expect(parseNumberText('1e')).toBe('bad')
    expect(parseNumberText('abc')).toBe('bad')
    expect(numText(null)).toBe('')
    expect(numText(0.0001)).toBe('0.0001')
  })
  it('knows what is switched on', () => {
    expect([isOn(true), isOn(false), isOn(0), isOn(3), isOn(''), isOn('face'), isOn('off')]).toEqual([true, false, false, true, false, true, false])
  })
})

describe('the settings model', () => {
  const schema = schemaFixture()
  const layout = buildLayout(schema)
  const names = (id: string) => layout.sections.find((s) => s.id === id)?.groups.map((g) => `${g.name}:${g.items.map((i) => i.id).join('+')}`)

  it('has the eight sections in order and leaves out tools and settings with no control', () => {
    expect(layout.sections.map((s) => s.id)).toEqual(['goal', 'dataset', 'training', 'adapter', 'likeness', 'experiment', 'where'])
    expect(layout.byControl.has('soup_rank')).toBe(false)
    expect(layout.byControl.has('no_control')).toBe(false)
  })
  it('draws each form key once, at the first setting that lists it', () => {
    expect(names('goal')).toEqual(['Model:model_preset+model_path'])
    expect(layout.byControl.get('model_preset')?.id).toBe('model_preset')
    expect(layout.byControl.get('model_path')?.controls).toEqual(['model_path'])
    expect(names('dataset')).toEqual(['Datasets:datasets'])
  })
  it('shows every level but config, and lets the layer boxes in', () => {
    expect(levelShows(setting({ key: 'a', level: 'config' }))).toBe(false)
    expect(levelShows(setting({ key: 'b', level: 'guided' }))).toBe(true)
    const adapter = names('adapter')!.join('|')
    expect(adapter).toContain('lora_targets')
    expect(adapter).not.toContain('lora_dropout')
    expect(layout.byControl.get('target_q')?.composite).toBe('targets')
  })
  it('puts the summary panel settings aside', () => {
    expect(layout.summaryItems.map((i) => i.id)).toEqual(['job_name'])
    expect(layout.byControl.get('job_name')?.id).toBe('job_name')
  })
  it('knows the composites', () => {
    expect(layout.byControl.get('datasets')?.composite).toBe('datasets')
    expect(layout.byControl.get('race_configs')?.composite).toBe('race')
  })
  it('finds the switch that owns an experimental extra', () => {
    const all = schema.settings
    const by = (k: string) => all.find((s) => s.key === k)!
    expect(ownerSetting(by('element_boost_weight'), all)?.key).toBe('element_boost')
    expect(ownerSetting(by('reward_lr'), all)?.key).toBe('reward_steps')
    expect(ownerSetting(by('race_configs'), all)?.key).toBe('race')
    expect(ownerSetting(by('dora'), all)).toBeNull()
    expect(ownerSetting(by('lora_rank'), all)).toBeNull()
  })

  it('hides a control the draft says is not visible, and an extra whose switch is off', () => {
    const d = draftFixture()
    const goal = layout.sections.find((s) => s.id === 'goal')!.groups[0].items.map((i) => i.id)
    expect(goal).toEqual(['model_preset', 'model_path'])
    expect(itemState(layout.byControl.get('model_path')!, d, layout).shown).toBe(false)
    const likeness = layout.sections.find((s) => s.id === 'likeness')!
    expect(likeness.groups.flatMap((g) => shownItems(g, d, layout)).map((i) => i.id)).toEqual(['element_boost', 'reward_steps'])
    const on = draftFixture({ values: { ...d.values, element_boost: true, reward_steps: 100 } })
    expect(likeness.groups.flatMap((g) => shownItems(g, on, layout)).map((i) => i.id)).toEqual(['element_boost', 'element_boost_weight', 'reward_steps', 'reward_lr'])
  })
  it('treats a missing visible as visible and carries the engine note', () => {
    const d = draftFixture()
    const st = itemState(layout.byControl.get('learning_rate')!, d, layout)
    expect(st).toEqual({ shown: true, enabled: false, notes: ['prodigyplus sets it'] })
    expect(itemState(layout.byControl.get('network_type')!, d, layout).enabled).toBe(true)
  })
  it('keeps an extra whose owner is itself hidden hidden', () => {
    const d = draftFixture()
    d.values.race = true
    d.fields.race = { visible: false }
    expect(itemState(layout.byControl.get('race_configs')!, d, layout).shown).toBe(false)
  })

  it('reads the kind of a control from the settings list (every control is described)', () => {
    expect(controlKind('dora', schema)).toBe('switch')
    expect(controlKind('lora_rank', schema)).toBe('number')
    expect(controlKind('network_type', schema)).toBe('select')
    expect(controlKind('job_name', schema)).toBe('text')
    expect(controlKind('datasets', schema)).toBe('datasets')
    expect(controlKind('race_configs', schema)).toBe('race_rows')
  })

  it('reads a label from the draft first, then the settings list', () => {
    const d = draftFixture()
    expect(controlLabel('lora_rank', d, schema)).toBe('Rank')
    d.fields.model_path = { label: 'Single file' }
    expect(controlLabel('model_path', d, schema)).toBe('Single file')
    const item = layout.byControl.get('model_path')!
    expect(itemLabel(item, schema, d)).toBe('Single file')
    expect(itemLabel(item, schema)).toBe('Model path')
  })

  it('says what a closed card holds, in one line', () => {
    const d = draftFixture()
    const g = layout.sections.find((s) => s.id === 'adapter')!.groups.find((x) => x.name === 'Type and size')!
    expect(groupSummary(g, d, layout, schema)).toBe('Rank 32, Alpha follows rank, Adapter type LoRA')
    d.fields.lora_alpha.yours = true
    d.fields.network_type = { options: [['lora', 'LoRA (the default)'], ['lokr', 'LoKr']] }
    expect(groupSummary(g, d, layout, schema)).toBe('Rank 32, Alpha 32, Adapter type LoRA')
    expect(followsText('lora_alpha', draftFixture(), layout)).toBe('follows rank')
  })
})

describe('the summary', () => {
  it('lists errors, then warnings, then notes, each text once', () => {
    const out = sortIssues([
      { level: 'info', message: 'n' },
      { level: 'warning', message: 'w1' },
      { level: 'error', message: 'e' },
      { level: 'warning', message: 'w2' },
      { level: 'error', message: 'e' }
    ])
    expect(out.map((i) => i.message)).toEqual(['e', 'w1', 'w2', 'n'])
  })
  it('counts changes and issues per section', () => {
    const layout = buildLayout(schemaFixture())
    const d = draftFixture({ issues: [{ key: 'lora_rank', message: 'bad rank' }, { message: 'no key' }] })
    const c = sectionCounts(d, [{ key: 'learning_rate', label: 'x', value: 1, app: 2 }], layout, ['device'])
    expect(c).toEqual({ training: { changed: 1, issues: 0 }, adapter: { changed: 0, issues: 1 }, where: { changed: 0, issues: 1 } })
    expect(changedKeys([{ key: 'a', label: 'a', value: 1, app: 2 }]).has('a')).toBe(true)
  })
})

describe('race configurations', () => {
  const d = draftFixture()
  const specs = raceSpecs(schemaFixture(), d)

  it('draws each setting with its own control: the kind, the label and the choices come from the settings list and the draft', () => {
    expect(specs.get('learning_rate')).toMatchObject({ kind: 'number', label: 'Learning rate' })
    expect(specs.get('optimizer')).toMatchObject({ kind: 'select', choices: [['adamw', 'AdamW'], ['automagic', 'Automagic']] })
    expect(specs.get('keel_gauge')).toMatchObject({ kind: 'switch' })
    expect(specs.get('hull_betas')).toMatchObject({ kind: 'numbers', label: 'Hull betas' })
    expect(specs.get('lora_targets')).toMatchObject({ kind: 'names', choices: [['q', 'q'], ['k', 'k'], ['v', 'v']] })
    expect(specs.get('hull_face_safe')).toMatchObject({ kind: 'switch' })
  })

  it('offers the settings by the groups of train/options, the rest under Other, and only ones with something to choose', () => {
    const offer = raceOffer(specs, { groups: [{ name: 'LR & optimizer', keys: ['learning_rate', 'optimizer'] }, { name: 'Seed', keys: ['seed'] }] })
    expect(offer.map((g) => g.name)).toEqual(['LR & optimizer', 'Seed', 'Other'])
    expect(offer[2].keys).toEqual(expect.arrayContaining(['keel_gauge', 'hull_betas', 'lora_targets']))
    const bare = raceSpecs(schemaFixture(), { ...d, fields: { ...d.fields, optimizer: {} } })
    expect(raceOffer(bare, undefined).flatMap((g) => g.keys)).not.toContain('optimizer')
  })

  it('makes rows from the draft: a drawable pair is typed, one the editor cannot draw is kept as it came', () => {
    const rows = raceRowsFromValue([{ name: 'c1', learning_rate: 0.0002, 'x y': 3, optimizer: 'nope', hull_betas: [0.9, 0.99] }, { name: 'c2' }], specs)
    expect(rows[0].name).toBe('c1')
    expect(rows[0].pairs.map((p) => [p.key, p.odd])).toEqual([['learning_rate', false], ['x y', true], ['optimizer', true], ['hull_betas', false]])
    expect(rows[0].pairs[3].text).toBe('0.9, 0.99')
    expect(rows[1].pairs).toEqual([])
  })

  it('makes the draft from rows: odd pairs go back untouched, an empty name is the position, an unreadable box is an error', () => {
    const odd = { 'x y': { deep: [1, 2] } }
    const rows = raceRowsFromValue([{ name: 'c1', learning_rate: 0.0002, ...odd }, { name: 'c2' }], specs)
    rows.push({ name: '  ', pairs: [pairFromValue(specs.get('keel_gauge'), 'keel_gauge', true)] })
    const p = raceValueFromRows(rows, specs)
    expect(p.value).toEqual([{ name: 'c1', learning_rate: 0.0002, 'x y': { deep: [1, 2] } }, { name: 'c2' }, { name: 'c3', keel_gauge: true }])
    expect(p.value[0]['x y']).toBe(rows[0].pairs[1].value) // the same value, not a copy of its text
    expect(p.errors).toEqual(['', '', ''])
    rows[0].pairs[0] = { ...rows[0].pairs[0], text: 'abc' }
    expect(raceValueFromRows(rows, specs).errors[0]).toBe('Learning rate: That is not a number.')
    rows[0].pairs[0] = { ...rows[0].pairs[0], text: '' }
    expect(raceValueFromRows(rows, specs).errors[0]).toBe('Learning rate: Needs a number.')
  })

  it('reads typed values: numbers as numbers, a list of numbers, a text, a choice', () => {
    expect(pairValue(specs.get('learning_rate'), pairFromValue(specs.get('learning_rate'), 'learning_rate', 0.5))).toEqual({ ok: true, value: 0.5 })
    expect(pairValue(specs.get('hull_betas'), { key: 'hull_betas', value: [], text: '0.9 0.99, 1', odd: false })).toEqual({ ok: true, value: [0.9, 0.99, 1] })
    expect(pairValue(specs.get('hull_betas'), { key: 'hull_betas', value: [], text: '0.9, x', odd: false }).ok).toBe(false)
    expect(oddText({ a: 1 })).toBe('{"a":1}')
    expect(oddText('abc')).toBe('abc')
  })

  it('starts a new pair from the draft value when its control can hold it', () => {
    expect(newPair(specs.get('learning_rate')!, 0.001)).toMatchObject({ value: 0.001, text: '0.001', odd: false })
    expect(newPair(specs.get('learning_rate')!, undefined)).toMatchObject({ value: 0, text: '0' })
    expect(newPair(specs.get('optimizer')!, 'bogus')).toMatchObject({ value: 'adamw' })
    expect(newPair(specs.get('keel_gauge')!, undefined)).toMatchObject({ value: false })
  })
})

describe('datasets and merge rows', () => {
  it('ticks and unticks a dataset, ignoring slashes and case in the path', () => {
    const a = tickDataset([], 'D:/data/elena', [1.0, 1.5])
    expect(a).toEqual([{ path: 'D:/data/elena', resolutions: [1, 1.5], repeats: 1 }])
    expect(tickDataset(a, 'd:\\data\\Elena\\', [1])).toBe(a)
    expect(tickDataset([], 'x', undefined)).toEqual([{ path: 'x', resolutions: [1], repeats: 1 }])
    expect(untickDataset(a, 'd:\\data\\elena')).toEqual([])
    expect(normPath('D:\\a\\B\\')).toBe('d:/a/b')
  })
  it('changes one member of a row; an emptied one leaves the row', () => {
    const rows = [{ path: 'a', repeats: 1, trigger: 'x' }, { path: 'b', repeats: 1 }]
    expect(setRowMember(rows, 'a', 'trigger', 'elena')).toEqual([{ path: 'a', repeats: 1, trigger: 'elena' }, { path: 'b', repeats: 1 }])
    expect(setRowMember(rows, 'a', 'trigger', '')).toEqual([{ path: 'a', repeats: 1 }, { path: 'b', repeats: 1 }])
  })
  it('moves rows and refuses to move past an end', () => {
    expect(moveRow([1, 2, 3], 1, -1)).toEqual([2, 1, 3])
    expect(moveRow([1, 2, 3], 2, 1)).toEqual([1, 2, 3])
    expect(moveRow([1, 2, 3], 0, -1)).toEqual([1, 2, 3])
  })
  it('knows the experts and which models have them', () => {
    expect(expertOptions([{ value: 'both', label: 'Both' }, { value: 'high', label: 'High' }])).toEqual([['both', 'Both'], ['high', 'High']])
    expect(expertOptions(undefined, [['both', 'Both experts'], ['low', 'Low']])).toEqual([['both', 'Both experts'], ['low', 'Low']])
    expect(expertOptions(undefined)).toHaveLength(3)
  })
  it('names GPUs and keeps the order a person ticked them in', () => {
    // the server's gpus carry the picker's id as `label`; `name` and `vram_gb` stay null in this release
    expect(gpuLabel({ id: 'cuda:0', label: 'cuda:0', name: null, vram_gb: null })).toBe('cuda:0')
    expect(gpuLabel({ id: 'cuda:0', label: 'cuda:0', name: 'RTX 5090', vram_gb: 31.6 })).toBe('RTX 5090 (32 GB)')
    expect(gpuLabel({ id: 'cpu', label: 'cpu' })).toBe('cpu')
    expect(toggleDevice('cuda:1', 'cuda:0', true)).toBe('cuda:1,cuda:0')
    expect(toggleDevice('cuda:1,cuda:0', 'cuda:1', false)).toBe('cuda:0')
    expect(toggleDevice('', 'cuda:0', true)).toBe('cuda:0')
  })
})

describe('the list editors and the summary check', () => {
  it('takes the draft rows when focus left or no change of its own waits, never over a change that waits', () => {
    expect(editorShouldTake([{ a: 1 }], [{ a: 1 }], false, false)).toBe(false)
    expect(editorShouldTake([], [{ a: 1 }], false, true)).toBe(true)
    expect(editorShouldTake([], [{ a: 1 }], true, false)).toBe(true)
    expect(editorShouldTake([], [{ a: 1 }], true, true)).toBe(false)
  })
  const p = (over = {}) => ({ summary: { id: 'x', rev: 3 }, forKey: 'x:3', waiting: false, loading: false, error: null, ...over })
  const d = { id: 'x', rev: 3 }
  it('lets Start through only while the summary is for the draft, nothing waits and the last request worked', () => {
    expect(summaryWait(p(), d, false)).toBeNull()
    expect(summaryWait(p({ waiting: true }), d, false)).toBe('Checking the settings...')
    expect(summaryWait(p({ loading: true }), d, false)).toBe('Checking the settings...')
    expect(summaryWait(p({ forKey: 'x:2' }), d, false)).toBe('Checking the settings...')
    expect(summaryWait(p({ summary: { id: 'x', rev: 2 } }), d, false)).toBe('Checking the settings...')
    expect(summaryWait(p({ summary: { id: 'y', rev: 3 } }), d, false)).toBe('Checking the settings...')
    expect(summaryWait(p(), d, true)).toBe('Sending your change...')
    expect(summaryWait(p({ error: 'boom' }), d, false)).toBe('boom')
    expect(summaryWait(p({ summary: null }), d, false)).toBe('Checking the settings...')
    expect(draftKey(d)).toBe('x:3')
  })
})

describe('addRefPath (a reference line added from a dataset or a Browse)', () => {
  it('adds the path on its own line, after the lines that are there and without blank lines between', () => {
    expect(addRefPath('', 'D:/refs/a')).toBe('D:/refs/a')
    expect(addRefPath('D:/refs/a', 'D:/refs/b')).toBe('D:/refs/a\nD:/refs/b')
    expect(addRefPath('D:/refs/a\n\n  \n', 'D:/refs/b')).toBe('D:/refs/a\nD:/refs/b')
    expect(addRefPath('D:/refs/a\r\nD:/refs/b\r\n', 'D:/refs/c')).toBe('D:/refs/a\nD:/refs/b\nD:/refs/c')
  })
  it('strips the path, and leaves the text alone for an empty one', () => {
    expect(addRefPath('x', '  D:/refs/a  ')).toBe('x\nD:/refs/a')
    expect(addRefPath('x\n', '')).toBe('x\n')
    expect(addRefPath('x\n', '   ')).toBe('x\n')
  })
  it('leaves the text alone when a line already names the path: slash style, a trailing slash, blanks and case do not matter', () => {
    const text = 'D:\\Refs\\Elena\n  d:/other/  \n'
    expect(addRefPath(text, 'd:/refs/elena')).toBe(text)
    expect(addRefPath(text, 'D:/refs/elena/')).toBe(text)
    expect(addRefPath(text, 'D:/other')).toBe(text)
    expect(addRefPath(text, 'D:/./refs//elena')).toBe(text)
    expect(addRefPath(text, 'D:/refs/elena2')).toBe('D:\\Refs\\Elena\n  d:/other/  \nD:/refs/elena2')
  })
})
