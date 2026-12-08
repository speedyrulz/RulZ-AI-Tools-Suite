import { describe, expect, it } from 'vitest'
import {
  buildLayout, changedKeys, expertOptions, formatOverrides, gpuLabel, groupSummary, guessKind, hasExperts, isOn, itemState, moveRow, normPath, numText,
  ownerSetting, parseNumberText, parseOverrides, parseTrainRoute, raceRowsFromValue, raceValueFromRows, sameValue, sectionCounts, setRowMember, shownItems,
  sortIssues, tickDataset, toggleDevice, trainHref, untickDataset, controlKind, followsText, levelShows, editorShouldTake, summaryWait, draftKey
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

  it('works out the kind of a control: the schema first, else from the draft', () => {
    const d = draftFixture()
    expect(controlKind('dora', schema, d)).toBe('switch')
    expect(controlKind('dora', { ...schema, controls: undefined }, d)).toBe('switch')
    expect(controlKind('lora_rank', { ...schema, controls: undefined }, d)).toBe('number')
    expect(controlKind('network_type', { ...schema, controls: undefined }, d)).toBe('select')
    expect(controlKind('job_name', { ...schema, controls: undefined }, d)).toBe('text')
    expect(guessKind('datasets', [], undefined)).toBe('datasets')
    expect(guessKind('race_configs', [], undefined)).toBe('race_rows')
    expect(guessKind('merge_loras', [], undefined)).toBe('merge_rows')
    expect(guessKind('x', null, undefined)).toBe('number')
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
  it('reads and writes "setting=value, ..." like the classic page', () => {
    expect(parseOverrides('learning_rate=2e-4, lora_targets=[q, k, v], dora=yes, name="a b"')).toEqual({ learning_rate: 0.0002, lora_targets: ['q', 'k', 'v'], dora: true, name: 'a b' })
    expect(parseOverrides('')).toEqual({})
    expect(parseOverrides('seed=7, ')).toEqual({ seed: 7 })
    expect(() => parseOverrides('learning_rate')).toThrow("'learning_rate' is not setting=value")
    expect(formatOverrides({ learning_rate: 0.0002, lora_targets: ['q', 'k'], dora: true, text: 'a b' })).toBe('learning_rate=0.0002, lora_targets=[q, k], dora=true, text="a b"')
  })
  it('makes rows from the draft and the draft from rows', () => {
    const rows = raceRowsFromValue([{ name: 'c1', learning_rate: 0.0002 }, { name: 'c2' }])
    expect(rows).toEqual([{ name: 'c1', text: 'learning_rate=0.0002' }, { name: 'c2', text: '' }])
    const allowed = new Set(['learning_rate', 'seed'])
    const p = raceValueFromRows([...rows, { name: '', text: 'rank=4' }, { name: 'bad', text: 'oops' }], allowed)
    expect(p.value[0]).toEqual({ name: 'c1', learning_rate: 0.0002 })
    expect(p.value[2]).toEqual({ name: 'c3', rank: 4 })
    expect(p.shared).toEqual(['', '', 'rank', ''])
    expect(p.errors[3]).toBe("Cannot read this: 'oops' is not setting=value")
    expect(p.errors.slice(0, 3)).toEqual(['', '', ''])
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
    expect(expertOptions({ both: 'Both', high: 'High' })).toEqual([['both', 'Both'], ['high', 'High']])
    expect(expertOptions(['both', 'low'])).toEqual([['both', 'both'], ['low', 'low']])
    expect(expertOptions(undefined)).toHaveLength(3)
    expect(hasExperts('Wan 2.2 T2V-A14B')).toBe(true)
    expect(hasExperts('Wan 2.2 TI2V-5B')).toBe(false)
    expect(hasExperts(undefined)).toBe(false)
  })
  it('names GPUs and keeps the order a person ticked them in', () => {
    expect(gpuLabel({ id: 'cuda:0', name: 'RTX 5090', vram_gb: 31.6 })).toBe('RTX 5090 (32 GB)')
    expect(gpuLabel({ id: 'cpu', name: 'cpu' })).toBe('cpu')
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
