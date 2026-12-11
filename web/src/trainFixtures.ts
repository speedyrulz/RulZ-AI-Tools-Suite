// Small hand-made fixtures of the version 2 shapes (docs/new-ui-contract.md, phase 3 release 2), for the tests.
import type { Draft, Estimates, GuideCatalog, GuideState, Offer, RecipeList, RunSet, Schema, SchemaSetting, Summary, TrainOptions } from './trainTypes'

let n = 0
export function setting(over: Partial<SchemaSetting> & { key: string }): SchemaSetting {
  n++
  return {
    type: 'float',
    level: 'all',
    section: 'Adapter',
    section_order: 4,
    subgroup: 'Type and size',
    order: n,
    label: over.key,
    hint: `hint of ${over.key}`,
    form_keys: [over.key],
    form_key: over.key,
    ...over
  }
}

const SECTIONS = ['Goal and model', 'Dataset', 'Training', 'Adapter', 'Likeness', 'Previews and saving', 'Experiment', 'Where to run', 'Tool (not a setting)', 'Summary panel']

export function schemaFixture(): Schema {
  n = 0
  const targetKeys = ['target_q', 'target_k']
  return {
    version: 1,
    sections: SECTIONS.map((name, i) => ({ name, order: i + 1 })),
    settings: [
      setting({ key: 'model_preset', type: 'str', section: 'Goal and model', section_order: 1, subgroup: 'Model', label: 'Model', form_keys: ['model_preset'] }),
      setting({ key: 'model_path', type: 'str', section: 'Goal and model', section_order: 1, subgroup: 'Model', label: 'Model path', form_keys: ['model_preset', 'model_path'], form_key: null }),
      setting({ key: 'datasets', type: 'list[dict]', section: 'Dataset', section_order: 2, subgroup: 'Datasets', label: '', form_keys: ['datasets'], level: 'guided' }),
      setting({ key: 'dataset_dir', type: 'str', section: 'Dataset', section_order: 2, subgroup: 'Datasets', label: '', form_keys: ['datasets'], level: 'guided' }),
      setting({ key: 'learning_rate', section: 'Training', section_order: 3, subgroup: 'Length and learning rate', label: 'Learning rate', level: 'guided' }),
      setting({ key: 'lora_rank', type: 'int', label: 'Rank', level: 'guided' }),
      setting({ key: 'lora_alpha', label: 'Alpha' }),
      setting({ key: 'network_type', type: 'str', label: 'Adapter type (LoRA, LoKr)' }),
      setting({ key: 'dora', type: 'bool', level: 'experimental', label: 'DoRA' }),
      setting({ key: 'lora_targets', type: 'list[str]', level: 'config', subgroup: 'Layers and blocks', label: 'Layers', form_keys: targetKeys, form_key: null }),
      setting({ key: 'lora_dropout', level: 'config', subgroup: 'Layers and blocks', label: 'Dropout' }),
      setting({ key: 'element_boost', type: 'bool', level: 'experimental', section: 'Likeness', section_order: 5, subgroup: 'Regions and loss watch', label: 'Element boost' }),
      setting({ key: 'element_boost_weight', level: 'experimental', section: 'Likeness', section_order: 5, subgroup: 'Regions and loss watch', label: 'Boost weight' }),
      setting({ key: 'reward_steps', type: 'int', level: 'experimental', section: 'Likeness', section_order: 5, subgroup: 'Controller', label: 'Reward steps' }),
      setting({ key: 'reward_lr', level: 'experimental', section: 'Likeness', section_order: 5, subgroup: 'Controller', label: 'Reward learning rate', notes: 'only with Reward steps; split: Reward' }),
      setting({ key: 'race_configs', type: 'list[dict]', level: 'experimental', section: 'Experiment', section_order: 7, subgroup: 'Race settings', label: 'Configurations', form_keys: ['race_configs'] }),
      setting({ key: 'race', type: 'bool', level: 'experimental', section: 'Experiment', section_order: 7, subgroup: 'Run as', label: 'Race' }),
      setting({ key: 'device', type: 'str', section: 'Where to run', section_order: 8, subgroup: 'GPUs', label: 'Training GPU' }),
      setting({ key: 'soup_rank', type: 'int', section: 'Tool (not a setting)', section_order: 9, subgroup: 'Seed soup', label: 'Soup rank' }),
      setting({ key: 'job_name', type: 'str', section: 'Summary panel', section_order: 10, subgroup: 'Run name and output folder', label: 'Job name', level: 'guided' }),
      setting({ key: 'no_control', type: 'str', section: 'Training', section_order: 3, subgroup: 'Length and learning rate', label: 'No control', form_keys: [], form_key: null })
    ],
    controls: {
      lora_rank: { kind: 'number', label: 'Rank', min: 1, max: 4096, step: 1 },
      learning_rate: { kind: 'number', label: 'Learning rate' },
      lora_alpha: { kind: 'number', label: 'Alpha' },
      network_type: { kind: 'select', label: 'Adapter type' },
      dora: { kind: 'switch', label: 'DoRA' },
      model_preset: { kind: 'select', label: 'Model' },
      model_path: { kind: 'text', label: 'Model path' },
      job_name: { kind: 'text', label: 'Job name' },
      datasets: { kind: 'datasets', label: 'Datasets' },
      race_configs: {
        kind: 'race_rows',
        label: 'Configurations',
        rows_of: {
          name: { kind: 'text', label: 'Name' },
          settings: {
            learning_rate: { control: true },
            optimizer: { control: true },
            seed: { control: true },
            keel_gauge: { control: true },
            hull_betas: { type: 'numbers', label: 'Hull betas' },
            hull_face_safe: { type: 'switch', label: 'Hull face-safe gain' },
            lora_targets: { type: 'names', label: 'Layer groups', choices: ['q', 'k', 'v'] },
            lora_dropout: { type: 'number', label: 'LoRA dropout (0 = off)' }
          }
        }
      },
      optimizer: { kind: 'select', label: 'Optimizer' },
      seed: { kind: 'number', label: 'Seed' },
      keel_gauge: { kind: 'switch', label: 'Keel gauge' },
      race: { kind: 'switch', label: 'Race' },
      element_boost: { kind: 'switch', label: 'Element boost' },
      element_boost_weight: { kind: 'number', label: 'Boost weight' },
      reward_steps: { kind: 'number', label: 'Reward steps' },
      reward_lr: { kind: 'number', label: 'Reward learning rate' },
      target_q: { kind: 'checkbox', label: 'q' },
      target_k: { kind: 'checkbox', label: 'k' },
      device: { kind: 'select', label: 'Training GPU' }
    }
  }
}

export function draftFixture(over: Partial<Draft> = {}): Draft {
  return {
    version: 2,
    id: '9f2c41d07ab35e61',
    rev: 12,
    values: {
      model_preset: 'Krea-2-Raw', model_path: 'org/krea', datasets: [], learning_rate: 0.0001, lora_rank: 32, lora_alpha: 32, network_type: 'lora',
      dora: false, element_boost: false, element_boost_weight: 1.5, reward_steps: 0, reward_lr: 0.00001, race: false, race_configs: [], target_q: true, target_k: false,
      device: 'cuda:0', job_name: 'elena_v4', output_dir: 'output'
    },
    fields: {
      lora_alpha: { enabled: true, visible: true, yours: false, follows: 'lora_rank' },
      lora_rank: { enabled: true, visible: true, yours: true },
      learning_rate: { enabled: false, visible: true, yours: true, note: 'prodigyplus sets it' },
      network_type: { options: [['lora', 'LoRA'], ['lokr', 'LoKr']] },
      optimizer: { options: [['adamw', 'AdamW'], ['automagic', 'Automagic']] },
      device: { options: [['cuda:0', 'cuda:0'], ['cpu', 'cpu']] },
      model_path: { visible: false }
    },
    config: {},
    issues: [],
    base: null,
    undo: null,
    notices: [],
    errors: [],
    ...over
  }
}

// ---------------------------------------------------------------- Guided (release 3a), in the contract's shapes

export function guideCatalogFixture(): GuideCatalog {
  return {
    goals: [
      { id: 'character', icon: 'person', title: 'Character / person', text: 'A particular person or character. Scored by likeness checks.', kind: null },
      { id: 'style', icon: 'palette', title: 'Style', text: 'An art or photo style that applies to anything.', kind: 'style' },
      { id: 'object', icon: 'category', title: 'Object', text: 'An animal, product or thing.', kind: 'thing' }
    ],
    focuses: [
      { id: 'face_only', icon: 'face', title: 'Face only', text: 'The face alone.', note: 'face only: face 3 / person 1' },
      { id: 'face_focus', icon: 'face_retouching_natural', title: 'Face focus', text: 'The face first, the body second.', note: 'face focus: face 3 / person 1.5' },
      { id: 'face_body', icon: 'accessibility_new', title: 'Face and body', text: 'Both the same.', note: 'face and body: 1.5 / 1.5' },
      { id: 'body_focus', icon: 'directions_walk', title: 'Body focus', text: 'The build first.', note: 'body focus: 1.5 / 3' },
      { id: 'body_only', icon: 'emoji_people', title: 'Body only', text: 'The build alone.', note: 'body only: 1 / 3' }
    ],
    evidence: {
      measured: { badge: 'Measured gain', text: 'Measured a gain.' },
      worse: { badge: 'Looked worse here', text: 'Scored below the plain setup.' },
      untested: { badge: 'Not tested yet', text: 'Built and working, nobody has measured it.' }
    },
    extra_groups: ['Adapter and optimizer', 'Likeness boosters', 'Compare setups'],
    likeness_groups: ['Likeness boosters', 'Compare setups'],
    extras: [
      { key: 'dora', group: 'Adapter and optimizer', title: 'DoRA', badge: 'measured', badge_text: 'Measured gain', badge_tip: 'Measured on more than one seed.', short: 'Splits each weight into size and direction.', what: 'DoRA trains a size and a direction apart.', tested: 'Two seeds of one set: +2 points.', cost: 'About 12% slower.', control: 'switch', options: {}, off: false, sub: [] },
      { key: 'element_boost', group: 'Likeness boosters', title: 'Element boost', badge: 'untested', badge_text: 'Not tested yet', badge_tip: 'Nobody has measured whether it improves the likeness.', short: 'Weighs the subject more in the loss.', what: 'Counts the subject more.', tested: 'Not measured.', cost: 'No extra time.', control: 'switch', options: {}, off: false, sub: ['element_boost_weight'] },
      { key: 'race', group: 'Compare setups', title: 'Configuration race', badge: 'worse', badge_text: 'Looked worse here', badge_tip: 'Scored below the plain setup.', short: 'Runs several setups side by side.', what: 'A race.', tested: 'One seed.', cost: 'More GPU time.', control: 'switch', options: {}, off: false, sub: [] }
    ]
  }
}

export function guidedSchemaFixture(): Schema {
  const s = schemaFixture()
  return {
    ...s,
    settings: [...s.settings, setting({ key: 'steps', type: 'int', section: 'Training', section_order: 3, subgroup: 'Length and learning rate', label: 'Steps', level: 'guided' })],
    controls: { ...s.controls, steps: { kind: 'number', label: 'Steps', min: 1 } },
    guide: guideCatalogFixture()
  }
}

export function offersFixture(): Offer[] {
  return [
    { key: 'steps', value: 4000, text: '4000', reason: 'Small dataset: more steps.', applied: false, auto: true, visible: true },
    { key: 'lora_rank', value: 16, text: '16', reason: 'A smaller rank is enough for a face.', applied: false, auto: false, visible: true },
    { key: 'learning_rate', value: 0.0001, text: '0.0001', reason: 'The measured rate.', applied: true, auto: true, visible: true },
    { key: 'dora', value: true, text: 'on', reason: 'Not shown for this model.', applied: false, auto: false, visible: false }
  ]
}

export function guideStateFixture(over: Partial<GuideState> = {}): GuideState {
  return {
    goal: 'character', focus: 'face_focus', set_up: false, extras_yes: null, extras_open: false, family: 'krea2', model_auto: null,
    extras: { dora: { shown: true, on: false, off: false }, element_boost: { shown: true, on: false, off: false }, race: { shown: false, on: false, off: false } },
    gpus: [{ index: 0, name: 'RTX 5090', total: 32607 }],
    scan: null,
    ...over
  }
}

/** A draft that carries the Guide's state and its offers. */
export function guidedDraftFixture(over: Partial<Draft> = {}, guide: Partial<GuideState> = {}): Draft {
  const d = draftFixture()
  return { ...d, values: { ...d.values, steps: 3000, noise_files: '' }, guide: guideStateFixture(guide), offers: offersFixture(), ...over }
}

export const recipesFixture: RecipeList = {
  recipes: [
    { id: 'character', name: 'Character / person', builtin: true, text: 'A particular person.', icon: 'person', goal: 'character' },
    { id: 'style', name: 'Style', builtin: true, text: 'A style.', icon: 'palette', goal: 'style' },
    { id: 'object', name: 'Object', builtin: true, text: 'A thing.', icon: 'category', goal: 'object' },
    { id: 'fast-face', name: 'Fast face', builtin: false, created: '2026-12-10', count: 7 },
    { id: 'one', name: 'One', builtin: false, created: '2026-12-10', count: 1 }
  ],
  unreadable: ['broken.yaml']
}

export function summaryFixture(over: Partial<Summary> = {}): Summary {
  return {
    id: '9f2c41d07ab35e61',
    rev: 12,
    rows: [{ label: 'Job', text: 'elena_v4' }, { label: 'Dataset', text: 'nvrss_elena: 62 images, 62 captioned' }],
    notes: { steps: 'About 96 epochs: 3,000 steps', race: '', noise: '' },
    issues: [
      { level: 'info', message: 'A note', blocks: [] },
      { level: 'error', message: 'Dataset folder not found: D:/x', blocks: ['start'] },
      { level: 'warning', message: 'Rank is high', blocks: [] }
    ],
    changes: [{ key: 'lora_rank', label: 'Rank', value: 64, app: 32 }],
    start: { can: false, why: 'Dataset folder not found: D:/x' },
    queue: { can: true, why: '' },
    later: 'Some checks run when you press Start: whether a run started elsewhere is still going.',
    ...over
  }
}

export const optionsFixture: TrainOptions = {
  gpus: [{ id: 'cuda:0', label: 'cuda:0', name: null, vram_gb: null }, { id: 'cuda:1', label: 'cuda:1', name: null, vram_gb: null }],
  configs: ['configs/elena.yaml'],
  megapixels: [0.25, 0.5, 1, 1.5],
  dataset_kinds: ['auto', 'person', 'thing', 'style'],
  race: { groups: [{ name: 'LR & optimizer', keys: ['learning_rate', 'optimizer'] }, { name: 'Seed', keys: ['seed'] }] },
  merge_experts: [{ value: 'both', label: 'Both experts' }, { value: 'high', label: 'High-noise expert' }, { value: 'low', label: 'Low-noise expert' }]
}

// ---------------------------------------------------------------- release 3b: run sets and estimates

/** The server's run set for a seeds text of the form "a-b" or "a, b, c" (a tiny parser, enough for the fixtures). */
export function runSetFixture(text: string, job = 'elena'): RunSet {
  const range = /^(\d+)-(\d+)$/.exec(text.trim())
  const seeds = range ? Array.from({ length: Number(range[2]) - Number(range[1]) + 1 }, (_, i) => Number(range[1]) + i) : text.split(',').map((x) => Number(x.trim())).filter((x) => Number.isFinite(x) && x >= 0 && x.toString() !== 'NaN')
  return { count: seeds.length, runs: seeds.map((seed) => ({ seed, job: `${job}_s${seed}` })) }
}

export function estimatesFixture(over: Partial<Estimates> = {}): Estimates {
  return {
    id: '9f2c41d07ab35e61',
    rev: 12,
    vram: { text: 'Fits in 32 GB (about 24 GB used)', level: 'ok', basis: 'Your run elena_v3 on cuda:0' },
    time: { text: 'About 2 h to 2 h 30 min', level: 'warn', basis: '3 finished runs like this one' },
    disk: { text: 'No finished run like this one to measure', level: 'unknown', basis: 'Needs a finished run with the same settings' },
    ...over
  }
}
