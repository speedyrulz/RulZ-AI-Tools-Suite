import { describe, expect, it } from 'vitest'
import {
  effectiveView, evidenceTone, gpuText, guidedSteps, hasGuide, iconName, offerLabel, pendingOffers, readView, scanText, shownExtras,
  showNoiseCheck, subItems, visibleOffers, VIEW_KEY, writeView
} from './guideModel'
import { guideCatalogFixture, guidedDraftFixture, guidedSchemaFixture } from './trainFixtures'
import { buildLayout } from './trainModel'
import { placeFromPath } from './router'

const schema = guidedSchemaFixture()
const layout = buildLayout(schema)
const cat = guideCatalogFixture()

describe('which view opens', () => {
  it('is Guided while the draft is not set up and All settings after, unless the person chose', () => {
    expect(effectiveView(null, true, false)).toBe('guided')
    expect(effectiveView(null, true, true)).toBe('all')
    expect(effectiveView('all', true, false)).toBe('all')
    expect(effectiveView('guided', true, true)).toBe('guided')
  })
  it('has only All settings on a server that sends no Guide', () => {
    expect(effectiveView('guided', false, false)).toBe('all')
    expect(hasGuide(guidedDraftFixture(), guidedSchemaFixture())).toBe(true)
    expect(hasGuide(guidedDraftFixture(), { ...schema, guide: undefined })).toBe(false)
    expect(hasGuide({ ...guidedDraftFixture(), guide: undefined }, schema)).toBe(false)
  })
  it('remembers the choice in the browser, and survives a browser that keeps nothing', () => {
    const mem = new Map<string, string>()
    const store = { getItem: (k: string) => mem.get(k) ?? null, setItem: (k: string, v: string) => void mem.set(k, v) }
    expect(readView(store)).toBeNull()
    writeView('all', store)
    expect(mem.get(VIEW_KEY)).toBe('all')
    expect(readView(store)).toBe('all')
    mem.set(VIEW_KEY, 'nonsense')
    expect(readView(store)).toBeNull()
    const refusing = { getItem: () => { throw new Error('no') }, setItem: () => { throw new Error('no') } }
    expect(readView(refusing)).toBeNull()
    expect(() => writeView('guided', refusing)).not.toThrow()
    expect(readView(null)).toBeNull()
  })
  it('opens /app/ on the Train page', () => {
    expect(placeFromPath('/app/')).toBe('train')
    expect(placeFromPath('/app')).toBe('train')
  })
})

describe('the offers', () => {
  const d = guidedDraftFixture()
  it('lists the visible ones, and of those the ones not in use yet', () => {
    expect(visibleOffers(d).map((o) => o.key)).toEqual(['steps', 'lora_rank', 'learning_rate'])
    expect(pendingOffers(d).map((o) => o.key)).toEqual(['steps', 'lora_rank'])
  })
  it('names a setting by the settings list, else the control, else the key', () => {
    expect(offerLabel('lora_rank', layout, schema, d)).toBe('Rank')
    expect(offerLabel('steps', layout, schema, d)).toBe('Steps')
    expect(offerLabel('mystery', layout, schema, d)).toBe('mystery')
  })
})

describe('the extras', () => {
  it('lists only the ones the draft shows, grouped in the catalogue order', () => {
    const groups = shownExtras(cat, guidedDraftFixture())
    expect(groups.map((g) => [g.group, g.extras.map((e) => e.key)])).toEqual([['Adapter and optimizer', ['dora']], ['Likeness boosters', ['element_boost']]])
  })
  it('colours the evidence: measured ok, worse or mixed a warning, the rest neutral', () => {
    expect(evidenceTone('measured')).toBe('ok')
    expect(evidenceTone('worse')).toBe('warn')
    expect(evidenceTone('mixed')).toBe('warn')
    expect(['others', 'cost', 'untested', 'tool'].map(evidenceTone)).toEqual(['neutral', 'neutral', 'neutral', 'neutral'])
  })
  it("draws an extra's own settings only while its owner switch is on", () => {
    const eb = cat.extras.find((e) => e.key === 'element_boost')!
    expect(subItems(eb, layout, guidedDraftFixture()).map((i) => i.id)).toEqual([])
    const on = guidedDraftFixture()
    on.values.element_boost = true
    expect(subItems(eb, layout, on).map((i) => i.id)).toEqual(['element_boost_weight'])
  })
})

describe('the basics and the facts', () => {
  it('are the settings of level guided, one step per section', () => {
    const steps = guidedSteps(layout, guidedDraftFixture())
    expect(steps.map((s) => [s.id, s.items.map((i) => i.id)])).toEqual([
      ['dataset', ['datasets']],
      ['training', ['learning_rate', 'steps']],
      ['adapter', ['lora_rank']]
    ])
  })
  it('says a GPU and the scan in a line', () => {
    expect(gpuText({ index: 0, name: 'RTX 5090', total: 32607 })).toBe('RTX 5090, 32 GB')
    expect(gpuText({ index: 1, name: 'CPU', total: 0 })).toBe('CPU')
    expect(scanText({ images: 62, captioned: 62, median_mp: 1, outliers: 0, missing: 0 })).toBe('62 images, 62 captioned, median 1.0 MP')
    expect(scanText({ images: 1, captioned: 0, median_mp: null, outliers: 2, missing: 1 })).toBe('1 image, 0 captioned, 2 outliers, 1 missing')
  })
  it('maps the Wizard icon names and has a plain one for a name it does not know', () => {
    expect(iconName('person')).toBe('User')
    expect(iconName('directions_walk')).toBe('Footprints')
    expect(iconName('something_new')).toBe('Sparkles')
  })
})

describe('the noise check button', () => {
  it('shows while LoRA files are listed and the switch is not hidden', () => {
    expect(showNoiseCheck(guidedDraftFixture())).toBe(false)
    const listed = guidedDraftFixture()
    listed.values.noise_files = 'a.safetensors\nb.safetensors'
    expect(showNoiseCheck(listed)).toBe(true)
    listed.values.noise_files = '   '
    expect(showNoiseCheck(listed)).toBe(false)
    listed.values.noise_files = 'a.safetensors'
    listed.fields.noise_run = { visible: false }
    expect(showNoiseCheck(listed)).toBe(false)
  })
})
