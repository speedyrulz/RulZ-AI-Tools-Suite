// The Guided view's rules, without a screen: which view opens, which offers and extras show, the evidence colours, the
// icons, the scan and GPU lines, and when the noise check button shows (docs/new-ui-contract.md, "Phase 3, release 3a").
import { itemLabel, itemState, valueText, type Item, type Layout, type SectionId } from './trainModel'
import type { Draft, GuideCatalog, GuideExtra, GuideGpu, GuideScan, Offer, Schema } from './trainTypes'

// ---------------------------------------------------------------- Guided or All settings

export type TrainView = 'guided' | 'all'
export const VIEW_KEY = 'rulz.train.view'

/** The remembered choice, or null (nothing stored, or a storage the browser refuses). */
export function readView(store: Pick<Storage, 'getItem'> | null = safeStorage()): TrainView | null {
  try {
    const v = store?.getItem(VIEW_KEY)
    return v === 'guided' || v === 'all' ? v : null
  } catch {
    return null
  }
}

export function writeView(v: TrainView, store: Pick<Storage, 'setItem'> | null = safeStorage()): void {
  try {
    store?.setItem(VIEW_KEY, v)
  } catch {
    /* a browser that keeps nothing: the choice lasts until the page is left */
  }
}

function safeStorage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage
  } catch {
    return null
  }
}

/**
 * The view that shows: the person's last choice; with none, Guided while the draft is not set up and All settings after.
 * A server that sends no Guide (no `guide` in the draft or the settings list) has only All settings.
 */
export function effectiveView(chosen: TrainView | null, hasGuide: boolean, setUp: boolean): TrainView {
  if (!hasGuide) return 'all'
  return chosen ?? (setUp ? 'all' : 'guided')
}

export const hasGuide = (draft: Draft | null | undefined, schema: Schema | null | undefined): boolean => !!(draft?.guide && schema?.guide)

// ---------------------------------------------------------------- icons

/** The classic Wizard's Material icon names to the page's Lucide icons (a name it does not know gets a plain one). */
export type GuideIcon = 'User' | 'Palette' | 'Shapes' | 'ScanFace' | 'UserRound' | 'Users' | 'Footprints' | 'PersonStanding' | 'Sparkles'
export const GUIDE_ICON: Record<string, GuideIcon> = {
  person: 'User',
  palette: 'Palette',
  category: 'Shapes',
  face: 'ScanFace',
  face_retouching_natural: 'UserRound',
  accessibility_new: 'Users',
  directions_walk: 'Footprints',
  emoji_people: 'PersonStanding'
}

export const iconName = (material: string): GuideIcon => GUIDE_ICON[material] ?? 'Sparkles'

// ---------------------------------------------------------------- the offers

/** The recommendations the control of which is shown now. */
export const visibleOffers = (draft: Draft): Offer[] => (draft.offers ?? []).filter((o) => o.visible)

/** The ones Apply recommended takes: shown and not held by the draft yet. */
export const pendingOffers = (draft: Draft): Offer[] => visibleOffers(draft).filter((o) => !o.applied)

/** A setting's label for an offer's row: the setting's own, else the control's, else the key. */
export function offerLabel(key: string, layout: Layout, schema: Schema | null, draft: Draft): string {
  const item = layout.byControl.get(key)
  return (item && itemLabel(item, schema, draft)) || draft.fields[key]?.label || layout.labels.get(key) || schema?.controls?.[key]?.label || key
}

/** An offer's key is the owner's value: Use would put the recommendation over it. */
export const isYours = (key: string, draft: Draft, changed: Set<string>): boolean => draft.fields[key]?.yours === true || changed.has(key)

/** What the draft holds for an offer's key, as a short text: the server's wording (`now`, as it words the recommendation), else the bare value. */
export const nowText = (o: Offer, draft: Draft): string => (typeof o.now === 'string' && o.now !== '' ? o.now : valueText(draft.values[o.key]))

// ---------------------------------------------------------------- the extras

export interface ExtraGroup {
  group: string
  extras: GuideExtra[]
}

/** The extras the draft shows now (`guide.extras[key].shown`), grouped in the catalogue's order. */
export function shownExtras(cat: GuideCatalog, draft: Draft): ExtraGroup[] {
  const state = draft.guide?.extras ?? {}
  const shown = cat.extras.filter((e) => state[e.key]?.shown)
  const order = [...cat.extra_groups, ...shown.map((e) => e.group).filter((g) => !cat.extra_groups.includes(g))]
  return [...new Set(order)].map((group) => ({ group, extras: shown.filter((e) => e.group === group) })).filter((g) => g.extras.length > 0)
}

export type Tone = 'ok' | 'warn' | 'neutral'

/** The status colour of an evidence id: a measured gain is ok; worse or mixed or small is a warning; the rest is neutral. */
export function evidenceTone(id: string): Tone {
  if (id === 'measured') return 'ok'
  if (id === 'worse' || id === 'mixed') return 'warn'
  return 'neutral'
}

/** The extra's own settings that the page draws under it while it is on (not the item that holds the extra's switch itself). */
export function subItems(ex: GuideExtra, layout: Layout, draft: Draft): Item[] {
  const own = layout.byControl.get(ex.key)
  const seen = new Set<Item>()
  for (const k of ex.sub) {
    const it = layout.byControl.get(k)
    if (it && it !== own && itemState(it, draft, layout).shown) seen.add(it)
  }
  return [...seen]
}

// ---------------------------------------------------------------- the basics

export interface GuidedStep {
  id: SectionId
  name: string
  items: Item[]
}

/**
 * The basics: the settings of level `guided`, in the settings list's order, one step per section. They are the same
 * settings as All settings, so they are drawn with the same controls. The run name and output folder are in the summary.
 */
export function guidedSteps(layout: Layout, draft: Draft): GuidedStep[] {
  return layout.sections
    .map((s) => ({
      id: s.id,
      name: s.name,
      items: s.groups.flatMap((g) => g.items).filter((it) => it.setting.level === 'guided' && itemState(it, draft, layout).shown)
    }))
    .filter((s) => s.items.length > 0)
}

// ---------------------------------------------------------------- facts

/** "RTX 5090, 32 GB" */
export function gpuText(g: GuideGpu): string {
  const gb = Math.round((g.total || 0) / 1024)
  return gb > 0 ? `${g.name}, ${gb} GB` : g.name
}

/** "62 images, 62 captioned, median 1.0 MP, 2 outliers, 1 missing a caption" (what is zero is left out where it is good news). */
export function scanText(s: GuideScan): string {
  const parts = [`${s.images} ${s.images === 1 ? 'image' : 'images'}`, `${s.captioned} captioned`]
  if (s.median_mp != null) parts.push(`median ${s.median_mp.toFixed(1)} MP`)
  if (s.outliers > 0) parts.push(`${s.outliers} ${s.outliers === 1 ? 'outlier' : 'outliers'}`)
  if (s.missing > 0) parts.push(`${s.missing} missing`)
  return parts.join(', ')
}

// ---------------------------------------------------------------- the noise check

/**
 * The probe noise check button shows while LoRA files are listed and the draft does not hide the switch (Wan 2.2 A14B
 * does).
 */
export function showNoiseCheck(draft: Draft): boolean {
  if (draft.fields.noise_run?.visible === false) return false
  return String(draft.values.noise_files ?? '').trim() !== ''
}
