// Going to a setting: Train > All settings, its section and card open, its control in view and focused. Navigation only:
// a setting that the draft hides is never switched on; the person is told where it is and why it is not shown.
import { useSyncExternalStore } from 'react'
import { navigate } from './nav'
import { readView, writeView } from './guideModel'
import { blockIdOf, blockKey } from './cardBlocks'
import { setBlockOpen } from './blockOpen'
import { toast } from './toast'
import { draftStore } from './trainData'
import {
  isOn, itemLabel, itemState, parseTrainRoute, shortLabel, trainHref,
  type Group, type Item, type Layout, type SectionModel
} from './trainModel'
import type { Draft, Schema } from './trainTypes'

export interface Found {
  item: Item
  section: SectionModel
  group: Group
}

/** The item that draws a setting (by its setting key or any of its control keys), or null: a setting with no control here. */
export function findSetting(layout: Layout | null, key: string): Found | null {
  if (!layout) return null
  for (const section of layout.sections) {
    for (const group of section.groups) {
      for (const item of group.items) {
        if (item.id === key || item.setting.form_key === key || item.controls.includes(key)) return { item, section, group }
      }
    }
  }
  return null
}

/** Why the draft hides a setting ("shown when Reward steps is on"), or null when it is shown (or the draft is not known). */
export function hiddenReason(f: Found, draft: Draft | null | undefined, layout: Layout, schema: Schema | null): string | null {
  if (!draft) return null
  if (itemState(f.item, draft, layout).shown) return null
  const vis = f.item.controls.filter((k) => draft.fields[k]?.visible !== false && k in draft.values)
  if (vis.length > 0 && f.item.owner) {
    const o = layout.byControl.get(f.item.owner)
    const name = o ? shortLabel(itemLabel(o, schema, draft) ?? f.item.owner) : f.item.owner
    if (!isOn(draft.values[f.item.owner]) || (o && !itemState(o, draft, layout).shown)) return `shown when ${name} is on`
  }
  return 'not used with the current model or goal'
}

export interface JumpPlan {
  found: Found
  href: string
  /** Why the setting is not on the page now; null when it is. */
  hidden: string | null
  /** "Adapter > LoRA", where it is. */
  where: string
}

export function planJump(layout: Layout | null, schema: Schema | null, draft: Draft | null | undefined, key: string): JumpPlan | null {
  if (!layout) return null
  const found = findSetting(layout, key)
  if (!found) return null
  const route = typeof location === 'undefined' ? null : parseTrainRoute(location.pathname, location.search)
  const open = route && route.section === found.section.id && route.open ? route.open : []
  const ids = open.includes(found.group.id) ? open : [...open, found.group.id]
  return {
    found,
    href: trainHref(found.section.id, ids),
    hidden: hiddenReason(found, draft, layout, schema),
    where: `${found.section.name} > ${found.group.name}`
  }
}

// ---------------------------------------------------------------- the Train page shows All settings

let epoch = 0
const epochListeners = new Set<() => void>()
/** Bumps when a jump switches the Train page from Guided to All: the page starts again and reads the choice. */
export function useTrainEpoch(): number {
  return useSyncExternalStore(
    (l) => {
      epochListeners.add(l)
      return () => epochListeners.delete(l)
    },
    () => epoch
  )
}

// ---------------------------------------------------------------- focus

function focusWhenThere(controls: string[], restarting = false): void {
  if (typeof document === 'undefined') return
  const done = (): boolean => {
    const el = Array.from(document.querySelectorAll<HTMLElement>('.tf[data-key]')).find((e) => controls.includes(e.getAttribute('data-key') ?? ''))
    if (!el) return false
    el.scrollIntoView?.({ block: 'center' })
    const ctl = el.querySelector<HTMLElement>('input:not([disabled]), select:not([disabled]), textarea:not([disabled]), button[role="switch"]:not([disabled]), button[role="checkbox"]:not([disabled]), [role="radio"]:not([disabled])')
    if (ctl) ctl.focus()
    else {
      el.tabIndex = -1
      el.focus()
    }
    el.classList.add('tf--found')
    setTimeout(() => el.classList.remove('tf--found'), 2500)
    return true
  }
  const watch = () => {
    if (done()) return
    const obs = new MutationObserver(() => {
      if (done()) stop()
    })
    const timer = setTimeout(() => stop(), 6000)
    const stop = () => {
      obs.disconnect()
      clearTimeout(timer)
    }
    obs.observe(document.body, { childList: true, subtree: true })
  }
  // the page is starting again (Guided to All): the control that is there now is about to be replaced, so look after it
  if (restarting) setTimeout(watch, 0)
  else watch()
}

/**
 * Open the setting: All settings, its section and card; the control focused when it is on the page. A hidden setting is
 * left hidden: the section opens and a note says where it is and why it is not shown. Returns false when the setting has
 * no place on the page (the caller shows its help text instead).
 */
export async function performJump(layout: Layout | null, schema: Schema | null, held: Draft | null | undefined, key: string, opts: { keepView?: boolean } = {}): Promise<boolean> {
  // the draft may have changed since this screen last read it (another tab, the Train page): ask again before deciding
  // whether the setting is shown
  await draftStore.load()
  const draft = draftStore.getSnapshot().draft ?? held
  const plan = planJump(layout, schema, draft, key)
  if (!plan) return false
  // `keepView`: the Train page itself shows All settings for this visit and the remembered view stays as it was (a
  // link from Guided's ticket to a setting Guided does not draw: the next visit opens Guided again)
  const before = opts.keepView ? 'all' : readView()
  if (!opts.keepView) writeView('all')
  if (before !== 'all') {
    epoch++
    epochListeners.forEach((l) => l())
  }
  navigate(plan.href)
  const label = itemLabel(plan.found.item, schema, draft) ?? key
  // the block that holds the setting opens, so the control is there to scroll to and focus (also the owner's switch,
  // which sits on the block's folded line and is drawn either way)
  const block = plan.hidden ? null : blockIdOf(plan.found.group, plan.found.item, layout as Layout)
  if (block) setBlockOpen(blockKey(plan.found.group.id, block), true)
  if (plan.hidden) toast(`${label} is in ${plan.where}, but it is not shown now: ${plan.hidden}. Nothing was changed.`, 'info')
  else focusWhenThere(plan.found.item.controls, before !== 'all')
  return true
}
