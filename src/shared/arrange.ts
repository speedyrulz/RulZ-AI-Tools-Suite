import { CATEGORIES } from './catalog'
import { rankBySearch, searchWords } from './search'
import type { AppView, InstalledSort } from './types'
import { recentIds } from './usage'
import { updateOffered } from './versions'

// How the home page lays the apps out: which ones a filter and a search leave, and the sections they go in.

/** Everything, the installed apps, the ones with a newer release, or one category (`cat:<name>`). */
export type HomeFilter = 'all' | 'installed' | 'updates' | `cat:${string}`

export interface HomeSection {
  id: string
  /** Null for a plain list without a heading (search results, the Installed and Updates filters). */
  title: string | null
  blurb?: string
  views: AppView[]
}

export interface HomeCounts {
  all: number
  installed: number
  updates: number
  /** In display order; a category without apps is left out. */
  categories: { name: string; count: number }[]
}

/** The categories in display order: the catalog's list first, then any an app names that the list doesn't have. */
export function categoryOrder(apps: AppView[]): string[] {
  const used = new Set(apps.map((v) => v.app.category))
  const known = CATEGORIES.map((c) => c.name).filter((name) => used.has(name))
  return [...known, ...[...used].filter((name) => !known.includes(name))]
}

/** A held app has no update to offer, however far behind it is (see updateOffered). */
function hasUpdate(view: AppView): boolean {
  return updateOffered(view)
}

/** The installed apps with a newer release that are not held: the Updates chip's number, and the tray icon's tooltip. */
export function updateCount(apps: AppView[]): number {
  return apps.filter(hasUpdate).length
}

export function homeCounts(apps: AppView[]): HomeCounts {
  return {
    all: apps.length,
    installed: apps.filter((v) => v.installed).length,
    updates: updateCount(apps),
    categories: categoryOrder(apps).map((name) => ({ name, count: apps.filter((v) => v.app.category === name).length }))
  }
}

function matchesFilter(view: AppView, filter: HomeFilter): boolean {
  if (filter === 'all') return true
  if (filter === 'installed') return !!view.installed
  if (filter === 'updates') return hasUpdate(view)
  return view.app.category === filter.slice(4)
}

/** A saved order read from settings.json: a list of distinct strings, or undefined when it is anything else or empty. */
export function cleanOrder(value: unknown): string[] | undefined {
  if (!Array.isArray(value) || value.some((x) => typeof x !== 'string')) return undefined
  const list = [...new Set(value as string[])]
  return list.length ? list : undefined
}

/** Sorts by the saved order. Apps that aren't in it follow, in the order they came in. */
function byOrder(views: AppView[], order: string[] | undefined): AppView[] {
  const saved = cleanOrder(order)
  if (!saved) return views
  const at = new Map(saved.map((id, i) => [id, i]))
  const rank = (v: AppView): number => at.get(v.app.id) ?? saved.length
  return views.map((v, i) => ({ v, i })).sort((a, b) => rank(a.v) - rank(b.v) || a.i - b.i).map((x) => x.v)
}

/** Anything but 'recent' or 'name' is 'order'. */
export function cleanSort(value: unknown): InstalledSort {
  return value === 'recent' || value === 'name' ? value : 'order'
}

export interface HomeSort {
  by: InstalledSort
  /**
   * For 'recent': app ids, most recently started first (recentIds). The home page passes a list it holds still
   * while the page is in view, so a launch does not move tiles under the pointer. Left out: worked out from the
   * views' lastUsed.
   */
  recent?: readonly string[]
}

/** The installed apps in the chosen sort. 'order' (or none) is the saved order; the other two start from it for ties. */
function sortInstalled(views: AppView[], order: string[] | undefined, sort: HomeSort | undefined): AppView[] {
  const saved = byOrder(views, order)
  const by = cleanSort(sort?.by)
  if (by === 'name') {
    const collator = (a: AppView, b: AppView): number => a.app.name.localeCompare(b.app.name, 'en', { sensitivity: 'base', numeric: true })
    return saved.map((v, i) => ({ v, i })).sort((a, b) => collator(a.v, b.v) || a.i - b.i).map((x) => x.v)
  }
  if (by === 'recent') {
    const list = sort?.recent ?? recentIds(views.map((v) => [v.app.id, v.lastUsed] as const))
    const at = new Map<string, number>()
    list.forEach((id, i) => {
      if (!at.has(id)) at.set(id, i)
    })
    const rank = (v: AppView): number => at.get(v.app.id) ?? list.length
    // Never-started apps all share the last rank, so they keep the saved-order sequence.
    return saved.map((v, i) => ({ v, i })).sort((a, b) => rank(a.v) - rank(b.v) || a.i - b.i).map((x) => x.v)
  }
  return saved
}

/**
 * The new full order to save after `id` is dragged to place `toIndex` among the installed apps (`shownIds` is the
 * order they are shown in now; `toIndex` counts after the app is taken out, so it is where the app ends up).
 * Saved ids that aren't shown (an app that is uninstalled for now) are kept next to the id they followed, so
 * installing it again puts it back where it was.
 */
export function moveInOrder(order: string[] | undefined, shownIds: string[], id: string, toIndex: number): string[] {
  const from = shownIds.indexOf(id)
  if (from < 0) return cleanOrder(order) ?? [...shownIds]
  const next = shownIds.filter((x) => x !== id)
  next.splice(Math.max(0, Math.min(next.length, toIndex)), 0, id)
  const shown = new Set(shownIds)
  const old = cleanOrder(order) ?? []
  const result = [...next]
  old.forEach((h, i) => {
    if (shown.has(h)) return
    // Right after the nearest earlier id of the old order that is in the result, or first.
    let after = -1
    for (let j = i - 1; j >= 0 && after < 0; j--) after = result.indexOf(old[j])
    result.splice(after + 1, 0, h)
  })
  return result
}

/**
 * The sections of the home page. With no filter and no search: the installed apps, then the others by category.
 * The installed apps follow the user's saved order, or the sort when one is given. A category filter lists that whole category, installed apps
 * first. A search lists its matches in one block, the best match first (see search.ts).
 */
export function arrangeHome(apps: AppView[], filter: HomeFilter, query: string, installedOrder?: string[], sort?: HomeSort): HomeSection[] {
  const shown = apps.filter((v) => matchesFilter(v, filter))
  if (searchWords(query).length) {
    const views = rankBySearch(shown, query, (v) => v.app)
    return views.length ? [{ id: 'results', title: null, views }] : []
  }
  if (!shown.length) return []

  if (filter.startsWith('cat:')) {
    const name = filter.slice(4)
    const blurb = CATEGORIES.find((c) => c.name === name)?.blurb
    return [{ id: filter, title: name, blurb, views: [...sortInstalled(shown.filter((v) => v.installed), installedOrder, sort), ...shown.filter((v) => !v.installed)] }]
  }

  if (filter !== 'all') return [{ id: filter, title: null, views: filter === 'installed' ? sortInstalled(shown, installedOrder, sort) : shown }]

  const sections: HomeSection[] = []
  const installed = sortInstalled(shown.filter((v) => v.installed), installedOrder, sort)
  if (installed.length) sections.push({ id: 'installed', title: 'Installed', views: installed })
  for (const name of categoryOrder(shown)) {
    const views = shown.filter((v) => !v.installed && v.app.category === name)
    if (views.length) sections.push({ id: `cat:${name}`, title: name, blurb: CATEGORIES.find((c) => c.name === name)?.blurb, views })
  }
  return sections
}

/** The app ids in the order the unfiltered home page shows them (what Previous / Next on an app's page follow). */
export function homeOrder(apps: AppView[], installedOrder?: string[], sort?: HomeSort): string[] {
  return arrangeHome(apps, 'all', '', installedOrder, sort).flatMap((s) => s.views.map((v) => v.app.id))
}

/** The ids before and after `id` in `order`, going round at the ends. Null when there is nowhere else to go. */
export function neighbors(order: string[], id: string): { previous: string; next: string } | null {
  const at = order.indexOf(id)
  if (at < 0 || order.length < 2) return null
  return { previous: order[(at - 1 + order.length) % order.length], next: order[(at + 1) % order.length] }
}
