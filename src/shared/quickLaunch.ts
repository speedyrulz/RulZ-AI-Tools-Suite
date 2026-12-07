import { homeOrder } from './arrange'
import { rankBySearch } from './search'
import type { AppView } from './types'
import { recentIds } from './usage'

// The quick-launch box (the global shortcut's search box): which apps it lists. Pure, for tests.

/** The box lists at most this many apps. */
export const QUICK_MAX = 8

/**
 * The installed apps the box lists, at most 8. No query: the ones started last (most recent first), then the other
 * installed apps in the home page's order. A query: the installed apps that match it, best first (the home page's
 * search rule; equal ones in the home page's order).
 */
export function quickResults(views: AppView[], query: string, installedOrder?: string[]): AppView[] {
  const byId = new Map(views.map((v) => [v.app.id, v]))
  const installed = homeOrder(views, installedOrder)
    .map((id) => byId.get(id))
    .filter((v): v is AppView => !!v && !!v.installed)
  if (query.trim()) return rankBySearch(installed, query, (v) => v.app).slice(0, QUICK_MAX)
  const recent = recentIds(installed.map((v) => [v.app.id, v.lastUsed] as const))
  const taken = new Set(recent)
  const ids = [...recent, ...installed.map((v) => v.app.id).filter((id) => !taken.has(id))].slice(0, QUICK_MAX)
  return ids.map((id) => byId.get(id)!)
}

/** The row Up / Down moves to from `at` among `count` rows (stops at the ends). */
export function moveHighlight(at: number, count: number, step: 1 | -1): number {
  if (count < 1) return 0
  return Math.max(0, Math.min(count - 1, at + step))
}
