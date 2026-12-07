import { homeOrder } from './arrange'
import { cleanAppId } from './launchRequest'
import type { AppView } from './types'
import { recentIds } from './usage'

// What the launcher's taskbar jump list holds (main/jumpList.ts sets it). Pure, for tests.

export const RECENT_GROUP = 'Recently used'
export const MY_APPS_GROUP = 'My apps'
export const RECENT_MAX = 5
export const MY_APPS_MAX = 7

export interface JumpListGroup {
  name: string
  ids: string[]
}

/**
 * The groups of the jump list: "Recently used" (the installed apps started last, at most 5) and "My apps" (the next
 * installed apps in the home page's saved order, at most 7). Apps set up wrong or with missing files stay in: picking
 * one opens the launcher with the reason. Ids in `removed` (taken off the list by the user in Windows) are left out:
 * Windows drops a whole group that holds one. A group without apps is left out.
 */
export function jumpListGroups(views: AppView[], installedOrder: string[] | undefined, removed: readonly string[]): JumpListGroup[] {
  const gone = new Set(removed)
  const candidates = views.filter((v) => v.installed && !gone.has(v.app.id))
  const recent = recentIds(candidates.map((v) => [v.app.id, v.lastUsed] as const)).slice(0, RECENT_MAX)
  const taken = new Set(recent)
  const allowed = new Set(candidates.map((v) => v.app.id))
  const mine = homeOrder(views, installedOrder)
    .filter((id) => allowed.has(id) && !taken.has(id))
    .slice(0, MY_APPS_MAX)
  const groups: JumpListGroup[] = []
  if (recent.length) groups.push({ name: RECENT_GROUP, ids: recent })
  if (mine.length) groups.push({ name: MY_APPS_GROUP, ids: mine })
  return groups
}

/** The removed app ids kept in jumplist-removed.json: distinct catalog ids. Anything else in the file is dropped. */
export function cleanRemovedIds(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  const out: string[] = []
  for (const v of value) {
    const id = cleanAppId(v)
    if (id && !out.includes(id)) out.push(id)
  }
  return out
}
