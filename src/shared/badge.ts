import type { AppView } from './types'

export type BadgeKind = 'working' | 'running' | 'new' | 'missing' | 'setup' | 'closed' | 'update' | 'held' | 'found' | 'installed'

/**
 * Which status badge an app gets; null for none. The first that fits wins. `showNew` is off on an app's own page, which
 * marks the app seen.
 */
export function badgeOf(view: AppView, showNew: boolean): BadgeKind | null {
  if (view.running) return view.work?.state === 'busy' ? 'working' : 'running'
  const i = view.installed
  if (!i) return view.isNew && showNew ? 'new' : null
  if (view.missing) return 'missing'
  if (i.needsSetup) return 'setup'
  if (view.closedEarly) return 'closed'
  if (view.updateAvailable) return 'update'
  if (view.held) return 'held'
  if (!i.managed) return 'found'
  return 'installed'
}
