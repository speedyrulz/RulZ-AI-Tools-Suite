import { jumpListGroups } from './jumpList'
import type { AppView } from './types'

// The launcher kept in the tray (main/trayIcon.ts): its menu and tooltip, and the memory figure the Settings dialog
// gives. Pure, for tests.

/**
 * What the launcher uses while it runs in the tray, in MB, shown in Settings. Measured 2026-12-07 (1.31.0 dev build,
 * GPU off), private memory of all its processes: 174-186 MB with the window opened and then hidden, 217 MB with the
 * quick-launch box made as well, 112-118 MB after a tray start that never opened the window (151 MB with the box).
 * Task Manager's Memory column shows private memory.
 */
export const TRAY_MEMORY_MB = 200

export const TRAY_TITLE = 'RulZ AI Tools Suite'
export const TRAY_OPEN = 'Open launcher'
export const TRAY_CHECK = 'Check for updates'
export const TRAY_QUIT = 'Quit'

/** One line of the tray menu. Group names are shown as lines that can't be clicked. */
export type TrayMenuLine =
  | { kind: 'group'; label: string }
  | { kind: 'app'; id: string; label: string }
  | { kind: 'separator' }
  | { kind: 'action'; action: 'open' | 'check' | 'quit'; label: string }

/**
 * The tray menu: the same groups as the taskbar jump list ("Recently used", "My apps": the same apps, order and
 * limits, and the apps the user removed from the jump list are left out here too), then Open launcher, Check for
 * updates and Quit.
 */
export function trayMenu(views: AppView[], installedOrder: string[] | undefined, removed: readonly string[]): TrayMenuLine[] {
  const names = new Map(views.map((v) => [v.app.id, v.app.name]))
  const lines: TrayMenuLine[] = []
  for (const g of jumpListGroups(views, installedOrder, removed)) {
    if (lines.length) lines.push({ kind: 'separator' })
    lines.push({ kind: 'group', label: g.name })
    for (const id of g.ids) lines.push({ kind: 'app', id, label: names.get(id) ?? id })
  }
  if (lines.length) lines.push({ kind: 'separator' })
  lines.push({ kind: 'action', action: 'open', label: TRAY_OPEN })
  lines.push({ kind: 'action', action: 'check', label: TRAY_CHECK })
  lines.push({ kind: 'separator' })
  lines.push({ kind: 'action', action: 'quit', label: TRAY_QUIT })
  return lines
}

/** The tray icon's tooltip: the launcher's name, and how many installed apps have an update. */
export function trayTooltip(updates: number): string {
  if (!Number.isFinite(updates) || updates < 1) return TRAY_TITLE
  const n = Math.floor(updates)
  return `${TRAY_TITLE}: ${n} ${n === 1 ? 'update' : 'updates'}`
}
