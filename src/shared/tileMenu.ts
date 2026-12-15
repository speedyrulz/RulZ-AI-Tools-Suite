import type { AppView, JobState } from './types'
import { updateOffered } from './versions'

// What the "..." menu on a tile offers. The same actions as the app's page and the card's buttons, so a tile never
// needs more than a click and one menu; which ones depend on the app's state.

export type TileMenuItem =
  | 'open'
  | 'browser'
  | 'stop'
  | 'update'
  | 'finish'
  | 'locate'
  | 'folder'
  | 'separator'
  | 'remove'
  | 'cancel'
  | 'install'

/**
 * The menu items, in order. `job` is the running job (null when none is running), `installable` whether Install can
 * start (canInstall). The order of the checks follows the card's buttons (AppActions).
 */
export function tileMenu(view: AppView, job: JobState | null, installable: boolean): TileMenuItem[] {
  if (job) return job.action === 'uninstall' ? ['open'] : ['open', 'cancel']
  const installed = view.installed
  if (!installed) return installable ? ['open', 'install'] : ['open']
  const items: TileMenuItem[] = ['open']
  // A running app: its page in the browser (a browser app that answers) and Stop, next to the page.
  if (view.running) {
    if (view.browserUrl) items.push('browser')
    items.push('stop')
  }
  if (view.missing && !installed.managed) items.push('locate')
  else if (installed.needsSetup) items.push('finish')
  else if (updateOffered(view)) items.push('update')
  items.push('folder', 'separator', 'remove')
  return items
}
