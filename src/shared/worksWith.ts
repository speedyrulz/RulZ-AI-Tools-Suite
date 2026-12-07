import type { AppView, CatalogApp } from './types'

export interface WorksWithRow {
  view: AppView
  why: string
  needed: boolean
}

/** The rows of an app's "Works with" box: needed apps first, then the order written in the catalog. An id that is not in `apps` is left out. */
export function worksWithRows(app: CatalogApp, apps: AppView[]): WorksWithRow[] {
  const rows: WorksWithRow[] = []
  for (const link of app.worksWith ?? []) {
    const view = apps.find((v) => v.app.id === link.id)
    if (view) rows.push({ view, why: link.why, needed: link.needed === true })
  }
  // Array.sort is stable: inside each group the catalog order stays.
  return rows.sort((a, b) => Number(b.needed) - Number(a.needed))
}

/** The apps this one cannot work without and that are not installed (their view's `installed` is null). */
export function missingNeeded(app: CatalogApp, apps: AppView[]): AppView[] {
  return worksWithRows(app, apps)
    .filter((r) => r.needed && r.view.installed === null)
    .map((r) => r.view)
}
