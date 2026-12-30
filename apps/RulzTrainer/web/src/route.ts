// Page addresses of phase 2: /app/runs, /app/runs/<id>[/<view>], /app/settings (docs/new-ui-contract.md, "Pages").

import { placeFromPath } from './router'
import { isTestAddress, parseTestPath } from './testRoute'

export const VIEWS = ['overview', 'pictures', 'charts', 'maps', 'log', 'files', 'settings'] as const
export type View = (typeof VIEWS)[number]

export const VIEW_LABEL: Record<View, string> = {
  overview: 'Overview', pictures: 'Pictures', charts: 'Charts', maps: 'Training maps', log: 'Log', files: 'Files', settings: 'Settings'
}

export type Route =
  | { page: 'runs' }
  | { page: 'run'; id: string; view: View }
  | { page: 'settings' }
  | { page: 'compare'; test?: { where: string; id: string }; badTest?: true }
  | { page: 'place' }

/** "/app/runs/history%3Aabc/charts" -> a run page. An unknown view falls back to the overview. */
export function parseRoute(path: string): Route {
  const rest = path.startsWith('/app') ? path.slice(4) : path
  const seg = rest.split('/').filter(Boolean)
  const first = seg[0]?.toLowerCase()
  if (first === 'settings' && seg.length === 1) return { page: 'settings' }
  if (first === 'compare') {
    // "/app/compare/test/<where>/<id>": the results of a Test LoRAs test (release 4c). A test address that does not parse is
    // "No such test" (badTest); anything else under compare is Compare.
    const test = parseTestPath(path)
    if (test) return { page: 'compare', test }
    return isTestAddress(path) ? { page: 'compare', badTest: true } : { page: 'compare' }
  }
  if (first !== 'runs') return { page: 'place' }
  if (seg.length === 1) return { page: 'runs' }
  let id = seg[1]
  try {
    id = decodeURIComponent(seg[1])
  } catch {
    /* keep the raw text; the server will say 404 */
  }
  const v = (seg[2] ?? 'overview').toLowerCase()
  const view = (VIEWS as readonly string[]).includes(v) ? (v as View) : 'overview'
  return { page: 'run', id, view }
}

/** What counts as one page for the scroll position and the focus: a run is one page whichever view it shows, and Train is
 *  one page whichever section is open. */
export function pageKey(path: string): string {
  const r = parseRoute(path)
  if (r.page === 'run') return `run:${r.id}`
  if (r.page === 'place' && placeFromPath(path) === 'train') return 'train'
  return path.replace(/\/+$/, '')
}

export function runHref(id: string, view: View = 'overview'): string {
  const base = `/app/runs/${encodeURIComponent(id)}`
  return view === 'overview' ? base : `${base}/${view}`
}

export const RUNS_HREF = '/app/runs'
export const DATASETS_HREF = '/app/datasets'

/** One dataset's page (phase 5): "/app/datasets/<id>". An id never carries a path. */
export const datasetHref = (id: string): string => `/app/datasets/${encodeURIComponent(id)}`
export const SETTINGS_HREF = '/app/settings'

/** Compare (phase 4, release 4a) exists: the Compare buttons show. */
export const COMPARE_READY: boolean = true

/** "/app/compare?runs=a,b": plain ids get slots 1, 2 ... in order (compareModel.parseRuns; a slot is written `id:slot`). */
export function compareHref(ids: string[], partsOf: string | null = null): string {
  const parts: string[] = []
  if (ids.length || !partsOf) parts.push(`runs=${ids.map(encodeURIComponent).join(',')}`)
  if (partsOf) parts.push(`partsof=${encodeURIComponent(partsOf)}`)
  return `/app/compare?${parts.join('&')}`
}

/** Replace the address without a new history entry (a canonical id differing from the page's). */
export function replaceRunAddress(id: string, view: View): void {
  const href = runHref(id, view)
  if (location.pathname !== href) history.replaceState(null, '', href)
  window.dispatchEvent(new Event('rulz:navigate'))
}
