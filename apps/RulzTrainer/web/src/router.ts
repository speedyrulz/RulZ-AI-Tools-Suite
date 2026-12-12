export type Place = 'train' | 'runs' | 'compare' | 'datasets' | 'gpus'

export const PLACES: { id: Place; label: string }[] = [
  { id: 'train', label: 'Train' },
  { id: 'runs', label: 'Runs' },
  { id: 'compare', label: 'Compare' },
  { id: 'datasets', label: 'Datasets' },
  { id: 'gpus', label: 'GPUs' }
]

export const BASE = '/app/'

export function placeHref(p: Place): string {
  return `${BASE}${p}`
}

/** The last address seen inside each place (path + query), so a place's tab goes back to where the person was. */
const lastIn: Partial<Record<Place, string>> = {}

/** Note an address the app is showing: it becomes its place's "last address" (nav.ts calls this on every move). */
export function rememberAddress(path: string, search = ''): void {
  if (!path.startsWith(BASE)) return
  const seg = path.slice(BASE.length).split('/').filter(Boolean)[0]?.toLowerCase()
  const p = PLACES.find((x) => x.id === seg)?.id
  if (p) lastIn[p] = path + search
}

/**
 * Where a place's tab leads: back to the last address inside that place (the run that was open, the Compare picks),
 * or the place's start when the person is already in that place (clicking it again is the way back to the list).
 */
export function tabHref(p: Place, current: boolean): string {
  return current ? placeHref(p) : lastIn[p] ?? placeHref(p)
}

/** Tests: forget every remembered address. */
export function forgetAddresses(): void {
  for (const k of Object.keys(lastIn)) delete lastIn[k as Place]
}

/** The place for a URL path: "/app/runs" -> runs; "/app/" and anything unknown -> train. */
export function placeFromPath(path: string): Place {
  const rest = path.startsWith('/app') ? path.slice(4) : path
  const seg = rest.split('/').filter(Boolean)[0]?.toLowerCase()
  return PLACES.find((p) => p.id === seg)?.id ?? 'train'
}
