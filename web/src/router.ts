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

/** The place for a URL path: "/app/runs" -> runs; "/app/" and anything unknown -> train. */
export function placeFromPath(path: string): Place {
  const rest = path.startsWith('/app') ? path.slice(4) : path
  const seg = rest.split('/').filter(Boolean)[0]?.toLowerCase()
  return PLACES.find((p) => p.id === seg)?.id ?? 'train'
}
