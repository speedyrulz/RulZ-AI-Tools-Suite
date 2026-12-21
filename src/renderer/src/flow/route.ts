// The window's addresses: the part after "#". Each screen can be opened directly. Pure.
import { RUN_ID, type RunId } from '@shared/flow/window'

export type Route =
  | { page: 'setup' }
  | { page: 'runs' }
  | { page: 'run'; id: RunId }
  | { page: 'review'; id: RunId; step: string }
  | { page: 'captions'; id: RunId; step: string }
  | { page: 'result'; id: RunId }

const STEP = /^[a-z0-9][a-z0-9-]{0,39}$/

/** The route of an address such as "#/run/<id>/review/look-pictures"; anything it does not know is the set-up screen. */
export function parseRoute(hash: string): Route {
  const parts = hash.replace(/^#/, '').split('/').filter(Boolean)
  const [a, id, b, step] = parts
  if (parts.length === 0) return { page: 'setup' }
  if (a === 'runs' && parts.length === 1) return { page: 'runs' }
  if (a === 'run' && id !== undefined && RUN_ID.test(id)) {
    if (parts.length === 2) return { page: 'run', id }
    if (parts.length === 3 && b === 'result') return { page: 'result', id }
    if (parts.length === 4 && step !== undefined && STEP.test(step)) {
      if (b === 'review') return { page: 'review', id, step }
      if (b === 'captions') return { page: 'captions', id, step }
    }
  }
  return { page: 'setup' }
}

export function hrefOf(r: Route): string {
  switch (r.page) {
    case 'setup': return '#/'
    case 'runs': return '#/runs'
    case 'run': return `#/run/${r.id}`
    case 'result': return `#/run/${r.id}/result`
    case 'review': return `#/run/${r.id}/review/${r.step}`
    case 'captions': return `#/run/${r.id}/captions/${r.step}`
  }
}

/** The place of the rail a route belongs to. */
export function placeOf(r: Route): 'workflows' | 'runs' {
  return r.page === 'setup' ? 'workflows' : 'runs'
}
