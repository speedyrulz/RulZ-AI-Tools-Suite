// The 'discover:*' channels with their input checked. No electron import: index.ts registers this table, tests call it
// directly. None of these is registered for the phone or the API server.
import type { DiscoverIpcInvoke } from '@shared/discover'
import type { DiscoverService } from './service'

export type DiscoverChannel = keyof DiscoverIpcInvoke

/** The same functions as the contract, each possibly async. */
export type DiscoverHandlers = {
  [K in DiscoverChannel]: (...args: Parameters<DiscoverIpcInvoke[K]>) => ReturnType<DiscoverIpcInvoke[K]> | Promise<ReturnType<DiscoverIpcInvoke[K]>>
}

function obj(v: unknown, what: string): Record<string, unknown> {
  if (!v || typeof v !== 'object' || Array.isArray(v)) throw new Error(`The ${what} is not valid.`)
  return v as Record<string, unknown>
}
function text(v: unknown, max = 400): string {
  if (typeof v !== 'string' || !v || v.length > max) throw new Error('That text is not valid.')
  return v
}

export function discoverHandlers(s: DiscoverService): DiscoverHandlers {
  return {
    'discover:search': (req) => s.search(obj(req, 'search')),
    'discover:repo': (repo, revision) => s.repo(repo, revision),
    'discover:verdict': (req) => {
      const r = obj(req, 'request')
      return s.verdict({ repo: text(r.repo, 200), revision: text(r.revision, 100), choiceId: text(r.choiceId, 600) })
    },
    'discover:downloads': () => s.downloads(),
    'discover:download': (req) => {
      const r = obj(req, 'request')
      const extras = r.extras === undefined ? [] : r.extras
      if (!Array.isArray(extras) || extras.length > 20) throw new Error('The list of extra files is not valid.')
      return s.download({ repo: text(r.repo, 200), revision: text(r.revision, 100), choiceId: text(r.choiceId, 600), extras: extras.map((e) => text(e, 600)) })
    },
    'discover:pause': (id) => s.pause(text(id, 100)),
    'discover:resume': (id) => s.resume(text(id, 100)),
    'discover:cancel': (id) => s.cancel(text(id, 100)),
    'discover:clear': () => s.clear(),
    'discover:updates': () => s.updateReport(),
    'discover:checkUpdates': (modelId) => s.checkUpdates(modelId === undefined || modelId === null ? undefined : text(modelId, 1000)),
    'discover:downloadUpdate': (modelId) => s.downloadUpdate(text(modelId, 1000))
  }
}
