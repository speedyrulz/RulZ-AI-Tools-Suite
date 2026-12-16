// The window's likeness calls, as ipcMain handlers on 'studio:likeness.<name>'. They are registered for the window only:
// they are not part of the handlers that phone access can reach, and none of them is in PHONE_INVOKE.
import type { LikenessApi } from '@shared/likeness'
import type { Handler } from '../ipc'
import { id, parsePersonInput } from '../validate'

export function createLikenessHandlers(svc: LikenessApi): Record<string, Handler> {
  return {
    'likeness.state': () => svc.state(),
    'likeness.downloadModels': () => svc.downloadModels(),
    'likeness.people.list': () => svc.people.list(),
    'likeness.people.save': (p) => svc.people.save(parsePersonInput(p)),
    'likeness.people.remove': (personId) => svc.people.remove(id(personId, 'The person id')),
    'likeness.people.pick': (kind) => {
      if (kind !== 'files' && kind !== 'folder') throw new Error('Pick files or a folder.')
      return svc.people.pick(kind)
    },
    'likeness.list': () => svc.list(),
    'likeness.get': (testId) => svc.get(id(testId, 'The test id')),
    'likeness.score': (testId, personId) => svc.score(id(testId, 'The test id'), id(personId, 'The person id')),
    'likeness.cancel': (testId) => svc.cancel(id(testId, 'The test id')),
    'likeness.redrawGrid': (testId) => svc.redrawGrid(id(testId, 'The test id'))
  }
}
