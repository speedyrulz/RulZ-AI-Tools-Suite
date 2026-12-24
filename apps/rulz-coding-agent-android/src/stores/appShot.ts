import { errorMessage, invoke } from '../lib/api'
import { createAppShotStore } from '../lib/appShotLogic'
import { UnconfirmedError } from '../lib/remote'
import { useLink } from './link'
import { useWorkspace } from './workspace'

export const useAppShot = createAppShotStore({
  take: (project, view) => invoke('run:screenshot', project, view),
  // "Took too long" is a plain sentence already, and not a lost connection.
  isLost: (e) => e instanceof UnconfirmedError && !/took too long/i.test(e.message),
  message: errorMessage
})

/** Keeps the scope (computer and project) current whatever tab is showing: a switch drops the pictures and late answers. */
const syncScope = (): void => {
  const computer = useLink.getState().currentId
  const project = useWorkspace.getState().project?.path ?? null
  useAppShot.getState().setScope(computer && project ? { computer, project } : null)
}
useLink.subscribe(syncScope)
useWorkspace.subscribe(syncScope)
syncScope()
