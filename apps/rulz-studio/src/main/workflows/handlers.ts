// The window's workflow calls, as ipcMain handlers on 'studio:workflows.<name>'. They are registered for the window only:
// they are not part of the handlers that phone access can reach, and none of them is in PHONE_INVOKE.
import type { WorkflowLayout, WorkflowRunRequest, WorkflowsApi } from '@shared/workflows'
import type { Handler } from '../ipc'

export function createWorkflowHandlers(d: WorkflowsApi): Record<string, Handler> {
  // the service checks everything it is given: these are only as typed as the window's own calls
  return {
    'workflows.list': (serverId) => d.list(serverId as string),
    'workflows.open': (serverId, path, update) => d.open(serverId as string, path as string, update === true),
    'workflows.openSnapshot': (snapshot, serverId) => d.openSnapshot(snapshot as string, (serverId ?? undefined) as string | undefined),
    'workflows.saveLayout': (snapshot, layout) => d.saveLayout(snapshot as string, layout as WorkflowLayout),
    'workflows.run': (req) => d.run(req as WorkflowRunRequest)
  }
}
