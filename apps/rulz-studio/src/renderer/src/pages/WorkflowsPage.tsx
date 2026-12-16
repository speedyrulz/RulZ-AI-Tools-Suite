import { useEffect } from 'react'
import { ChangedBar, FormCards, FormHeader, FormNotes } from '../components/workflows/FormCards'
import { WorkflowBar, WorkflowPreview } from '../components/workflows/Preview'
import { RefusedView, WorkflowList } from '../components/workflows/WorkflowList'
import { selectOnlineIds, useServers } from '../stores/servers'
import { useWorkflows } from '../stores/workflows'

function WorkflowForm() {
  const submitting = useWorkflows((s) => s.submitting)
  return (
    <div className="flex h-full min-h-0 flex-col">
      <FormHeader />
      <ChangedBar />
      <div className="flex min-h-0 flex-1">
        <div className="flex w-[440px] shrink-0 flex-col border-r border-border">
          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
            <fieldset disabled={submitting} className="m-0 min-w-0 space-y-4 border-0 p-0">
              <FormNotes />
              <FormCards />
            </fieldset>
          </div>
          <WorkflowBar />
        </div>
        <div className="min-w-0 flex-1 space-y-5 overflow-y-auto p-6">
          <WorkflowPreview />
        </div>
      </div>
    </div>
  )
}

export function WorkflowsPage() {
  const isOpen = useWorkflows((s) => s.open !== null)
  const isRefused = useWorkflows((s) => s.refused !== null)
  const generate = useWorkflows((s) => s.generate)
  const syncServer = useWorkflows((s) => s.syncServer)
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  // A string, so the effect runs when the set of online servers changes and not on every status push.
  const onlineKey = selectOnlineIds({ servers, statuses }).join('\n')

  useEffect(() => {
    syncServer(onlineKey ? onlineKey.split('\n') : [])
  }, [onlineKey, syncServer])

  useEffect(() => {
    if (!isOpen) return
    const onKey = (e: KeyboardEvent): void => {
      if (e.ctrlKey && e.key === 'Enter') {
        if (e.repeat) return
        e.preventDefault()
        if (!useWorkflows.getState().arranging) void generate()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [isOpen, generate])

  if (isOpen) return <WorkflowForm />
  if (isRefused) return <RefusedView />
  return <WorkflowList />
}
