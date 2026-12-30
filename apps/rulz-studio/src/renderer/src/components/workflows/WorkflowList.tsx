import { AlertTriangle, ArrowLeft, FileText, Folder, Loader2, RefreshCw, Search, ServerOff, Workflow } from 'lucide-react'
import { useEffect, useMemo, useRef } from 'react'
import { serverLabel } from '../../lib/create'
import { focusLost } from '../../lib/pageKeys'
import { cn } from '../../lib/format'
import { REFUSED_TITLES, dateText, filterList, folderOf } from '../../lib/workflows'
import { selectOnlineIds, useServers } from '../../stores/servers'
import { useWorkflows } from '../../stores/workflows'
import { WorkflowRentalNote } from '../rental/CardLine'
import { Button, Card, EmptyState, Field, IconButton, Input, PageTitle, Select } from '../ui'

/** Where the focus goes when the page changes between the list and a workflow: into the form after a row was opened, and
 *  back to that row after Back. Nothing moves when the page is only shown again. */
export const workflowFocus = { intoForm: false, row: '' }

/** The page before a workflow is open: pick a server, find a workflow, open it. */
export function WorkflowList() {
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const serverId = useWorkflows((s) => s.serverId)
  const search = useWorkflows((s) => s.search)
  const list = useWorkflows((s) => s.list)
  const opening = useWorkflows((s) => s.opening)
  const setServer = useWorkflows((s) => s.setServer)
  const setSearch = useWorkflows((s) => s.setSearch)
  const loadList = useWorkflows((s) => s.loadList)
  const openWorkflow = useWorkflows((s) => s.openWorkflow)
  const online = selectOnlineIds({ servers, statuses })
  const shown = useMemo(() => filterList(list.entries, search), [list.entries, search])
  const noServer = online.length === 0
  const serverOnline = online.includes(serverId)
  const busy = list.status === 'loading'
  const rows = useRef(new Map<string, HTMLButtonElement>())
  const clicked = useRef('')

  useEffect(() => {
    rows.current.get(workflowFocus.row)?.focus()
    workflowFocus.row = ''
    // left while a workflow was still opening: nothing is moved into its form later
    return () => {
      const s = useWorkflows.getState()
      if (!s.open && !s.refused) workflowFocus.intoForm = false
    }
  }, [])
  // The row was off while its workflow was read. If it could not be opened, the focus goes back to it.
  useEffect(() => {
    if (opening !== null || !clicked.current) return
    if (focusLost()) rows.current.get(clicked.current)?.focus()
    clicked.current = ''
  }, [opening])

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-8">
      <PageTitle title="Workflows">Run a workflow you saved in ComfyUI as a simple form. RulZ Render shows its prompt, size, models and seeds, and keeps every picture&apos;s settings.</PageTitle>
      <WorkflowRentalNote />
      {noServer ? (
        <EmptyState icon={<ServerOff size={28} />} title="No server is running">
          Workflows are read from a running ComfyUI server. Start one with RulZ ComfyUI Launcher, then come back here.
        </EmptyState>
      ) : (
        <>
          <div className="flex flex-wrap items-end gap-3">
            <div className="w-64">
              <Field label="Server">
                <Select aria-label="Server" value={serverOnline ? serverId : ''} onChange={(e) => setServer(e.target.value)}>
                  {online.map((id) => {
                    const s = servers.find((x) => x.id === id)
                    return (
                      <option key={id} value={id}>
                        {s ? serverLabel(s, statuses.find((t) => t.id === id)) : id}
                      </option>
                    )
                  })}
                </Select>
              </Field>
            </div>
            <div className="relative min-w-56 flex-1">
              <Search size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-faint" />
              <Input aria-label="Search the workflows" placeholder="Search the workflows" className="pl-9" value={search} onChange={(e) => setSearch(e.target.value)} />
            </div>
            <IconButton label="Refresh the list" className="border border-border bg-panel-2" disabled={busy} onClick={() => void loadList()}>
              <RefreshCw size={16} className={cn(busy && 'animate-spin')} />
            </IconButton>
          </div>
          {list.status === 'loading' && list.entries.length === 0 ? (
            <p role="status" className="flex items-center gap-2 text-[13px] text-muted">
              <Loader2 size={16} className="animate-spin" />
              Reading the workflows saved on this server
            </p>
          ) : list.status === 'error' ? (
            <Card>
              <div className="space-y-3">
                <p className="flex items-start gap-2 text-[13px] text-danger-text">
                  <AlertTriangle size={16} className="mt-px shrink-0" />
                  <span>The workflows could not be read: {list.error}</span>
                </p>
                <p className="text-xs text-muted">Check that the server is running, then try again.</p>
                <Button size="sm" onClick={() => void loadList()}>
                  <RefreshCw size={14} />
                  Try again
                </Button>
              </div>
            </Card>
          ) : list.status === 'ready' && list.entries.length === 0 ? (
            <EmptyState icon={<Workflow size={28} />} title="No workflows saved on this server">
              Save one in ComfyUI with Workflow, then Save, and press Refresh here.
            </EmptyState>
          ) : shown.length === 0 && list.status === 'ready' ? (
            <EmptyState icon={<Search size={28} />} title="No workflow matches">
              Nothing matches &ldquo;{search.trim()}&rdquo;. Clear the search to see them all.
            </EmptyState>
          ) : (
            <ul aria-label="Saved workflows" className="space-y-2">
              {shown.map((e) => {
                const folder = folderOf(e.path)
                const isOpening = opening === e.path
                return (
                  <li key={e.path}>
                    <button
                      type="button"
                      ref={(el) => {
                        if (el) rows.current.set(e.path, el)
                        else rows.current.delete(e.path)
                      }}
                      disabled={opening !== null}
                      onClick={() => {
                        clicked.current = e.path
                        workflowFocus.intoForm = true
                        void openWorkflow(e.path)
                      }}
                      className="flex w-full items-center gap-3 rounded-xl border border-border bg-panel px-4 py-3 text-left transition-colors hover:border-border-strong hover:bg-hover disabled:cursor-not-allowed disabled:opacity-45"
                    >
                      {isOpening ? <Loader2 size={16} className="shrink-0 animate-spin text-muted" /> : <FileText size={16} className="shrink-0 text-muted" />}
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-[13px] font-medium">{e.name}</span>
                        {folder && (
                          <span className="mt-0.5 flex items-center gap-1 truncate text-xs text-faint">
                            <Folder size={12} className="shrink-0" />
                            {folder}
                          </span>
                        )}
                      </span>
                      <span className="shrink-0 text-xs text-faint tabular-nums">{isOpening ? 'Opening' : dateText(e.modified)}</span>
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
        </>
      )}
    </div>
  )
}

/** A workflow Studio cannot use: the reasons, in place, and the way back. */
export function RefusedView() {
  const refused = useWorkflows((s) => s.refused)
  const back = useWorkflows((s) => s.back)
  const backButton = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!workflowFocus.intoForm) return
    workflowFocus.intoForm = false
    backButton.current?.focus()
  }, [])
  if (!refused) return null
  return (
    <div className="mx-auto max-w-3xl space-y-6 p-8">
      <div>
        <Button
          ref={backButton}
          size="sm"
          variant="ghost"
          onClick={() => {
            workflowFocus.row = refused.path
            back()
          }}
        >
          <ArrowLeft size={14} />
          Back to the list
        </Button>
      </div>
      <Card title={refused.name}>
        <div className="space-y-3">
          <p className="flex items-start gap-2 text-[13px] font-medium text-danger-text">
            <AlertTriangle size={16} className="mt-px shrink-0" />
            {REFUSED_TITLES[refused.reason]}
          </p>
          {refused.problems.length > 0 && (
            <ul aria-label="Why this workflow cannot be used" className="list-disc space-y-1.5 pl-5 text-[13px] text-body">
              {refused.problems.map((p) => (
                <li key={p}>{p}</li>
              ))}
            </ul>
          )}
          <p className="text-xs text-muted">Change the workflow in ComfyUI and save it again, then press Refresh on the list.</p>
        </div>
      </Card>
    </div>
  )
}
