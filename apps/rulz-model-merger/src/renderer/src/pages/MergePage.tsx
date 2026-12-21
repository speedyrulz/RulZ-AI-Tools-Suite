import { GitMerge, RefreshCw } from 'lucide-react'
import { useEffect } from 'react'
import { CombineSection } from '../components/combine/CombineSection'
import { DiffSection } from '../components/diffmap/DiffSection'
import { ExtractSection } from '../components/extract/ExtractSection'
import { CheckPanel } from '../components/merge/CheckPanel'
import { AddToQueueButton } from '../components/queue/AddToQueueButton'
import { JobsCard } from '../components/merge/JobsCard'
import { LorasCard } from '../components/merge/LorasCard'
import { BakeOutputCard, MixCard, SourcesCard } from '../components/merge/RecipeCards'
import { Button, Card, PageTitle, Segmented, Tooltip } from '../components/ui'
import { mergeQueueReason, mergeStartReason } from '../lib/history'
import { useApp } from '../stores/app'
import { useExtract } from '../stores/extract'
import { useMerge } from '../stores/merge'
import type { MergePageMode } from '../lib/extract'

/** The merge half of the page: it needs a connection to ComfyUI. */
function MergeSection() {
  const status = useApp((s) => s.status)
  const caps = useApp((s) => s.capabilities)
  const capsError = useApp((s) => s.capabilitiesError)
  const refreshCapabilities = useApp((s) => s.refreshCapabilities)
  const setPage = useApp((s) => s.setPage)
  const recipe = useMerge((s) => s.recipe)
  const check = useMerge((s) => s.check)
  const checking = useMerge((s) => s.checking)
  const checkError = useMerge((s) => s.checkError)
  const runCheck = useMerge((s) => s.runCheck)
  const jobs = useMerge((s) => s.jobs)
  const starting = useMerge((s) => s.starting)
  const start = useMerge((s) => s.start)

  // The first check after coming back to the page, when the form is already filled in.
  useEffect(() => {
    if (useMerge.getState().check === null) useMerge.getState().runCheck()
  }, [])

  const connected = !!status?.reachable && (status.own || status.sharedQueueAccepted)

  if (!connected || !caps) {
    const sharedNotAccepted = !!status?.reachable && !status.own && !status.sharedQueueAccepted
    return (
      <div>
        <Card title="Connect to ComfyUI first">
          <p className="text-[13px] text-muted">
            {sharedNotAccepted
              ? 'Merges run in the queue of the connected ComfyUI. This server was not started by this app, so you need to agree to share its queue on the Server page.'
              : status?.reachable
                ? capsError
                  ? `The models of the server could not be read: ${capsError}`
                  : 'Loading the models of the server.'
                : "Merges are run by ComfyUI, so they need a connection. Start the app's own server or connect to a URL on the Server page."}
          </p>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            {status?.reachable && capsError && (
              <Button variant="primary" onClick={() => void refreshCapabilities()}>
                <RefreshCw size={16} />
                Refresh models
              </Button>
            )}
            <Button variant={status?.reachable && capsError ? 'secondary' : 'primary'} onClick={() => setPage('server')}>
              Go to the Server page
            </Button>
          </div>
        </Card>
      </div>
    )
  }

  // Why the button is off, most useful reason first (shared with History's Re-run).
  const reason = mergeStartReason({ recipe, connected, nodes: caps.nodes, jobs, check, checking, checkError, starting })
  // "Add to queue" asks the same form questions; a merge that is running or starting does not matter, the queue waits for it.
  const queueReason = mergeQueueReason({ recipe, connected, nodes: caps.nodes, jobs, check, checking, checkError, starting })

  const ready = !!recipe.a && (recipe.mode === 'bake' || !!recipe.b) && (recipe.mode !== 'addDifference' || !!recipe.c)
  const button = (
    <Button variant="primary" size="lg" disabled={reason !== null} onClick={() => void start()}>
      <GitMerge size={18} />
      Merge and save
    </Button>
  )

  return (
    <div className="space-y-6">
      <SourcesCard caps={caps} />
      {recipe.mode === 'bake' ? <BakeOutputCard /> : <MixCard check={check} />}
      <LorasCard caps={caps} />
      <CheckPanel check={check} checking={checking} ready={ready} kind={recipe.kind} />
      <div className="flex items-center gap-4">
        {reason ? (
          <Tooltip content={reason}>
            <span tabIndex={0} className="inline-flex">
              {button}
            </span>
          </Tooltip>
        ) : (
          button
        )}
        <AddToQueueButton reason={queueReason} onAdd={() => useMerge.getState().addToQueue()} />
        {reason && <span className="text-[13px] text-muted">{reason}</span>}
        {checkError && !checking && (
          <Button size="sm" onClick={() => runCheck()}>
            Retry
          </Button>
        )}
      </div>
      <JobsCard />
    </div>
  )
}

export function MergePage() {
  const mode = useExtract((s) => s.mode)
  const setMode = useExtract((s) => s.setMode)
  return (
    <div className="space-y-6">
      <PageTitle title="Merge">
        {mode === 'extract'
          ? 'Saves what one model changed from another as a LoRA. It runs in the app on the CPU; ComfyUI is not needed.'
          : mode === 'compare'
            ? 'Shows how much two models differ, block by block. It runs in the app on the CPU; ComfyUI is not needed and nothing is changed.'
            : mode === 'combine'
              ? 'Combines several fine-tunes of one base model with TIES or DARE, so they disturb each other less. It runs in the app on the CPU; ComfyUI is not needed.'
              : 'Mix two or three models into one new file, or bake LoRAs into one. ComfyUI does the work and saves it in its output folder.'}
      </PageTitle>
      <Segmented<MergePageMode>
        label="What to do"
        value={mode}
        onChange={setMode}
        options={[
          { value: 'merge', label: 'Merge models' },
          { value: 'extract', label: 'Extract a LoRA' },
          { value: 'compare', label: 'Compare models' },
          { value: 'combine', label: 'Combine fine-tunes' }
        ]}
      />
      {mode === 'extract' ? <ExtractSection /> : mode === 'compare' ? <DiffSection /> : mode === 'combine' ? <CombineSection /> : <MergeSection />}
    </div>
  )
}
