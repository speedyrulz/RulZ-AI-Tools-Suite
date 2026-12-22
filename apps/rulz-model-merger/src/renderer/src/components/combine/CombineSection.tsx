import { Combine } from 'lucide-react'
import { useEffect } from 'react'
import { combineCanCheck, combineQueueReason, combineStartReason } from '../../lib/combine'
import { extractJobIsActive } from '../../lib/extract'
import { useCombine } from '../../stores/combine'
import { useDiff } from '../../stores/diffmap'
import { useExtract } from '../../stores/extract'
import { AddToQueueButton } from '../queue/AddToQueueButton'
import { Button, Tooltip } from '../ui'
import { CheckPanel } from './CheckPanel'
import { MethodCard, ModelsCard } from './FormCards'
import { JobsCard } from './JobsCard'

/** The "Combine fine-tunes" half of the Merge page. It needs no ComfyUI connection. */
export function CombineSection() {
  const recipe = useCombine((s) => s.recipe)
  const check = useCombine((s) => s.check)
  const checkKey = useCombine((s) => s.checkKey)
  const checking = useCombine((s) => s.checking)
  const checkError = useCombine((s) => s.checkError)
  const jobs = useCombine((s) => s.jobs)
  const starting = useCombine((s) => s.starting)
  const runCheck = useCombine((s) => s.runCheck)
  const start = useCombine((s) => s.start)
  const extractRunning = useExtract((s) => s.jobs.some((j) => extractJobIsActive(j.status)))
  const compareRunning = useDiff((s) => s.job?.status === 'running')

  // The model list and the check are read from disk each time the page opens: the files or the models folder may have changed.
  useEffect(() => {
    void useCombine.getState().loadModels()
    useCombine.getState().runCheck()
  }, [])

  const otherRunning = extractRunning ? 'extract' : compareRunning ? 'compare' : null
  const reason = combineStartReason({ recipe, jobs, otherRunning, check, checkKey, checking, checkError, starting })
  const queueReason = combineQueueReason({ recipe, jobs, otherRunning, check, checkKey, checking, checkError, starting })
  const button = (
    <Button variant="primary" size="lg" disabled={reason !== null} onClick={() => void start()}>
      <Combine size={18} />
      Combine and save
    </Button>
  )

  return (
    <div className="space-y-6">
      <ModelsCard />
      <MethodCard />
      <CheckPanel check={check} checking={checking} checkError={checkError} ready={combineCanCheck(recipe)} />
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
        <AddToQueueButton reason={queueReason} onAdd={() => useCombine.getState().addToQueue()} />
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
