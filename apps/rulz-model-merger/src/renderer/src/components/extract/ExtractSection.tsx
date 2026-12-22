import { Diff } from 'lucide-react'
import { useEffect } from 'react'
import { combineJobIsActive } from '../../lib/combine'
import { extractQueueReason, extractStartReason } from '../../lib/extract'
import { useCombine } from '../../stores/combine'
import { useExtract } from '../../stores/extract'
import { AddToQueueButton } from '../queue/AddToQueueButton'
import { Button, Tooltip } from '../ui'
import { CheckPanel } from './CheckPanel'
import { LoraCard, ModelsCard } from './FormCards'
import { JobsCard } from './JobsCard'

/** The "Extract a LoRA" half of the Merge page. It needs no ComfyUI connection. */
export function ExtractSection() {
  const recipe = useExtract((s) => s.recipe)
  const check = useExtract((s) => s.check)
  const checkKey = useExtract((s) => s.checkKey)
  const checking = useExtract((s) => s.checking)
  const checkError = useExtract((s) => s.checkError)
  const jobs = useExtract((s) => s.jobs)
  const starting = useExtract((s) => s.starting)
  const runCheck = useExtract((s) => s.runCheck)
  const start = useExtract((s) => s.start)

  // The model list and the check are read from disk each time the page opens: the files or the models folder may have changed.
  useEffect(() => {
    void useExtract.getState().loadModels()
    useExtract.getState().runCheck()
  }, [])

  const combineRunning = useCombine((s) => s.jobs.some((j) => combineJobIsActive(j.status)))

  const reason = extractStartReason({ recipe, jobs, check, checkKey, checking, checkError, starting, combineRunning })
  const queueReason = extractQueueReason({ recipe, jobs, check, checkKey, checking, checkError, starting, combineRunning })
  const button = (
    <Button variant="primary" size="lg" disabled={reason !== null} onClick={() => void start()}>
      <Diff size={18} />
      Extract and save
    </Button>
  )

  return (
    <div className="space-y-6">
      <ModelsCard />
      <LoraCard />
      <CheckPanel check={check} checking={checking} checkError={checkError} ready={!!recipe.a && !!recipe.b && recipe.a !== recipe.b} />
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
        <AddToQueueButton reason={queueReason} onAdd={() => useExtract.getState().addToQueue()} />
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
