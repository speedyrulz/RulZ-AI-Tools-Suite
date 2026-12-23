import type { Job } from '@shared/types'
import { Loader2, MemoryStick } from 'lucide-react'
import { useState } from 'react'
import { notifyInfo } from '../lib/notify'
import { useJobs } from '../stores/jobs'
import { Button } from './ui'

/** On a job that waits for RAM while ComfyUI is idle: has ComfyUI unload the models it keeps. Nothing otherwise. */
export function FreeMemoryButton({ job }: { job: Job }) {
  const freeMemory = useJobs((s) => s.freeMemory)
  const [busy, setBusy] = useState(false)
  const name = job.state === 'waiting' ? job.canFreeMemory : undefined
  if (!name) return null
  const press = async (): Promise<void> => {
    setBusy(true)
    const ok = await freeMemory(job.id)
    setBusy(false)
    if (ok) notifyInfo('ComfyUI is unloading its models. The job starts by itself once enough RAM is free.')
  }
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button size="sm" disabled={busy} onClick={() => void press()}>
        {busy ? <Loader2 size={14} className="animate-spin" /> : <MemoryStick size={14} />}
        Free ComfyUI&apos;s memory
      </Button>
      <span className="text-xs text-muted">Unloads the models {name} still keeps from earlier jobs. They load again when a job needs them.</span>
    </div>
  )
}
