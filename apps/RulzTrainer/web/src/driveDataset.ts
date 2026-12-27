// Datasets in Google Drive (docs/drive-to-rentals-contract.md, section 14): whether Drive can take a zip now, and the
// saves that are running. A save lives above the page, as a Check does: it is there when the page opens again.
import { useCallback, useEffect, useRef, useState } from 'react'
import { getJson } from './api'
import { JobStore } from './datasetStore'
import type { DatasetList, DriveView } from './datasetModel'

/** The last answer: a page that opens again draws with it and reads it again behind it. */
let lastView: DriveView | null = null

/** The `drive` key of the dataset list. The list's own hook keeps only the datasets, so it is read here. */
export function useDriveView(): { view: DriveView | null; reload: () => void } {
  const [view, setView] = useState<DriveView | null>(lastView)
  const seq = useRef(0)
  const reload = useCallback(() => {
    const n = ++seq.current
    getJson<DatasetList>('/api/v1/datasets')
      .then((d) => {
        if (n !== seq.current) return
        lastView = d.drive ?? null
        setView(lastView)
      })
      // the list's own read shows what went wrong
      .catch(() => undefined)
  }, [])
  useEffect(() => {
    reload()
    window.addEventListener('focus', reload)
    return () => {
      seq.current++
      window.removeEventListener('focus', reload)
    }
  }, [reload])
  return { view, reload }
}

// ---------------------------------------------------------------- the saves

const stores = new Map<string, JobStore>()
/** The job each dataset's store was last given: a job is not asked for from the start twice. */
const followed = new Map<string, string>()
/** The zips of this PC added in this tab, by the new dataset's id (no password is kept; `path` is null when the job
 *  was started before the page was loaded). */
export const zipForms = new Map<string, { path: string | null; name: string; /** The job whose end was acted on. */ ended?: string }>()

export function driveStore(datasetId: string): JobStore {
  let s = stores.get(datasetId)
  if (!s) {
    s = new JobStore()
    stores.set(datasetId, s)
  }
  return s
}

export function followDrive(datasetId: string, jobId: string): void {
  if (followed.get(datasetId) === jobId) return
  followed.set(datasetId, jobId)
  driveStore(datasetId).track(jobId)
}

/** The id of the job a Save or a zip answered. */
export const driveJobId = (r: { job: string | { id: string } }): string => (typeof r.job === 'string' ? r.job : r.job.id)

/** Tests: forget what is kept. */
export function forgetDriveDataset(): void {
  lastView = null
  stores.forEach((s) => s.clear())
  stores.clear()
  followed.clear()
  zipForms.clear()
}
