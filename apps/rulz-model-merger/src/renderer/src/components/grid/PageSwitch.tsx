import type { GridJob } from '@shared/grid'
import { pageButtonLabel, pageTitle, pageTotal } from '../../lib/results'
import { pageCardText } from '../../lib/twoGpu'
import { Segmented } from '../ui'

/**
 * Above the table of a two-setting sweep: one button per prompt or seed (each is its own page of X across and Y down), and
 * the prompt or seed of the page shown. With a single page only its prompt or seed is shown; without a second setting nothing is drawn.
 */
export function PageSwitch({ job, page, onPage }: { job: GridJob; page: number; onPage: (page: number) => void }) {
  const total = pageTotal(job)
  if (!job.request.axisY) return null
  if (total < 2) return <p className="mb-3 text-[13px] break-words text-muted">{pageTitle(job, 0)}</p>
  const options = Array.from({ length: total }, (_, p) => ({ value: String(p), label: pageButtonLabel(job, p) }))
  return (
    <div className="mb-3 space-y-1.5">
      <Segmented label="Page" value={String(page)} options={options} onChange={(v) => onPage(Number(v))} />
      <p className="text-[13px] break-words text-muted">
        <span className="font-medium text-text">Page {page + 1} of {total}.</span> {pageTitle(job, page)}
      </p>
      {pageCardText(job, page) && <p className="text-xs text-faint">{pageCardText(job, page)}</p>}
    </div>
  )
}
