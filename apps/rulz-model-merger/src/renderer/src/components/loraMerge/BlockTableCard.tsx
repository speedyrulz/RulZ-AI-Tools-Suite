import { useMemo, useState } from 'react'
import { blockTableBlockReason, blockTableView, formatChange, formatOverlap, loraPairs, type BlockNumbers } from '../../lib/blockTable'
import { namedRows } from '../../lib/loraMerge'
import { splitName } from '../../lib/merge'
import { useLoraMerge } from '../../stores/loraMerge'
import { Button, CancelButton, Card, SELECT_CLASS, Tooltip } from '../ui'
import { LayerProgress } from './LayerProgress'

/** The number of a LoRA on the page (its row) and its file name, in the order of the table. */
interface Column {
  n: number
  file: string
}

function Cells({ numbers, max, several }: { numbers: BlockNumbers; max: number | null; several: boolean }) {
  return (
    <>
      {numbers.sizes.map((size, i) => (
        <td key={i} className="px-3 py-1 text-right">
          {formatChange(size)}
          {max !== null && (
            <div aria-hidden className="mt-0.5 ml-auto h-1 w-16 overflow-hidden rounded-full bg-border">
              <div className="ml-auto h-full bg-accent" style={{ width: `${max > 0 ? (size / max) * 100 : 0}%` }} />
            </div>
          )}
        </td>
      ))}
      {several && (
        <>
          <td className="px-3 py-1 text-right">{formatOverlap(numbers.overlap)}</td>
          <td className="py-1 pr-1 pl-3 text-right">{formatChange(numbers.result)}</td>
        </>
      )}
    </>
  )
}

/**
 * Per block: how large each LoRA's change is, how two of them point, and how large their weighted sum is. Computed once
 * in the background; weights and block strengths change the numbers without computing again.
 */
export function BlockTableCard() {
  const rows = useLoraMerge((s) => s.rows)
  const check = useLoraMerge((s) => s.check)
  const checking = useLoraMerge((s) => s.checking)
  const checkError = useLoraMerge((s) => s.checkError)
  const jobs = useLoraMerge((s) => s.jobs)
  const state = useLoraMerge((s) => s.blockTable)
  const rankTableRunning = useLoraMerge((s) => s.rankTable.status === 'running')
  const compute = useLoraMerge((s) => s.computeBlockTable)
  const cancel = useLoraMerge((s) => s.cancelBlockTable)
  const [pairAt, setPairAt] = useState(0)
  const running = state.status === 'running'
  const reason = blockTableBlockReason({ rows, check, checking, checkError, jobs, running, rankTableRunning })
  const table = state.status === 'done' ? state.table : null
  const named = useMemo(() => namedRows(rows), [rows])
  const columns: Column[] = rows.flatMap((r, i) => (r.name ? [{ n: i + 1, file: splitName(r.name).file }] : []))
  const pairs = loraPairs(named.length)
  const pair = pairs[pairAt] ?? pairs[0] ?? [0, 0]
  const [a, b] = pair
  const view = useMemo(() => (table ? blockTableView(table, named, [a, b]) : null), [table, named, a, b])
  const several = named.length > 1
  const max = view ? view.rows.reduce((m, r) => Math.max(m, ...r.sizes), 0) : 0

  const button = (
    <Button size="sm" disabled={reason !== null} onClick={() => void compute()}>
      {state.status === 'idle' ? 'Compute' : 'Compute again'}
    </Button>
  )

  return (
    <Card
      title="Block table"
      description="The size of each LoRA's weight change per block, with the weights and block strengths above. It is not how strong the effect looks in an image. Nothing is saved."
      actions={
        running ? (
          <CancelButton
            onCancel={async () => {
              await cancel()
              return true
            }}
          />
        ) : reason ? (
          <Tooltip content={reason}>
            <span tabIndex={0} className="inline-flex">
              {button}
            </span>
          </Tooltip>
        ) : (
          button
        )
      }
    >
      {state.status === 'idle' && (
        <p className="text-[13px] text-muted">
          Compute to see which blocks each LoRA changes and where the LoRAs overlap.{reason ? ` ${reason}` : ''}
        </p>
      )}
      {running && <LayerProgress progress={state.progress} />}
      {state.status === 'error' && <p className="text-[13px] break-words text-danger-text">The table could not be computed: {state.error}</p>}
      {view && (
        <div className="space-y-2">
          {several && (
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs text-faint">Overlap: 1 the same direction, 0 unrelated, below 0 against each other.</p>
              {pairs.length > 1 && (
                <label className="flex items-center gap-2 text-xs whitespace-nowrap text-muted">
                  Overlap of
                  <select className={SELECT_CLASS} value={pairs[pairAt] ? pairAt : 0} onChange={(e) => setPairAt(Number(e.target.value))}>
                    {pairs.map(([x, y], i) => (
                      <option key={i} value={i}>
                        LoRA {columns[x]?.n} and LoRA {columns[y]?.n}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>
          )}
          <div role="region" aria-label="Block table" tabIndex={0} className="max-h-[420px] overflow-auto rounded-lg border border-border">
            <table className="w-full border-collapse text-[13px] tabular-nums">
              <caption className="sr-only">Size of the weight change of each LoRA in each block{several ? ', the overlap of two of them and the size of the result' : ''}</caption>
              <thead className="sticky top-0 bg-panel">
                <tr className="border-b border-border text-xs text-faint">
                  <th scope="col" className="sticky left-0 bg-panel py-1.5 pr-3 pl-2 text-left font-medium">
                    Block
                  </th>
                  {columns.map((c, i) => (
                    <th key={i} scope="col" className="px-3 py-1.5 text-right font-medium" title={c.file}>
                      LoRA {c.n}
                      <div className="ml-auto max-w-[120px] truncate font-normal">{c.file}</div>
                    </th>
                  ))}
                  {several && (
                    <>
                      <th scope="col" className="px-3 py-1.5 text-right font-medium">
                        Overlap
                        <div className="font-normal">
                          LoRA {columns[a]?.n} and {columns[b]?.n}
                        </div>
                      </th>
                      <th scope="col" className="py-1.5 pr-3 pl-3 text-right font-medium" title="The size of the weighted sum, before a shrink drops anything">
                        Result
                      </th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {view.rows.map((r) => (
                  <tr key={r.key} className="border-b border-border last:border-b-0">
                    <th scope="row" className="sticky left-0 bg-panel py-1 pr-3 pl-2 text-left font-medium whitespace-nowrap" title={`${r.layers.toLocaleString('en-US')} layers`}>
                      {r.label}
                    </th>
                    <Cells numbers={r} max={max} several={several} />
                  </tr>
                ))}
              </tbody>
              <tfoot className="sticky bottom-0 bg-panel-2 font-semibold">
                <tr className="border-t border-border">
                  <th scope="row" className="sticky left-0 bg-panel-2 py-1.5 pr-3 pl-2 text-left whitespace-nowrap">
                    All blocks
                  </th>
                  <Cells numbers={view.total} max={null} several={several} />
                </tr>
              </tfoot>
            </table>
          </div>
        </div>
      )}
    </Card>
  )
}
