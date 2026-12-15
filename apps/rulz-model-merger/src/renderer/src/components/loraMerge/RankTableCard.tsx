import { Loader2 } from 'lucide-react'
import { cn } from '../../lib/format'
import { formatPercent, jobFraction, rankTableBlockReason, rankTableRowLabel } from '../../lib/loraMerge'
import { useLoraMerge } from '../../stores/loraMerge'
import { Badge, Button, CancelButton, Card, Tooltip } from '../ui'

/**
 * For a few target ranks, how much of each layer's change a shrink keeps (mean and lowest over the layers). Computed
 * on demand in the background thread, so a rank can be picked before anything is saved.
 */
export function RankTableCard() {
  const rows = useLoraMerge((s) => s.rows)
  const rank = useLoraMerge((s) => s.rank)
  const check = useLoraMerge((s) => s.check)
  const checking = useLoraMerge((s) => s.checking)
  const checkError = useLoraMerge((s) => s.checkError)
  const jobs = useLoraMerge((s) => s.jobs)
  const state = useLoraMerge((s) => s.rankTable)
  const compute = useLoraMerge((s) => s.computeRankTable)
  const cancel = useLoraMerge((s) => s.cancelRankTable)
  const running = state.status === 'running'
  const reason = rankTableBlockReason({ rows, check, checking, checkError, jobs, running })
  const frac = jobFraction(state.progress)
  const table = state.status === 'done' ? state.table : null
  const chosenListed = !!table && table.rows.some((r) => r.rank === rank || (r.rank >= table.maxRank && rank >= table.maxRank))

  const button = (
    <Button size="sm" disabled={reason !== null} onClick={() => void compute()}>
      {state.status === 'idle' ? 'Compute' : 'Compute again'}
    </Button>
  )

  return (
    <Card
      title="Rank table"
      description="How much of each layer's change a lower rank keeps. Nothing is saved; it only helps you pick the target rank."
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
          Compute the share kept at ranks 8 to 128 for the LoRAs above, with their weights.{reason ? ` ${reason}` : ''}
        </p>
      )}
      {running && (
        <div className="space-y-2">
          <p className="flex items-center gap-2 text-[13px] text-muted">
            <Loader2 size={14} className="animate-spin" />
            {state.progress
              ? `Computing: layer ${state.progress.done.toLocaleString('en-US')} of ${state.progress.total.toLocaleString('en-US')}.`
              : 'Computing: reading the LoRAs.'}
          </p>
          <div
            className="h-1.5 overflow-hidden rounded-full bg-border"
            role="progressbar"
            aria-label="Layers done"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={frac === null ? undefined : Math.round(frac * 100)}
          >
            <div className={cn('h-full bg-accent transition-[width]', frac === null && 'w-1/3 animate-pulse')} style={frac === null ? undefined : { width: `${frac * 100}%` }} />
          </div>
        </div>
      )}
      {state.status === 'error' && <p className="text-[13px] break-words text-danger-text">The table could not be computed: {state.error}</p>}
      {table && (
        <div className="space-y-2">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[420px] border-collapse text-[13px] tabular-nums">
              <caption className="sr-only">Share of each layer kept at each target rank</caption>
              <thead>
                <tr className="border-b border-border text-left text-xs text-faint">
                  <th scope="col" className="py-1.5 pr-3 font-medium">
                    Target rank
                  </th>
                  <th scope="col" className="px-3 py-1.5 text-right font-medium">
                    Kept on average
                  </th>
                  <th scope="col" className="py-1.5 pl-3 text-right font-medium">
                    Lowest layer
                  </th>
                </tr>
              </thead>
              <tbody>
                {table.rows.map((r) => {
                  const chosen = r.rank === rank || (r.rank >= table.maxRank && rank >= table.maxRank)
                  return (
                    <tr key={r.rank} className="border-b border-border last:border-b-0">
                      <th scope="row" className="py-1.5 pr-3 text-left font-medium">
                        <span className="inline-flex items-center gap-2">
                          {rankTableRowLabel(r.rank, table.maxRank)}
                          {chosen && <Badge tone="accent">chosen</Badge>}
                        </span>
                      </th>
                      <td className="px-3 py-1.5 text-right">{formatPercent(r.mean)}</td>
                      <td className="py-1.5 pl-3 text-right">{formatPercent(r.min)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-faint">
            {table.layers.toLocaleString('en-US')} layers; the largest has rank {table.maxRank.toLocaleString('en-US')}. A layer that already has a
            lower rank keeps all of itself.
            {!chosenListed && ` The chosen rank ${rank} is not in this table; compute again to add it.`}
          </p>
        </div>
      )}
    </Card>
  )
}
