import { FolderOpen, Images, Play, RotateCcw, Trash2 } from 'lucide-react'
import { Component, memo, type ReactNode } from 'react'
import type { HistoryEntry } from '@shared/history'
import { call } from '../../lib/api'
import { MIX_RERUN_TEXT, entryDate, entryKindLabel, entryOutput, entryReadable, entryStatus, entrySummary, isMixBuild } from '../../lib/history'
import { useHistory } from '../../stores/history'
import { FinishMissingButton } from '../grid/FinishMissing'
import { TryLoraButton } from '../tryLora/TryLora'
import { Badge, Button, StatusChip } from '../ui'

interface RowProps {
  entry: HistoryEntry
  onDeleteGrid: (id: string) => void
}

/** Only Remove / Delete, for an entry that cannot be read or drawn. Nothing here reads the recipe. */
function BrokenRow({ entry, onDeleteGrid }: RowProps) {
  const kind = entry?.kind
  const id = entry?.job?.id
  const canAct = (kind === 'merge' || kind === 'loraMerge' || kind === 'extract' || kind === 'combine' || kind === 'quantize' || kind === 'quantMeasure' || kind === 'quantVerify' || kind === 'grid') && typeof id === 'string' && id !== ''
  return (
    <li className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-danger-border bg-danger-bg px-3 py-2.5">
      <p className="text-[13px] text-danger-text">This entry could not be read.</p>
      {canAct &&
        (kind === 'grid' ? (
          <Button size="sm" variant="ghost" data-act="remove" onClick={() => onDeleteGrid(id)}>
            <Trash2 size={14} />
            Delete grid
          </Button>
        ) : (
          <Button size="sm" variant="ghost" data-act="remove" onClick={() => void useHistory.getState().remove(entry)}>
            <Trash2 size={14} />
            Remove from history
          </Button>
        ))}
    </li>
  )
}

class RowBoundary extends Component<RowProps & { children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true }
  }
  componentDidUpdate(prev: RowProps): void {
    if (this.state.failed && prev.entry !== this.props.entry) this.setState({ failed: false })
  }
  render(): ReactNode {
    return this.state.failed ? <BrokenRow entry={this.props.entry} onDeleteGrid={this.props.onDeleteGrid} /> : this.props.children
  }
}

function ReadableRow({ entry, onDeleteGrid }: RowProps) {
  const st = entryStatus(entry)
  const output = entryOutput(entry)
  const running = entry.kind === 'grid' && entry.job.status === 'running'
  // Every row has the same buttons: a screen reader is told which entry each belongs to.
  const of = `${entryKindLabel(entry)} ${entryDate(entry)}`
  const { reopen, rerun, remove, openInResults } = useHistory.getState()
  // Rows out of sight are not laid out or painted. 92 px is the usual height without padding and border.
  return (
    <li className="space-y-2 rounded-lg border border-border bg-panel-2 px-3 py-2.5 [contain-intrinsic-size:auto_92px] [content-visibility:auto]">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        <Badge tone={entry.kind === 'grid' ? 'accent' : 'neutral'}>{entryKindLabel(entry)}</Badge>
        <span className="text-xs text-faint tabular-nums">{entryDate(entry)}</span>
        <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
      </div>
      <p className="text-[13px] break-words">{entrySummary(entry) || 'No details saved.'}</p>
      {output && (
        <p className="text-xs break-all text-muted" title={output}>
          {output}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <Button size="sm" aria-label={`Reopen, ${of}`} disabled={running} onClick={() => void reopen(entry)}>
          <RotateCcw size={14} />
          Reopen
        </Button>
        {isMixBuild(entry) ? (
          <span className="text-xs text-muted">{MIX_RERUN_TEXT}</span>
        ) : (
          <Button size="sm" aria-label={`Re-run, ${of}`} disabled={running} onClick={() => void rerun(entry)}>
            <Play size={14} />
            Re-run
          </Button>
        )}
        {(entry.kind === 'loraMerge' || entry.kind === 'extract') && <TryLoraButton entry={entry} />}
        {entry.kind === 'grid' ? (
          <>
            <Button size="sm" aria-label={`Open in Results, ${of}`} disabled={running} onClick={() => void openInResults(entry.job.id)}>
              <Images size={14} />
              Open in Results
            </Button>
            <FinishMissingButton job={entry.job} />
            <Button size="sm" aria-label={`Open folder, ${of}`} onClick={() => void call('grid:openFolder', entry.job.id)}>
              <FolderOpen size={14} />
              Open folder
            </Button>
            <Button size="sm" variant="ghost" data-act="remove" aria-label={`Delete grid, ${of}`} disabled={running} onClick={() => onDeleteGrid(entry.job.id)}>
              <Trash2 size={14} />
              Delete grid
            </Button>
          </>
        ) : (
          <Button size="sm" variant="ghost" data-act="remove" aria-label={`Remove from history, ${of}`} onClick={() => void remove(entry)}>
            <Trash2 size={14} />
            Remove from history
          </Button>
        )}
      </div>
    </li>
  )
}

/** Memoised: typing in the search box redraws the page on every key. */
export const HistoryRow = memo(function HistoryRow(props: RowProps) {
  if (!entryReadable(props.entry)) return <BrokenRow {...props} />
  return (
    <RowBoundary {...props}>
      <ReadableRow {...props} />
    </RowBoundary>
  )
})
