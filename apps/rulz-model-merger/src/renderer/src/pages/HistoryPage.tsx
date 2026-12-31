import { Trash2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { HistoryRow } from '../components/history/HistoryRow'
import { Button, Card, Dialog, Input, PageTitle, Segmented } from '../components/ui'
import { HISTORY_FILTERS, entryRowKeys, entryStatus, filterEntries } from '../lib/history'
import { useRowFocus } from '../lib/rowFocus'
import { useGrid } from '../stores/grid'
import { useHistory } from '../stores/history'

export function HistoryPage() {
  const entries = useHistory((s) => s.entries)
  const loaded = useHistory((s) => s.loaded)
  const error = useHistory((s) => s.error)
  const filter = useHistory((s) => s.filter)
  const query = useHistory((s) => s.query)
  const setFilter = useHistory((s) => s.setFilter)
  const setQuery = useHistory((s) => s.setQuery)
  const [confirm, setConfirm] = useState<string | null>(null)

  useEffect(() => {
    void useHistory.getState().refresh()
  }, [])

  const shown = useMemo(() => filterEntries(entries, filter, query), [entries, filter, query])
  const rowKeys = useMemo(() => entryRowKeys(shown), [shown])
  const rowFocus = useRowFocus(rowKeys.join())

  return (
    <div className="space-y-6">
      <PageTitle title="History">
        Every merge, bake, combine of fine-tunes, LoRA merge, LoRA extract, quantize run, measurement, verification and grid, kept after the app closes. Reopen fills its page with the recipe;{' '}
        <span className="whitespace-nowrap">Re-run</span> reopens it and presses its start button, except for a rented measurement.
      </PageTitle>
      <Card>
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <Segmented label="Show" value={filter} options={HISTORY_FILTERS} onChange={setFilter} />
          <div className="w-64">
            <Input aria-label="Search names" placeholder="Search names" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
        </div>
        {error && (
          <div role="alert" className="mb-4 flex flex-wrap items-center gap-3 text-[13px] text-danger-text">
            <p className="break-words">{error}</p>
            <Button size="sm" onClick={() => void useHistory.getState().refresh()}>
              Try again
            </Button>
          </div>
        )}
        <div ref={rowFocus.ref} onClickCapture={rowFocus.onClickCapture} tabIndex={-1} role="group" aria-label="Entries">
          {shown.length === 0 && error && !loaded ? null : shown.length === 0 ? (
            <p className="text-[13px] text-muted">
              {!loaded ? 'Loading history.' : entries.length === 0 ? 'Nothing here yet. Finished jobs and grids show up in this list.' : 'Nothing matches.'}
            </p>
          ) : (
            <div className="space-y-2">
              {shown.map((e, i) => (
                <ul key={rowKeys[i]} data-row={rowKeys[i]} className={e.kind === 'quantMeasure' && entryStatus(e).tone === 'danger' ? '[&>li>p:first-of-type]:text-danger-text' : undefined}>
                  <HistoryRow entry={e} onDeleteGrid={setConfirm} />
                </ul>
              ))}
            </div>
          )}
        </div>
      </Card>
      <Dialog
        open={confirm !== null}
        onOpenChange={(o) => {
          if (!o) setConfirm(null)
        }}
        title="Delete this grid?"
        footer={
          <>
            <Button onClick={() => setConfirm(null)}>Keep it</Button>
            <Button
              variant="danger"
              onClick={() => {
                const id = confirm
                setConfirm(null)
                if (id) void useGrid.getState().remove(id).then(() => useHistory.getState().refresh())
              }}
            >
              <Trash2 size={14} />
              Delete grid
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-muted">The folder of this grid, with its images, goes to the Recycle Bin. You can restore it from there.</p>
      </Dialog>
    </div>
  )
}
