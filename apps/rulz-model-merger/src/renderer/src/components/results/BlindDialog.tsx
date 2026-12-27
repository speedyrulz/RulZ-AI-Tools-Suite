import * as DialogPrimitive from '@radix-ui/react-dialog'
import { ArrowDown, ArrowLeft, ArrowRight, ListOrdered, RefreshCw, RotateCcw, SkipForward, Star, Trash2, Undo2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { gridPageLabel, type GridJob } from '@shared/grid'
import { blindKey, blindRanking, candidateId, candidateLabel, candidatePages, type BlindCandidate, type BlindTurn } from '../../lib/blind'
import { cellAt, columnValueUnavailable, imageKey } from '../../lib/grid'
import { RESET_VIEW, isFavourite } from '../../lib/results'
import { useBlind } from '../../stores/blind'
import { protectImages, useGrid } from '../../stores/grid'
import { toggleStar, useFavourites } from '../../stores/results'
import { Button, Dialog, DialogMark, useReturnFocus } from '../ui'
import { saveMix } from './actions'
import { ZoomPane } from './CompareView'

const fileOf = (job: GridJob, turn: BlindTurn | undefined, side: 'left' | 'right'): string | null => (turn ? (cellAt(job, turn[side].col, turn[side].row)?.file ?? null) : null)

/** The picture ready to be drawn (a broken one comes back as it is: the frame then shows that). */
const decode = async (url: string): Promise<HTMLImageElement> => {
  const img = new Image()
  img.src = url
  await img.decode().catch(() => undefined)
  return img
}

function useImage(gridId: string, file: string | null): string | undefined {
  return useGrid((s) => (file ? s.images[imageKey(gridId, file)] : undefined))
}

/**
 * The two pictures of the turn shown, handed out only when both are loaded and decoded, so neither side appears first.
 * The next pair is fetched and decoded ahead.
 */
function usePair(job: GridJob): { left?: string; right?: string; ratio: number; failed: boolean; retry: () => void } {
  const turn = useBlind((s) => s.queue[0])
  const next = useBlind((s) => s.queue[1])
  const shown = useBlind((s) => s.shown)
  const setShown = useBlind((s) => s.setShown)
  const files = [fileOf(job, turn, 'left'), fileOf(job, turn, 'right'), fileOf(job, next, 'left'), fileOf(job, next, 'right')]
  const wanted = files.filter((f): f is string => !!f)
  const list = wanted.join(' ')
  const leftUrl = useImage(job.id, files[0])
  const rightUrl = useImage(job.id, files[1])
  const nextLeft = useImage(job.id, files[2])
  const nextRight = useImage(job.id, files[3])
  const failed = useGrid((s) => files.slice(0, 2).some((f) => !!f && s.failedImages[imageKey(job.id, f)]))
  const [ready, setReady] = useState<{ key: string; left: string; right: string; ratio: number } | null>(null)

  useEffect(() => {
    const release = protectImages(wanted.map((f) => imageKey(job.id, f)))
    for (const f of wanted) void useGrid.getState().ensureImage(job.id, f)
    return release
  }, [job.id, list])

  useEffect(() => {
    if (nextLeft) void decode(nextLeft)
    if (nextRight) void decode(nextRight)
  }, [nextLeft, nextRight])

  const key = turn?.key
  const isShown = !!key && shown === key
  useEffect(() => {
    if (!key || !leftUrl || !rightUrl || isShown) return
    let live = true
    void Promise.all([decode(leftUrl), decode(rightUrl)]).then(([img]) => {
      if (!live) return
      setReady({ key, left: leftUrl, right: rightUrl, ratio: img.naturalHeight > 0 ? img.naturalWidth / img.naturalHeight : 1 })
      setShown(key)
    })
    return () => {
      live = false
    }
  }, [key, leftUrl, rightUrl, isShown])

  const ok = ready && ready.key === key
  return {
    left: ok ? ready.left : undefined,
    right: ok ? ready.right : undefined,
    ratio: ready?.ratio ?? 1,
    failed,
    retry: () => useGrid.getState().retryImages(job.id, wanted)
  }
}

function Voting({ job }: { job: GridJob }) {
  const turn = useBlind((s) => s.queue[0])
  const view = useBlind((s) => s.zoom)
  const setZoom = useBlind((s) => s.setZoom)
  const { left, right, ratio, failed, retry } = usePair(job)
  if (!turn) return null
  return (
    <div className="flex w-full flex-col items-center gap-3">
      {failed && (
        <div className="flex flex-wrap items-center gap-3 text-[13px] text-danger-text">
          <span>A picture of this pair could not be loaded. Retry, or skip the pair.</span>
          <Button size="sm" onClick={retry}>
            <RefreshCw size={14} />
            Retry images
          </Button>
        </div>
      )}
      {/* As wide as two pictures that still fit the height of the window. Names say the side only. */}
      <div className="grid w-full grid-cols-2 gap-3" style={{ maxWidth: `calc((100vh - 260px) * ${2 * ratio})` }}>
        <ZoomPane url={left} alt="Left" label="Left" badge="Left" emptyText="Loading image" view={view} onView={setZoom} />
        <ZoomPane url={right} alt="Right" label="Right" badge="Right" emptyText="Loading image" view={view} onView={setZoom} />
      </div>
    </div>
  )
}

function Ranking({ job }: { job: GridJob }) {
  const candidates = useBlind((s) => s.candidates)
  const votes = useBlind((s) => s.votes)
  const images = useBlind((s) => s.images)
  const close = useBlind((s) => s.close)
  const favs = useFavourites(job)
  const noMix = columnValueUnavailable(job)

  // A star is on a cell; a setting is starred when its picture on every page is.
  const star = (c: BlindCandidate, on: boolean): void => {
    for (const cell of candidatePages(job, c, images)) if (isFavourite(favs, cell) === on) void toggleStar(job.id, cell)
  }

  return (
    <div className="w-full max-w-[900px]">
      <table className="w-full border-separate border-spacing-y-1 text-[13px] tabular-nums">
        <thead>
          <tr className="text-left text-xs text-muted">
            <th className="w-14 px-2 font-medium">Place</th>
            <th className="px-2 font-medium">Setting</th>
            <th className="px-2 font-medium">Share of wins</th>
            <th className="px-2 font-medium">Wins, ties, losses</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {blindRanking(job, candidates, votes).map((r) => {
            const label = candidateLabel(job, r.candidate)
            const cells = candidatePages(job, r.candidate, images)
            const on = cells.length > 0 && cells.every((c) => isFavourite(favs, c))
            return (
              <tr key={candidateId(r.candidate)} className="bg-panel-2">
                <td className="rounded-l-md px-2 py-1.5 font-semibold">{r.place ?? '-'}</td>
                <td className="px-2 py-1.5 break-words">{label}</td>
                <td className="px-2 py-1.5">{r.share === null ? 'Not compared' : `${Math.round(r.share * 100)}%`}</td>
                <td className="px-2 py-1.5 text-muted">
                  {r.wins}, {r.ties}, {r.losses} of {r.comparisons}
                </td>
                <td className="rounded-r-md px-2 py-1.5">
                  <div className="flex justify-end gap-2">
                    <Button
                      size="sm"
                      aria-pressed={on}
                      // One name: aria-pressed says whether it is starred.
                      aria-label={`Star ${label}`}
                      title={on ? 'Remove the star from its images' : 'Star its images'}
                      onClick={() => star(r.candidate, on)}
                    >
                      <Star size={14} fill={on ? 'currentColor' : 'none'} />
                      Star
                    </Button>
                    {!noMix && cells.length > 0 && (
                      <Button
                        size="sm"
                        onClick={() => {
                          close()
                          saveMix(job, cells[0])
                        }}
                      >
                        Save this mix
                      </Button>
                    )}
                  </div>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      {noMix && <p className="mt-2 text-xs text-faint">{noMix}</p>}
    </div>
  )
}

/** Full screen voting between two pictures of one prompt or seed. Nothing in the voting view names a setting. */
export function BlindDialog({ job }: { job: GridJob }) {
  const turn = useBlind((s) => s.queue[0])
  const left = useBlind((s) => s.queue.length)
  const total = useBlind((s) => s.pairs.length)
  const judged = useBlind((s) => s.votes.length)
  const shown = useBlind((s) => s.shown)
  const ranking = useBlind((s) => s.ranking)
  const loading = useBlind((s) => s.loading)
  const problem = useBlind((s) => s.problem)
  const notice = useBlind((s) => s.notice)
  const zoomed = useBlind((s) => s.zoom.scale !== 1)
  const { close, vote, skip, undo, setRanking, setZoom, startOver } = useBlind.getState()
  const [asking, setAsking] = useState(false)
  const giveBack = useReturnFocus(true)

  // On the window: a button that turns off after a click loses the focus, and the keys must go on working.
  useEffect(() => {
    if (ranking || asking) return
    const onKey = (e: KeyboardEvent): void => {
      const key = blindKey(e)
      if (!key) return
      e.preventDefault()
      const s = useBlind.getState()
      if (key === 'skip') s.skip()
      else if (key === 'undo') s.undo()
      else s.vote(key)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [ranking, asking])

  const noVote = problem ?? (loading ? 'The votes are being read.' : !turn ? 'Every pair is judged.' : shown !== turn.key ? 'Wait until both pictures are shown.' : null)
  const noSkip = !turn ? 'There is no pair to skip.' : left < 2 ? 'This is the last pair left.' : null
  const noUndo = problem ?? (judged === 0 ? 'There is no vote to undo.' : null)
  const noOver = problem ?? (judged === 0 ? 'There are no votes yet.' : null)
  const message = problem ?? (loading ? 'Reading the votes.' : !ranking && !turn ? (total ? 'Every pair is judged.' : 'There is no pair to compare.') : null)

  return (
    <>
      <DialogPrimitive.Root open onOpenChange={(o) => !o && close()}>
        <DialogPrimitive.Portal>
          <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-scrim backdrop-blur-[2px]" />
          <DialogPrimitive.Content onCloseAutoFocus={giveBack} className="fixed inset-4 z-50 flex flex-col rounded-xl border border-border bg-panel focus:outline-none">
            <DialogMark />
            <div className="flex items-start justify-between gap-4 border-b border-border px-5 py-3">
              <div className="min-w-0">
                <DialogPrimitive.Title className="font-[family-name:var(--font-display)] text-base font-semibold">{ranking ? 'Blind pick ranking' : 'Blind pick'}</DialogPrimitive.Title>
                <DialogPrimitive.Description className="mt-0.5 max-h-16 overflow-y-auto text-[13px] break-words text-muted">
                  {ranking ? 'Share of wins counts a tie as half a win.' : turn ? gridPageLabel(job.request, turn.page) : 'Pick the better picture of each pair.'}
                </DialogPrimitive.Description>
              </div>
              <div className="flex shrink-0 items-center gap-3">
                <span className="text-xs text-faint tabular-nums" aria-live="polite">
                  {judged} of {total} pairs judged
                </span>
                <DialogPrimitive.Close className="rounded-md p-1.5 text-muted hover:bg-hover hover:text-text" aria-label="Close">
                  <X size={16} />
                </DialogPrimitive.Close>
              </div>
            </div>
            <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-3 overflow-auto p-4">
              {notice && (
                <p className="text-[13px] break-words text-warn-text" role="status">
                  {notice}
                </p>
              )}
              {message && <p className="text-[13px] text-muted">{message}</p>}
              {!loading && (ranking ? <Ranking job={job} /> : <Voting job={job} />)}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border px-5 py-3">
              <p className="text-xs text-faint">{ranking ? 'Esc closes.' : 'Left or Right: that picture is better. Down: can’t tell. S: skip. Backspace: undo. Esc closes.'}</p>
              <div className="flex flex-wrap items-center gap-2">
                <Button size="sm" variant="ghost" disabled={noOver !== null} title={noOver ?? undefined} onClick={() => setAsking(true)}>
                  <Trash2 size={14} />
                  Start over
                </Button>
                {ranking ? (
                  <Button size="sm" variant="primary" disabled={!turn} title={turn ? undefined : 'Every pair is judged.'} onClick={() => setRanking(false)}>
                    Back to voting
                  </Button>
                ) : (
                  <>
                    <Button size="sm" variant="ghost" disabled={!zoomed} title={zoomed ? undefined : 'The pictures are not zoomed.'} onClick={() => setZoom(RESET_VIEW)}>
                      <RotateCcw size={14} />
                      Reset zoom
                    </Button>
                    <Button size="sm" disabled={noUndo !== null} title={noUndo ?? undefined} onClick={undo}>
                      <Undo2 size={14} />
                      Undo
                    </Button>
                    <Button size="sm" disabled={noSkip !== null} title={noSkip ?? undefined} onClick={skip}>
                      <SkipForward size={14} />
                      Skip
                    </Button>
                    <Button size="sm" disabled={noVote !== null} title={noVote ?? undefined} onClick={() => vote('left')}>
                      <ArrowLeft size={14} />
                      Left is better
                    </Button>
                    <Button size="sm" disabled={noVote !== null} title={noVote ?? undefined} onClick={() => vote('tie')}>
                      <ArrowDown size={14} />
                      Can’t tell
                    </Button>
                    <Button size="sm" disabled={noVote !== null} title={noVote ?? undefined} onClick={() => vote('right')}>
                      <ArrowRight size={14} />
                      Right is better
                    </Button>
                    <Button size="sm" variant={!turn && judged > 0 ? 'primary' : 'secondary'} disabled={loading} title={loading ? 'The votes are being read.' : undefined} onClick={() => setRanking(true)}>
                      <ListOrdered size={14} />
                      Show ranking
                    </Button>
                  </>
                )}
              </div>
            </div>
          </DialogPrimitive.Content>
        </DialogPrimitive.Portal>
      </DialogPrimitive.Root>
      {/* Beside the full screen dialog, not inside it: its keys stay its own. */}
      <Dialog
        open={asking}
        onOpenChange={setAsking}
        title="Start over?"
        footer={
          <>
            <Button onClick={() => setAsking(false)}>Keep votes</Button>
            <Button
              variant="danger"
              onClick={() => {
                setAsking(false)
                void startOver()
              }}
            >
              Start over
            </Button>
          </>
        }
      >
        <p className="text-[13px]">This removes every blind vote of this grid.</p>
      </Dialog>
    </>
  )
}
