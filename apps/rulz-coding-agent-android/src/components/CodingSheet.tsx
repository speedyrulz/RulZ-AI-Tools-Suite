import { ChevronRight, Trophy } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { summarizeCodingRun, scoreText } from '@shared/coding'
import type { CodingKit, CodingRun, CodingState } from '@shared/types'
import { errorMessage, invoke, on } from '../lib/api'
import { activeRunLine, CODING_STATUS, isOldCodingError, OLD_CODING_MSG, phoneScoreLines, taskTitle } from '../lib/codingLogic'
import { baseName, cn, formatDuration, relativeTime } from '../lib/format'
import { useLink } from '../stores/link'
import { Badge, Sheet, Spinner } from './ui'

/**
 * Coding practice from the phone, read only: the scoreboard (model, settings, kit version, solved / tried per family)
 * and the runs. Runs are started, stopped and removed on the computer.
 */
export function CodingSheet({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const [state, setState] = useState<CodingState | null>(null)
  const [kit, setKit] = useState<CodingKit | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const linked = useLink((l) => l.state.kind === 'connected')
  useEffect(() => {
    if (!open || !linked) return
    let live = true
    // Each answer is shown when it comes: a run's state held back until the kit is read could replace a newer coding:changed.
    Promise.all([invoke('coding:state').then((s) => live && setState(s)), invoke('coding:kit').then((k) => live && setKit(k))])
      .then(() => live && setProblem(null))
      .catch((e) => live && setProblem(isOldCodingError(e) ? OLD_CODING_MSG : errorMessage(e)))
    return () => {
      live = false
    }
  }, [open, linked])
  useEffect(() => on('coding:changed', (s) => setState(s)), [])
  const lines = useMemo(() => phoneScoreLines(state?.runs ?? [], state?.kitVersion ?? null), [state])
  const active = activeRunLine(state, kit)

  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="Coding practice" description="Started on the computer. Each task is a small web page the model builds alone, graded by the app." full>
      <div className="space-y-4 px-4 pb-6">
        {problem ? (
          <p className="rounded-xl border border-border bg-panel p-3 text-[14px]">{problem}</p>
        ) : !state ? (
          <div className="flex items-center gap-2 text-[14px] text-muted">
            <Spinner /> Loading…
          </div>
        ) : (
          <>
            {state.notice && <p className="rounded-xl border border-border bg-panel p-3 text-[13px]">{state.notice}</p>}
            {active && (
              <div className="rounded-xl border border-accent/40 bg-panel p-3 text-[14px]" data-testid="coding-active">
                <div className="font-medium">Coding practice is running</div>
                <div className="mt-0.5 text-[13px] text-muted">{active.text}</div>
              </div>
            )}
            <div className="space-y-2">
              <div className="flex items-center gap-1.5 text-[13px] font-medium text-muted">
                <Trophy size={15} /> Scoreboard{state.kitVersion ? ` · kit ${state.kitVersion}` : ''}
              </div>
              {lines.length === 0 ? (
                <p className="text-[14px] text-muted">No coding practice runs yet. Start one on the computer.</p>
              ) : (
                lines.map((l) => (
                  <div key={l.key} className={cn('rounded-xl border border-border bg-panel px-3.5 py-3', l.oldKit && 'opacity-60')}>
                    <div className="flex items-center gap-2">
                      <span className="min-w-0 flex-1 truncate text-[14px] font-medium">{l.model}</span>
                      <span className="shrink-0 text-[15px] font-semibold tabular-nums">{l.all}</span>
                    </div>
                    <div className="mt-0.5 text-[12px] text-faint">{l.settings}</div>
                    <div className="mt-1 flex flex-wrap gap-x-3 text-[12px] tabular-nums text-muted">
                      <span>build {l.build}</span>
                      <span>fix {l.fix}</span>
                      <span>kit {l.kit}</span>
                      <span>{l.note}</span>
                    </div>
                  </div>
                ))
              )}
            </div>
            {state.runs.length > 0 && (
              <div className="space-y-2">
                <div className="text-[13px] font-medium text-muted">Runs</div>
                {state.runs.map((r) => (
                  <RunCard key={r.id} run={r} kit={kit} active={r.id === state.activeId} />
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </Sheet>
  )
}

function RunCard({ run, kit, active }: { run: CodingRun; kit: CodingKit | null; active: boolean }) {
  const [open, setOpen] = useState(false)
  const s = summarizeCodingRun(run)
  return (
    <div className="overflow-hidden rounded-xl border border-border bg-panel">
      <button type="button" className="w-full px-3.5 py-3 text-left active:bg-hover" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <div className="flex items-center gap-2">
          <ChevronRight size={15} className={cn('shrink-0 text-faint transition-transform', open && 'rotate-90')} />
          <span className="min-w-0 flex-1 truncate text-[14px] font-medium">{baseName(run.identity.model)}</span>
          {active ? <Badge tone="accent">running</Badge> : run.status === 'stopped' ? <Badge tone="warn">stopped</Badge> : <Badge>done</Badge>}
          <span className="shrink-0 text-[14px] font-semibold tabular-nums">{scoreText(s.score)}</span>
        </div>
        <div className="mt-1 pl-5 text-[12px] text-faint tabular-nums">
          {relativeTime(run.createdAt)} · kit {run.identity.kitVersion}
          {s.averageMs !== null && <> · {formatDuration(s.averageMs)} a task</>}
        </div>
      </button>
      {open && (
        <div className="space-y-1.5 border-t border-border px-3.5 py-3">
          {run.stopNote && <p className="rounded-lg border border-border bg-panel p-2.5 text-[13px]">{run.stopNote}</p>}
          {run.items.map((i, n) => (
            <div key={`${i.taskId}-${i.attempt}-${n}`} className="flex items-center gap-2 text-[13px]">
              <span className="min-w-0 flex-1 truncate">
                {taskTitle(kit, i.taskId)} <span className="text-faint">· try {i.attempt}</span>
              </span>
              {i.ms !== undefined && <span className="text-[12px] tabular-nums text-faint">{formatDuration(i.ms)}</span>}
              <Badge tone={CODING_STATUS[i.status].tone}>{CODING_STATUS[i.status].label}</Badge>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
