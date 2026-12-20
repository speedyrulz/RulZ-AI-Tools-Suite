import { ChevronDown, ChevronRight, FolderOpen, LoaderCircle, Play, Square, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { toast } from 'sonner'
import { averageTaskMs, CODING_GPU_NOTE, CODING_MINUTES_PER_TASK, codingScoreboard, MAX_CODING_ATTEMPTS, planCodingRun, scoreText, summarizeCodingRun } from '@shared/coding'
import { CLOUD_BATCH_NOTE, cloudText, RENTAL_NOTE } from '@shared/modes'
import type { CodingItem, CodingItemStatus, CodingKit, CodingRun, CodingSelection, CodingState } from '@shared/types'
import { errorMessage, invoke, on } from '../lib/api'
import { formatDuration, relativeTime } from '../lib/format'
import { activeModelId, useApp } from '../stores/app'
import { modelLabel, rentalText } from './common'
import { Badge, Button, Dialog, Field, IconButton, NumberInput, ProgressBar, Select, Switch } from './ui'

export const CODING_STATUS_TONE: Record<CodingItemStatus, 'neutral' | 'ok' | 'warn' | 'danger' | 'accent'> = {
  pending: 'neutral',
  running: 'accent',
  works: 'ok',
  broken: 'danger',
  'could-not-run': 'warn',
  error: 'warn',
  stopped: 'neutral'
}

export const CODING_STATUS_LABEL: Record<CodingItemStatus, string> = {
  pending: 'not run',
  running: 'running',
  works: 'works',
  broken: 'broken',
  'could-not-run': 'could not grade',
  error: 'error',
  stopped: 'stopped'
}

/** The coding runs and the kit; follows the main process while open. */
function useCodingState(open: boolean): { state: CodingState | null; kit: CodingKit | null; error: string | null; set: (s: CodingState) => void } {
  const [state, setState] = useState<CodingState | null>(null)
  const [kit, setKit] = useState<CodingKit | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    if (!open) return
    let live = true
    Promise.all([invoke('coding:state'), invoke('coding:kit')])
      .then(([s, k]) => {
        if (!live) return
        setState(s)
        setKit(k)
        setError(null)
      })
      .catch((e) => live && setError(errorMessage(e)))
    const off = on('coding:changed', (s) => setState(s))
    return () => {
      live = false
      off()
    }
  }, [open])
  return { state, kit, error, set: setState }
}

const selectionValue = (s: CodingSelection): string => (s.kind === 'all' ? 'all' : s.kind === 'family' ? `family:${s.family}` : `task:${s.taskId}`)
function selectionOf(v: string): CodingSelection {
  if (v === 'family:build' || v === 'family:fix') return { kind: 'family', family: v.slice(7) as 'build' | 'fix' }
  if (v.startsWith('task:')) return { kind: 'task', taskId: v.slice(5) }
  return { kind: 'all' }
}

/** Coding practice: start a run of the built-in kit, watch it, and compare models and settings on the scoreboard. */
export function CodingPracticeDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const { state, kit, error, set } = useCodingState(open)
  const active = state?.activeId ? (state.runs.find((r) => r.id === state.activeId) ?? null) : null
  return (
    <Dialog open={open} onOpenChange={onOpenChange} title="Coding practice" description="Small web pages the model builds or fixes on its own, each graded by the app." className="w-[min(860px,calc(100vw-32px))]">
      <div className="max-h-[70vh] min-h-[320px] space-y-4 overflow-y-auto px-5 py-4" data-testid="coding-practice">
        {error ? (
          <div className="rounded-lg border border-warn/40 bg-warn/10 p-3 text-[13px]">{error}</div>
        ) : !state || !kit ? (
          <div className="flex items-center gap-2 text-[13px] text-muted">
            <LoaderCircle size={14} className="animate-spin" /> Loading…
          </div>
        ) : (
          <>
            {state.notice && <div className="rounded-lg border border-warn/40 bg-warn/10 p-3 text-[13px]">{state.notice}</div>}
            {active ? <RunProgress run={active} kit={kit} stopping={state.stopping} onState={set} /> : !state.notice && <StartBox kit={kit} runs={state.runs} onState={set} />}
            <Scoreboard runs={state.runs} kitVersion={kit.version} />
            <RunList state={state} kit={kit} onState={set} />
          </>
        )}
      </div>
    </Dialog>
  )
}

function StartBox({ kit, runs, onState }: { kit: CodingKit; runs: CodingRun[]; onState: (s: CodingState) => void }) {
  const modelId = useApp((s) => activeModelId(s.settings, s.connection))
  const rental = useApp((s) => s.connection.models.find((m) => m.id === modelId)?.rental)
  const cloud = useApp((s) => s.connection.models.find((m) => m.id === modelId)?.cloud)
  const [selection, setSelection] = useState<CodingSelection>({ kind: 'all' })
  const [attempts, setAttempts] = useState(1)
  const [starting, setStarting] = useState(false)
  /** The yes for a model off this computer: asked for every run, never remembered. */
  const [offYes, setOffYes] = useState(false)
  useEffect(() => setOffYes(false), [modelId])
  const planned = useMemo(() => planCodingRun(kit.tasks, selection, attempts).length, [kit, selection, attempts])
  const avg = useMemo(() => averageTaskMs(runs), [runs])
  const count = (f: 'build' | 'fix'): number => kit.tasks.filter((t) => t.family === f).length
  const offMachine = !!(rental || cloud)

  const start = async (): Promise<void> => {
    setStarting(true)
    try {
      onState(await invoke('coding:start', selection, attempts, offMachine && offYes))
    } catch (e) {
      toast.error(errorMessage(e))
    } finally {
      setStarting(false)
    }
  }

  return (
    <div className="space-y-3 rounded-lg border border-border bg-panel p-3">
      <div className="flex items-center gap-2 text-[13px]">
        <span className="font-medium">New run</span>
        <span className="text-muted">with {modelLabel(modelId) || 'the model in use'}</span>
        <span className="ml-auto text-[11.5px] text-faint">kit {kit.version}</span>
      </div>
      <div className="grid grid-cols-2 gap-x-4 gap-y-3">
        <Field label="Tasks">
          <Select aria-label="Tasks" value={selectionValue(selection)} onChange={(e) => setSelection(selectionOf(e.target.value))}>
            <option value="all">All tasks ({kit.tasks.length})</option>
            <option value="family:build">Build tasks ({count('build')})</option>
            <option value="family:fix">Fix tasks ({count('fix')})</option>
            {kit.tasks.map((t) => (
              <option key={t.id} value={`task:${t.id}`}>
                One task: {t.title}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Tries per task" hint={`1 to ${MAX_CODING_ATTEMPTS}`}>
          <NumberInput className="w-full" label="Tries per task" value={attempts} min={1} max={MAX_CODING_ATTEMPTS} onChange={(v) => setAttempts(Math.min(MAX_CODING_ATTEMPTS, Math.max(1, v ?? 1)))} />
        </Field>
      </div>
      <div className="rounded-lg border border-border bg-bg px-3 py-2 text-[12.5px] text-muted">
        {CODING_GPU_NOTE}
        {avg !== null && planned > 0 && <> About {formatDuration(avg * planned)} for {planned} {planned === 1 ? 'task' : 'tasks'}, from past runs.</>} Each task runs in a new folder of
        its own, unattended: it may only change files in that folder (no commands, no outside tools), for at most {CODING_MINUTES_PER_TASK} minutes. Your project opens again at the end. Practice folders are deleted after 30 days.
      </div>
      {offMachine && (
        <div className="space-y-1.5 rounded-lg border border-warn/40 bg-warn/10 p-3 text-[13px]">
          <div>
            {cloud ? (
              <>
                <Badge tone="warn">{cloudText({ cloud })}</Badge> {modelLabel(modelId)} runs on OpenRouter. {CLOUD_BATCH_NOTE}
              </>
            ) : (
              <>
                <Badge tone="warn">{rentalText({ rental })}</Badge> {modelLabel(modelId)} runs on a rented computer. {RENTAL_NOTE.replace('This model runs on a rented computer. ', '')}
              </>
            )}
          </div>
          <label className="flex items-center gap-2">
            <Switch checked={offYes} onCheckedChange={setOffYes} label={cloud ? 'Yes, run this practice on OpenRouter' : 'Yes, run this practice on the rented computer'} />{' '}
            {cloud ? 'Yes, run this practice on OpenRouter' : 'Yes, run this practice on the rented computer'}
          </label>
        </div>
      )}
      <div className="flex items-center gap-3">
        <div className="flex-1" />
        <span className="text-[13px] tabular-nums text-muted">
          {planned} {planned === 1 ? 'task' : 'tasks'}
        </span>
        <Button variant="primary" disabled={!planned || starting || (offMachine && !offYes)} onClick={() => void start()}>
          {starting ? <LoaderCircle size={14} className="animate-spin" /> : <Play size={14} />} Start coding practice
        </Button>
      </div>
    </div>
  )
}

function RunProgress({ run, kit, stopping, onState }: { run: CodingRun; kit: CodingKit; stopping: CodingState['stopping']; onState: (s: CodingState) => void }) {
  const s = summarizeCodingRun(run)
  const current = run.items.find((i) => i.status === 'running')
  const index = current ? run.items.indexOf(current) + 1 : s.finished
  const title = current ? (kit.tasks.find((t) => t.id === current.taskId)?.title ?? current.taskId) : null
  const [, tick] = useState(0)
  useEffect(() => {
    const t = setInterval(() => tick((n) => n + 1), 1000)
    return () => clearInterval(t)
  }, [])
  const stop = async (mode: 'after' | 'now'): Promise<void> => {
    try {
      onState(await invoke('coding:stop', mode))
    } catch (e) {
      toast.error(errorMessage(e))
    }
  }
  return (
    <div className="space-y-3 rounded-lg border border-accent/40 bg-panel p-3" data-testid="coding-progress">
      <div className="flex items-center gap-2 text-[13px]">
        <LoaderCircle size={14} className="animate-spin text-accent" />
        <span className="font-medium">Coding practice is running</span>
        <span className="ml-auto tabular-nums text-muted">
          task {Math.min(index, s.total)} of {s.total}
        </span>
      </div>
      <ProgressBar value={s.total ? s.finished / s.total : 0} />
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-muted">
        {current ? (
          <span>
            <span className="text-text">{title}</span> · try {current.attempt}
            {current.startedAt ? <span className="tabular-nums"> · {formatDuration(Date.now() - current.startedAt)}</span> : null}
          </span>
        ) : (
          <span>Between tasks…</span>
        )}
        <span className="tabular-nums">
          works {s.score.solved} of {s.score.tried} graded
        </span>
      </div>
      <div className="flex items-center gap-2">
        {stopping && <span className="text-[12px] text-warn">{stopping === 'after' ? 'Stopping after this task…' : 'Stopping…'}</span>}
        <div className="flex-1" />
        <Button disabled={!!stopping} onClick={() => void stop('after')}>
          <Square size={13} /> Stop after this task
        </Button>
        <Button variant="danger" disabled={stopping === 'now'} onClick={() => void stop('now')}>
          Stop now
        </Button>
      </div>
    </div>
  )
}

function Scoreboard({ runs, kitVersion }: { runs: CodingRun[]; kitVersion: string }) {
  const rows = useMemo(() => codingScoreboard(runs), [runs])
  if (!rows.length) return <div className="text-[13px] text-muted">No coding practice runs yet. Finished tasks are scored here, per model and settings.</div>
  return (
    <div className="space-y-2">
      <div className="text-[13px] font-medium">Scoreboard</div>
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full text-[12.5px]" data-testid="coding-scoreboard">
          <thead className="bg-panel text-left text-[11.5px] text-muted">
            <tr>
              <th className="px-3 py-1.5 font-medium">Model</th>
              <th className="px-3 py-1.5 font-medium">Settings</th>
              <th className="px-3 py-1.5 font-medium">Kit</th>
              <th className="px-3 py-1.5 text-right font-medium">Build</th>
              <th className="px-3 py-1.5 text-right font-medium">Fix</th>
              <th className="px-3 py-1.5 text-right font-medium">All</th>
              <th className="px-3 py-1.5 text-right font-medium">Avg time</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {rows.map((r) => (
              <tr key={r.key} className={r.kitVersion !== kitVersion ? 'text-faint' : undefined}>
                <td className="px-3 py-1.5">
                  <div className="flex items-center gap-1.5">
                    <span className="truncate font-medium">{modelLabel(r.model)}</span>
                    {r.cloud && <Badge tone="warn">OpenRouter</Badge>}
                    {r.rental && <Badge tone="warn">rental</Badge>}
                  </div>
                  <div className="text-[11px] text-faint">
                    {r.runs} {r.runs === 1 ? 'run' : 'runs'} · last {relativeTime(r.lastRunAt)}
                  </div>
                </td>
                <td className="px-3 py-1.5 text-muted" title={`Settings fingerprint ${r.fingerprint}`}>
                  {r.settings || '—'}
                </td>
                <td className="px-3 py-1.5 tabular-nums text-muted">{r.kitVersion}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{scoreText(r.families.build)}</td>
                <td className="px-3 py-1.5 text-right tabular-nums">{scoreText(r.families.fix)}</td>
                <td className="px-3 py-1.5 text-right font-medium tabular-nums">{scoreText(r.score)}</td>
                <td className="px-3 py-1.5 text-right tabular-nums text-muted">{r.averageMs === null ? '—' : formatDuration(r.averageMs)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="text-[11px] text-faint">Solved / tried per family. A tried task was graded works or broken; tasks that could not be graded or failed for other reasons are not counted. Runs of another kit version are greyed.</div>
    </div>
  )
}

function RunList({ state, kit, onState }: { state: CodingState; kit: CodingKit; onState: (s: CodingState) => void }) {
  const [openId, setOpenId] = useState<string | null>(null)
  const [confirmId, setConfirmId] = useState<string | null>(null)
  const remove = useCallback(
    async (id: string): Promise<void> => {
      try {
        onState(await invoke('coding:delete', id))
        setConfirmId(null)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },
    [onState]
  )
  if (!state.runs.length) return null
  return (
    <div className="space-y-2">
      <div className="text-[13px] font-medium">Runs</div>
      <div className="divide-y divide-border rounded-lg border border-border">
        {state.runs.map((run) => {
          const s = summarizeCodingRun(run)
          const isActive = run.id === state.activeId
          const expanded = openId === run.id
          return (
            <div key={run.id}>
              <div className="flex items-center gap-2 px-3 py-2">
                <button className="flex min-w-0 flex-1 items-center gap-2 text-left" aria-expanded={expanded} onClick={() => setOpenId(expanded ? null : run.id)}>
                  {expanded ? <ChevronDown size={14} className="shrink-0 text-muted" /> : <ChevronRight size={14} className="shrink-0 text-muted" />}
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2 text-[13px]">
                      <span className="truncate font-medium">{modelLabel(run.identity.model)}</span>
                      <Badge tone={isActive ? 'accent' : run.status === 'done' ? 'ok' : 'neutral'}>{isActive ? 'running' : run.status}</Badge>
                    </div>
                    <div className="truncate text-[11.5px] text-muted">
                      {relativeTime(run.createdAt)} · {run.identity.settings || 'settings unknown'} · kit {run.identity.kitVersion}
                    </div>
                  </div>
                  <div className="shrink-0 text-right tabular-nums">
                    <div className="text-[13px] font-medium">{scoreText(s.score)}</div>
                    <div className="text-[11.5px] text-muted">{s.averageMs === null ? '' : formatDuration(s.averageMs)}</div>
                  </div>
                </button>
                {confirmId === run.id ? (
                  <div className="flex shrink-0 items-center gap-1">
                    <Button size="sm" variant="danger" onClick={() => void remove(run.id)}>
                      Remove
                    </Button>
                    <Button size="sm" variant="ghost" onClick={() => setConfirmId(null)}>
                      Keep
                    </Button>
                  </div>
                ) : (
                  <IconButton label={isActive ? 'Running now' : 'Remove run and its folders'} disabled={isActive} onClick={() => setConfirmId(run.id)}>
                    <Trash2 size={15} />
                  </IconButton>
                )}
              </div>
              {expanded && (
                <div className="space-y-2 border-t border-border bg-panel px-3 py-3">
                  {run.stopNote && <div className="rounded-lg border border-warn/40 bg-warn/10 p-2.5 text-[12.5px]">{run.stopNote}</div>}
                  <div className="divide-y divide-border rounded-md border border-border">
                    {run.items.map((item, i) => (
                      <ItemRow key={`${item.taskId}-${item.attempt}-${i}`} item={item} kit={kit} />
                    ))}
                  </div>
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

function ItemRow({ item, kit }: { item: CodingItem; kit: CodingKit }) {
  const [showTask, setShowTask] = useState(false)
  const task = kit.tasks.find((t) => t.id === item.taskId)
  const failed = item.checks?.filter((c) => c.result !== 'works') ?? []
  return (
    <div className="px-2.5 py-1.5">
      <div className="flex items-center gap-2 text-[12px]">
        <button className="truncate text-left font-medium hover:underline" onClick={() => setShowTask((v) => !v)} aria-expanded={showTask} title="Show the task">
          {task?.title ?? item.taskId}
        </button>
        <span className="text-faint">{item.family}</span>
        <span className="tabular-nums text-faint">try {item.attempt}</span>
        <Badge tone={CODING_STATUS_TONE[item.status]} className="h-5 px-2 text-[11px]">
          {CODING_STATUS_LABEL[item.status]}
        </Badge>
        {item.timedOut && <span className="text-[11px] text-warn">time limit</span>}
        <span className="ml-auto text-[11.5px] tabular-nums text-muted">
          {item.toolRounds !== undefined && <>{item.toolRounds} rounds · </>}
          {item.ms !== undefined ? formatDuration(item.ms) : ''}
        </span>
        {item.folder && !item.folderGone && (
          <IconButton label="Open folder" onClick={() => void invoke('shell:showItem', item.folder!).catch((e) => toast.error(errorMessage(e)))}>
            <FolderOpen size={14} />
          </IconButton>
        )}
      </div>
      {failed.map((c) => (
        <div key={c.name} className="text-[11.5px] text-faint">
          {c.name}: {c.detail}
        </div>
      ))}
      {item.error && <div className="text-[11.5px] text-danger">{item.error}</div>}
      {showTask && task && <div className="mt-1 whitespace-pre-wrap rounded-md border border-border bg-bg p-2 text-[11.5px] text-muted">{task.prompt}</div>}
    </div>
  )
}
