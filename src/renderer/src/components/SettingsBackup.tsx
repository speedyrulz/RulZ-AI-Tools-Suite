import { AlertTriangle, ArchiveRestore, DatabaseBackup, Download, Loader2, Play, RefreshCw, Undo2 } from 'lucide-react'
import { useEffect, useRef, useState, type MouseEvent } from 'react'
import {
  ALL_INSTALLED,
  batchPlan,
  batchSummary,
  canCheckAgain,
  canStartInstall,
  installButtonText,
  INSTALL_BLOCKS_RESTORE,
  INSTALL_BLOCKS_UNDO,
  LIST_RAN_OUT,
  restoreList,
  UPDATE_ALL_BLOCKS_INSTALL,
  waitingText
} from '@shared/backupInstall'
import type { RestoreAppView, RestorePreview, RestoreResult, UndoResult, UndoView } from '@shared/settingsBackup'
import {
  appAria,
  buildChoices,
  canTick,
  changesText,
  CLOSED_TICK,
  failedMessage,
  groupApps,
  included,
  INCLUDED_LINES,
  INCLUDED_TITLE,
  initialPicks,
  isCut,
  keepPicks,
  keepUndoClosed,
  listOnlyText,
  NEWER_TICK,
  NEWER_WARN,
  pickable,
  previewDescription,
  quietLine,
  restoreButtonText,
  restoredLine,
  restoreHeadline,
  rowAria,
  rowsHeading,
  savedView,
  SECTION_HINT,
  SECTION_TITLE,
  setClosed,
  setNewerOk,
  setOn,
  shortText,
  skippedHeading,
  SKIPPED_NOTE,
  stateHelp,
  stateInfo,
  STALE_PREVIEW,
  toggleRow,
  undoCanTick,
  undoClosedIds,
  undoCount,
  undoDescription,
  undoHeadline,
  undoLine,
  undoneLine,
  UNDO_AVAILABLE,
  UNDO_NOTE,
  valueText,
  versionLine,
  type AppPick,
  type Picks
} from '@shared/settingsBackupText'
import { errorMessage, invoke } from '../lib/api'
import { progressText } from '../lib/installBatch'
import { act, updateAllBusy, useApps } from '../stores/apps'
import { InstallList, QueueView, useInstallList } from './BackupInstall'
import { ToneStatus } from './DestroyRentalDialog'
import { Button, Checkbox, Dialog, Section } from './ui'

// ---------- The restore dialog ----------

type Phase = 'choose' | 'working' | 'done'

function AppBlock({
  view,
  pick,
  locked,
  onPick,
  onStart
}: {
  view: RestoreAppView
  pick: AppPick
  locked: boolean
  onPick: (next: AppPick) => void
  onStart: () => void
}) {
  const info = stateInfo(view.state)
  const help = stateHelp(view)
  const version = versionLine(view)
  const on = included(view, pick)
  const can = pickable(view)
  return (
    <section aria-label={appAria(view)} className="rounded-lg border border-border bg-panel-2 px-3 py-2">
      <div className="flex flex-wrap items-center justify-between gap-x-3">
        <div className="min-w-0 flex-1">
          <Checkbox
            checked={on}
            disabled={locked || !canTick(view, pick)}
            onChange={(v) => onPick(setOn(view, pick, v))}
            label={<span className="font-semibold break-words">{shortText(view.name, 60)}</span>}
          />
        </div>
        <ToneStatus tone={info.tone} word={info.word} />
      </div>
      <div className="space-y-1 pl-[30px] text-[13px] text-muted">
        {help && <p className="break-words">{help}</p>}
        {view.state === 'blocked' && view.neverStarted && (
          <Button size="sm" disabled={locked} aria-label={`Start ${shortText(view.name, 60)}`} onClick={onStart}>
            <Play className="size-3.5" /> Start it
          </Button>
        )}
        {version && (
          <p className="flex items-start gap-2 text-warn-text">
            <AlertTriangle className="mt-px size-4 shrink-0" aria-hidden />
            <span>{version}</span>
          </p>
        )}
        {can && <p className="tabular-nums">{changesText(view)}</p>}
        {view.state === 'cantTell' && (
          <Checkbox checked={pick.closed} disabled={locked} onChange={(v) => onPick(setClosed(view, pick, v))} label={CLOSED_TICK} />
        )}
        {can && view.newer && (
          <Checkbox
            checked={pick.newerOk}
            disabled={locked}
            onChange={(v) => onPick(setNewerOk(view, pick, v))}
            label={NEWER_TICK}
            hint={NEWER_WARN}
          />
        )}
        {can && view.rows.length > 0 && (
          <div className="pt-1">
            <h4 className="text-[12px] font-medium text-faint">{rowsHeading(view.rows.length)}</h4>
            <ul className="mt-1 space-y-1">
              {view.rows.map((row) => (
                <li key={row.id} className="rounded-md border border-border bg-panel px-2.5 py-1" aria-label={rowAria(row)}>
                  <Checkbox
                    checked={pick.rows.includes(row.id)}
                    disabled={locked || !on}
                    onChange={(v) => onPick(toggleRow(pick, row.id, v))}
                    label={<span className="break-words">{shortText(row.label, 80)}</span>}
                    hint={
                      <>
                        <span className="block break-words">Now: {valueText(row.current)}</span>
                        <span className="block break-words">Would be: {valueText(row.next)}</span>
                        {row.warn && <span className="mt-0.5 block break-words text-warn-text">{shortText(row.warn, 10_000)}</span>}
                      </>
                    }
                  />
                  {(isCut(row.current) || isCut(row.next)) && (
                    <details className="mt-1 pl-6 text-[12px]">
                      <summary className="cursor-pointer text-faint">Show the whole text</summary>
                      <p className="mt-1 text-faint">Now:</p>
                      <p className="max-h-40 overflow-auto whitespace-pre-wrap break-words text-muted">{row.current}</p>
                      <p className="mt-1 text-faint">Would be:</p>
                      <p className="max-h-40 overflow-auto whitespace-pre-wrap break-words text-muted">{row.next}</p>
                    </details>
                  )}
                </li>
              ))}
            </ul>
          </div>
        )}
        {view.skipped.length > 0 && (
          <details className="pt-1">
            <summary className="cursor-pointer text-[12px] text-faint">{skippedHeading(view.skipped.length)}</summary>
            <p className="mt-1 text-[12px] text-faint">{SKIPPED_NOTE}</p>
            <ul className="mt-1 list-disc space-y-0.5 pl-5 text-[12px] text-muted">
              {view.skipped.map((s, n) => (
                <li key={n} className="break-words">
                  {shortText(s, 200)}
                </li>
              ))}
            </ul>
          </details>
        )}
      </div>
    </section>
  )
}

function ResultLines({ headline, lines, note }: { headline: string; lines: { tone: 'ok' | 'warn' | 'danger' | 'neutral'; word: string; text: string }[]; note?: string }) {
  return (
    <div className="space-y-3 text-[13px] text-muted" aria-live="polite">
      <p className="text-[14px] font-semibold text-text">{headline}</p>
      <ul className="space-y-2">
        {lines.map((l, n) => (
          <li key={n} className="flex flex-wrap items-start gap-x-3 gap-y-1 rounded-lg border border-border bg-panel-2 px-3 py-2">
            <ToneStatus tone={l.tone} word={l.word} />
            <span className="min-w-0 flex-1 break-words">{l.text}</span>
          </li>
        ))}
      </ul>
      {note && <p>{note}</p>}
    </div>
  )
}

/**
 * The question before a restore, and before installing the apps a backup lists. The file was opened and checked by the
 * main process; this dialog only shows what it said and sends back what was ticked. A restore can't be closed or clicked
 * twice; installing goes on in the store, so this can be closed and opened again meanwhile.
 */
function RestoreDialog({ initial, onClose }: { initial: RestorePreview; onClose: (restored: boolean) => void }) {
  const [preview, setPreview] = useState(initial)
  const [picks, setPicks] = useState<Picks>(() => initialPicks(initial))
  const [phase, setPhase] = useState<Phase>('choose')
  const [result, setResult] = useState<RestoreResult | null>(null)
  const [checking, setChecking] = useState(false)
  const [stale, setStale] = useState(false)
  /** A restore found the list run out: the new one is shown, to be looked at before another Restore. */
  const [ranOut, setRanOut] = useState(false)
  /** Set at once (the phase only shows after a render): a double click sends one restore, and one batch. */
  const sent = useRef(false)
  const starting = useRef(false)
  const startingApps = useRef(new Set<string>())
  const first = useRef<HTMLButtonElement>(null)
  const summaryTop = useRef<HTMLDivElement>(null)
  const shown = useRef(initial)

  const batch = useApps((s) => (s.backupInstall?.backupId === preview.backupId ? s.backupInstall : null))
  const apps = useApps((s) => s.apps)
  const updatingAll = useApps(updateAllBusy)
  const running = !!batch?.running
  const ran = !!batch && !batch.running
  const install = useInstallList(preview, running)

  const locked = phase === 'working'
  const { apps: restoreApps, waiting } = restoreList(preview.apps, running ? [] : install.plan.rows)
  const groups = groupApps({ apps: restoreApps })
  const choices = buildChoices(preview, picks)
  const listOnly = listOnlyText(preview)
  /** The backup has no settings at all, so there is nothing about restoring. */
  const restores = !listOnly
  const hasRows = install.plan.rows.length > 0
  const needsCheck = canCheckAgain(preview.apps, apps)
  const summary = ran ? batchSummary(batch.results) : null
  const nothingLeft =
    preview.installs.length > 0 && !ran && !hasRows && !install.plan.installing.length && !install.plan.finishSetup.length && !install.plan.filesMissing.length

  /** A newer preview of the same file takes the place of the one shown, keeping the ticks that still say the same. */
  const adopt = (next: RestorePreview): void => {
    const before = shown.current
    if (next === before) return
    shown.current = next
    setPicks((cur) => keepPicks(before, cur, next))
    setPreview(next)
    setStale(false)
  }

  // The batch has ended: the store has made the preview anew, so that the apps just installed can be restored.
  const ended = ran ? batch.preview : undefined
  useEffect(() => {
    if (ended) adopt(ended)
    else if (ended === null) setStale(true)
  }, [ended])

  // The button that had the focus is gone after these changes. The first button is the one that changes nothing.
  useEffect(() => {
    first.current?.focus()
    summaryTop.current?.scrollIntoView({ block: 'nearest' })
  }, [phase, running])

  // "Check again" goes away once nothing is left to check, and leaves the focus on no control.
  useEffect(() => {
    const at = document.activeElement
    if (!needsCheck && (at === document.body || at?.getAttribute('role') === 'dialog')) first.current?.focus()
  }, [needsCheck])

  const check = (): void => {
    if (checking || locked || running) return
    setChecking(true)
    invoke('settingsBackup:check', preview.confirmId)
      .then((next) => next ?? invoke('settingsBackup:again', preview.backupId))
      .then((next) => (next ? adopt(next) : setStale(true)))
      .catch(() => setStale(true))
      .finally(() => setChecking(false))
  }

  const go = (): void => {
    if (sent.current || stale || checking || running || choices.length === 0) return
    sent.current = true
    setRanOut(false)
    setPhase('working')
    invoke('settingsBackup:restore', preview.confirmId, choices)
      .then(
        (r) => r,
        (e: unknown): RestoreResult => ({ apps: [], error: errorMessage(e) })
      )
      .then(async (r) => {
        // Nothing was done, and installing can take longer than a list lasts: it is made anew, to be looked at again.
        const next = r.ranOut ? await invoke('settingsBackup:again', preview.backupId).catch(() => null) : null
        if (next) {
          adopt(next)
          setRanOut(true)
          sent.current = false
          setPhase('choose')
          return
        }
        setResult(r)
        setPhase('done')
      })
  }

  const installChosen = (): void => {
    if (starting.current || running || locked || updatingAll || !canStartInstall(install.plan, install.picks)) return
    starting.current = true
    setRanOut(false)
    const { items, left } = batchPlan({ plan: install.plan, picks: install.picks, installs: preview.installs, apps, held: install.held })
    void act(() => useApps.getState().installFromBackup(preview, items, left)).finally(() => (starting.current = false))
  }

  // Never a second one for the same app while the first is on its way.
  const startApp = (appId: string): void => {
    if (startingApps.current.has(appId)) return
    startingApps.current.add(appId)
    void act(() => invoke('apps:launch', appId, true)).finally(() => startingApps.current.delete(appId))
  }

  const close = (): void => {
    if (locked) return
    // Forgets the file and how the batch ended, so that Restore... asks for a file again. A running batch is kept.
    useApps.getState().closeBackup(preview.backupId)
    onClose(phase === 'done')
  }

  /** The second click of a double click on Install must not cancel the queue or close the window. */
  const once = (action: () => void) => (e: MouseEvent) => {
    if (e.detail < 2) action()
  }

  const installs = !running && hasRows
  const count = install.chosen.length
  // One primary button: installing comes first, and after a batch the restore does.
  const installLeads = installs && (!restores || (count > 0 && !(ran && choices.length > 0)))
  const installButton = installs && (
    <Button
      key="install"
      variant={installLeads ? 'primary' : 'secondary'}
      disabled={locked || checking || updatingAll || install.spaceWaiting || !canStartInstall(install.plan, install.picks)}
      onClick={installChosen}
    >
      <Download className="size-4" />
      {installButtonText(count)}
    </Button>
  )
  const restoreButton = restores && (
    <Button
      key="restore"
      variant={installLeads || running ? 'secondary' : 'primary'}
      disabled={locked || running || stale || checking || choices.length === 0}
      title={running ? INSTALL_BLOCKS_RESTORE : undefined}
      onClick={go}
    >
      {locked ? <Loader2 className="size-4 animate-spin" /> : <ArchiveRestore className="size-4" />}
      {restoreButtonText(running ? 0 : choices.length)}
    </Button>
  )

  let footer
  if (running) {
    footer = (
      <>
        <Button key="cancel-install" disabled={batch?.cancelling} onClick={once(() => useApps.getState().cancelBackupInstall())}>
          {batch?.cancelling ? 'Cancelling…' : 'Cancel installing'}
        </Button>
        <Button key="close" ref={first} onClick={once(close)}>
          Close
        </Button>
        {restoreButton || (
          <Button key="installing" variant="secondary" disabled>
            <Loader2 className="size-4 animate-spin" /> Installing…
          </Button>
        )}
      </>
    )
  } else if (phase === 'done' || (!restores && !hasRows)) {
    footer = (
      <Button key="close" ref={first} onClick={close}>
        Close
      </Button>
    )
  } else {
    footer = (
      <>
        <Button key="leave" ref={first} variant="secondary" disabled={locked} onClick={close}>
          {ran ? 'Close' : 'Cancel'}
        </Button>
        {restores && needsCheck && (
          <Button key="check" variant="secondary" disabled={locked || checking || stale} onClick={check}>
            {checking ? <Loader2 className="size-4 animate-spin" /> : <RefreshCw className="size-4" />}
            Check again
          </Button>
        )}
        {installLeads ? [restoreButton, installButton] : [installButton, restoreButton]}
      </>
    )
  }

  const title = phase === 'done' ? 'Restore finished' : running ? 'Installing apps' : restores ? 'Restore settings' : 'Install apps from a backup'

  return (
    <Dialog
      open
      onOpenChange={(o) => !o && close()}
      title={title}
      description={previewDescription(preview)}
      className="w-[720px]"
      footer={footer}
      onOpenAutoFocus={(e) => {
        e.preventDefault()
        first.current?.focus()
      }}
      // The queue's view is shorter than the rows, so the second click of a double click on Install lands beside the dialog.
      onInteractOutside={(e) => {
        if (!running) return
        e.preventDefault()
        // The click beside the dialog takes the focus all the same: it goes back once that is over.
        setTimeout(() => first.current?.focus())
      }}
    >
      {/* Always there, so that a screen reader hears each change of it: the queue's step, then its end. */}
      <p className="sr-only" aria-live="polite">
        {running ? progressText(batch?.progress ?? null, !!batch?.cancelling) : phase === 'done' ? '' : (summary?.headline ?? '')}
      </p>
      {phase === 'done' && result && (
        <ResultLines
          headline={restoreHeadline(result)}
          lines={result.apps.map(restoredLine)}
          note={result.apps.some((a) => a.changed > 0) ? UNDO_AVAILABLE : undefined}
        />
      )}
      {phase !== 'done' && running && batch && (
        <div className="text-[13px] text-muted">
          <QueueView batch={batch} restores={restores} />
        </div>
      )}
      {phase !== 'done' && !running && (
        <div className="space-y-3 text-[13px] text-muted">
          {summary && (
            <div ref={summaryTop}>
              <ResultLines headline={summary.headline} lines={summary.lines} />
            </div>
          )}
          {stale && (
            <p className="flex items-start gap-2 text-warn-text" aria-live="polite">
              <AlertTriangle className="mt-px size-4 shrink-0" aria-hidden />
              <span>{STALE_PREVIEW}</span>
            </p>
          )}
          {ranOut && (
            <p className="flex items-start gap-2 text-warn-text" role="alert">
              <AlertTriangle className="mt-px size-4 shrink-0" aria-hidden />
              <span>{LIST_RAN_OUT}</span>
            </p>
          )}
          {updatingAll && installs && <p>{UPDATE_ALL_BLOCKS_INSTALL}</p>}
          {locked && (
            <p className="flex items-center gap-2" aria-live="polite">
              <Loader2 className="size-4 animate-spin text-accent" /> Restoring… this can take a moment. Please keep this window open.
            </p>
          )}
          {listOnly && <p>{listOnly}</p>}
          {nothingLeft && !restores && <p>{ALL_INSTALLED}</p>}
          <InstallList
            plan={install.plan}
            picks={install.picks}
            warnings={install.warnings}
            looking={install.looking}
            locked={locked}
            ran={ran}
            onTick={install.tick}
          />
          {restores && hasRows && groups.main.length > 0 && <h3 className="pt-1 text-xs font-medium tracking-wide text-faint uppercase">Settings to restore</h3>}
          {restores && groups.main.length === 0 && waiting === 0 && <p>Nothing in this file can be restored on this PC.</p>}
          {groups.main.map((v) => (
            <AppBlock
              key={v.appId}
              view={v}
              pick={picks[v.appId]}
              locked={locked}
              onPick={(next) => setPicks((cur) => ({ ...cur, [v.appId]: next }))}
              onStart={() => startApp(v.appId)}
            />
          ))}
          {waiting > 0 && <p>{waitingText(waiting)}</p>}
          {groups.quiet.length > 0 && (
            <ul className="space-y-1 text-[12px] text-faint">
              {groups.quiet.map((q) => (
                <li key={q.kind} className="break-words">
                  {quietLine(q.kind, q.names)}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </Dialog>
  )
}

// ---------- The undo dialog ----------

function UndoDialog({ initial, onClose }: { initial: UndoView; onClose: (undone: boolean) => void }) {
  const [view, setView] = useState(initial)
  const [closed, setClosedIds] = useState<Record<string, boolean>>({})
  const [phase, setPhase] = useState<Phase>('choose')
  const [result, setResult] = useState<UndoResult | null>(null)
  const [checking, setChecking] = useState(false)
  const [gone, setGone] = useState(false)
  const sent = useRef(false)
  const first = useRef<HTMLButtonElement>(null)

  const locked = phase === 'working'
  const count = undoCount(view, closed)
  const needsCheck = view.apps.some((a) => a.state === 'running' || a.state === 'cantTell')

  useEffect(() => {
    if (phase === 'done') first.current?.focus()
  }, [phase])

  const check = (): void => {
    if (checking || locked) return
    setChecking(true)
    invoke('settingsBackup:undoView')
      .then((next) => {
        if (!next) {
          setGone(true)
          return
        }
        setClosedIds((cur) => keepUndoClosed(next, cur))
        setView(next)
      })
      .catch(() => setGone(true))
      .finally(() => setChecking(false))
  }

  const go = (): void => {
    if (sent.current || gone || count === 0) return
    sent.current = true
    setPhase('working')
    invoke('settingsBackup:undo', view.confirmId, undoClosedIds(view, closed))
      .then(
        (r) => r,
        (e: unknown): UndoResult => ({ apps: [], error: errorMessage(e) })
      )
      .then((r) => {
        setResult(r)
        setPhase('done')
      })
  }

  const close = (): void => {
    if (!locked) onClose(phase === 'done')
  }

  let footer
  if (phase === 'done') {
    footer = (
      <Button ref={first} onClick={close}>
        Close
      </Button>
    )
  } else {
    footer = (
      <>
        <Button ref={first} variant="secondary" disabled={locked} onClick={close}>
          Cancel
        </Button>
        {needsCheck && (
          <Button variant="secondary" disabled={locked || checking || gone} onClick={check}>
            {checking ? <Loader2 className="size-4 animate-spin" /> : <RefreshCw className="size-4" />}
            Check again
          </Button>
        )}
        <Button variant="primary" disabled={locked || gone || count === 0} onClick={go}>
          {locked ? <Loader2 className="size-4 animate-spin" /> : <Undo2 className="size-4" />}
          Undo restore
        </Button>
      </>
    )
  }

  return (
    <Dialog
      open
      onOpenChange={(o) => !o && close()}
      title={phase === 'done' ? 'Undo finished' : 'Undo the last restore?'}
      description={phase === 'done' ? undefined : undoDescription(view)}
      className="w-[620px]"
      footer={footer}
      onOpenAutoFocus={(e) => {
        e.preventDefault()
        first.current?.focus()
      }}
    >
      {phase === 'done' && result && <ResultLines headline={undoHeadline(result)} lines={result.apps.map(undoneLine)} note={UNDO_NOTE} />}
      {phase !== 'done' && (
        <div className="space-y-3 text-[13px] text-muted">
          {gone && (
            <p className="flex items-start gap-2 text-warn-text" aria-live="polite">
              <AlertTriangle className="mt-px size-4 shrink-0" aria-hidden />
              <span>There is nothing left to undo.</span>
            </p>
          )}
          {locked && (
            <p className="flex items-center gap-2" aria-live="polite">
              <Loader2 className="size-4 animate-spin text-accent" /> Putting the settings back… Please keep this window open.
            </p>
          )}
          <ul className="space-y-2">
            {view.apps.map((a) => {
              const info = stateInfo(a.state)
              const help = stateHelp(a)
              const n = a.changes
              return (
                <li key={a.appId} aria-label={`${shortText(a.name, 60)}, ${info.word}`} className="rounded-lg border border-border bg-panel-2 px-3 py-2">
                  <div className="flex flex-wrap items-center justify-between gap-x-3">
                    <span className="min-w-0 flex-1 font-semibold break-words text-text">{shortText(a.name, 60)}</span>
                    <ToneStatus tone={info.tone} word={info.word} />
                  </div>
                  <p className="tabular-nums">{n} {n === 1 ? 'setting' : 'settings'} to put back</p>
                  {help && undoCanTick(a, !!closed[a.appId]) === false && <p className="break-words">{help}</p>}
                  {a.state === 'cantTell' && (
                    <Checkbox
                      checked={!!closed[a.appId]}
                      disabled={locked}
                      onChange={(v) => setClosedIds((cur) => ({ ...cur, [a.appId]: v }))}
                      label={CLOSED_TICK}
                    />
                  )}
                </li>
              )
            })}
          </ul>
        </div>
      )}
    </Dialog>
  )
}

// ---------- The section ----------

export function SettingsBackup() {
  const installedCount = useApps((s) => s.apps.filter((a) => a.installed).length)
  const batch = useApps((s) => s.backupInstall)
  const installing = !!batch?.running
  const [saving, setSaving] = useState(false)
  const [opening, setOpening] = useState(false)
  const [saved, setSaved] = useState<ReturnType<typeof savedView> | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const [preview, setPreview] = useState<RestorePreview | null>(null)
  const [undo, setUndo] = useState<UndoView | null>(null)
  const [undoOpen, setUndoOpen] = useState(false)
  const busyNow = useRef(false)

  const loadUndo = (): void => {
    invoke('settingsBackup:undoView')
      .then((v) => setUndo(v))
      .catch(() => undefined)
  }
  useEffect(loadUndo, [])

  const save = (): void => {
    if (busyNow.current) return
    busyNow.current = true
    setSaving(true)
    setProblem(null)
    void act(async () => {
      try {
        const a = await invoke('settingsBackup:save')
        if (a.ok) setSaved(savedView(a))
        else {
          setSaved(null)
          setProblem(failedMessage(a))
        }
      } finally {
        busyNow.current = false
        setSaving(false)
      }
    })
  }

  const open = (): void => {
    if (busyNow.current) return
    busyNow.current = true
    setOpening(true)
    setProblem(null)
    void act(async () => {
      try {
        // While apps are being installed from a backup, or their end was not seen, this shows that one.
        const a = await useApps.getState().openBackup()
        if (a.ok) setPreview(a.preview)
        else setProblem(failedMessage(a))
      } finally {
        busyNow.current = false
        setOpening(false)
      }
    })
  }

  // Read again first: the view of the page may be old, and its confirm id only lives a few minutes.
  const openUndo = (): void => {
    if (busyNow.current) return
    busyNow.current = true
    void act(async () => {
      try {
        const v = await invoke('settingsBackup:undoView')
        setUndo(v)
        setUndoOpen(!!v)
      } finally {
        busyNow.current = false
      }
    })
  }

  const working = saving || opening
  return (
    <Section
      icon={<DatabaseBackup />}
      title={SECTION_TITLE}
      hint={SECTION_HINT}
      actions={
        <>
          <Button variant="secondary" disabled={working || installedCount === 0} onClick={save}>
            {saving ? <Loader2 className="size-4 animate-spin" /> : <DatabaseBackup className="size-4" />}
            {saving ? 'Saving…' : 'Back up settings'}
          </Button>
          <Button variant="secondary" disabled={working} onClick={open}>
            {opening ? <Loader2 className="size-4 animate-spin" /> : <ArchiveRestore className="size-4" />}
            {opening ? 'Opening…' : 'Restore...'}
          </Button>
        </>
      }
    >
      {installedCount === 0 && !batch && (
        <p className="border-t border-border px-6 py-4 text-[13px] text-faint">
          No apps are installed yet. Choose Restore... to install the apps that a backup lists.
        </p>
      )}
      {batch && (
        <div className="flex flex-wrap items-center gap-3 border-t border-border px-6 py-3 text-[13px]">
          <p className="min-w-[240px] flex-1 break-words text-muted" aria-live="polite">
            {batch.running ? `From a backup: ${progressText(batch.progress, batch.cancelling)}` : `From a backup: ${batchSummary(batch.results).headline}`}
          </p>
          <Button size="sm" disabled={working} onClick={open}>
            <Download className="size-3.5" /> {batch.running ? 'Show progress' : 'Show what happened'}
          </Button>
        </div>
      )}
      {undo && (
        <div className="flex flex-wrap items-center gap-3 border-t border-border px-6 py-3 text-[13px]">
          <p className="min-w-[240px] flex-1 break-words text-muted">
            {undoLine(undo)}
            {installing && <span className="block">{INSTALL_BLOCKS_UNDO}</span>}
          </p>
          <Button size="sm" disabled={working || installing} onClick={openUndo}>
            <Undo2 className="size-3.5" /> Undo
          </Button>
        </div>
      )}
      {problem && (
        <p className="border-t border-border px-6 py-3 text-[13px] text-muted" aria-live="polite">
          <ToneStatus tone="danger" word="Not done" className="mr-2" />
          {problem}
        </p>
      )}
      {saved && (
        <div className="space-y-2 border-t border-border px-6 py-3 text-[13px]" aria-live="polite">
          <p className="text-muted">
            <ToneStatus tone="ok" word="Saved" className="mr-2" />
            {saved.headline}
          </p>
          {saved.noted && <p className="text-muted">{saved.noted}</p>}
          <p className="text-muted">
            Saved in <span className="font-mono text-[12px] break-all text-text">{saved.file}</span>
          </p>
          {saved.lines.map((l) => (
            <p key={l.appId} className="flex items-start gap-2 text-muted">
              <ToneStatus tone={l.tone} word={l.tone === 'danger' ? 'Problem' : 'Note'} />
              <span className="min-w-0 flex-1 break-words">{l.text}</span>
            </p>
          ))}
        </div>
      )}
      <details className="border-t border-border px-6 py-3 text-[13px]">
        <summary className="cursor-pointer text-muted">{INCLUDED_TITLE}</summary>
        <ul className="mt-2 list-disc space-y-1 pl-5 text-muted">
          {INCLUDED_LINES.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      </details>
      {preview && (
        <RestoreDialog
          initial={preview}
          onClose={(restored) => {
            setPreview(null)
            if (restored) loadUndo()
          }}
        />
      )}
      {undoOpen && undo && (
        <UndoDialog
          initial={undo}
          onClose={(undone) => {
            setUndoOpen(false)
            if (undone) loadUndo()
          }}
        />
      )}
    </Section>
  )
}
