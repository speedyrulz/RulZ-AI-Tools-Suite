import { AlertTriangle, ArchiveRestore, DatabaseBackup, Loader2, RefreshCw, Undo2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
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
import { act, useApps } from '../stores/apps'
import { ToneStatus } from './DestroyRentalDialog'
import { Button, Checkbox, Dialog, Section } from './ui'

// ---------- The restore dialog ----------

type Phase = 'choose' | 'working' | 'done'

function AppBlock({
  view,
  pick,
  locked,
  onPick
}: {
  view: RestoreAppView
  pick: AppPick
  locked: boolean
  onPick: (next: AppPick) => void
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
 * The question before a restore. The file was opened and checked by the main process; this dialog only shows what it said and
 * sends back which apps and which rows were ticked. While it works nothing can be closed or clicked twice.
 */
function RestoreDialog({ initial, onClose }: { initial: RestorePreview; onClose: (restored: boolean) => void }) {
  const [preview, setPreview] = useState(initial)
  const [picks, setPicks] = useState<Picks>(() => initialPicks(initial))
  const [phase, setPhase] = useState<Phase>('choose')
  const [result, setResult] = useState<RestoreResult | null>(null)
  const [checking, setChecking] = useState(false)
  const [stale, setStale] = useState(false)
  /** Set at once (the phase only shows after a render): a double click sends one restore. */
  const sent = useRef(false)
  const first = useRef<HTMLButtonElement>(null)

  const locked = phase === 'working'
  const groups = groupApps(preview)
  const choices = buildChoices(preview, picks)
  const listOnly = listOnlyText(preview)
  const needsCheck = preview.apps.some((a) => a.state === 'running' || a.state === 'cantTell')

  useEffect(() => {
    if (phase === 'done') first.current?.focus()
  }, [phase])

  const check = (): void => {
    if (checking || locked) return
    setChecking(true)
    invoke('settingsBackup:check', preview.confirmId)
      .then((next) => {
        if (!next) {
          setStale(true)
          return
        }
        setPicks((cur) => keepPicks(preview, cur, next))
        setPreview(next)
      })
      .catch(() => setStale(true))
      .finally(() => setChecking(false))
  }

  const go = (): void => {
    if (sent.current || stale || checking || choices.length === 0) return
    sent.current = true
    setPhase('working')
    invoke('settingsBackup:restore', preview.confirmId, choices)
      .then(
        (r) => r,
        (e: unknown): RestoreResult => ({ apps: [], error: errorMessage(e) })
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
  // A backup with only the list of apps has nothing to restore, so there is only Close.
  if (phase === 'done' || listOnly) {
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
          <Button variant="secondary" disabled={locked || checking || stale} onClick={check}>
            {checking ? <Loader2 className="size-4 animate-spin" /> : <RefreshCw className="size-4" />}
            Check again
          </Button>
        )}
        <Button variant="primary" disabled={locked || stale || checking || choices.length === 0} onClick={go}>
          {locked ? <Loader2 className="size-4 animate-spin" /> : <ArchiveRestore className="size-4" />}
          {restoreButtonText(choices.length)}
        </Button>
      </>
    )
  }

  return (
    <Dialog
      open
      onOpenChange={(o) => !o && close()}
      title={phase === 'done' ? 'Restore finished' : 'Restore settings'}
      description={previewDescription(preview)}
      className="w-[720px]"
      footer={footer}
      onOpenAutoFocus={(e) => {
        e.preventDefault()
        first.current?.focus()
      }}
    >
      {phase === 'done' && result && (
        <ResultLines
          headline={restoreHeadline(result)}
          lines={result.apps.map(restoredLine)}
          note={result.apps.some((a) => a.changed > 0) ? UNDO_AVAILABLE : undefined}
        />
      )}
      {phase !== 'done' && (
        <div className="space-y-3 text-[13px] text-muted">
          {stale && (
            <p className="flex items-start gap-2 text-warn-text" aria-live="polite">
              <AlertTriangle className="mt-px size-4 shrink-0" aria-hidden />
              <span>{STALE_PREVIEW}</span>
            </p>
          )}
          {locked && (
            <p className="flex items-center gap-2" aria-live="polite">
              <Loader2 className="size-4 animate-spin text-accent" /> Restoring… this can take a moment. Please keep this window open.
            </p>
          )}
          {listOnly ? <p>{listOnly}</p> : groups.main.length === 0 && <p>Nothing in this file can be restored on this PC.</p>}
          {groups.main.map((v) => (
            <AppBlock key={v.appId} view={v} pick={picks[v.appId]} locked={locked} onPick={(next) => setPicks((cur) => ({ ...cur, [v.appId]: next }))} />
          ))}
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
        const a = await invoke('settingsBackup:open')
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
          <Button variant="secondary" disabled={working || installedCount === 0} onClick={open}>
            {opening ? <Loader2 className="size-4 animate-spin" /> : <ArchiveRestore className="size-4" />}
            {opening ? 'Opening…' : 'Restore...'}
          </Button>
        </>
      }
    >
      {installedCount === 0 && <p className="border-t border-border px-6 py-4 text-[13px] text-faint">No apps are installed yet.</p>}
      {undo && (
        <div className="flex flex-wrap items-center gap-3 border-t border-border px-6 py-3 text-[13px]">
          <p className="min-w-[240px] flex-1 break-words text-muted">{undoLine(undo)}</p>
          <Button size="sm" disabled={working} onClick={openUndo}>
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
