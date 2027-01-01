import { AlertTriangle, ArrowLeft, CheckCircle2, ClipboardCopy, FolderOpen, HardDrive, Loader2, Stethoscope, Trash2, Wrench, XCircle } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { findApp } from '@shared/catalog'
import {
  DISK_KIND_LABEL,
  DISK_KINDS,
  JOBS_RUNNING,
  LEVEL_WORD,
  type CheckRow,
  type CleanupList,
  type CleanupResult,
  type DiskProgress,
  type DiskReport,
  type Level
} from '@shared/maintenance'
import { SettingsBackup } from '../components/SettingsBackup'
import { Button, Dialog, Section } from '../components/ui'
import { invoke, on } from '../lib/api'
import { cn, formatBytes } from '../lib/format'
import { act, isActive, useApps } from '../stores/apps'

const LEVEL_ICON: Record<Level, typeof CheckCircle2> = { ok: CheckCircle2, warn: AlertTriangle, danger: XCircle }
const LEVEL_COLOR: Record<Level, string> = { ok: 'text-ok-text', warn: 'text-warn-text', danger: 'text-danger-text' }

/** The status as an icon and a word: colour alone never says it. */
export function Status({ level, className }: { level: Level; className?: string }) {
  const Icon = LEVEL_ICON[level]
  return (
    <span className={cn('inline-flex shrink-0 items-center gap-1.5 text-[12.5px] font-medium whitespace-nowrap', LEVEL_COLOR[level], className)}>
      <Icon className="size-4" aria-hidden /> {LEVEL_WORD[level]}
    </span>
  )
}

// ---------- 1. Check all apps ----------

function CheckRowView({ row, onChecked }: { row: CheckRow; onChecked: (row: CheckRow) => void }) {
  const job = useApps((s) => s.jobs[row.appId])
  const repairing = isActive(job)
  const worked = useRef(repairing)
  // A repair (or an update) that ends may have put the problem right: the app is looked at again.
  useEffect(() => {
    const ended = worked.current && !repairing
    worked.current = repairing
    // (one that was uninstalled meanwhile has nothing to check: its row stays as the check found it)
    if (ended) void invoke('maintenance:checkOne', row.appId).then(onChecked, () => undefined)
  }, [repairing, row.appId, onChecked])
  return (
    <div className="border-t border-border px-6 py-3">
      <div className="flex items-center gap-3">
        <div className="min-w-0 flex-1 truncate text-sm font-semibold">{row.name}</div>
        {row.repair && (
          <Button
            size="sm"
            disabled={repairing}
            title="Runs the app's setup steps again (the app's Repair)"
            onClick={() => void act(() => invoke('apps:repair', row.appId))}
          >
            {repairing ? <Loader2 className="size-3.5 animate-spin" /> : <Wrench className="size-3.5" />}
            {repairing ? 'Repairing…' : 'Repair'}
          </Button>
        )}
        <Status level={row.level} />
      </div>
      <ul className="mt-2 space-y-1">
        {row.items.map((i, n) => (
          <li key={n} className="flex items-start gap-2 text-[13px]">
            <Status level={i.level} className="w-[92px] pt-px text-[12px]" />
            <span className="min-w-0 flex-1 break-words text-muted">{i.text}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

/** "1 of 1 app needs a look." / "2 of 9 apps need a look." */
export const problemsText = (problems: number, all: number): string =>
  `${problems} of ${all} ${all === 1 ? 'app' : 'apps'} ${problems === 1 ? 'needs' : 'need'} a look.`

function HealthCheck() {
  const [rows, setRows] = useState<CheckRow[]>([])
  const [running, setRunning] = useState(false)
  const [done, setDone] = useState(false)
  const [failed, setFailed] = useState(false)
  const runningNow = useRef(false)
  const installedCount = useApps((s) => s.apps.filter((a) => a.installed).length)

  useEffect(
    () =>
      on('maintenance:row', (row) => {
        if (!runningNow.current) return
        setRows((list) => [...list.filter((r) => r.appId !== row.appId), row])
      }),
    []
  )

  const run = (): void => {
    if (runningNow.current) return
    runningNow.current = true
    setRunning(true)
    setDone(false)
    setFailed(false)
    setRows([])
    void act(async () => {
      try {
        setRows(await invoke('maintenance:check'))
        setDone(true)
      } catch (e) {
        setFailed(true)
        throw e
      } finally {
        runningNow.current = false
        setRunning(false)
      }
    })
  }

  const replaceRow = useCallback((row: CheckRow): void => setRows((list) => list.map((r) => (r.appId === row.appId ? row : r))), [])

  const copy = (): void => {
    void act(async () => {
      const text = await invoke('maintenance:report', rows)
      await navigator.clipboard.writeText(text)
      toast.success('Report copied. Your user folder is shown as %USERPROFILE%.')
    })
  }

  const problems = rows.filter((r) => r.level !== 'ok').length
  return (
    <Section
      icon={<Stethoscope />}
      title="Check all apps"
      hint="Looks at each installed app's folder, setup and Python environment. Nothing is started or changed."
      actions={
        <>
          <Button variant="secondary" disabled={!rows.length || running} onClick={copy}>
            <ClipboardCopy className="size-4" /> Copy report
          </Button>
          <Button variant="primary" disabled={running || installedCount === 0} onClick={run}>
            {running ? <Loader2 className="size-4 animate-spin" /> : <Stethoscope className="size-4" />}
            {running ? 'Checking…' : 'Check all apps'}
          </Button>
        </>
      }
    >
      {installedCount === 0 && <p className="border-t border-border px-6 py-4 text-[13px] text-faint">No apps are installed yet.</p>}
      {failed && !running && (
        <p className="border-t border-border px-6 py-3 text-[13px] text-muted" aria-live="polite">
          <Status level="danger" className="mr-2" />
          The check could not finish. Try again.
        </p>
      )}
      {done && !failed && !running && (
        <p className="border-t border-border px-6 py-3 text-[13px] text-muted" aria-live="polite">
          {problems === 0 ? 'No problems found.' : problemsText(problems, rows.length)}
        </p>
      )}
      {rows.map((r) => (
        <CheckRowView key={r.appId} row={r} onChecked={replaceRow} />
      ))}
    </Section>
  )
}

// ---------- 2. Disk use ----------

function when(ms: number): string {
  return new Date(ms).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

function DiskUse({ onOpenApp }: { onOpenApp: (id: string) => void }) {
  const [report, setReport] = useState<DiskReport | null>(null)
  const [measuring, setMeasuring] = useState(false)
  const [progress, setProgress] = useState<DiskProgress | null>(null)
  const measuringNow = useRef(false)
  const library = findApp('model-library')

  useEffect(() => {
    let alive = true
    void invoke('maintenance:diskCached')
      .then((r) => alive && setReport((cur) => cur ?? r))
      .catch(() => undefined)
    const off = on('maintenance:diskProgress', (p) => measuringNow.current && setProgress(p))
    // Back on the page while a measurement still runs: take it up again (asking again shares the run in progress).
    void invoke('maintenance:diskStatus')
      .then((st) => {
        if (!alive || !st.running) return
        // Attach to the run in progress: this asks for its result and never starts another one.
        measuringNow.current = true
        setMeasuring(true)
        if (st.progress) setProgress(st.progress)
        void invoke('maintenance:diskAttach')
          .then((r) => {
            if (alive && r) setReport(r)
          })
          .catch(() => undefined)
          .finally(() => {
            measuringNow.current = false
            if (alive) {
              setMeasuring(false)
              setProgress(null)
            }
          })
      })
      .catch(() => undefined)
    return () => {
      alive = false
      off()
    }
  }, [])

  const measure = (): void => {
    if (measuringNow.current) return
    measuringNow.current = true
    setMeasuring(true)
    setProgress({ files: 0, label: '' })
    void act(async () => {
      try {
        const r = await invoke('maintenance:diskMeasure')
        if (r) setReport(r)
        else toast('Measuring cancelled. The earlier sizes are kept.')
      } finally {
        measuringNow.current = false
        setMeasuring(false)
        setProgress(null)
      }
    })
  }

  return (
    <Section
      icon={<HardDrive />}
      title="Disk use"
      hint={report ? `Measured ${when(report.measuredAt)}${report.incomplete ? '. Some folders couldn\'t be read, so these sizes are too low' : ''}` : 'Not measured yet. Measuring reads every file name in the apps\' folders, which can take a minute.'}
      actions={
        measuring ? (
          <Button variant="secondary" onClick={() => void invoke('maintenance:diskCancel')}>
            Cancel
          </Button>
        ) : (
          <Button variant="secondary" onClick={measure}>
            {report ? 'Measure again' : 'Measure'}
          </Button>
        )
      }
    >
      {measuring && progress && (
        <p className="border-t border-border px-6 py-3 text-[13px] text-muted tabular-nums" aria-live="polite">
          <Loader2 className="mr-2 inline size-4 animate-spin" />
          Counting {progress.label || '…'}: {progress.files.toLocaleString()} files and folders so far
        </p>
      )}
      {report && (
        <div className="overflow-x-auto border-t border-border px-6 py-3">
          <table className="w-full text-[13px] tabular-nums">
            <thead>
              <tr className="text-left text-[12px] text-faint">
                <th className="py-1.5 pr-4 font-medium">App</th>
                <th className="px-3 py-1.5 text-right font-medium">Total</th>
                {DISK_KINDS.map((k) => (
                  <th key={k} className="px-3 py-1.5 text-right font-medium">
                    {DISK_KIND_LABEL[k]}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {report.apps.map((a) => (
                <tr key={a.appId} className="border-t border-border">
                  <td className="py-1.5 pr-4" title={a.dir}>
                    {a.name}
                  </td>
                  <td className="px-3 py-1.5 text-right font-semibold">{formatBytes(a.total)}</td>
                  {DISK_KINDS.map((k) => (
                    <td key={k} className="px-3 py-1.5 text-right text-muted">
                      {formatBytes(a[k])}
                    </td>
                  ))}
                </tr>
              ))}
              {!report.apps.length && (
                <tr>
                  <td colSpan={7} className="py-2 text-faint">
                    No installed app has a folder to measure.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
          <h3 className="mt-4 mb-1 text-[12px] font-medium text-faint">Shared caches (used by several apps)</h3>
          <table className="w-full text-[13px] tabular-nums">
            <tbody>
              {report.caches.map((c) => (
                <tr key={c.id} className="border-t border-border">
                  <td className="py-1.5 pr-4">{c.label}</td>
                  <td className="px-3 py-1.5 font-mono text-[12px] text-faint" title={c.path}>
                    {c.path}
                  </td>
                  <td className="py-1.5 text-right font-semibold">{c.bytes === null ? 'Not there' : formatBytes(c.bytes)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div className="flex flex-wrap items-center gap-3 border-t border-border px-6 py-3 text-[13px] text-muted">
        <p className="min-w-[260px] flex-1">Model files are not deleted here: use Model Library&apos;s delete, which checks what uses them.</p>
        {library && (
          <Button size="sm" onClick={() => onOpenApp(library.id)}>
            Open {library.name}
          </Button>
        )}
      </div>
    </Section>
  )
}

// ---------- 3. Clean up ----------

function CleanUp() {
  const [looking, setLooking] = useState(false)
  const [list, setList] = useState<CleanupList | null>(null)
  const [confirmOpen, setConfirmOpen] = useState(false)
  const [working, setWorking] = useState(false)
  const [blocked, setBlocked] = useState(false)
  const [result, setResult] = useState<{ result: CleanupResult; bytes: Record<string, number> } | null>(null)
  const cancel = useRef<HTMLButtonElement>(null)

  const look = (): void => {
    if (looking) return
    setLooking(true)
    setResult(null)
    setBlocked(false)
    void act(async () => {
      try {
        const l = await invoke('maintenance:cleanupList')
        setList(l)
        setBlocked(l.blocked)
        if (l.items.length) setConfirmOpen(true)
        else if (!l.blocked && !l.kept.length) toast('Nothing to clean up.')
        else if (!l.blocked) toast('Nothing the launcher may move. Folders kept from an update are listed below.')
      } finally {
        setLooking(false)
      }
    })
  }

  const go = (): void => {
    if (!list?.confirmId || working) return
    const sizes = Object.fromEntries(list.items.map((i) => [i.path, i.bytes]))
    setWorking(true)
    void act(async () => {
      try {
        const r = await invoke('maintenance:cleanup', list.confirmId!, list.items.map((i) => i.id))
        setResult({ result: r, bytes: sizes })
        setConfirmOpen(false)
        setList({ ...list, confirmId: null, items: [] })
      } finally {
        setWorking(false)
      }
    })
  }

  const freed = result ? result.result.moved.reduce((n, p) => n + (result.bytes[p] ?? 0), 0) : 0
  const total = list?.items.reduce((n, i) => n + i.bytes, 0) ?? 0
  return (
    <Section
      icon={<Trash2 />}
      title="Clean up"
      hint="Only two kinds of folder: the half-unpacked new versions the launcher leaves after an update, and the pip cache. Never a model or an output."
      actions={
        <Button variant="secondary" disabled={looking} onClick={look}>
          {looking ? <Loader2 className="size-4 animate-spin" /> : <Trash2 className="size-4" />}
          {looking ? 'Looking…' : 'Clean up'}
        </Button>
      }
    >
      {blocked && (
        <p className="border-t border-border px-6 py-3 text-[13px] text-muted" aria-live="polite">
          <Status level="warn" className="mr-2" />
          {JOBS_RUNNING}.
        </p>
      )}
      {result && (
        <div className="space-y-2 border-t border-border px-6 py-3 text-[13px]" aria-live="polite">
          {result.result.error && (
            <p className="text-muted">
              <Status level="warn" className="mr-2" />
              {result.result.error}.
            </p>
          )}
          {result.result.notes?.map((n) => (
            <p key={n} className="text-muted">
              <Status level="warn" className="mr-2" />
              {n}.
            </p>
          ))}
          {result.result.moved.length > 0 && (
            <p className="text-muted">
              <Status level="ok" className="mr-2" />
              {result.result.moved.length} {result.result.moved.length === 1 ? 'folder' : 'folders'} sent to the Recycle Bin ({formatBytes(freed)}).
            </p>
          )}
          {result.result.failed.map((f) => (
            <p key={f.path} className="text-muted">
              <Status level="warn" className="mr-2" />
              <span className="font-mono text-[12px] text-text">{f.path}</span> was left alone: {f.reason}.
            </p>
          ))}
        </div>
      )}
      {list && list.kept.length > 0 && (
        <div className="space-y-2 border-t border-border px-6 py-3 text-[13px]">
          {list.kept.map((k) => (
            <div key={k.path} className="rounded-lg border border-border bg-panel-2 px-3 py-2">
              <div className="flex items-center gap-3">
                <span className="min-w-0 flex-1 break-all font-mono text-[12px] text-text">{k.path}</span>
                <span className="shrink-0 font-semibold tabular-nums">{formatBytes(k.bytes)}</span>
                <Button size="sm" onClick={() => void act(() => invoke('maintenance:openFolder', k.path))}>
                  <FolderOpen className="size-3.5" /> Open folder
                </Button>
              </div>
              <div className="mt-1 text-[12px] text-muted">
                A previous version kept during an update. It may be the only copy of the app or hold its old models and outputs: check it and delete it yourself if you don&apos;t need it.
              </div>
            </div>
          ))}
        </div>
      )}
      <Dialog
        open={confirmOpen && !!list?.items.length}
        onOpenChange={(o) => !o && !working && setConfirmOpen(false)}
        title="Clean up these folders?"
        description={`${formatBytes(total)} in all`}
        onOpenAutoFocus={(e) => {
          e.preventDefault()
          cancel.current?.focus()
        }}
        footer={
          <>
            <Button ref={cancel} variant="secondary" disabled={working} onClick={() => setConfirmOpen(false)}>
              Cancel
            </Button>
            <Button variant="danger" disabled={working} onClick={go}>
              {working ? <Loader2 className="size-4 animate-spin" /> : <Trash2 className="size-4" />}
              Send to Recycle Bin
            </Button>
          </>
        }
      >
        <div className="space-y-3 text-[13px] text-muted">
          <p>
            These folders go to the Recycle Bin when their drive has one. If the Recycle Bin is off for that drive, or a folder is too big for it, Windows deletes the folder for good. Nothing else is touched.
          </p>
          <ul className="space-y-2">
            {list?.items.map((i) => (
              <li key={i.id} className="rounded-lg border border-border bg-panel-2 px-3 py-2">
                <div className="flex items-baseline justify-between gap-3">
                  <span className="min-w-0 break-all font-mono text-[12px] text-text">{i.path}</span>
                  <span className="shrink-0 font-semibold text-text tabular-nums">{formatBytes(i.bytes)}</span>
                </div>
                <div className="mt-0.5 text-[12px] text-faint">{i.label}</div>
              </li>
            ))}
          </ul>
        </div>
      </Dialog>
    </Section>
  )
}

// ---------- The page ----------

export function MaintenancePage({ onBack, onOpenApp }: { onBack: () => void; onOpenApp: (id: string) => void }) {
  return (
    <>
      <div className="sticky top-0 z-20 border-b border-transparent bg-bg/90 backdrop-blur">
        <div className="mx-auto flex h-12 max-w-[1280px] items-center gap-3 px-8">
          <button
            onClick={onBack}
            title="Back to all apps (Esc)"
            className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 text-[13px] text-muted transition-colors hover:text-text"
          >
            <ArrowLeft className="size-4" /> All apps
          </button>
        </div>
      </div>
      <div className="mx-auto max-w-[1280px] px-8 pt-1 pb-16">
        <h1 className="font-[family-name:var(--font-display)] text-[28px] leading-tight font-bold tracking-tight">Maintenance</h1>
        <p className="mt-1 text-[15px] text-muted">Check that your apps are healthy, see where the disk space goes, and clear out leftovers.</p>
        <HealthCheck />
        <DiskUse onOpenApp={onOpenApp} />
        <CleanUp />
        <SettingsBackup />
      </div>
    </>
  )
}
