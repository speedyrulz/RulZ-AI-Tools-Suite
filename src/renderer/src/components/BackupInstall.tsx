// The part of the restore dialog that installs the apps a backup lists: the rows with their ticks, what else the list
// says, and the progress of the queue. The queue itself is in the store, so it goes on without the dialog.
import { AlertTriangle, Loader2, Wrench } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import {
  answeredHeld,
  chosenRows,
  CLOSE_KEEPS_INSTALLING,
  heldAsks,
  installingNow,
  installPlan,
  INSTALL_BLOCKS_RESTORE,
  isTicked,
  LOOKING_UP,
  type HeldAnswers,
  type InstallPicks,
  type InstallPlan,
  type InstallRow,
  type NamedApp
} from '@shared/backupInstall'
import type { RestorePreview } from '@shared/settingsBackup'
import { shortText } from '@shared/settingsBackupText'
import type { SpaceWarning } from '@shared/space'
import { invoke } from '../lib/api'
import { progressText, queueRows } from '../lib/installBatch'
import { act, useApps, type BackupInstallState } from '../stores/apps'
import { ToneStatus } from './DestroyRentalDialog'
import { Button, Checkbox, ProgressBar } from './ui'

/** How long Install waits to hear about free space before it can be clicked anyway, as Update all does. */
const SPACE_WAIT_MS = 2000

const HEADING = 'text-xs font-medium tracking-wide text-faint uppercase'

/**
 * The rows of a preview, the owner's ticks, and what must be known before Install: the held versions and the free space.
 * While the queue runs nothing is looked up: its rows are not shown.
 */
export function useInstallList(preview: RestorePreview, running: boolean) {
  const apps = useApps((s) => s.apps)
  const jobs = useApps((s) => s.jobs)
  const requirements = useApps((s) => s.requirements)
  const batchSpace = useApps((s) => s.batchSpace)
  const [picks, setPicks] = useState<InstallPicks>({})
  const [held, setHeld] = useState<HeldAnswers>({})
  const asked = useRef(new Set<string>())
  const [space, setSpace] = useState<{ key: string; warnings: SpaceWarning[] } | null>(null)

  const plan = useMemo(
    () => installPlan({ installs: preview.installs, unknownInstalls: preview.unknownInstalls, apps, jobs, requirements, held }),
    [preview, apps, jobs, requirements, held]
  )

  // Only the apps that have a row: asking about installed ones would use up GitHub requests for nothing.
  const lookUp = running ? '' : plan.rows.filter((r) => r.looking).map((r) => r.appId).join(',')
  useEffect(() => {
    const ids = lookUp.split(',').filter((id) => id && !asked.current.has(id))
    if (!ids.length) return
    for (const id of ids) asked.current.add(id)
    const asks = heldAsks(preview.installs.filter((b) => ids.includes(b.id)))
    void invoke('apps:heldVersions', asks)
      .catch(() => [])
      .then((list) => setHeld((cur) => ({ ...cur, ...answeredHeld(asks, list) })))
  }, [lookUp])

  const chosen = chosenRows(plan, picks)
  // One question for all of them, asked again when the ticks change.
  const spaceKey = running ? '' : chosen.map((r) => r.appId).join(',')
  useEffect(() => {
    if (!spaceKey) return
    let alive = true
    // A drive that is slow to answer does not hold Install back for long; its answer is still shown when it comes.
    const timer = setTimeout(() => setSpace({ key: spaceKey, warnings: [] }), SPACE_WAIT_MS)
    void batchSpace(spaceKey.split(',')).then((warnings) => {
      if (!alive) return
      clearTimeout(timer)
      setSpace({ key: spaceKey, warnings })
    })
    return () => {
      alive = false
      clearTimeout(timer)
    }
  }, [spaceKey])

  return {
    plan,
    picks,
    held,
    chosen,
    looking: chosen.some((r) => r.looking),
    // The last answer stays until the next one is there, so the list does not jump.
    warnings: spaceKey ? (space?.warnings ?? []) : [],
    spaceWaiting: spaceKey !== '' && space?.key !== spaceKey,
    tick: (appId: string, on: boolean): void => setPicks((cur) => ({ ...cur, [appId]: on }))
  }
}

function SpaceLines({ warnings }: { warnings: SpaceWarning[] }) {
  return (
    <div aria-live="polite">
      {warnings.map((w) =>
        w.level === 'unknown' ? (
          <p key={w.drive} className="mt-1.5 text-xs text-faint">
            {w.text}
          </p>
        ) : (
          <p
            key={w.drive}
            className={`mt-2 flex gap-2 rounded-lg border px-3 py-2.5 text-[13px] ${
              w.level === 'danger' ? 'border-danger/25 bg-danger/[0.07] text-danger-text' : 'border-warn/25 bg-warn/[0.07] text-warn-text'
            }`}
          >
            <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden />
            <span>{w.text}</span>
          </p>
        )
      )}
    </div>
  )
}

function Row({ row, ticked, locked, onTick }: { row: InstallRow; ticked: boolean; locked: boolean; onTick: (on: boolean) => void }) {
  const name = shortText(row.name, 60)
  return (
    <section aria-label={`Install ${name}, ${row.status.word}`} className="rounded-lg border border-border bg-panel-2 px-3 py-2">
      <div className="flex flex-wrap items-center justify-between gap-x-3">
        <div className="min-w-0 flex-1">
          <Checkbox checked={ticked} disabled={locked} onChange={onTick} label={<span className="font-semibold break-words">{name}</span>} />
        </div>
        <ToneStatus tone={row.status.tone} word={row.status.word} />
      </div>
      <div className="space-y-1 pl-[30px] text-[13px] text-muted">
        {row.lines.map((line) => (
          <p key={line} className="break-words">
            {line}
          </p>
        ))}
      </div>
    </section>
  )
}

/** Apps whose setup did not finish, each with the repair call of its own page. */
function FinishSetup({ list }: { list: NamedApp[] }) {
  const jobs = useApps((s) => s.jobs)
  /** Set at once: a double click starts one repair. */
  const sent = useRef(new Set<string>())
  const finish = (appId: string): void => {
    if (sent.current.has(appId)) return
    sent.current.add(appId)
    useApps.getState().dismissJob(appId)
    void act(() => invoke('apps:repair', appId)).finally(() => sent.current.delete(appId))
  }
  return (
    <section className="space-y-2">
      <h3 className={HEADING}>Finish setup</h3>
      <ul className="space-y-2">
        {list.map((a) => {
          const job = jobs[a.appId]
          const busy = installingNow(undefined, job)
          const name = shortText(a.name, 60)
          return (
            <li key={a.appId} className="rounded-lg border border-border bg-panel-2 px-3 py-2">
              <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
                <span className="min-w-0 flex-1 font-semibold break-words text-text">{name}</span>
                <Button size="sm" disabled={busy} aria-label={`Finish setup of ${name}`} onClick={() => finish(a.appId)}>
                  {busy ? <Loader2 className="size-3.5 animate-spin" /> : <Wrench className="size-3.5" />}
                  Finish setup
                </Button>
              </div>
              <p className="break-words" aria-live="polite">
                {busy ? job?.label : job?.phase === 'error' ? `It did not finish: ${job.error ?? 'it failed.'}` : a.text}
              </p>
            </li>
          )
        })}
      </ul>
    </section>
  )
}

function NamedList({ heading, list }: { heading: string; list: NamedApp[] }) {
  if (!list.length) return null
  return (
    <section className="space-y-1">
      <h3 className={HEADING}>{heading}</h3>
      <ul className="space-y-1">
        {list.map((a) => (
          <li key={a.appId} className="break-words">
            <span className="font-medium text-text">{shortText(a.name, 60)}:</span> {a.text}
          </li>
        ))}
      </ul>
    </section>
  )
}

/**
 * The apps of the list that can be installed, then the rest of what the list says. After a batch (`ran`) its summary has
 * named what was left out, so only what can still be done here is shown.
 */
export function InstallList({
  plan,
  picks,
  warnings,
  looking,
  locked,
  ran,
  onTick
}: {
  plan: InstallPlan
  picks: InstallPicks
  warnings: SpaceWarning[]
  looking: boolean
  locked: boolean
  ran: boolean
  onTick: (appId: string, on: boolean) => void
}) {
  return (
    <>
      {plan.rows.length > 0 && (
        <section className="space-y-2">
          <h3 className={HEADING}>{ran ? 'Apps still to install' : 'Apps to install'}</h3>
          <SpaceLines warnings={warnings} />
          {plan.rows.map((row) => (
            <Row key={row.appId} row={row} ticked={isTicked(row, picks)} locked={locked} onTick={(on) => onTick(row.appId, on)} />
          ))}
          <p aria-live="polite">{looking ? LOOKING_UP : ''}</p>
        </section>
      )}
      {plan.finishSetup.length > 0 && <FinishSetup list={plan.finishSetup} />}
      {!ran && (
        <>
          <NamedList heading="Files missing" list={plan.filesMissing} />
          <NamedList heading="Not at the saved version" list={plan.notAtSaved} />
          <NamedList heading="Being installed already" list={plan.installing} />
          {plan.unknown.length > 0 && (
            <p className="text-[12px] break-words text-faint">Not known to this launcher, so not installed: {plan.unknown.map((id) => shortText(id, 60)).join(', ')}.</p>
          )}
        </>
      )}
    </>
  )
}

/** The queue while it runs: where it is, the running job's own progress, and every app of the batch. */
export function QueueView({ batch, restores }: { batch: BackupInstallState; restores: boolean }) {
  const job = useApps((s) => (batch.progress ? s.jobs[batch.progress.appId] : undefined))
  const active = !batch.cancelling && installingNow(undefined, job)
  return (
    <div className="space-y-3">
      <p className="flex items-center gap-2 text-[14px] font-semibold text-text">
        <Loader2 className="size-4 shrink-0 animate-spin text-accent" aria-hidden />
        <span className="min-w-0 break-words">{progressText(batch.progress, batch.cancelling)}</span>
      </p>
      {active && job && (
        <div
          role="progressbar"
          aria-label={job.label}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={job.progress === null ? undefined : Math.round(job.progress * 100)}
        >
          <p className="mb-1 break-words">{job.label}</p>
          <ProgressBar value={job.progress} />
        </div>
      )}
      <p>{CLOSE_KEEPS_INSTALLING}</p>
      {restores && <p>{INSTALL_BLOCKS_RESTORE}</p>}
      <ul className="space-y-1">
        {queueRows(batch.items, batch.results, batch.progress).map((row) => (
          <li key={row.appId} className="flex flex-wrap items-center justify-between gap-x-3 rounded-lg border border-border bg-panel-2 px-3 py-2">
            <span className="min-w-0 flex-1 break-words text-text">{shortText(row.name, 60)}</span>
            <ToneStatus tone={row.tone} word={row.word} />
          </li>
        ))}
      </ul>
    </div>
  )
}
