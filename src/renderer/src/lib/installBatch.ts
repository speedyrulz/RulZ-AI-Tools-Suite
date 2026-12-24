// The queue behind "Install N apps": one app at a time, with the calls an install and Other versions make already. What it
// needs from the window comes in as `BatchPorts`, so tests/installBatch.test.ts can run it.
import { BATCH_TEXT, installingNow, outcomeStatus, type BatchItem, type BatchOutcome, type BatchResult } from '@shared/backupInstall'
import type { StateTone } from '@shared/settingsBackupText'
import type { AppView, InstallOptions, JobState } from '@shared/types'
import { runQueue } from './queue'

export interface BatchPorts {
  /** The apps as they are now, asked from main: the list of the window may be a moment behind a job's end. */
  views(): Promise<AppView[]>
  job(appId: string): JobState | undefined
  dismissJob(appId: string): void
  defaultDir(appId: string): Promise<string>
  install(appId: string, opts: InstallOptions): Promise<void>
  installVersion(appId: string, tag: string): Promise<void>
  hold(appId: string): Promise<void>
  cancel(appId: string): Promise<void>
  /** The final phase of the job just started. */
  wait(appId: string): Promise<JobState['phase']>
  cancelled(): boolean
  onStep?(progress: BatchProgress): void
  onResult?(result: BatchResult): void
}

export interface BatchProgress {
  appId: string
  name: string
  step: 'installing' | 'switching' | 'holding'
  /** 1 for the first app. */
  number: number
  total: number
}

const STEP_TEXT: Record<BatchProgress['step'], string> = {
  installing: 'Installing',
  switching: 'Switching to your held version of',
  holding: 'Holding your version of'
}

/** The one line that says where the queue is. It changes once per app and step, so it can be read out as it does. */
export function progressText(progress: BatchProgress | null, cancelling: boolean): string {
  if (cancelling) return 'Cancelling…'
  if (!progress) return 'Getting ready…'
  return `${STEP_TEXT[progress.step]} ${progress.name}, app ${progress.number} of ${progress.total}.`
}

export interface QueueRow {
  appId: string
  name: string
  tone: StateTone
  word: string
}

/** Every app of the batch in its order: how it ended, what is being done to it, or that it waits. */
export function queueRows(items: readonly Pick<BatchItem, 'appId' | 'name'>[], results: readonly BatchResult[], progress: BatchProgress | null): QueueRow[] {
  return items.map(({ appId, name }) => {
    const result = results.find((r) => r.appId === appId)
    const status = result ? outcomeStatus(result.outcome) : { tone: 'neutral' as const, word: progress?.appId === appId ? 'In progress' : 'Waiting' }
    return { appId, name, ...status }
  })
}

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

function atTarget(view: AppView | undefined, target: NonNullable<BatchItem['target']>): boolean {
  const info = view?.installed
  if (!info || info.needsSetup) return false
  if (info.version === target.version || info.versionLabel === target.version) return true
  // A source install is at a commit, which may be the one the release's source tag names.
  return !!target.sha && !!info.version && /^[0-9a-f]{7,40}$/i.test(info.version) && target.sha.startsWith(info.version)
}

/**
 * Installs the items in their order. A failure does not stop the rest; cancelling does. Gives one result per item, in
 * the items' order.
 */
export async function installBatch(items: readonly BatchItem[], p: BatchPorts): Promise<BatchResult[]> {
  const results = new Map<string, BatchResult>()
  const end = (item: BatchItem, outcome: BatchOutcome, reason: string | null = null, tried = true): void => {
    const result = { appId: item.appId, name: item.name, outcome, tried, reason }
    results.set(item.appId, result)
    p.onResult?.(result)
  }
  const step = (item: BatchItem, at: BatchProgress['step']): void =>
    p.onStep?.({ appId: item.appId, name: item.name, step: at, number: items.indexOf(item) + 1, total: items.length })
  const itemOf = (id: string): BatchItem => items.find((i) => i.appId === id)!
  const viewOf = async (id: string): Promise<AppView | undefined> => (await p.views()).find((v) => v.app.id === id)
  const why = (id: string): string => p.job(id)?.error ?? 'It failed.'

  /** An app that was installed before its turn (found on the PC, or installed by hand) is not touched. */
  const installedMeanwhile = (item: BatchItem, view: AppView): void => {
    if (view.installed!.needsSetup) end(item, 'setup', BATCH_TEXT.setupUnfinished, false)
    else if (item.target && !(atTarget(view, item.target) && view.installed!.held)) end(item, 'offSaved', BATCH_TEXT.meanwhileOff(item.target.version), false)
    else end(item, 'leftOut', BATCH_TEXT.meanwhile, false)
  }

  /** The install has ended well: what is left is the held version. */
  const finish = async (item: BatchItem): Promise<JobState['phase']> => {
    const { appId, target, note } = item
    const settled = (): void => end(item, note ? 'offSaved' : 'done', note)
    if (!target) {
      settled()
      return 'done'
    }
    if (!atTarget(await viewOf(appId), target)) {
      if (p.cancelled()) {
        end(item, 'offSaved', BATCH_TEXT.notSwitched(target.version, BATCH_TEXT.cancelled))
        return 'cancelled'
      }
      step(item, 'switching')
      p.dismissJob(appId)
      try {
        await p.installVersion(appId, target.tag)
      } catch (e) {
        end(item, 'offSaved', BATCH_TEXT.notSwitched(target.version, message(e)))
        return 'error'
      }
      // Cancel was clicked before there was a job to cancel.
      if (p.cancelled()) await p.cancel(appId)
      const phase = await p.wait(appId)
      if (phase !== 'done') {
        const reason = phase === 'cancelled' ? BATCH_TEXT.cancelled : why(appId)
        const after = (await viewOf(appId))?.installed
        // A source app has the new record, held or not, before its setup runs.
        if (after?.needsSetup) end(item, 'setup', BATCH_TEXT.switchSetup(target.version, reason, after.held === true))
        else end(item, 'offSaved', BATCH_TEXT.notSwitched(target.version, reason))
        return phase
      }
    }
    step(item, 'holding')
    try {
      // Installing a release holds it, but not the newest one.
      await p.hold(appId)
    } catch (e) {
      end(item, 'offSaved', BATCH_TEXT.notHeld(target.version, message(e)))
      return 'error'
    }
    settled()
    return 'done'
  }

  await runQueue({
    next: (tried) => {
      const item = p.cancelled() ? undefined : items.find((i) => !tried.has(i.appId))
      return item ? { id: item.appId, name: item.name } : null
    },
    start: async (id) => {
      const item = itemOf(id)
      const view = await viewOf(id)
      if (installingNow(view, p.job(id))) throw new Error(BATCH_TEXT.alreadyInstalling)
      if (view?.installed) {
        installedMeanwhile(item, view)
        throw new Error(BATCH_TEXT.meanwhile)
      }
      // Only now: Cancel cancels the job of the app the progress names, which must be one of this batch.
      step(item, 'installing')
      const dir = await p.defaultDir(id)
      if (p.cancelled()) throw new Error(BATCH_TEXT.beforeTurn)
      p.dismissJob(id)
      await p.install(id, {
        dir,
        desktopShortcut: item.shortcuts.desktop,
        startMenuShortcut: item.shortcuts.startMenu,
        components: item.components,
        launchAfter: false,
        installPrerequisites: true
      })
      if (p.cancelled()) await p.cancel(id)
    },
    wait: async (id) => {
      const item = itemOf(id)
      try {
        const phase = await p.wait(id)
        if (phase === 'done') return await finish(item)
        const reason = phase === 'cancelled' ? BATCH_TEXT.installCancelled : why(id)
        if ((await viewOf(id))?.installed?.needsSetup) end(item, 'setup', BATCH_TEXT.setupFailed(reason, item.target?.version))
        else end(item, 'notInstalled', reason)
        return phase
      } catch (e) {
        end(item, 'notInstalled', `${BATCH_TEXT.unknownEnd} ${message(e)}`)
        return 'error'
      }
    },
    onResult: (r) => {
      if (r.end === 'refused' && !results.has(r.id)) end(itemOf(r.id), 'notInstalled', message(r.error))
    }
  })
  for (const item of items) if (!results.has(item.appId)) end(item, 'notInstalled', BATCH_TEXT.beforeTurn)
  return items.map((i) => results.get(i.appId)!)
}
