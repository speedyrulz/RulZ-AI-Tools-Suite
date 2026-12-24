// Installing the apps of a settings backup: the rows the owner sees, what is ticked, the order, and what is said at the end.
// Pure functions only, so tests/backupInstall.test.ts can run all of it. The rules are in docs/settings-backup.md.
import { statusFor } from './requirements'
import type { BackupInstall, RestoreAppView } from './settingsBackup'
import { endSentence, plural, shortText, type StateTone } from './settingsBackupText'
import type { AppView, JobState, RequirementStatus } from './types'
import type { HeldAsk, HeldMatch, HeldVersion } from './versions'
import { missingNeeded } from './worksWith'

/** The lookup's answers by app id. A held app that is not in it is still being looked up. */
export type HeldAnswers = Readonly<Record<string, HeldMatch | undefined>>

export interface InstallRow {
  appId: string
  name: string
  /** Said as a word with an icon of this tone. */
  status: { tone: StateTone; word: string }
  /** Ticked before the owner changes it. */
  ticked: boolean
  /** Its held version is still being looked up: it can't be installed yet. */
  looking: boolean
  /** What will happen and what to know, one sentence or two per line. */
  lines: string[]
}

export interface NamedApp {
  appId: string
  name: string
  text: string
}

export interface InstallPlan {
  /** Apps of the list that this launcher knows and that are not installed here. */
  rows: InstallRow[]
  /** Already being installed: left to that. */
  installing: NamedApp[]
  /** Installed, but the setup did not finish ('apps:repair' finishes it). */
  finishSetup: NamedApp[]
  filesMissing: NamedApp[]
  /** Installed, but not held at the version the backup held. */
  notAtSaved: NamedApp[]
  /** Ids this launcher does not know. */
  unknown: string[]
}

/** What the owner changed; an app that is not in it is as its row says. */
export type InstallPicks = Readonly<Record<string, boolean>>

/** One app to install, with everything that is decided before the first one starts. */
export interface BatchItem {
  appId: string
  name: string
  components: string[]
  shortcuts: { desktop: boolean; startMenu: boolean }
  /** The release to switch to after the newest is installed, and to hold; null for no hold. */
  target: { tag: string; version: string; sha: string | null } | null
  /** Why it is not at its saved version even when all goes well; else null. */
  note: string | null
}

/** done: as the backup had it. offSaved: installed, but not at its saved version. leftOut: left as it was. */
export type BatchOutcome = 'done' | 'offSaved' | 'setup' | 'notInstalled' | 'leftOut'

export interface BatchResult {
  appId: string
  name: string
  outcome: BatchOutcome
  /** One of the apps the batch set out to install, which the headline counts. */
  tried: boolean
  /** Null only for 'done'. */
  reason: string | null
}

// ---------- Texts ----------

export const UPDATE_ALL_BLOCKS_INSTALL = 'Update all is running. Install from the backup when it is done.'
export const INSTALL_BLOCKS_UPDATE_ALL = 'Apps are being installed from a backup. Use Update all when that is done.'
export const INSTALL_RUNNING = 'Apps are already being installed from a backup.'
export const INSTALL_BLOCKS_RESTORE = 'Apps are being installed from this backup. Restore the settings when that is done.'
export const INSTALL_BLOCKS_UNDO = 'Apps are being installed from a backup. Undo is there again when that is done.'
export const CLOSE_KEEPS_INSTALLING = 'You can close this window: installing goes on. Choose Restore... to see it again.'
export const LOOKING_UP = 'Looking up your held versions. You can install when that is done.'
export const ALL_INSTALLED = 'Every app this launcher knows from the list is installed here.'
export const LIST_RAN_OUT = 'Nothing was restored, because the list had run out. It was made anew: check it, then choose Restore again.'

const SETUP_UNFINISHED = 'Its setup did not finish. Use Finish setup.'
const UNKNOWN_HERE = 'This launcher does not know it.'
const BEING_INSTALLED = 'It is already being installed.'

export const BATCH_TEXT = {
  beforeTurn: 'Cancelled before its turn.',
  cancelled: 'Cancelled.',
  installCancelled: 'Cancelled while it was being installed.',
  alreadyInstalling: 'It is already being installed, so it was left to that.',
  meanwhile: 'It was installed meanwhile, so it was left as it is.',
  unknownEnd: 'The launcher could not tell how it ended.',
  setupUnfinished: SETUP_UNFINISHED,
  setupFailed: (why: string, version?: string): string =>
    `${endSentence(why)} ${SETUP_UNFINISHED}${version ? ` It is not held at ${version} yet: do that under Other versions on its page afterwards.` : ''}`,
  meanwhileOff: (version: string): string => `It was installed meanwhile, so it was left as it is. It is not held at ${version}.`,
  notSwitched: (version: string, why: string): string =>
    `It is installed at the newest version and is not held, because it could not be switched to ${version}. ${endSentence(why)}`,
  switchSetup: (version: string, why: string, held: boolean): string =>
    `${endSentence(why)} It did not finish its setup while being switched to ${version}${held ? ', and is held there' : ' and is not held'}. Use Finish setup.`,
  notHeld: (version: string, why: string): string => `It is at ${version} but is not held. ${endSentence(why)}`
} as const

// ---------- The rows ----------

export function installingNow(view: AppView | undefined, job: JobState | null | undefined): boolean {
  const now = job ?? view?.job
  return !!now && now.phase !== 'done' && now.phase !== 'error' && now.phase !== 'cancelled'
}

/** A saved version as the launcher shows it; null when the backup doesn't say. */
function savedText(b: Pick<BackupInstall, 'version' | 'label'>): string | null {
  const v = b.label ?? b.version
  return v ? (/^[0-9a-f]{40}$/i.test(v) ? v.slice(0, 7) : v) : null
}

const heldName = (b: BackupInstall): string => {
  const v = savedText(b)
  return v ? `Your held version (${v})` : 'Your held version'
}

/** What to ask the lookup for: the held apps of the list. */
export function heldAsks(installs: readonly BackupInstall[]): HeldAsk[] {
  return installs.filter((b) => b.held).map((b) => ({ appId: b.id, version: b.version, ...(b.label ? { label: b.label } : {}) }))
}

export function heldAnswers(list: readonly HeldVersion[]): HeldAnswers {
  return Object.fromEntries(list.map(({ appId, ...match }) => [appId, match as HeldMatch]))
}

/** Every app that was asked about gets an answer: one the list leaves out was not looked up, so its row does not wait for ever. */
export function answeredHeld(asks: readonly HeldAsk[], list: readonly HeldVersion[]): HeldAnswers {
  return { ...Object.fromEntries(asks.map((a): [string, HeldMatch] => [a.appId, { found: 'unknown' }])), ...heldAnswers(list) }
}

export interface PlanInput {
  installs: readonly BackupInstall[]
  unknownInstalls: readonly string[]
  apps: readonly AppView[]
  jobs: Readonly<Record<string, JobState | undefined>>
  requirements: readonly RequirementStatus[]
  held: HeldAnswers
}

export function installPlan(o: PlanInput): InstallPlan {
  const plan: InstallPlan = { rows: [], installing: [], finishSetup: [], filesMissing: [], notAtSaved: [], unknown: [...o.unknownInstalls] }
  const missing: { backup: BackupInstall; view: AppView }[] = []
  for (const b of o.installs) {
    const view = o.apps.find((v) => v.app.id === b.id)
    if (!view) {
      plan.unknown.push(b.id)
      continue
    }
    const at = { appId: b.id, name: view.app.name }
    // Asked first: a source app has its record before its setup has run. A repair is that setup being finished, so it
    // stays under Finish setup, where its progress shows.
    const repairing = !!view.installed?.needsSetup && (o.jobs[b.id] ?? view.job)?.action === 'repair'
    if (installingNow(view, o.jobs[b.id]) && !repairing) plan.installing.push({ ...at, text: BEING_INSTALLED })
    else if (!view.installed) missing.push({ backup: b, view })
    else if (view.installed.needsSetup) plan.finishSetup.push({ ...at, text: SETUP_UNFINISHED })
    else if (view.missing) {
      const what = view.installed.managed
        ? 'If they are on another drive, connect it. If they are gone, uninstall it on its page, then open this backup again.'
        : 'Use Locate on its card, or uninstall it on its page and open this backup again.'
      plan.filesMissing.push({ ...at, text: `Its files are missing. ${what}` })
    } else {
      const text = offSaved(b, view)
      if (text) plan.notAtSaved.push({ ...at, text })
    }
  }
  const listed = new Set(missing.map((m) => m.backup.id))
  plan.rows = missing.map((m) => rowOf(m.backup, m.view, o, listed))
  return plan
}

/** For an installed app the backup held: how it differs from that, or null. */
function offSaved(b: BackupInstall, view: AppView): string | null {
  const info = view.installed!
  const saved = savedText(b)
  if (!b.held || !saved || !info.managed) return null
  const same = info.version === b.version || (!!b.label && info.versionLabel === b.label)
  if (same) return info.held ? null : `It is at ${saved} but is not held. Turn on Hold on its page.`
  const now = savedText({ version: info.version, label: info.versionLabel }) ?? 'an unknown version'
  return `It is installed at ${now}${info.held ? ' and held' : ', not held'}. The backup held ${saved}. If that version is still offered, you can switch to it under Other versions on its page.`
}

function rowOf(b: BackupInstall, view: AppView, o: PlanInput, listed: ReadonlySet<string>): InstallRow {
  const match = b.held ? o.held[b.id] : undefined
  const looking = !!b.held && !match
  const lines: string[] = []
  let status: InstallRow['status'] = { tone: 'ok', word: 'Newest version' }
  let ticked = b.managed

  if (!b.held) lines.push('Installs the newest version.')
  else if (!match) {
    status = { tone: 'neutral', word: 'Looking up' }
    lines.push('Looking for your held version…')
  } else if (match.found === 'none' || match.found === 'unknown') {
    ticked = false
    status = { tone: 'warn', word: match.found === 'none' ? 'Version not found' : 'Not looked up' }
    const why = match.found === 'none' ? 'was not found' : 'could not be looked up'
    lines.push(`${heldName(b)} ${why}. If you tick it, the newest version is installed and not held.`)
  } else {
    status = match.found === 'older' ? { tone: 'warn', word: 'Older version' } : { tone: 'ok', word: 'Held version' }
    if (match.found === 'older') lines.push(`${heldName(b)} is not available any more. ${match.version}, the nearest older release, is offered instead.`)
    lines.push(match.onlyHold ? `Installs ${match.version}, the newest version, and holds it.` : `Installs the newest version, then ${match.version}, and holds it.`)
    if (match.found === 'exact' && match.commitsAfter) lines.push(`Your version was ${savedText(b)}. The commits after ${match.version} are not in that release.`)
  }

  if (!b.managed) {
    status = { tone: 'warn', word: 'Added by hand' }
    lines.push('It was found or added by hand, so you may keep it somewhere else. Tick it to install it in the default folder.')
  }
  // What winget can't install, as the install dialog of one app finds it.
  const byHand = view.app.requirements
    .filter((r) => !r.optional)
    .map((r) => statusFor(r, o.requirements.find((s) => s.id === r.id)))
    .filter((s): s is RequirementStatus => !!s && !s.ok && !s.canInstall)
  if (byHand.length) lines.push(`${byHand.map((s) => s.label).join(' and ')} ${plural(byHand.length, 'needs', 'need')} to be installed by hand first.`)
  for (const needed of missingNeeded(view.app, [...o.apps])) {
    const name = needed.app.name
    lines.push(
      listed.has(needed.app.id)
        ? `It needs ${name}. When both are ticked, ${name} is installed first.`
        : `It needs ${name}, which is not installed. Installing this app does not install it.`
    )
  }
  return { appId: b.id, name: view.app.name, status, ticked, looking, lines }
}

// ---------- Beside the restore list ----------

/**
 * The apps of the restore list without those that are offered for installing above it: "Not installed, so skipped"
 * would read as if that were the end of them. `waiting` is how many were taken out.
 */
export function restoreList(apps: readonly RestoreAppView[], rows: readonly InstallRow[]): { apps: RestoreAppView[]; waiting: number } {
  const offered = new Set(rows.map((r) => r.appId))
  const kept = apps.filter((a) => !(a.state === 'notInstalled' && offered.has(a.appId)))
  return { apps: kept, waiting: apps.length - kept.length }
}

export function waitingText(n: number): string {
  return `The settings of ${n} ${plural(n, 'app', 'apps')} to install can be restored once ${plural(n, 'it is', 'they are')} installed.`
}

/** Whether "Check again" can change the restore list: something to close or to start, or an app that is here by now. */
export function canCheckAgain(apps: readonly RestoreAppView[], views: readonly AppView[]): boolean {
  return apps.some((a) => {
    if (a.state === 'running' || a.state === 'cantTell' || a.neverStarted) return true
    if (a.state !== 'notInstalled') return false
    const view = views.find((v) => v.app.id === a.appId)
    return !!view?.installed && !view.missing
  })
}

// ---------- What is ticked ----------

export const isTicked = (row: InstallRow, picks: InstallPicks): boolean => picks[row.appId] ?? row.ticked

export const chosenRows = (plan: Pick<InstallPlan, 'rows'>, picks: InstallPicks): InstallRow[] => plan.rows.filter((r) => isTicked(r, picks))

/** Something is ticked, and nothing ticked is still being looked up. */
export function canStartInstall(plan: Pick<InstallPlan, 'rows'>, picks: InstallPicks): boolean {
  const chosen = chosenRows(plan, picks)
  return chosen.length > 0 && !chosen.some((r) => r.looking)
}

export function installButtonText(n: number): string {
  return n > 0 ? `Install ${n} ${plural(n, 'app', 'apps')}` : 'Install'
}

// ---------- The batch ----------

/** An app that others of the batch need goes before them; otherwise the order stays. */
export function installOrder<T extends { appId: string }>(items: readonly T[], apps: readonly AppView[]): T[] {
  const out: T[] = []
  const seen = new Set<string>()
  const visit = (item: T): void => {
    // Also ends a circle of apps that need each other.
    if (seen.has(item.appId)) return
    seen.add(item.appId)
    const view = apps.find((v) => v.app.id === item.appId)
    for (const needed of view ? missingNeeded(view.app, [...apps]) : []) {
      const first = items.find((x) => x.appId === needed.app.id)
      if (first) visit(first)
    }
    out.push(item)
  }
  items.forEach(visit)
  return out
}

/** The apps to install, in order, and everything of the list that is not tried, with why. */
export function batchPlan(o: {
  plan: InstallPlan
  picks: InstallPicks
  installs: readonly BackupInstall[]
  apps: readonly AppView[]
  held: HeldAnswers
}): { items: BatchItem[]; left: BatchResult[] } {
  const items: BatchItem[] = []
  const left: BatchResult[] = []
  const leave = (appId: string, name: string, outcome: BatchOutcome, reason: string): void => void left.push({ appId, name, outcome, tried: false, reason })

  for (const row of o.plan.rows) {
    const b = o.installs.find((x) => x.id === row.appId)
    const view = o.apps.find((v) => v.app.id === row.appId)
    if (!b || !view) continue
    const match = b.held ? o.held[b.id] : undefined
    if (!isTicked(row, o.picks) || row.looking) {
      const why = !b.managed
        ? ' It was found or added by hand.'
        : match?.found === 'none'
          ? ` ${heldName(b)} was not found.`
          : match?.found === 'unknown'
            ? ` ${heldName(b)} could not be looked up.`
            : ''
      leave(row.appId, row.name, 'leftOut', `Not ticked.${why}`)
      continue
    }
    const found = match && (match.found === 'exact' || match.found === 'older') ? match : null
    let note: string | null = null
    if (found?.found === 'older') note = `Installed at ${found.version} and held. ${heldName(b)} is not available any more.`
    else if (found?.commitsAfter) note = `Installed at ${found.version} and held. The commits after it in ${savedText(b)} are not in it.`
    else if (b.held && !found) {
      note = `Installed at the newest version and not held. ${heldName(b)} ${match?.found === 'none' ? 'was not found' : 'could not be looked up'}.`
    }
    items.push({
      appId: row.appId,
      name: row.name,
      // Only parts the catalog has.
      components: b.components.filter((c) => view.app.components?.some((x) => x.id === c)),
      shortcuts: { ...b.shortcuts },
      target: found ? { tag: found.tag, version: found.version, sha: found.sha } : null,
      note
    })
  }
  for (const a of o.plan.installing) leave(a.appId, a.name, 'leftOut', a.text)
  for (const a of o.plan.finishSetup) leave(a.appId, a.name, 'setup', a.text)
  for (const a of o.plan.filesMissing) leave(a.appId, a.name, 'notInstalled', a.text)
  for (const a of o.plan.notAtSaved) leave(a.appId, a.name, 'offSaved', a.text)
  for (const id of o.plan.unknown) leave(id, id, 'notInstalled', UNKNOWN_HERE)
  return { items: installOrder(items, o.apps), left }
}

// ---------- The end ----------

const OUTCOMES: Record<BatchOutcome, { tone: StateTone; word: string }> = {
  done: { tone: 'ok', word: 'Installed' },
  offSaved: { tone: 'warn', word: 'Not at its saved version' },
  setup: { tone: 'danger', word: 'Setup not finished' },
  notInstalled: { tone: 'danger', word: 'Not installed' },
  leftOut: { tone: 'neutral', word: 'Left out' }
}

export const outcomeStatus = (outcome: BatchOutcome): { tone: StateTone; word: string } => OUTCOMES[outcome]

/** The one summary: how many were installed, then every app that was not, or not at its saved version, with why. */
export function batchSummary(results: readonly BatchResult[]): { headline: string; lines: { appId: string; tone: StateTone; word: string; text: string }[] } {
  const tried = results.filter((r) => r.tried)
  const done = tried.filter((r) => r.outcome === 'done' || r.outcome === 'offSaved').length
  return {
    headline: tried.length ? `Installed ${done} of ${tried.length} ${plural(tried.length, 'app', 'apps')}.` : 'Nothing was installed.',
    lines: results
      .filter((r) => r.outcome !== 'done')
      .map((r) => ({ appId: r.appId, ...OUTCOMES[r.outcome], text: `${shortText(r.name, 60)}: ${endSentence(r.reason ?? '')}` }))
  }
}
