// The likeness service: keeps people, finds the installed RulZ AI Trainer, scores a test's pictures with its command
// (on the CPU, in a child process), stores one record per test, and makes the test's grid picture wait for the scores.
//
// A record's phases:
//   waiting   the test's pictures are still being made          -> queued (all ended, one done) | removed / back to done
//   queued    in line, one scoring at a time, in order           -> scoring
//   scoring   the command runs                                   -> done | failed | cancelled (or back to done)
//   done, failed, cancelled: finished. score() starts a new one; an older result stays until the new one is in.
// A restart starts queued and scoring records again and lets waiting ones go on; records whose test is gone are deleted.
import { randomUUID } from 'node:crypto'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, normalize } from 'node:path'
import { SCORE_CONTRACT, type LikenessApi, type LikenessRecord, type Person, type ScorerState } from '@shared/likeness'
import type { TestStatus } from '@shared/types'
import { BadResult, buildRequest, mapResult } from './map'
import { createPeopleStore, createRecordStore, MAX_PEOPLE, pathOk, PERSON_NAME_MAX, PHOTOS_MAX, publicRecord, type StoredRecord } from './records'
import { CHECK_MS, IDLE_MS, runCli, type CliEvent, type CliRun, type RunnerDeps, type RunnerTimers, type SpawnLike } from './runner'
import { DOES_NOT_START, findTrainer } from './trainer'

const ENDED: ReadonlySet<string> = new Set(['done', 'failed', 'cancelled', 'gone'])
const ACTIVE: ReadonlySet<string> = new Set(['waiting', 'queued', 'scoring'])
const PICKED_MAX = 5000
const PROGRESS_MS = 300

export interface LikenessDeps {
  /** The app's data folder (records and people go in it). */
  appDataDir: string
  /** %APPDATA%, where the launcher keeps installed.json. */
  appData: string
  packaged: boolean
  env: NodeJS.ProcessEnv
  spawn: SpawnLike
  killTree?: RunnerDeps['killTree']
  timers: RunnerTimers
  now?: () => number
  exists?: (path: string) => boolean
  readText?: (path: string) => string
  /** Where the request and result files of a scoring go (a fresh folder inside it); the OS temp folder by default. */
  tempDir?: string
  /** Every test with its cells' state, read once at start(); after that the lists given to testsChanged() are used. */
  listTests: () => TestStatus[]
  /** File of a library picture, or null. */
  filePath: (itemId: string) => string | null
  /** The library's trash (the one that tells the test service). */
  trash: (itemIds: string[]) => Promise<{ trashed: string[]; failed: { id: string; error: string }[] }>
  /** The dialog: the paths the user chose, [] when cancelled. */
  pick: (kind: 'files' | 'folder') => Promise<string[]>
  /** Every record change: the full list, sent before the refresh. */
  onRecords: (records: LikenessRecord[]) => void
  /** Makes the test service work out its statuses again (the grid gate may have changed). */
  refresh: () => void
  /** How long a state() answer is reused. */
  stateTtlMs?: number
  idleMs?: number
}

/** What tests.run and tests.saveGrid (ipc.ts) need. */
export interface LikenessGate {
  hasPerson(id: string): boolean
  /** Starts a 'waiting' record for a test that was just queued. false when the person is gone by now (the test then
   *  simply gets its grid without scores). */
  attach(testId: string, personId: string): boolean
  /** A grid was saved with the scores of `scoresAt`. */
  gridSaved(testId: string, scoresAt: number | undefined): void
}

export interface LikenessService extends LikenessApi, LikenessGate {
  /** True while the test's pictures wait for scores (and it has no grid yet). */
  holdGrid(testId: string): boolean
  /** The test service's list changed. */
  testsChanged(list: TestStatus[]): void
  /** After the scheduler has recovered its jobs: records are checked against the tests, queued ones start. */
  start(): void
  /** Ends the child (the record stays as it is, so the next start scores again). Resolves when it is gone. */
  stop(): Promise<void>
}

interface Active {
  testId: string
  /** cancel(), or the test was removed: the outcome is ignored. */
  canceled: boolean
  run?: CliRun
  finished: Promise<void>
}

const clone = <T,>(v: T): T => structuredClone(v)

function without(r: StoredRecord, ...keys: (keyof StoredRecord)[]): StoredRecord {
  const next = { ...r }
  for (const k of keys) delete (next as Record<string, unknown>)[k]
  return next
}

export function createLikenessService(d: LikenessDeps): LikenessService {
  const now = d.now ?? Date.now
  const exists = d.exists ?? existsSync
  const people = createPeopleStore(d.appDataDir)
  const store = createRecordStore(d.appDataDir)
  const records = new Map<string, StoredRecord>()
  for (const r of store.all()) records.set(r.testId, r)
  const idleMs = d.idleMs ?? IDLE_MS
  const stateTtl = d.stateTtlMs ?? 5000

  let latest: TestStatus[] = []
  /** Tests that were in the list at some time this session: only the removal of one of these deletes a record's file. */
  const seen = new Set<string>()
  let started = false
  let stopping = false
  let current: Active | undefined
  let downloading: Promise<ScorerState> | undefined
  let downloadRun: CliRun | undefined
  let checkRun: CliRun | undefined
  let stateCache: { at: number; value: ScorerState } | undefined
  let stateFlight: Promise<ScorerState> | undefined
  /** Paths the dialog returned this session: the only ones a person may be saved with besides the ones it already has. */
  const picked = new Set<string>()

  // ------------------------------------------------------------------ records

  /** Records whose last write failed: written again at the next change and when the app stops. The grid is released
   *  in memory meanwhile. */
  const unsaved = new Set<string>()

  const persist = (r: StoredRecord): void => {
    try {
      store.save(r)
      unsaved.delete(r.testId)
    } catch (e) {
      unsaved.add(r.testId)
      console.error('RulZ Render: a likeness record could not be saved:', e instanceof Error ? e.message : e)
    }
  }

  function retryUnsaved(): void {
    for (const id of [...unsaved]) {
      const r = records.get(id)
      if (r) persist(r)
      else unsaved.delete(id)
    }
  }

  const put = (r: StoredRecord, save = true): void => {
    records.set(r.testId, r)
    if (save) persist(r)
  }

  function changed(): void {
    retryUnsaved()
    try {
      d.onRecords([...records.values()].map(publicRecord))
    } catch {
      // the page may be closing
    }
    try {
      d.refresh()
    } catch (e) {
      console.error('RulZ Render: the tests could not be refreshed:', e instanceof Error ? e.message : e)
    }
  }

  const statusOf = (testId: string): TestStatus | undefined => latest.find((s) => s.run.id === testId)
  const hasGrid = (testId: string): boolean => !!statusOf(testId)?.run.gridItemId

  /** All ended, and how many pictures are done. */
  function progressOf(s: TestStatus): { ended: boolean; done: number } {
    return { ended: s.cells.every((c) => ENDED.has(c.state)), done: s.cells.filter((c) => c.state === 'done').length }
  }

  /** The record after a scoring ended without a new result: the older result (and its person) again, or `phase`. */
  function settledBack(r: StoredRecord, phase: 'cancelled' | 'failed', error?: string): StoredRecord {
    if (phase === 'cancelled' && r.result) {
      return { ...without(r, 'step', 'progress', 'error', 'previousPerson', 'queuedAt'), person: r.previousPerson ?? r.person, phase: 'done' }
    }
    // a failure keeps the older result, so it also keeps the person that result belongs to
    const kept = r.result ? { person: r.previousPerson ?? r.person } : {}
    return { ...without(r, 'step', 'progress', 'queuedAt', 'previousPerson'), ...kept, phase, ...(error !== undefined ? { error } : {}) }
  }

  function fail(testId: string, message: string): void {
    const r = records.get(testId)
    if (!r) return
    put(settledBack(r, 'failed', message))
    changed()
  }

  /** Drops a record whose test is gone: its scoring is ended and its file deleted. */
  function drop(testId: string): void {
    if (current?.testId === testId) {
      current.canceled = true
      current.run?.cancel()
    }
    records.delete(testId)
    unsaved.delete(testId)
    try {
      store.remove(testId)
    } catch (e) {
      console.error('RulZ Render: a likeness record could not be deleted:', e instanceof Error ? e.message : e)
    }
  }

  /** Looks at every record against the tests. true when a record changed. */
  function evaluate(): boolean {
    // the tests are not known before start(): nothing can be said about a record yet
    if (!started) return false
    let any = false
    for (const r of [...records.values()]) {
      const st = statusOf(r.testId)
      if (!st) {
        // a test that was never in the list (an unreadable tests.json gives an empty one) is no reason to delete anything
        if (seen.has(r.testId)) {
          drop(r.testId)
          any = true
        }
        continue
      }
      if (r.phase !== 'waiting') continue
      const { ended, done } = progressOf(st)
      if (!ended) continue
      if (done > 0) put({ ...r, phase: 'queued', queuedAt: now() })
      // nothing came out of the test: no scoring; an older result is shown again
      else if (r.result) put(settledBack(r, 'cancelled'))
      else drop(r.testId)
      any = true
    }
    return any
  }

  let settling = false
  let again = false
  let force = false
  /** Evaluates, announces, and starts the next scoring. Calls that arrive meanwhile (the refresh runs tests events
   *  back into testsChanged) are folded into one more round. */
  function settle(announce = false): void {
    if (announce) force = true
    if (settling) {
      again = true
      return
    }
    settling = true
    try {
      do {
        again = false
        const any = evaluate()
        if (any || force) {
          force = false
          changed()
        }
        pump()
      } while (again)
    } finally {
      settling = false
    }
  }

  // ------------------------------------------------------------------ scoring

  function pump(): void {
    if (!started || stopping || current || downloading) return
    const next = [...records.values()].filter((r) => r.phase === 'queued').sort((a, b) => (a.queuedAt ?? 0) - (b.queuedAt ?? 0))[0]
    if (!next) return
    const act: Active = { testId: next.testId, canceled: false, finished: Promise.resolve() }
    current = act
    act.finished = scoreOne(act).catch((e) => {
      console.error('RulZ Render: scoring failed unexpectedly:', e instanceof Error ? e.message : e)
      if (!act.canceled && !stopping) fail(act.testId, 'The scoring failed unexpectedly.')
    }).finally(() => {
      if (current === act) current = undefined
      settle()
    })
  }

  async function scoreOne(act: Active): Promise<void> {
    const id = act.testId
    const first = records.get(id)
    if (!first) return
    put({ ...without(first, 'error', 'progress'), phase: 'scoring', step: 'Getting ready' })
    changed()

    const found = findTrainer({ appData: d.appData, env: d.env, packaged: d.packaged, exists, readText: d.readText })
    if (!found.ok) return fail(id, found.reason)
    const status = statusOf(id)
    if (!status) return fail(id, 'The test is not in the list any more.')
    const paths = new Map<number, string>()
    status.cells.forEach((c, i) => {
      if (c.state !== 'done' || !c.itemId) return
      const p = d.filePath(c.itemId)
      if (p && exists(p)) paths.set(i, p)
    })
    if (paths.size === 0) return fail(id, 'None of the test pictures is on disk any more, so there is nothing to score.')
    const person = first.person
    for (const p of [...person.photos, ...person.bodyPhotos]) {
      if (!exists(p)) return fail(id, 'A photo of the person is not there any more. Open People, check the photos and score again.')
    }
    const request = buildRequest(status.run, person, paths)
    const sent = [...paths.keys()]

    let dir: string | undefined
    try {
      dir = mkdtempSync(join(d.tempDir ?? tmpdir(), 'rulz-studio-likeness-'))
      const reqFile = join(dir, 'request.json')
      const outFile = join(dir, 'result.json')
      writeFileSync(reqFile, JSON.stringify(request))
      if (act.canceled || stopping) return

      let lastStep = ''
      let lastAt = 0
      const onEvent = (ev: CliEvent): void => {
        if (ev.event !== 'progress' || act.canceled || stopping) return
        const cur = records.get(id)
        if (!cur || cur.phase !== 'scoring') return
        const step = typeof ev.step === 'string' ? ev.step.slice(0, 200) : cur.step
        const total = typeof ev.total === 'number' && ev.total > 0 ? ev.total : undefined
        const progress = total !== undefined && typeof ev.done === 'number' && Number.isFinite(ev.done) ? Math.min(1, Math.max(0, ev.done / total)) : undefined
        const t = now()
        if (step === lastStep && t - lastAt < PROGRESS_MS) return
        lastStep = step ?? ''
        lastAt = t
        // progress is for the window only: the file is written when the phase changes
        const next: StoredRecord = { ...without(cur, 'progress'), ...(step !== undefined ? { step } : {}), ...(progress !== undefined ? { progress } : {}) }
        put(next, false)
        changed()
      }
      const run = runCli(
        { spawn: d.spawn, timers: d.timers, env: d.env, killTree: d.killTree },
        { trainer: found.trainer, args: ['score', '--request', reqFile, '--out', outFile], idleMs, timeoutMessage: 'The scoring did not answer for 10 minutes, so it was stopped.', onEvent }
      )
      act.run = run
      if (act.canceled || stopping) run.cancel(stopping ? 1500 : undefined)
      const outcome = await run.done
      if (act.canceled || stopping) return
      if (outcome.kind !== 'ok') return fail(id, outcome.message ?? 'The scoring failed.')

      let result
      try {
        result = mapResult(JSON.parse(readFileSync(outFile, 'utf8')) as unknown, status.run, sent, now())
      } catch (e) {
        console.error('RulZ Render: the scoring result was refused:', e instanceof BadResult ? e.message : e instanceof Error ? e.message : e)
        return fail(id, 'The scoring result could not be used. Update RulZ AI Trainer and RulZ Render from the launcher, then score again.')
      }
      const cur = records.get(id)
      if (!cur) return
      put({ ...without(cur, 'step', 'progress', 'error', 'previousPerson', 'queuedAt'), phase: 'done', result })
      changed()
    } finally {
      // a folder that cannot be removed now is only litter: it never turns a finished score into a failure
      if (dir) {
        try {
          rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
        } catch (e) {
          console.warn('RulZ Render: a temporary scoring folder could not be removed:', e instanceof Error ? e.message : e)
        }
      }
    }
  }

  // ------------------------------------------------------------------ state of the scorer

  async function readState(): Promise<ScorerState> {
    const found = findTrainer({ appData: d.appData, env: d.env, packaged: d.packaged, exists, readText: d.readText })
    if (!found.ok) return { state: 'unavailable', reason: found.reason }
    if (stopping) return { state: 'unavailable', reason: 'RulZ Render is closing.' }
    const run = runCli(
      { spawn: d.spawn, timers: d.timers, env: d.env, killTree: d.killTree },
      { trainer: found.trainer, args: ['check'], idleMs: CHECK_MS, timeoutMessage: DOES_NOT_START }
    )
    checkRun = run
    const outcome = await run.done
    if (checkRun === run) checkRun = undefined
    if (outcome.kind === 'canceled') return { state: 'unavailable', reason: 'RulZ Render is closing.' }
    if (outcome.kind === 'error' && outcome.code) return { state: 'unavailable', reason: outcome.message ?? DOES_NOT_START }
    const ev = outcome.events.find((e) => e.event === 'check')
    if (outcome.kind !== 'ok' || !ev) return { state: 'unavailable', reason: DOES_NOT_START }
    if (ev.contract !== SCORE_CONTRACT) {
      return { state: 'unavailable', reason: 'RulZ AI Trainer and RulZ Render do not use the same scoring version. Update both from the RulZ AI Tools Suite launcher.' }
    }
    const models = ev.models as Record<string, { present?: unknown; mb?: unknown } | undefined> | undefined
    const m = (k: string): { present: boolean; mb: number } => {
      const x = models?.[k]
      return { present: x?.present === true, mb: typeof x?.mb === 'number' && Number.isFinite(x.mb) ? x.mb : 0 }
    }
    const face = m('face')
    const second = m('secondFace')
    const body = m('body')
    const missingMB = Math.round([face, second, body].filter((x) => !x.present).reduce((n, x) => n + x.mb, 0))
    const trainerVersion = typeof ev.version === 'string' && ev.version ? ev.version : found.trainer.version
    const base = { trainerVersion, secondFace: second.present, missingMB }
    return face.present && body.present ? { state: 'ready', ...base } : { state: 'needs-models', ...base }
  }

  function state(): Promise<ScorerState> {
    if (stateCache && now() - stateCache.at < stateTtl) return Promise.resolve(stateCache.value)
    if (!stateFlight) {
      stateFlight = readState()
        .then((v) => {
          stateCache = { at: now(), value: v }
          return v
        })
        .finally(() => {
          stateFlight = undefined
        })
    }
    return stateFlight
  }

  function downloadModels(): Promise<ScorerState> {
    if (downloading) return downloading
    if (current) return Promise.reject(new Error('A scoring is running. Download the models when it has finished.'))
    const found = findTrainer({ appData: d.appData, env: d.env, packaged: d.packaged, exists, readText: d.readText })
    if (!found.ok) return Promise.reject(new Error(found.reason))
    const run = runCli(
      { spawn: d.spawn, timers: d.timers, env: d.env, killTree: d.killTree },
      { trainer: found.trainer, args: ['download'], idleMs, timeoutMessage: 'The download did not make progress for 10 minutes, so it was stopped.' }
    )
    downloadRun = run
    if (stopping) run.cancel(1500)
    const p = run.done
      .then(async (outcome) => {
        stateCache = undefined
        if (outcome.kind === 'canceled') throw new Error('The download was stopped.')
        if (outcome.kind !== 'ok') throw new Error(outcome.message ?? 'The download failed.')
        return state()
      })
      .finally(() => {
        downloading = undefined
        downloadRun = undefined
        stateCache = undefined
        settle()
      })
    downloading = p
    return p
  }

  // ------------------------------------------------------------------ people

  const peopleList = (): Person[] => clone(people.list())

  function savePerson(p: Omit<Person, 'id'> & { id?: string }): Person[] {
    const name = typeof p?.name === 'string' ? p.name.trim() : ''
    if (name.length < 1 || name.length > PERSON_NAME_MAX) throw new Error(`The name must be 1 to ${PERSON_NAME_MAX} characters.`)
    const list = (v: unknown, what: string, min: number): string[] => {
      if (!Array.isArray(v) || v.length < min || v.length > PHOTOS_MAX) {
        throw new Error(min > 0 ? `${what} must be 1 to ${PHOTOS_MAX} photos or folders.` : `${what} can be up to ${PHOTOS_MAX} photos or folders.`)
      }
      return [...new Set(v.map(String))]
    }
    const photos = list(p.photos, 'The photos', 1)
    const bodyPhotos = list(p.bodyPhotos ?? [], 'The body photos', 0)
    const before = typeof p.id === 'string' ? people.list().find((x) => x.id === p.id) : undefined
    const own = new Set([...(before?.photos ?? []), ...(before?.bodyPhotos ?? [])].map((x) => normalize(x)))
    for (const path of [...photos, ...bodyPhotos]) {
      if (!pathOk(path)) throw new Error('A photo path is not valid.')
      if (!picked.has(normalize(path)) && !own.has(normalize(path))) throw new Error(`RulZ Render only uses photos you choose with its own buttons: ${path}. Choose it again.`)
      if (!exists(path)) throw new Error(`A photo or folder is not there: ${path}`)
    }
    const person: Person = { id: before ? before.id : randomUUID(), name, photos, bodyPhotos }
    const next = before ? people.list().map((x) => (x.id === person.id ? person : x)) : [...people.list(), person]
    if (next.length > MAX_PEOPLE) throw new Error(`RulZ Render keeps up to ${MAX_PEOPLE} people. Remove one first.`)
    people.set(next)
    return peopleList()
  }

  // ------------------------------------------------------------------ the service

  return {
    state,
    downloadModels,

    people: {
      list: async () => peopleList(),
      save: async (p) => savePerson(p),
      remove: async (id) => {
        people.set(people.list().filter((x) => x.id !== id))
        return peopleList()
      },
      pick: async (kind) => {
        const paths = await d.pick(kind)
        for (const p of paths) {
          if (picked.size >= PICKED_MAX) picked.clear()
          picked.add(normalize(p))
        }
        return paths
      }
    },

    list: async () => [...records.values()].map(publicRecord).map(clone),
    get: async (testId) => {
      const r = records.get(testId)
      return r ? clone(publicRecord(r)) : null
    },

    async score(testId, personId) {
      const person = people.list().find((x) => x.id === personId)
      if (!person) throw new Error('That person is not in the list. Add them under People first.')
      const st = statusOf(testId)
      if (!st) throw new Error('That test is not in the list.')
      const existing = records.get(testId)
      if (existing && ACTIVE.has(existing.phase)) throw new Error('This test is already being scored. Cancel that first.')
      const { ended, done } = progressOf(st)
      if (ended && done === 0) throw new Error('None of this test\'s pictures is left to score.')
      const next: StoredRecord = {
        testId,
        person: clone(person),
        phase: ended ? 'queued' : 'waiting',
        ...(ended ? { queuedAt: now() } : {}),
        // the older result stays until the new one is in
        ...(existing?.result ? { result: existing.result, previousPerson: existing.previousPerson ?? existing.person, ...(existing.gridScoresAt !== undefined ? { gridScoresAt: existing.gridScoresAt } : {}) } : {})
      }
      put(next)
      settle(true)
    },

    async cancel(testId) {
      const r = records.get(testId)
      if (!r || !ACTIVE.has(r.phase)) return
      put(settledBack(r, 'cancelled'))
      if (current?.testId === testId) {
        current.canceled = true
        current.run?.cancel()
      }
      settle(true)
    },

    async redrawGrid(testId) {
      const r = records.get(testId)
      if (!r?.result) throw new Error('This test has no scores yet.')
      const gridId = statusOf(testId)?.run.gridItemId
      if (!gridId) throw new Error('This test has no grid picture to draw again.')
      const res = await d.trash([gridId])
      if (res.failed.length > 0 || !res.trashed.includes(gridId)) {
        const why = res.failed[0]?.error
        throw new Error(`The grid picture could not be moved to the Recycle Bin${why ? `: ${why}` : '.'}`)
      }
      const cur = records.get(testId)
      if (cur && cur.gridScoresAt !== undefined) put(without(cur, 'gridScoresAt'))
      settle(true)
    },

    holdGrid(testId) {
      const r = records.get(testId)
      return !!r && ACTIVE.has(r.phase) && !hasGrid(testId)
    },

    hasPerson: (id) => people.list().some((x) => x.id === id),

    attach(testId, personId) {
      const person = people.list().find((x) => x.id === personId)
      if (!person) return false
      put({ testId, person: clone(person), phase: 'waiting' })
      settle(true)
      return true
    },

    gridSaved(testId, scoresAt) {
      const r = records.get(testId)
      if (!r?.result || scoresAt === undefined || scoresAt !== r.result.at || r.gridScoresAt === scoresAt) return
      put({ ...r, gridScoresAt: scoresAt })
      settle(true)
    },

    testsChanged(list) {
      if (!started) return
      latest = list
      for (const s of list) seen.add(s.run.id)
      settle()
    },

    start() {
      started = true
      latest = d.listTests()
      for (const s of latest) seen.add(s.run.id)
      for (const r of [...records.values()]) {
        // no test for it: it is left out (not shown, not scored) and its file stays where it is
        if (!seen.has(r.testId)) {
          records.delete(r.testId)
          continue
        }
        // what was being scored when Studio stopped starts again, in its old place in the line
        if (r.phase === 'scoring') put({ ...without(r, 'step', 'progress'), phase: 'queued', queuedAt: r.queuedAt ?? now() })
      }
      settle(true)
    },

    async stop() {
      stopping = true
      current?.run?.cancel(1500)
      downloadRun?.cancel(1500)
      checkRun?.cancel(1500)
      await Promise.allSettled([current?.finished, downloading, stateFlight])
      retryUnsaved()
    }
  }
}
