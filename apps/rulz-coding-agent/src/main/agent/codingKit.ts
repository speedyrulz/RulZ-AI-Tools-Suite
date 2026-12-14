// The coding practice kit (resources/coding-kit, shipped with the app) and the grading of a practice folder. The
// checks come from the kit, never from the folder, so the model cannot change them; grading never uses the model.
import { promises as fs } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import type { CheckResultKind, CodingKit, CodingKitCheck, CodingKitTask } from '@shared/types'
import { assertNoLinks } from '../project/practiceCleanup'
import { parsePageActions, type PageAction, type PageReport, type PageTarget } from './pageCheck'
import { CHECK_LIMIT_MS, CHECK_WAIT_MS, checkTarget, couldNotRunReason, judgeCheck } from './savedChecks'

/** The folder electron-builder copies the kit to, under the packaged app's resources (see electron-builder.yml). */
export const CODING_KIT_RESOURCE = 'coding-kit'

/** Where the kit is: next to the packaged app's resources, or in the source tree (dev, tests). `mainDir` is out/main. */
export function codingKitDir(packaged: boolean, resourcesPath: string, mainDir: string): string {
  return packaged ? join(resourcesPath, CODING_KIT_RESOURCE) : resolve(mainDir, '../../resources', CODING_KIT_RESOURCE)
}

const ID = /^[a-z0-9][a-z0-9-]{0,62}$/
const isTexts = (v: unknown): v is string[] => Array.isArray(v) && v.every((t) => typeof t === 'string' && t.length > 0 && t.length <= 200)

/** Reads and checks kit.json. Throws a plain sentence when it is missing or not as expected. */
export async function loadCodingKit(dir: string): Promise<CodingKit> {
  let raw: unknown
  try {
    raw = JSON.parse((await fs.readFile(join(dir, 'kit.json'), 'utf8')).replace(/^\uFEFF/, ''))
  } catch (e) {
    throw new Error(`The coding practice kit could not be read (${(e as Error).message}).`)
  }
  const k = raw as Partial<CodingKit> | null
  if (!k || k.v !== 1 || typeof k.version !== 'string' || !Array.isArray(k.tasks)) throw new Error('The coding practice kit is not in a form this app knows.')
  const seen = new Set<string>()
  const tasks: CodingKitTask[] = []
  for (const t of k.tasks as Partial<CodingKitTask>[]) {
    const id = typeof t?.id === 'string' ? t.id : ''
    const where = `Kit task "${id || '?'}"`
    if (!ID.test(id) || seen.has(id)) throw new Error(`${where}: its id is missing, not plain, or used twice.`)
    seen.add(id)
    if (t.family !== 'build' && t.family !== 'fix') throw new Error(`${where}: family must be build or fix.`)
    if (t.tier !== 1 && t.tier !== 2 && t.tier !== 3) throw new Error(`${where}: tier must be 1, 2 or 3.`)
    if (typeof t.title !== 'string' || !t.title.trim() || typeof t.prompt !== 'string' || !t.prompt.trim()) throw new Error(`${where}: it needs a title and a prompt.`)
    if (t.starter !== null && (typeof t.starter !== 'string' || !ID.test(t.starter))) throw new Error(`${where}: starter must be a folder name or null.`)
    if (t.starter) {
      const st = await fs.stat(join(dir, 'starters', t.starter)).catch(() => null)
      if (!st?.isDirectory()) throw new Error(`${where}: its starter folder is missing.`)
    }
    if (!Array.isArray(t.checks) || !t.checks.length) throw new Error(`${where}: it needs at least one check.`)
    const checks: CodingKitCheck[] = []
    for (const c of t.checks as Partial<CodingKitCheck>[]) {
      if (typeof c?.name !== 'string' || !c.name.trim()) throw new Error(`${where}: a check has no name.`)
      if (c.page?.kind !== 'file' || typeof c.page.path !== 'string' || !/^[\w.-]+\.html$/.test(c.page.path)) throw new Error(`${where}, check "${c.name}": the page must be an HTML file in the folder.`)
      const parsed = parsePageActions(c.actions)
      if ('error' in parsed) throw new Error(`${where}, check "${c.name}": ${parsed.error}`)
      if (!isTexts(c.expectText) || !c.expectText.length || !isTexts(c.expectAbsent ?? [])) throw new Error(`${where}, check "${c.name}": expectText needs at least one text.`)
      checks.push({ name: c.name, page: { kind: 'file', path: c.page.path }, actions: parsed.actions, expectText: c.expectText, expectAbsent: c.expectAbsent ?? [] })
    }
    tasks.push({ id, family: t.family, tier: t.tier, title: t.title.trim(), prompt: t.prompt.trim(), starter: t.starter ?? null, checks })
  }
  if (!tasks.length) throw new Error('The coding practice kit has no tasks.')
  return { v: 1, version: k.version, tasks }
}

/** Copies a task's starter (or nothing) into a new, empty practice folder. */
export async function prepareFolder(kitDir: string, task: CodingKitTask, folder: string, practiceRoot?: string): Promise<void> {
  // Never made through a link: the practice root and the run folder must be real folders of the app's own.
  if (practiceRoot) await assertNoLinks(practiceRoot, dirname(folder))
  await fs.mkdir(dirname(folder), { recursive: true })
  if (practiceRoot) await assertNoLinks(practiceRoot, dirname(folder))
  // Never into a folder that is there already (it is always a new one).
  if (await fs.lstat(folder).catch(() => null)) throw new Error(`${folder} is there already`)
  if (task.starter) await fs.cp(join(kitDir, 'starters', task.starter), folder, { recursive: true, errorOnExist: true, force: false })
  else await fs.mkdir(folder)
}

export type CheckPageFn = (target: PageTarget, waitMs: number, signal: AbortSignal | undefined, actions?: PageAction[], opts?: { limitMs?: number }) => Promise<PageReport>

export interface GradeResult {
  result: CheckResultKind
  checks: { name: string; result: CheckResultKind; detail: string }[]
}

/**
 * Runs a task's checks on a practice folder, the way the app judges saved checks, with these differences: a page
 * that is missing is broken (the model did not make it), every check gets the whole time limit (so running out of
 * it is too slow, not "could not run"), and a page that never finishes loading is broken (a file page has nothing
 * but the model's code in it). Only a check window that could not be set up is "could not run".
 * Overall: broken when any check is broken; else could-not-run when any could not run; else works.
 */
/** Ends with an error as soon as `signal` aborts, even when `p` never settles (a check window that hangs). */
function untilAborted<T>(p: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return p
  if (signal.aborted) return Promise.reject(new Error('stopped'))
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(new Error('stopped'))
    signal.addEventListener('abort', onAbort, { once: true })
    p.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort))
  })
}

export async function gradeFolder(folder: string, checks: CodingKitCheck[], checkPage: CheckPageFn, signal?: AbortSignal): Promise<GradeResult> {
  const out: GradeResult['checks'] = []
  for (const c of checks) {
    if (signal?.aborted) break
    const found = await checkTarget(folder, c.page).catch((e: Error) => e)
    // Grading a practice folder: the window loads nothing but the folder's own files.
    const target = found instanceof Error ? found : { ...found, practiceFolder: folder }
    if (target instanceof Error) {
      out.push({ name: c.name, result: 'broken', detail: `${c.page.path} is missing` })
      continue
    }
    // A check window that could not be set up (a busy PC) is tried once more before the check counts as "could not run".
    let report: PageReport | null = null
    let failed = ''
    for (let attempt = 0; attempt < 2 && !signal?.aborted; attempt++) {
      try {
        report = await untilAborted(checkPage(target, CHECK_WAIT_MS, signal, c.actions as PageAction[], { limitMs: CHECK_LIMIT_MS }), signal)
        failed = ''
      } catch (e) {
        report = null
        failed = (e as Error).message
        continue
      }
      if (couldNotRunReason(report, { fullLimit: true }) !== 'the check window could not be set up') break
    }
    if (signal?.aborted) break
    if (!report) {
      out.push({ name: c.name, result: 'could-not-run', detail: `the check window failed (${failed})` })
      continue
    }
    const judged = judgeCheck(report, c as unknown as Parameters<typeof judgeCheck>[1], target, { fullLimit: true })
    if (judged.result === 'could-not-run' && couldNotRunReason(report, { fullLimit: true }) === 'the page took too long to load') {
      out.push({ name: c.name, result: 'broken', detail: 'the page never finished loading (its script may be stuck)' })
      continue
    }
    out.push({ name: c.name, ...judged })
  }
  const result: CheckResultKind = out.some((c) => c.result === 'broken') ? 'broken' : out.some((c) => c.result === 'could-not-run') || out.length < checks.length ? 'could-not-run' : 'works'
  return { result, checks: out }
}
