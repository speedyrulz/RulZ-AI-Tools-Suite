// Saved checks ("Keep what works working"): short page checks the agent saves once a feature works, which the app
// itself runs again after later tasks. This file holds the parts that need neither Electron nor the session: the
// stored format, reading save_check's arguments, judging a page report, and the texts the owner and the model see.
import { createHash, randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { resolve } from 'node:path'
import type { CheckResultKind, SavedCheckInfo } from '@shared/types'
import { describePageAction, pageTarget, parsePageActions, type PageAction, type PageReport, type PageTarget } from './pageCheck'
import { isInside, resolveInProject } from './pathGuard'

/** Where a check's page is. A server page keeps only its path (with query and #fragment): the host and port can change between runs. */
export type SavedCheckPage = { kind: 'file'; path: string } | { kind: 'server'; path: string }

export interface SavedCheckResult {
  at: number
  result: CheckResultKind
  /** In plain words: what broke, or why it could not run. */
  detail: string
}

/**
 * One saved check, as stored in the project's data file (`checks`). Versioned; never edited in place: replacing a check
 * saves a new one and retires the old one (`retiredBy`). Only `last` and the retire fields ever change.
 */
export interface SavedCheck {
  v: 1
  id: string
  /** Plain words, e.g. "Adding an item to the list". */
  name: string
  page: SavedCheckPage
  actions: PageAction[]
  /** Texts that must be on the page after the steps. */
  expectText: string[]
  /** Texts that must not be on the page after the steps. */
  expectAbsent: string[]
  /** The task that saved it (Undo of that task removes it). */
  createdBy: string
  createdAt: number
  /** The task that retired it (Undo of that task brings it back). Missing on a check the owner deleted. */
  retiredBy?: string
  /** Set when it was retired or deleted: it no longer runs. */
  retiredAt?: number
  last?: SavedCheckResult
}

/** The results of one run of the saved checks, kept per task so "Fix these" and "This changed on purpose" work from stored data. */
export interface CheckRun {
  taskId: string
  at: number
  results: { id: string; result: CheckResultKind; detail: string }[]
}

export const MAX_ACTIVE_CHECKS = 20
export const MAX_EXPECT_TEXTS = 10
const MAX_EXPECT_CHARS = 200
const MAX_NAME_CHARS = 100
/** All the checks of one run together get this long (approval questions and installing the app's pieces not counted). */
export const CHECKS_TOTAL_MS = 120_000
/** How long a started app gets to show its local address and answer. */
export const APP_START_WAIT_MS = 60_000
/** A single check never runs longer than check_page allows. */
export const CHECK_LIMIT_MS = 60_000
/** How long the page runs after it loads, before the steps (check_page's default). */
export const CHECK_WAIT_MS = 2000
/** A check is not started with less time than this left. */
export const MIN_CHECK_MS = 3000

export const isActive = (c: SavedCheck): boolean => !c.retiredAt

export const newCheckId = (): string => `c${randomBytes(4).toString('hex')}`

const LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\]|0\.0\.0\.0)$/i

/** The page as a short text: the server path, or the file. */
export const pageLabel = (p: SavedCheckPage): string => (p.kind === 'server' ? `${p.path} on your app's server` : p.path)

export function checkInfo(c: SavedCheck): SavedCheckInfo {
  return { id: c.id, name: c.name, page: c.page.path, pageKind: c.page.kind, steps: c.actions.length, createdAt: c.createdAt, ...(c.last ? { last: { ...c.last } } : {}) }
}

export interface SaveCheckDraft {
  name: string
  page: SavedCheckPage
  actions: PageAction[]
  expectText: string[]
  expectAbsent: string[]
  replaces?: string
  /** The address the model gave (server pages): used for the first run only, never stored. */
  origin?: string
}

/** A JSON list of texts (or a real list), `min` to MAX_EXPECT_TEXTS of them. */
function textList(input: unknown, param: string, min: number): string[] | { error: string } {
  let raw = input
  if (raw === undefined || raw === null || raw === '') raw = []
  else if (typeof raw === 'string') {
    try {
      raw = JSON.parse(raw)
    } catch {
      // A single text given plainly is taken as a list of one.
      raw = [raw]
    }
  }
  if (typeof raw === 'string') raw = [raw]
  if (!Array.isArray(raw)) return { error: `"${param}" must be a JSON list of texts, like ["milk", "1 item"].` }
  const out = raw.map((t) => (typeof t === 'number' ? String(t) : typeof t === 'string' ? t.replace(/\s+/g, ' ').trim() : null))
  if (out.some((t) => t === null)) return { error: `"${param}" must be a JSON list of texts, like ["milk", "1 item"].` }
  const texts = (out as string[]).filter(Boolean)
  if (texts.length < min) return { error: `"${param}" needs at least ${min} text${min === 1 ? '' : 's'}: what must be on the page after the steps, like ["milk"].` }
  if (texts.length > MAX_EXPECT_TEXTS) return { error: `"${param}" has ${texts.length} texts; at most ${MAX_EXPECT_TEXTS}.` }
  const long = texts.find((t) => t.length > MAX_EXPECT_CHARS)
  if (long) return { error: `"${param}": each text may be at most ${MAX_EXPECT_CHARS} characters. Use a short piece of the text instead.` }
  return texts
}

/** Reads save_check's arguments. Throws nothing: returns a plain-English error the model can act on. */
export async function parseSaveCheck(root: string, args: Record<string, unknown>): Promise<{ draft: SaveCheckDraft } | { error: string }> {
  const name = typeof args.name === 'string' ? args.name.replace(/\s+/g, ' ').trim() : ''
  if (!name) return { error: 'Give the check a "name": a few plain words for the feature it checks, like "Adding an item to the list".' }
  if (name.length > MAX_NAME_CHARS) return { error: `"name" is too long (at most ${MAX_NAME_CHARS} characters).` }
  const raw = typeof args.page === 'string' ? args.page.trim().replace(/^["']|["']$/g, '') : ''
  if (!raw) return { error: 'Give the "page": a local address like "http://localhost:5173/cart", or an HTML file in the project like "index.html".' }
  let page: SavedCheckPage
  let origin: string | undefined
  if (/^https?:\/\//i.test(raw)) {
    let url: URL
    try {
      url = new URL(raw)
    } catch {
      return { error: `"${raw}" is not a valid web address.` }
    }
    if (!LOCAL_HOST.test(url.hostname)) return { error: `A saved check can only open the owner's own app: an address on this computer (localhost) or an HTML file in the project. "${raw}" is on the internet.` }
    // Only the path is kept: the app may get another port next time (Vite moves when its port is taken).
    page = { kind: 'server', path: `${url.pathname || '/'}${url.search}${url.hash}` }
    origin = url.origin
  } else {
    const target = await resolveInProject(root, raw.replace(/[?#].*$/, '')).catch((e: Error) => e)
    if (target instanceof Error) return { error: target.message }
    const st = await fs.stat(target.abs).catch(() => null)
    if (!st?.isFile()) return { error: `"${target.rel || raw}" is not a file in the project. Give an HTML file like "index.html", or a local address like "http://localhost:5173".` }
    page = { kind: 'file', path: target.rel.replace(/\\/g, '/') }
  }
  const parsed = parsePageActions(args.actions)
  if ('error' in parsed) return { error: parsed.error }
  if (!parsed.actions.length) return { error: '"actions" needs at least one step: a saved check tries the feature out, like [{"do": "type", "target": "New item", "text": "milk"}, {"do": "click", "target": "Add"}].' }
  const expectText = textList(args.expect_text, 'expect_text', 1)
  if (!Array.isArray(expectText)) return expectText
  const expectAbsent = textList(args.expect_absent, 'expect_absent', 0)
  if (!Array.isArray(expectAbsent)) return expectAbsent
  const replaces = typeof args.replaces === 'string' && args.replaces.trim() ? args.replaces.trim() : undefined
  return { draft: { name, page, actions: parsed.actions, expectText, expectAbsent, ...(replaces ? { replaces } : {}), ...(origin ? { origin } : {}) } }
}

/** The page to open for a check: its file (checked again: it must still be in the project), or the stored path on `origin`. */
export function checkTarget(root: string, page: SavedCheckPage, origin?: string): Promise<PageTarget> {
  if (page.kind === 'file') return pageTarget(root, page.path)
  if (!origin) return Promise.reject(new Error('the app is not running'))
  return pageTarget(root, `${origin}${page.path.startsWith('/') ? '' : '/'}${page.path}`)
}

// The exact phrases pageWindow.ts uses for a check that ran out of time or could not be set up (pinned by a test):
// these mean the check could not run, not that the feature broke.
const TIME_LIMIT = /the check took more than \d+(?:\.\d+)? seconds, so it was ended/
const LOAD_TIMEOUT = /the page took more than \d+(?:\.\d+)? seconds to load/
const WINDOW_SETUP = /check_page could not (?:clear the saved data|set up its window)/
const NOT_ANSWERING = /ERR_CONNECTION_REFUSED|ERR_CONNECTION_RESET|ERR_CONNECTION_CLOSED|ERR_ADDRESS_UNREACHABLE|ERR_EMPTY_RESPONSE/i

/** Why a report means the check could not be run (time ran out, the window could not be set up, the server stopped answering); null when it ran. */
export function couldNotRunReason(r: PageReport): string | null {
  if (r.steps?.some((s) => s.status === 'failed' && s.error && TIME_LIMIT.test(s.error))) return 'time ran out'
  if (r.crashed && TIME_LIMIT.test(r.crashed)) return 'time ran out'
  if (r.crashed && LOAD_TIMEOUT.test(r.crashed)) return 'the page took too long to load'
  if (r.crashed && WINDOW_SETUP.test(r.crashed)) return 'the check window could not be set up'
  if (r.loadError && NOT_ANSWERING.test(r.loadError)) return 'your app did not answer'
  return null
}

const squash = (s: string): string => s.replace(/\s+/g, ' ').trim().toLowerCase()
const clip = (s: string, n: number): string => (s.length > n ? `${s.slice(0, n)}…` : s)

/**
 * The verdict on one run of a check: "works" when the steps ran, every expected text is there (case and spacing
 * ignored: styles can change how text is shown), no unwanted text is there and the page showed no errors; "broken"
 * with what went wrong in plain words; "could not run" when the report says the check itself could not be done.
 */
export function judgeCheck(report: PageReport, check: Pick<SavedCheck, 'actions' | 'expectText' | 'expectAbsent'>, target: PageTarget): { result: CheckResultKind; detail: string } {
  const cannot = couldNotRunReason(report)
  if (cannot) return { result: 'could-not-run', detail: cannot }
  const problems: string[] = []
  if (report.loadError) problems.push(`the page did not load (${clip(report.loadError, 160)})`)
  else {
    if (report.status && report.status >= 400) problems.push(`the page answered with an error (status ${report.status})`)
    if (report.crashed) problems.push(clip(report.crashed.replace(/\.$/, ''), 200))
    const failed = report.steps?.findIndex((s) => s.status === 'failed') ?? -1
    if (failed >= 0) {
      const s = report.steps![failed]
      problems.push(`step ${failed + 1} (${describePageAction(s.action, s.what)}) failed: ${clip(s.error ?? 'unknown problem', 200)}`)
    }
    const errors = report.messages.filter((m) => m.level === 'error')
    if (errors.length) problems.push(`the page showed ${errors.length === 1 ? 'an error' : `${errors.length} errors`}: "${clip(errors[0].message, 160)}"`)
    // Only the app's own files count: a picture from the internet that fails to load (offline) is not the app breaking.
    const own = report.failedRequests.filter((f) => f.url.startsWith(target.allowedPrefix) && !/\/favicon\.ico(?:[?#]|$)/i.test(f.url))
    if (own.length) problems.push(`a file the page needs did not load (${clip(own[0].url, 120)}: ${own[0].problem})`)
    if (failed < 0) {
      const text = squash(report.text)
      for (const t of check.expectText) if (!text.includes(squash(t))) problems.push(`the text "${clip(t, 80)}" never appeared`)
      for (const t of check.expectAbsent) if (text.includes(squash(t))) problems.push(`the text "${clip(t, 80)}" is on the page but should not be`)
    }
  }
  if (!problems.length) return { result: 'works', detail: 'Everything it expects was there.' }
  return { result: 'broken', detail: problems.slice(0, 3).join('; ') }
}

/** The results notice of one run: "3 of 4 saved checks still work.", a line per broken check, could-not-run grouped by reason. */
export function resultsNotice(results: { name: string; result: CheckResultKind; detail: string }[]): { text: string; tone: 'ok' | 'warn'; broken: number } {
  const total = results.length
  const works = results.filter((r) => r.result === 'works').length
  const broken = results.filter((r) => r.result === 'broken')
  const cannot = results.filter((r) => r.result === 'could-not-run')
  const head =
    works === total
      ? total === 1
        ? 'The saved check still works.'
        : `All ${total} saved checks still work.`
      : `${works} of ${total} saved ${total === 1 ? 'check still works' : 'checks still work'}.`
  const lines = [head]
  for (const b of broken) lines.push(`- **${b.name}**: ${b.detail}.`)
  const reasons = new Map<string, string[]>()
  for (const c of cannot) reasons.set(c.detail, [...(reasons.get(c.detail) ?? []), c.name])
  for (const [why, names] of reasons) {
    lines.push(names.length === 1 ? `- **${names[0]}** could not run: ${why}.` : `- ${names.length} checks could not run: ${why}.`)
  }
  if (broken.length) lines.push(`**Fix these** asks me to fix ${broken.length === 1 ? 'it' : 'them'}. If you asked for this change, **This changed on purpose** retires ${broken.length === 1 ? 'that check' : 'those checks'}.`)
  return { text: lines.join('\n'), tone: works === total ? 'ok' : 'warn', broken: broken.length }
}

/** What the conversation shows when the owner clicks "Fix these" on a saved-checks notice. */
export const FIX_SAVED_SHOWN = 'Please fix what the saved checks found broken.'

/** A check in words for the model: its page, steps and what it expects. */
export function describeCheck(c: SavedCheck): string {
  const steps = c.actions.map((a, i) => `${i + 1}. ${describePageAction(a)}`).join('; ')
  const page = c.page.kind === 'server' ? `the path ${c.page.path} on the app's local server` : `the file ${c.page.path}`
  const must = c.expectText.map((t) => `"${t}"`).join(', ')
  const mustNot = c.expectAbsent.length ? `; must not show ${c.expectAbsent.map((t) => `"${t}"`).join(', ')}` : ''
  return `"${c.name}" (id ${c.id}) on ${page}. Steps: ${steps}. Afterwards the page must show ${must}${mustNot}, with no errors.`
}

/** The task "Fix these" starts for broken saved checks: built from the stored checks and their stored results. */
export function fixSavedChecksTask(items: { check: SavedCheck; detail: string }[]): string {
  return (
    'These saved checks worked before, but they fail now, after the last change. Find out why and fix the app so they work again. ' +
    'Then try each one again with check_page and the same steps. If one of them fails because the owner asked for that change, ' +
    "don't undo the change: say so, and save a new check with save_check and replaces = the old check's id.\n" +
    items.map((x) => `- ${describeCheck(x.check)}\n  What went wrong: ${x.detail}.`).join('\n')
  )
}

/**
 * What the remembered yes for starting the app is tied to besides the command: the text of the start script it runs
 * (package.json's scripts for npm, pnpm and yarn) and every project file the command names (path, size and time). Any
 * change gives another key, so the owner is asked again.
 */
export async function startScriptKey(root: string, command: string): Promise<string> {
  const parts: string[] = []
  if (/\b(?:npm|pnpm|yarn|npx)\b/i.test(command)) {
    const pkg = await fs.readFile(resolve(root, 'package.json'), 'utf8').catch(() => '')
    let scripts: unknown = null
    try {
      scripts = (JSON.parse(pkg) as { scripts?: unknown }).scripts ?? null
    } catch {
      scripts = pkg ? `unreadable:${pkg.length}` : null
    }
    parts.push(`scripts:${JSON.stringify(scripts)}`)
  }
  for (const m of command.matchAll(/[\w.\\/-]+\.(?:pyw?|m?js|cjs|ts|ps1|bat|cmd)\b/gi)) {
    const abs = resolve(root, m[0])
    if (!isInside(root, abs)) continue
    const st = await fs.stat(abs).catch(() => null)
    parts.push(`${m[0].replace(/\\/g, '/').toLowerCase()}:${st ? `${st.size}:${Math.round(st.mtimeMs)}` : 'missing'}`)
  }
  return createHash('sha1').update(parts.join('\n')).digest('hex')
}
