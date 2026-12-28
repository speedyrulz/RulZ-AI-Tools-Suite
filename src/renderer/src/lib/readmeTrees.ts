import type { Root } from 'hast'
import type { ReadmeDoc } from '@shared/types'

// Gets a README's HTML tree without blocking the window: the parse runs in a worker, and the last few trees are
// kept so going back to an app's page is instant.

/** The part of a Worker this file uses, so tests can stand in for it. */
export interface ReadmeWorker {
  postMessage(message: { id: number; doc: ReadmeDoc }): void
  terminate(): void
  onmessage: ((e: { data: { id: number; tree?: Root; error?: string } }) => void) | null
  onerror: ((e: unknown) => void) | null
  onmessageerror: ((e: unknown) => void) | null
}

const KEEP = 4
const IDLE_MS = 30_000
/** A worker that parsed this many characters holds over 100 MB for them: it ends soon, and the next README gets a new one. */
const LONG_WORK = 300_000
const LONG_IDLE_MS = 1_000
/** A long README takes about a second. A worker silent for this long is given up on: "Loading README…" must not stay for good. */
const ANSWER_MS = 10_000
/** A README of this many characters is shown in two steps: its beginning at once, all of it when that is parsed too. */
const TWO_STEPS = 200_000
/** The beginning ends at the first heading after this many characters. */
const START = 20_000

// (the browser's own; declared here because the tests' typecheck knows no browser globals)
declare const Worker: new (url: URL, options: { type: 'module' }) => ReadmeWorker

// Written out like this so that Vite finds the worker's file and builds it.
const defaultMaker = (): ReadmeWorker => new Worker(new URL('./readme.worker.ts', import.meta.url), { type: 'module' })
let makeWorker: () => ReadmeWorker = defaultMaker

interface Job {
  doc: ReadmeDoc
  resolve: (tree: Root) => void
  reject: (e: Error) => void
}

const cache = new Map<string, { key: string; tree: Root }>() // least recently used first
/** The parses in progress, so two callers share one. `start`: the beginning of a long README. */
const running = new Map<string, { start: Promise<Root> | null; whole: Promise<Root> }>()
const jobs = new Map<number, Job>()
let worker: ReadmeWorker | null = null
/** How many characters the worker was given to parse. */
let given = 0
let broken = false
let nextId = 1
let idleTimer: ReturnType<typeof setTimeout> | undefined
let answerTimer: ReturnType<typeof setTimeout> | undefined
/** How often in a row the worker did not answer in time. Once can be a busy PC. */
let silent = 0

/** Everything the tree depends on; two documents with the same key give the same tree. */
function keyOf(doc: ReadmeDoc): string {
  return JSON.stringify([doc.markdown, doc.assetBase, doc.assetVersions ?? null, doc.linkBase])
}

/** Parses on the page itself: slower for the window, but the README still shows. */
function parseHere(doc: ReadmeDoc): Promise<Root> {
  return import('./readmeTree').then((m) => m.buildReadmeTree(doc))
}

function stopWorker(): void {
  clearTimeout(idleTimer)
  clearTimeout(answerTimer)
  idleTimer = undefined
  worker?.terminate()
  worker = null
  given = 0
}

/** Ends the worker, and parses the documents that wait for it on the page. */
function leaveWorker(): void {
  stopWorker()
  const waiting = [...jobs.values()]
  jobs.clear()
  for (const job of waiting) parseHere(job.doc).then(job.resolve, job.reject)
}

/** The worker is gone or cannot be trusted: every waiting document, and every later one, is parsed on the page. */
function breakWorker(): void {
  broken = true
  leaveWorker()
}

/** Gives the worker ANSWER_MS from now for its next answer. The first time it is silent, the next document gets a new worker. */
function awaitAnswer(): void {
  clearTimeout(answerTimer)
  answerTimer = setTimeout(() => {
    if (++silent > 1) breakWorker()
    else leaveWorker()
  }, ANSWER_MS)
}

function startIdleTimer(): void {
  clearTimeout(idleTimer)
  idleTimer = setTimeout(() => {
    if (jobs.size === 0) stopWorker()
  }, given >= LONG_WORK ? LONG_IDLE_MS : IDLE_MS)
}

function getWorker(): ReadmeWorker | null {
  if (broken) return null
  if (worker) return worker
  try {
    const w = makeWorker()
    w.onmessage = (e) => {
      const job = jobs.get(e.data.id)
      if (!job) return
      jobs.delete(e.data.id)
      silent = 0
      clearTimeout(answerTimer)
      if (jobs.size === 0) startIdleTimer()
      else awaitAnswer()
      if (e.data.tree) job.resolve(e.data.tree)
      else job.reject(new Error(e.data.error ?? 'README parse failed'))
    }
    w.onerror = () => breakWorker()
    w.onmessageerror = () => breakWorker()
    worker = w
    return w
  } catch {
    broken = true
    return null
  }
}

function parse(doc: ReadmeDoc): Promise<Root> {
  const w = getWorker()
  if (!w) return parseHere(doc)
  clearTimeout(idleTimer)
  return new Promise<Root>((resolve, reject) => {
    const id = nextId++
    jobs.set(id, { doc, resolve, reject })
    try {
      w.postMessage({ id, doc })
      given += doc.markdown.length
      if (jobs.size === 1) awaitAnswer()
    } catch {
      breakWorker()
    }
  })
}

/** The beginning of a long README, up to a heading outside code blocks. Null for a short one, or without such a heading in its first half. */
export function readmeStart(markdown: string): string | null {
  if (markdown.length < TWO_STEPS) return null
  let fence = ''
  for (const m of markdown.matchAll(/^ {0,3}(?:(`{3,}|~{3,})(.*)|#{1,6}[ \t])/gm)) {
    if (m.index > markdown.length / 2) return null
    if (!m[1]) {
      if (!fence && m.index >= START) return markdown.slice(0, m.index)
    } else if (!fence) fence = m[1]
    // Closed by at least as many of the same character, with nothing after them.
    else if (m[1].startsWith(fence) && !m[2].trim()) fence = ''
  }
  return null
}

/**
 * The README's tree. Do not change it: it may be handed out again. `onStart` gets the tree of a long README's beginning
 * first, while the rest is still parsed; it is not called when the whole tree is there already, or for a short README.
 */
export function readmeTree(appId: string, doc: ReadmeDoc, onStart?: (tree: Root) => void): Promise<Root> {
  const key = keyOf(doc)
  const hit = cache.get(appId)
  if (hit && hit.key === key) {
    cache.delete(appId)
    cache.set(appId, hit)
    return Promise.resolve(hit.tree)
  }
  const jobKey = appId + '\0' + key
  const early = (start: Promise<Root> | null): void => void (onStart && start?.then(onStart, () => undefined))
  const shared = running.get(jobKey)
  if (shared) {
    early(shared.start)
    return shared.whole
  }
  // (Without a worker the page itself parses: the beginning would only make it stand still for longer.)
  const beginning = getWorker() && readmeStart(doc.markdown)
  const start = beginning ? parse({ ...doc, markdown: beginning }) : null
  early(start)
  // (its error is of no interest: the whole README gives the same one, or none)
  start?.catch(() => undefined)
  const p = parse(doc).then(
    (tree) => {
      running.delete(jobKey)
      cache.delete(appId)
      cache.set(appId, { key, tree })
      while (cache.size > KEEP) cache.delete(cache.keys().next().value as string)
      return tree
    },
    (e) => {
      running.delete(jobKey)
      throw e
    }
  )
  running.set(jobKey, { start, whole: p })
  return p
}

/** For tests: forget every tree, end the worker and use `maker` (or the real one) for the next. */
export function resetReadmeTrees(maker?: () => ReadmeWorker): void {
  stopWorker()
  jobs.clear()
  cache.clear()
  running.clear()
  broken = false
  silent = 0
  makeWorker = maker ?? defaultMaker
}
