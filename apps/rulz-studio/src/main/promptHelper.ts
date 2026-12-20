// The prompt helper: asks RulZ LLM Suite's OpenAI-compatible server (on this PC) to expand, rewrite or vary a prompt.
// Only the main process talks to it, only at the address in the settings, never streaming. Prompts and answers are
// not stored or logged here.
import type { PromptHelperModel, PromptHelperRequest, PromptHelperResult, PromptHelperSettings, PromptHelperStatus } from '@shared/types'

export const HELPER_TIMEOUT_MS = 120_000
export const STATUS_TIMEOUT_MS = 5_000
export const CANCELLED_MESSAGE = 'Cancelled.'

export const REDIRECT_MESSAGE = 'LLM Suite answered with a redirect to another address. RulZ Render only asks the address in Settings, so change it there.'
export const TIMEOUT_MESSAGE = 'LLM Suite took longer than 2 minutes to answer. Try a shorter prompt or a faster model.'

export type FetchLike = (url: string, init?: { method?: string; headers?: Record<string, string>; body?: string; signal?: AbortSignal; redirect?: 'manual' | 'error' | 'follow' }) => Promise<{
  ok: boolean
  status: number
  json(): Promise<unknown>
}>

export interface PromptHelperDeps {
  getSettings: () => PromptHelperSettings
  fetch?: FetchLike
  timeoutMs?: number
  statusTimeoutMs?: number
}

export interface PromptHelper {
  status(): Promise<PromptHelperStatus>
  run(req: PromptHelperRequest): Promise<PromptHelperResult>
  cancel(requestId: string): void
}

// ---- cleaning ----------------------------------------------------------------------------------------------------------
const QUOTE_PAIRS: [string, string][] = [
  ['"', '"'],
  ["'", "'"],
  ['“', '”'],
  ['‘', '’'],
  ['«', '»'],
  ['`', '`']
]

function stripQuotes(s: string): string {
  let t = s.trim()
  for (let i = 0; i < 3; i++) {
    const pair = QUOTE_PAIRS.find(([a, b]) => t.length >= 2 && t.startsWith(a) && t.endsWith(b))
    if (!pair) break
    t = t.slice(pair[0].length, t.length - pair[1].length).trim()
  }
  return t
}

const PREAMBLE_RE = /^(?:(?:sure|certainly|of course|okay|ok|absolutely|great)\b[^\n]*?[:!.]\s*\n|here(?:'s|’s| is| are)\b[^\n]*?:\s*\n|(?:expanded|rewritten|improved|new|revised|updated)\s+prompt\s*:\s*\n?)/i
const LABEL_RE = /^(?:(?:expanded|rewritten|improved|new|revised|updated|final)\s+)?prompt\s*:\s*/i

/** An answer as plain prompt text: no <think> blocks, code fences, "Here is ..." lead-ins, labels or wrapping quotes. */
export function cleanAnswer(raw: string): string {
  let t = String(raw ?? '')
  t = t.replace(/<think(?:ing)?>[\s\S]*?<\/think(?:ing)?>/gi, '')
  t = t.replace(/^[\s\S]*<\/think(?:ing)?>/i, '') // a lone closing tag: the thinking came first
  t = t.replace(/<\/?think(?:ing)?>/gi, '')
  t = t.trim()
  const fence = /^```[a-z]*\s*\n([\s\S]*?)\n?```$/i.exec(t)
  if (fence) t = fence[1].trim()
  for (let i = 0; i < 3; i++) {
    const before = t
    t = t.replace(PREAMBLE_RE, '').trim()
    t = t.replace(LABEL_RE, '').trim()
    t = stripQuotes(t)
    if (t === before) break
  }
  return t
}

/** The prompts of a variations answer: one per line, numbering and bullets removed, duplicates dropped. */
export function parseVariations(raw: string, count: number): string[] {
  const body = cleanAnswer(raw)
  const out: string[] = []
  for (const line of body.split(/\r?\n/)) {
    let l = line.trim()
    if (!l) continue
    l = l.replace(/^(?:[-*•]\s+|\(?\d{1,2}[.):]\s+|#\d{1,2}[.):]?\s+)/, '')
    l = l.replace(/^\*\*[^*]{1,40}\*\*\s*:?\s*/, (m) => (/(variation|prompt|option|version)/i.test(m) ? '' : m))
    l = l.replace(/^(?:variation|prompt|option|version)\s*\d{1,2}\s*[:.-]\s*/i, '')
    l = stripQuotes(l)
    if (!l) continue
    if (/:$/.test(l) && l.length < 80) continue // a lead-in such as "Here are 4 variations:"
    if (!out.includes(l)) out.push(l)
  }
  return out.slice(0, count)
}

// ---- messages ------------------------------------------------------------------------------------------------------------
function kindWord(kind: 'image' | 'video'): string {
  return kind === 'video' ? 'video clip' : 'picture'
}

const RULES =
  'Answer with the prompt text only: no title, no explanation, no quotation marks around it, no markdown. Keep the idea and every name, number and piece of text that the user wrote. Do not add anything the user ruled out.'

export function buildMessages(req: PromptHelperRequest): { role: 'system' | 'user'; content: string }[] {
  const what = kindWord(req.kind)
  const style = req.style?.trim() ? ` The model that will render it likes this: ${req.style.trim()}` : ''
  const motion = req.kind === 'video' ? ' Describe what moves and what can be heard.' : ''
  if (req.action === 'expand') {
    return [
      {
        role: 'system',
        content: `You write prompts for an AI ${what} generator. Expand the user's short prompt into a richer one: add concrete detail about the subject, setting, light, mood and style, in plain sentences.${motion}${style} ${RULES}`
      },
      { role: 'user', content: req.prompt }
    ]
  }
  if (req.action === 'rewrite') {
    return [
      {
        role: 'system',
        content: `You write prompts for an AI ${what} generator. Rewrite the user's prompt so it suits the model that will render it, keeping its meaning and length about the same.${motion}${style || ' No special style notes are known: write clear, natural sentences.'} ${RULES}`
      },
      { role: 'user', content: req.prompt }
    ]
  }
  const n = req.count ?? 4
  return [
    {
      role: 'system',
      content: `You write prompts for an AI ${what} generator. Write exactly ${n} different variations of the user's prompt: same subject and intent, different wording, composition, light or mood.${motion}${style} Put each variation on its own single line, with no numbering, no bullets, no blank lines and no other text.`
    },
    { role: 'user', content: req.prompt }
  ]
}

// ---- client --------------------------------------------------------------------------------------------------------------
/** The entries of GET /v1/models. `cloud` is any entry that carries a cloud object (OpenRouter and the like): its
 *  prompts leave this PC. `state` is LLM Suite's own "loaded" / "not-loaded"; anything else counts as not loaded. */
function modelsOf(body: unknown): PromptHelperModel[] {
  const data = (body as { data?: unknown })?.data
  if (!Array.isArray(data)) return []
  const out: PromptHelperModel[] = []
  for (const m of data) {
    const e = m as { id?: unknown; state?: unknown; cloud?: unknown }
    if (typeof e?.id !== 'string' || !e.id.trim()) continue
    const cloud = e.cloud !== undefined && e.cloud !== null && e.cloud !== false
    out.push({ id: e.id.trim(), loaded: e.state === 'loaded', cloud })
  }
  return out
}

/** The model used when none is picked: the first local one that is loaded. Never a cloud model. */
export function defaultModel(models: PromptHelperModel[]): string | null {
  return models.find((m) => m.loaded && !m.cloud)?.id ?? null
}

const isRedirect = (status: number): boolean => status >= 300 && status < 400

function notRunning(url: string): string {
  return `LLM Suite is not running at ${url}. Start it and share a model in its Developer tab.`
}
const NO_MODEL = 'LLM Suite has no model shared. Share one in its Developer tab.'
export const NO_LOCAL_MODEL = 'LLM Suite has no local model loaded. Load one in LLM Suite, or pick a model in Settings.'

export function createPromptHelper(deps: PromptHelperDeps): PromptHelper {
  const doFetch: FetchLike = deps.fetch ?? ((url, init) => fetch(url, init as RequestInit) as unknown as ReturnType<FetchLike>)
  const timeoutMs = deps.timeoutMs ?? HELPER_TIMEOUT_MS
  const statusTimeoutMs = deps.statusTimeoutMs ?? STATUS_TIMEOUT_MS
  const running = new Map<string, AbortController>()

  /** The model list; throws the "not running" sentence when the server does not answer. */
  async function listModels(url: string, signal: AbortSignal): Promise<PromptHelperModel[]> {
    let res
    try {
      res = await doFetch(`${url}/v1/models`, { method: 'GET', signal, redirect: 'manual' })
    } catch {
      if (signal.aborted) throw new Error(CANCELLED_MESSAGE)
      throw new Error(notRunning(url))
    }
    // A redirect would send the request (and later the prompt) to a host the user did not configure.
    if (isRedirect(res.status)) throw new Error(REDIRECT_MESSAGE)
    if (!res.ok) throw new Error(`LLM Suite at ${url} answered with an error (${res.status}).`)
    try {
      return modelsOf(await res.json())
    } catch {
      if (signal.aborted) throw new Error(CANCELLED_MESSAGE)
      throw new Error(`LLM Suite at ${url} did not answer the way an OpenAI-style server does.`)
    }
  }

  async function status(): Promise<PromptHelperStatus> {
    const s = deps.getSettings()
    const ac = new AbortController()
    const timer = setTimeout(() => ac.abort(), statusTimeoutMs)
    try {
      const models = await listModels(s.url, ac.signal)
      if (models.length === 0) return { state: 'no-model', models: [], message: NO_MODEL }
      const loaded = models.filter((m) => m.loaded && !m.cloud).length
      if (loaded === 0) return { state: 'no-model', models, message: NO_LOCAL_MODEL }
      return { state: 'running', models, message: `Running at ${s.url}, ${loaded} local ${loaded === 1 ? 'model' : 'models'} loaded.` }
    } catch (e) {
      const msg = ac.signal.aborted && (e as Error).message === CANCELLED_MESSAGE ? notRunning(s.url) : (e as Error).message
      return { state: 'not-running', models: [], message: msg }
    } finally {
      clearTimeout(timer)
    }
  }

  async function run(req: PromptHelperRequest): Promise<PromptHelperResult> {
    const s = deps.getSettings()
    if (running.has(req.id)) throw new Error('That request is already running.')
    const ac = new AbortController()
    running.set(req.id, ac)
    let timedOut = false
    const timer = setTimeout(() => {
      timedOut = true
      ac.abort()
    }, timeoutMs)
    try {
      let model = s.model.trim()
      if (!model) {
        let list: PromptHelperModel[]
        try {
          list = await listModels(s.url, ac.signal)
        } catch (e) {
          if (timedOut && (e as Error).message === CANCELLED_MESSAGE) throw new Error(TIMEOUT_MESSAGE)
          throw e
        }
        if (list.length === 0) throw new Error(NO_MODEL)
        // Never a cloud model unless the user picked it in Settings.
        const pick = defaultModel(list)
        if (!pick) throw new Error(NO_LOCAL_MODEL)
        model = pick
      }
      let res
      try {
        res = await doFetch(`${s.url}/v1/chat/completions`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model, messages: buildMessages(req), stream: false, temperature: req.action === 'variations' ? 0.9 : 0.7 }),
          signal: ac.signal,
          redirect: 'manual'
        })
      } catch {
        if (timedOut) throw new Error(TIMEOUT_MESSAGE)
        if (ac.signal.aborted) throw new Error(CANCELLED_MESSAGE)
        throw new Error(notRunning(s.url))
      }
      // Never follow a redirect: it would forward the prompt to a host the user did not configure.
      if (isRedirect(res.status)) throw new Error(REDIRECT_MESSAGE)
      if (!res.ok) {
        throw new Error(
          res.status === 404 || res.status === 400
            ? `LLM Suite could not use the model "${model}". Pick another one in Settings.`
            : `LLM Suite answered with an error (${res.status}).`
        )
      }
      let body: unknown
      try {
        body = await res.json()
      } catch {
        if (timedOut) throw new Error(TIMEOUT_MESSAGE)
        if (ac.signal.aborted) throw new Error(CANCELLED_MESSAGE)
        throw new Error('LLM Suite sent an answer that could not be read.')
      }
      const content = (body as { choices?: { message?: { content?: unknown } }[] })?.choices?.[0]?.message?.content
      if (typeof content !== 'string') throw new Error('LLM Suite sent an answer without text.')
      if (req.action === 'variations') {
        const prompts = parseVariations(content, req.count ?? 4)
        if (prompts.length === 0) throw new Error('LLM Suite sent no usable prompts. Try again.')
        return { prompts }
      }
      const one = cleanAnswer(content)
      if (!one) throw new Error('LLM Suite sent an empty answer. Try again.')
      return { prompts: [one] }
    } finally {
      clearTimeout(timer)
      running.delete(req.id)
    }
  }

  return {
    status,
    run,
    cancel(requestId) {
      running.get(requestId)?.abort()
    }
  }
}
