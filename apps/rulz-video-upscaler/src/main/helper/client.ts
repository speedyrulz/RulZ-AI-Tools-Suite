// Talks to a server that speaks as OpenAI's does: Ollama, LM Studio, RulZ LLM Suite, llama.cpp, OpenRouter and many others. It sends what
// it is given and nothing else, follows no redirect, and every failure becomes a sentence. Who may be asked at all is decided in helper.ts.
import { connect } from 'node:net'
import { COMMAND_NAMES } from '@shared/commands'
import type { HelperServer } from '@shared/helper'
import { UserError } from '../errors'
import { isRecord } from '../files'
import type { ChatMessage, ToolCall } from './memory'
import { cloudOf, type Address } from './place'
import type { Tool } from './tools'

export interface Target extends Address {
  /** As the person knows it. */
  name: string
  server: HelperServer
  isOllama: boolean
  isOpenRouter: boolean
  key: string | null
}

export interface ClientLimits {
  connectMs: number
  /** Nothing came. Long, because a program on this PC may be loading the model. */
  silentMs: number
}
const LIMITS: ClientLimits = { connectMs: 15_000, silentMs: 5 * 60_000 }

export interface ClientDeps {
  /** For a server on this PC or in the own network: past every proxy. */
  near: typeof fetch
  online: typeof fetch
  scrub: (text: string) => string
  limits?: Partial<ClientLimits>
}

/** Somebody ended it. Nothing has to be said about it. */
export class Ended extends Error {}
/** The talk did not fit into what the model takes at once. */
export class TooLong extends UserError {}
/** The server wants a break. `after`: seconds, when it said how long. */
export class TooMany extends UserError {
  constructor(
    message: string,
    readonly after: number | null
  ) {
    super(message)
  }
}

const MB = 1024 * 1024
/** Bytes of a whole answer. Each word of a model comes with about 200 bytes around it. */
const MAX_ANSWER = 8 * MB
const MAX_MODELS = 20 * MB
const MAX_ERROR = 64 * 1024
/** Letters a model may write before it is taken for one that does not stop. */
const MAX_TEXT = 60_000
const MAX_CALLS = 64
/** OpenRouter wants the credit for the longest possible answer, so it has to be told one. */
const MAX_TOKENS = 8192

export interface Answered {
  text: string
  calls: ToolCall[]
}

/** What may be shown of it: models put their thoughts between <think> and </think>, and some forget the first of the two. */
export function shown(raw: string): string {
  let text = raw.replace(/<(think|thinking)>[^]*?<\/\1>/gi, '')
  const end = [...text.matchAll(/<\/(?:think|thinking)>/gi)].at(-1)
  if (end) text = text.slice(end.index + end[0].length)
  text = text.replace(/<(?:think|thinking)>[^]*$/i, '')
  // Half of the sign, which the next piece completes.
  const half = /<\/?[a-z]*$/i.exec(text)
  if (half && ['<think>', '<thinking>', '</think>', '</thinking>'].some((sign) => sign.startsWith(half[0].toLowerCase()))) text = text.slice(0, half.index)
  return text.trim()
}

/** A model that was not made for tools writes its command as text. That is refused and not guessed at. */
function isCallAsText(text: string): boolean {
  const bare = text.replace(/^```\w*\s*/, '')
  if (/^<\|?(tool_call|function)/i.test(bare) || /^\[TOOL_CALLS\]/.test(bare)) return true
  const name = /^[[{][^]{0,80}?"(?:name|function|tool)"\s*:\s*"([\w-]+)"/.exec(bare)?.[1]?.replaceAll('_', '-')
  return name !== undefined && (COMMAND_NAMES as string[]).includes(name)
}

const OTHER_MODEL = 'Choose another model, one whose page says tools or function calling.'
const NO_TOOLS = `This model cannot use tools, and without them it cannot work the app. ${OTHER_MODEL}`
const NO_ROOM = 'The model had no room left for its answer. Press New talk, or load the model with a larger context: 8192 or more.'
const TOO_LONG = 'This is more than the model takes at once. Press New talk, or load the model with a larger context: 8192 or more.'

export class HelperClient {
  private readonly limits: ClientLimits

  constructor(private readonly d: ClientDeps) {
    this.limits = { ...LIMITS, ...d.limits }
  }

  // ---------- what is asked ----------

  /** The ids of the models, by name. OpenRouter says which of its models know tools; the others are left out then. */
  async models(t: Target, signal: AbortSignal): Promise<string[]> {
    return this.ask(t, 'GET', `${t.url}/models`, undefined, signal, this.limits.connectMs, async (body) => {
      const given = readJson(await body.all(MAX_MODELS))
      const list = Array.isArray(given) ? given : isRecord(given) ? (Array.isArray(given.data) ? given.data : given.models) : null
      if (!Array.isArray(list)) throw new UserError(`${t.name} gave no list of models. Look at the address: it mostly ends with /v1.`)
      const fits = (m: Record<string, unknown>): boolean => !Array.isArray(m.supported_parameters) || m.supported_parameters.includes('tools')
      // RulZ LLM Suite says of a model that it runs on a rented machine or at OpenRouter.
      const isHere = (m: Record<string, unknown>): boolean => t.place === 'online' || (!m.rental && !m.cloud)
      const elsewhere = t.isOllama && t.place !== 'online' ? await this.remoteOnes(t, signal) : []
      const ids = list.filter(isRecord).filter(fits).filter(isHere).flatMap((m) => [m.id ?? m.name].filter((id): id is string => typeof id === 'string' && id.length > 0 && id.length <= 300)).filter((id) => t.place === 'online' || (cloudOf(t.server, id) === null && !elsewhere.includes(id)))
      return [...new Set(ids)].sort((a, b) => a.localeCompare(b, 'en')).slice(0, 5000)
    })
  }

  /** `write` gets the whole text so far. */
  async chat(t: Target, model: string, messages: readonly ChatMessage[], tools: readonly Tool[], write: (text: string) => void, signal: AbortSignal): Promise<Answered> {
    const body = { model, messages, tools, stream: true, ...(t.isOpenRouter && { max_tokens: MAX_TOKENS }) }
    const answered = await this.ask(t, 'POST', `${t.url}/chat/completions`, body, signal, this.limits.silentMs, async (given) => {
      const reader = new Reply(t, this, write)
      for await (const line of given.lines(MAX_ANSWER)) if (reader.take(line)) break
      return reader.end()
    })
    const text = shown(answered.text)
    if (answered.calls.length === 0 && isCallAsText(text)) throw new UserError(`This model writes its commands as text, so the app cannot carry them out. ${OTHER_MODEL}`)
    return { text, calls: answered.calls }
  }

  /** The models in Ollama that run on its servers, whatever they are called here. What cannot be told now is asked before the first message. */
  private async remoteOnes(t: Target, signal: AbortSignal): Promise<string[]> {
    return this.ask(t, 'GET', `${t.url.replace(/\/v1$/, '')}/api/tags`, undefined, signal, this.limits.connectMs, async (body) => {
      const given = readJson(await body.all(MAX_MODELS))
      const all = isRecord(given) && Array.isArray(given.models) ? given.models.filter(isRecord) : []
      return all.filter(isRemote).flatMap((m) => [String(m.name), String(m.name).replace(/:latest$/, '')])
    }).catch((e: unknown) => {
      if (e instanceof Ended) throw e
      return []
    })
  }

  /** Whether Ollama passes the questions to this model on to its own servers. Nothing of the talk is in it. Another program than Ollama does not
   *  know the question, and then it is no. */
  async runsElsewhere(t: Target, model: string, signal: AbortSignal): Promise<boolean> {
    return this.ask(t, 'POST', `${t.url.replace(/\/v1$/, '')}/api/show`, { model }, signal, this.limits.connectMs, async (body) => isRemote(readJson(await body.all(MAX_MODELS)))).catch((e: unknown) => {
      // Without an answer from Ollama nobody knows it, so nothing is sent.
      if (e instanceof Ended || t.isOllama) throw e
      return false
    })
  }

  /** Asks Ollama to take the model out of the graphics memory. Nothing of the talk is in it. */
  async unload(t: Target, model: string, signal: AbortSignal): Promise<void> {
    await this.ask(t, 'POST', `${t.url.replace(/\/v1$/, '')}/api/generate`, { model, keep_alive: 0, stream: false }, signal, this.limits.connectMs, (body) => body.all(MB))
  }

  /** How much text Ollama lets the model take in at once, in tokens. It cuts off what is more without a word. null: the model is not loaded. */
  async context(t: Target, model: string, signal: AbortSignal): Promise<number | null> {
    return this.ask(t, 'GET', `${t.url.replace(/\/v1$/, '')}/api/ps`, undefined, signal, this.limits.connectMs, async (body) => {
      const given = readJson(await body.all(MB))
      const all = isRecord(given) && Array.isArray(given.models) ? given.models.filter(isRecord) : []
      const size = all.find((m) => [model, `${model}:latest`].includes(String(m.name)))?.context_length
      return typeof size === 'number' && size > 0 ? size : null
    })
  }

  // ---------- how ----------

  private async ask<T>(t: Target, method: 'GET' | 'POST', url: string, body: unknown, outer: AbortSignal, firstMs: number, use: (body: Body) => Promise<T>): Promise<T> {
    if (outer.aborted) throw new Ended()
    const inner = new AbortController()
    const end = (): void => inner.abort(new Ended())
    outer.addEventListener('abort', end, { once: true })
    let timer: NodeJS.Timeout | undefined
    const within = (ms: number, why: string): void => {
      clearTimeout(timer)
      timer = setTimeout(() => inner.abort(new UserError(why)), ms)
    }
    let given: Body | null = null
    try {
      if (t.place !== 'online') {
        // A program that is still loading its model gives no sign, and a PC that is not there gives none either. This tells them apart.
        within(this.limits.connectMs, notThere(t))
        await orAborted(reach(t, inner.signal), inner.signal)
      }
      within(firstMs, firstMs === this.limits.connectMs ? notThere(t) : silent(t))
      const response = await orAborted(
        (t.place === 'online' ? this.d.online : this.d.near)(url, {
          method,
          // Electron refuses any redirect with this, and Node answers with it: it is refused below.
          redirect: 'manual',
          credentials: 'omit',
          cache: 'no-store',
          referrerPolicy: 'no-referrer',
          signal: inner.signal,
          headers: { accept: 'application/json, text/event-stream', ...(body !== undefined && { 'content-type': 'application/json' }), ...(t.key && { authorization: `Bearer ${t.key}` }), ...(t.place !== 'online' && NOT_ELSEWHERE) },
          ...(body !== undefined && { body: JSON.stringify(body) })
        }),
        inner.signal
      )
      given = new Body(response, inner.signal, () => within(response.ok ? firstMs : this.limits.connectMs, silent(t)))
      if (response.type === 'opaqueredirect' || (response.status >= 300 && response.status < 400)) throw new UserError(redirected(t))
      if (!response.ok) throw this.failure(t, response.status, await given.all(MAX_ERROR, true).catch(() => ''), response.headers.get('retry-after'))
      return await use(given)
    } catch (e) {
      if (inner.signal.aborted) throw inner.signal.reason
      if (e instanceof UserError) throw e
      throw new UserError(given ? `${t.name} broke off in the middle of its answer. Try again.` : notReached(t, e))
    } finally {
      clearTimeout(timer)
      outer.removeEventListener('abort', end)
      given?.close()
    }
  }

  /** The sentence for what a server refused. */
  failure(t: Target, status: number, text: string, after: string | null = null): UserError {
    const given = readJson(text)
    const error = isRecord(given) ? (given.error ?? given) : given
    const message = typeof error === 'string' ? error : isRecord(error) ? [error.message, error.detail].find((m) => typeof m === 'string' && m) : undefined
    // The server behind OpenRouter says more than OpenRouter does.
    const all = `${typeof message === 'string' ? message : ''} ${text.slice(0, 4000)}`
    if (status === 402 || /insufficient_quota|insufficient (credit|balance|fund)/i.test(all)) return new UserError(`There is no credit left at ${t.name}, or not enough for this model. Look at your account there.`)
    if (/context.{0,20}(length|size|window|limit|overflow)|(exceed|larger|greater|longer).{0,60}\bcontext|too many tokens|prompt is too long|\bn_(ctx|keep)\b/i.test(all)) return new TooLong(TOO_LONG)
    if (/(support|enable|require|param|allow).{0,60}\btools?\b|\btools?\b.{0,60}(support|requires|not enabled|not available)|function calling|--jinja/i.test(all)) return new UserError(NO_TOOLS)
    if (status === 401 || (status === 403 && /key|auth|token|credential/i.test(all))) return new UserError(t.key ? `${t.name} did not accept the key. Look whether it was copied whole and still counts.` : `${t.name} wants a key. Put it in where you chose the server.`)
    if (status === 413) return new TooLong(TOO_LONG)
    if (status === 429) return new TooMany(`${t.name} got too many requests and wants a break. Try again in a minute, or choose another model.`, after !== null && /^\d+$/.test(after) ? Number(after) : null)
    if (/model.{0,120}(not found|not exist|not available|not loaded|unknown)|(unknown|invalid|no such|not a valid) model|not a valid model|no models? (is |are )?loaded|no endpoints found/i.test(all)) return new UserError(`${t.name} does not have this model, or it is not loaded there. Look for the models again and choose one.`)
    if (status === 404 || status === 405) return new UserError(`${t.name} does not know this address. Look at it: it mostly ends with /v1.`)
    const own = typeof message === 'string' ? this.d.scrub(message).replace(/\s+/g, ' ').trim().slice(0, 200) : ''
    return new UserError(`${t.name} could not answer.${own ? ` It said: ${own}` : ` Its error has the number ${status}.`}`)
  }
}

/** RulZ LLM Suite refuses with this what would leave the PC it runs on, for a rented machine or for OpenRouter. Others pass over it. */
const NOT_ELSEWHERE = { 'x-rulz-rental': 'deny' }
const isRemote = (m: unknown): boolean => isRecord(m) && Boolean(m.remote_host || m.remote_model)
const hostOf = (t: Target): string => new URL(t.url).host
const notThere = (t: Target): string =>
  t.place === 'pc' ? `${t.name} does not answer at ${hostOf(t)}. Start it on this PC, then try again.` : t.place === 'network' ? `${t.name} does not answer at ${hostOf(t)}. Look whether the PC is on, and whether the program there lets others in.` : `${t.name} does not answer. Look at your internet connection, then try again.`
const silent = (t: Target): string => `${t.name} said nothing for a long time, so the app stopped waiting. Look there what it is doing, then try again.`
const redirected = (t: Target): string => `${t.name} sends the app on to another address. The app does not follow, so that nothing goes to somebody you did not choose. Put in the right address yourself.`

/** All that an error and its causes say. */
function wordsOf(e: unknown): string {
  const words: string[] = []
  for (let at = e, n = 0; at && n < 5; at = (at as Error).cause, n++) words.push(String((at as NodeJS.ErrnoException).code ?? ''), String((at as Error).message ?? at))
  return words.join(' ')
}

function notReached(t: Target, e: unknown): string {
  const words = wordsOf(e)
  if (/redirect/i.test(words)) return redirected(t)
  if (/CERT|SSL|TLS/i.test(words)) return `The app cannot be sure that it talks to ${t.name}: its certificate is not trusted on this PC.`
  if (/UNSAFE_PORT|bad port/i.test(words)) return 'This port belongs to another kind of program. Look at the address.'
  return notThere(t)
}

function readJson(text: string): unknown {
  try {
    return JSON.parse(text.replace(/^\uFEFF/, '')) as unknown
  } catch {
    return null
  }
}

/** Ends with the signal, whatever the promise does. */
function orAborted<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((done, failed) => {
    const end = (): void => failed(signal.reason)
    if (signal.aborted) end()
    signal.addEventListener('abort', end, { once: true })
    void work.then(done, failed).finally(() => signal.removeEventListener('abort', end))
  })
}

/** Whether somebody listens there. */
function reach(t: Target, signal: AbortSignal): Promise<void> {
  const u = new URL(t.url)
  return new Promise((done, failed) => {
    const socket = connect({ host: u.hostname.replace(/^\[|\]$/g, ''), port: Number(u.port) || (u.protocol === 'https:' ? 443 : 80) })
    const end = (run: () => void) => (): void => {
      signal.removeEventListener('abort', gone)
      socket.destroy()
      run()
    }
    const gone = end(() => failed(new Ended()))
    signal.addEventListener('abort', gone, { once: true })
    socket.once('connect', end(done))
    socket.once('error', (e) => end(() => failed(e))())
  })
}

/** The answer of a server, read no further than it may be long. */
class Body {
  private readonly reader: ReadableStreamDefaultReader<Uint8Array> | undefined
  private readonly decoder = new TextDecoder()

  constructor(
    response: Response,
    private readonly signal: AbortSignal,
    private readonly alive: () => void
  ) {
    this.reader = response.body?.getReader() as ReadableStreamDefaultReader<Uint8Array> | undefined
  }

  private async *pieces(most: number, cut: boolean): AsyncGenerator<string> {
    if (!this.reader) return
    for (let size = 0; ; ) {
      this.alive()
      const { done, value } = await orAborted(this.reader.read(), this.signal)
      if (done) return
      size += value.byteLength
      if (size > most && cut) return
      if (size > most) throw new UserError('The answer was far too long, so the app did not read it to the end. Try again, or choose another model.')
      yield this.decoder.decode(value, { stream: true })
    }
  }

  /** `cut`: too long is no mistake. */
  async all(most: number, cut = false): Promise<string> {
    let text = ''
    for await (const piece of this.pieces(most, cut)) text += piece
    return text
  }

  async *lines(most: number): AsyncGenerator<string> {
    let rest = ''
    for await (const piece of this.pieces(most, false)) {
      // Only the new piece can hold the end of a line.
      if (!/[\r\n]/.test(piece)) {
        rest += piece
        continue
      }
      const lines = (rest + piece).split(/\r?\n/)
      rest = lines.pop() ?? ''
      yield* lines
    }
    if (rest) yield rest
  }

  close(): void {
    void this.reader?.cancel().catch(() => undefined)
  }
}

/** Puts an answer together: one that comes in pieces (`data: {...}` lines), and one that comes as a whole. */
class Reply {
  private text = ''
  private readonly slots: { index: unknown; id: string; name: string; args: string }[] = []
  private plain = ''
  private streams = false
  private finished = false
  /** It was cut off, because it may not write or take in more. */
  private full = false

  constructor(
    private readonly t: Target,
    private readonly client: Pick<HelperClient, 'failure'>,
    private readonly write: (text: string) => void
  ) {}

  /** True when that was all. */
  take(line: string): boolean {
    if (!line.startsWith('data:')) {
      if (!this.streams) this.plain += `${line}\n`
      return false
    }
    this.streams = true
    const data = line.slice(5).trim()
    if (data === '[DONE]') return (this.finished = true)
    this.read(readJson(data), data)
    return this.finished
  }

  end(): Answered {
    if (!this.streams) {
      const given = readJson(this.plain)
      if (!isRecord(given)) throw new UserError(`${this.t.name} gave an answer that the app cannot read. Look at the address: it mostly ends with /v1.`)
      this.read(given, this.plain)
      if (!Array.isArray(given.choices) || given.choices.length === 0) throw new UserError(`${this.t.name} gave an answer without words.`)
      this.finished = true
    }
    // Half an answer may be half a command.
    if (!this.finished) throw new UserError(`${this.t.name} broke off in the middle of its answer. Try again.`)
    // Then the last command is half a command, or the model only thought.
    if (this.full && (this.slots.length > 0 ? readJson(this.slots.at(-1)!.args || '{}') === null : !shown(this.text))) throw new TooLong(NO_ROOM)
    const ids = new Set<string>()
    const calls = this.slots
      .filter((s) => s.name)
      .map(({ id, name, args }, i) => {
        const own = id && id.length <= 200 && !ids.has(id) ? id : `call_${Date.now().toString(36)}${i}`
        ids.add(own)
        return { id: own, name, args }
      })
    return { text: this.text, calls }
  }

  private read(given: unknown, raw: string): void {
    if (!isRecord(given)) return
    if (given.error) throw this.client.failure(this.t, 200, raw)
    const choice: unknown = Array.isArray(given.choices) ? given.choices[0] : null
    if (!isRecord(choice)) return
    if (choice.error) throw this.client.failure(this.t, 200, JSON.stringify({ error: choice.error }))
    if (choice.finish_reason) this.finished = true
    if (choice.finish_reason === 'length') this.full = true
    const part = isRecord(choice.delta) ? choice.delta : choice.message
    if (!isRecord(part)) return
    const words = typeof part.content === 'string' ? part.content : Array.isArray(part.content) ? part.content.map((p) => (isRecord(p) && typeof p.text === 'string' ? p.text : '')).join('') : ''
    if (words) {
      this.text += words
      if (this.text.length > MAX_TEXT) throw new UserError('The model did not stop writing, so the app ended it. Try again, or choose another model.')
      this.write(shown(this.text))
    }
    for (const call of Array.isArray(part.tool_calls) ? part.tool_calls : []) if (isRecord(call)) this.takeCall(call)
  }

  /** The first piece of a call has its name, the later ones more of its values. Not every server counts them, and some give all the same number. */
  private takeCall(call: Record<string, unknown>): void {
    const f = isRecord(call.function) ? call.function : {}
    const id = typeof call.id === 'string' ? call.id : ''
    const name = typeof f.name === 'string' ? f.name : ''
    const last = this.slots.at(-1)
    const same = call.index === undefined ? last : this.slots.findLast((s) => s.index === call.index)
    const more = typeof f.arguments === 'string' ? f.arguments : isRecord(f.arguments) ? JSON.stringify(f.arguments) : ''
    const isNew = !same || (name !== '' && same.name !== '' && (id !== '' ? id !== same.id : more !== '' && readJson(same.args) !== null))
    const slot = isNew ? { index: call.index, id, name: '', args: '' } : same
    if (isNew) this.slots.push(slot)
    if (this.slots.length > MAX_CALLS) throw new UserError('The model wanted to do far too much at once, so nothing of it was done. Ask for less, or choose another model.')
    slot.id ||= id
    slot.name ||= name
    slot.args += more
    if (slot.args.length > MAX_TEXT) throw new UserError('The model did not stop writing, so the app ended it. Try again, or choose another model.')
  }
}
