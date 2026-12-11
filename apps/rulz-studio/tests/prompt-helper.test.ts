import { describe, expect, it } from 'vitest'
import { buildMessages, cleanAnswer, createPromptHelper, parseVariations, type FetchLike } from '../src/main/promptHelper'
import type { PromptHelperRequest } from '../src/shared/types'

const URL = 'http://127.0.0.1:1234'

interface Seen {
  url: string
  method?: string
  body?: Record<string, unknown>
}

/** A fake LLM Suite: routes by path, records what was asked. */
function fakeSuite(
  o: {
    models?: string[]
    /** Raw /v1/models entries (state, cloud), used instead of `models`. */
    entries?: unknown[]
    down?: boolean
    chat?: (body: Record<string, unknown>) => unknown
    chatStatus?: number
    hang?: boolean
    /** Status of the /v1/models answer (default 200) and of the chat answer, when a redirect is wanted. */
    modelsStatus?: number
    redirectChat?: boolean
    /** /v1/models headers come at once but the body never ends (until aborted). */
    modelsBodyHangs?: boolean
  } = {}
) {
  const seen: Seen[] = []
  const redirects: (string | undefined)[] = []
  const f: FetchLike = (url, init) => {
    seen.push({ url, method: init?.method, body: init?.body ? (JSON.parse(init.body) as Record<string, unknown>) : undefined })
    redirects.push(init?.redirect)
    if (o.down) return Promise.reject(new TypeError('fetch failed'))
    const reply = (status: number, body: unknown) => Promise.resolve({ ok: status >= 200 && status < 300, status, json: async () => body })
    if (url.endsWith('/v1/models')) {
      if (o.modelsStatus) return reply(o.modelsStatus, {})
      if (o.modelsBodyHangs) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: () => new Promise((_res, rej) => init?.signal?.addEventListener('abort', () => rej(new Error('aborted'))))
        })
      }
      return reply(200, { data: o.entries ?? (o.models ?? ['model-a', 'model-b']).map((id) => ({ id, state: 'loaded' })) })
    }
    if (o.redirectChat) return reply(307, {})
    if (o.hang) {
      return new Promise((_res, rej) => {
        init?.signal?.addEventListener('abort', () => rej(new Error('aborted')))
      })
    }
    const body = JSON.parse(init!.body!) as Record<string, unknown>
    return reply(o.chatStatus ?? 200, { choices: [{ message: { content: o.chat ? o.chat(body) : 'an answer' } }] })
  }
  return { f, seen, redirects }
}

/** A list shaped like the real LLM Suite's: the first entry is a local model that is not loaded, then loaded cloud
 *  ones (OpenRouter, with a `cloud` object), then a loaded local model. */
const REAL_LIST = [
  { id: 'local-26b', state: 'not-loaded' },
  { id: 'openrouter/vendor/free-a', state: 'loaded', cloud: { provider: 'openrouter', free: true } },
  { id: 'openrouter/vendor/paid-b', state: 'loaded', cloud: { provider: 'openrouter', free: false } },
  { id: 'local-8b', state: 'loaded' }
]

const req = (over: Partial<PromptHelperRequest> = {}): PromptHelperRequest => ({ id: 'r1', action: 'expand', prompt: 'a cat', kind: 'image', ...over })
const helper = (f: FetchLike, settings = { url: URL, model: '' }, extra: { timeoutMs?: number } = {}) =>
  createPromptHelper({ getSettings: () => settings, fetch: f, ...extra })

describe('cleanAnswer', () => {
  it('strips wrapping quotes, think blocks, lead-ins and code fences', () => {
    expect(cleanAnswer('"A cat on a roof."')).toBe('A cat on a roof.')
    expect(cleanAnswer('“A cat on a roof.”')).toBe('A cat on a roof.')
    expect(cleanAnswer('<think>hmm, what to write\nmore</think>\nA cat on a roof.')).toBe('A cat on a roof.')
    expect(cleanAnswer('<think>only thoughts</think>')).toBe('')
    expect(cleanAnswer('Here is the expanded prompt:\n\nA cat on a roof at dusk.')).toBe('A cat on a roof at dusk.')
    expect(cleanAnswer("Here's a rewritten version:\n\"A cat on a roof.\"")).toBe('A cat on a roof.')
    expect(cleanAnswer('Sure! Here is your prompt:\nA cat.')).toBe('A cat.')
    expect(cleanAnswer('Prompt: A cat on a roof.')).toBe('A cat on a roof.')
    expect(cleanAnswer('```\nA cat on a roof.\n```')).toBe('A cat on a roof.')
    expect(cleanAnswer('  \n A cat on a roof. \n ')).toBe('A cat on a roof.')
  })
  it('keeps quotes that belong to the text and plain prompts as they are', () => {
    expect(cleanAnswer('A sign that says "OPEN" above the door')).toBe('A sign that says "OPEN" above the door')
    expect(cleanAnswer('A cat, "tabby", on a roof')).toBe('A cat, "tabby", on a roof')
    expect(cleanAnswer('Here comes the sun over a field')).toBe('Here comes the sun over a field')
    expect(cleanAnswer('')).toBe('')
  })
})

describe('parseVariations', () => {
  it('takes one prompt per line, without numbers, bullets, quotes or a lead-in', () => {
    const raw = 'Here are 3 variations:\n1. "A cat on a roof"\n2) A cat in the rain\n- A cat by a window\n\n'
    expect(parseVariations(raw, 4)).toEqual(['A cat on a roof', 'A cat in the rain', 'A cat by a window'])
  })
  it('drops duplicates and keeps at most the count asked for', () => {
    expect(parseVariations('a\na\nb\nc\nd', 3)).toEqual(['a', 'b', 'c'])
    expect(parseVariations('<think>x</think>\nVariation 1: one\nVariation 2: two', 8)).toEqual(['one', 'two'])
    expect(parseVariations('', 4)).toEqual([])
  })
})

describe('buildMessages', () => {
  it('puts the style note and the video wording in, and the prompt as the user message', () => {
    const m = buildMessages(req({ action: 'rewrite', style: 'likes long sentences', kind: 'video' }))
    expect(m[0].role).toBe('system')
    expect(m[0].content).toContain('likes long sentences')
    expect(m[0].content).toContain('video clip')
    expect(m[0].content).toContain('what can be heard')
    expect(m[1]).toEqual({ role: 'user', content: 'a cat' })
    expect(buildMessages(req({ action: 'variations', count: 5 }))[0].content).toContain('exactly 5')
  })
})

describe('prompt helper client', () => {
  it('reports running with the models LLM Suite lists', async () => {
    const { f, seen } = fakeSuite()
    const s = await helper(f).status()
    expect(s.state).toBe('running')
    expect(s.models).toEqual([
      { id: 'model-a', loaded: true, cloud: false },
      { id: 'model-b', loaded: true, cloud: false }
    ])
    expect(s.message).toBe('Running at http://127.0.0.1:1234, 2 local models loaded.')
    expect(seen).toEqual([{ url: `${URL}/v1/models`, method: 'GET', body: undefined }])
  })
  it('counts only loaded local models, and flags cloud ones', async () => {
    const s = await helper(fakeSuite({ entries: REAL_LIST }).f).status()
    expect(s.state).toBe('running')
    expect(s.message).toBe('Running at http://127.0.0.1:1234, 1 local model loaded.')
    expect(s.models.map((m) => [m.id, m.loaded, m.cloud])).toEqual([
      ['local-26b', false, false],
      ['openrouter/vendor/free-a', true, true],
      ['openrouter/vendor/paid-b', true, true],
      ['local-8b', true, false]
    ])
  })
  it('says there is no local model loaded when only cloud or unloaded ones are listed', async () => {
    const entries = REAL_LIST.filter((m) => m.id !== 'local-8b')
    const s = await helper(fakeSuite({ entries }).f).status()
    expect(s.state).toBe('no-model')
    expect(s.message).toBe('LLM Suite has no local model loaded. Load one in LLM Suite, or pick a model in Settings.')
  })
  it('never picks a cloud model or an unloaded one by itself', async () => {
    const { f, seen } = fakeSuite({ entries: REAL_LIST })
    await helper(f).run(req())
    expect(seen[1].body?.model).toBe('local-8b')
    const onlyCloud = fakeSuite({ entries: REAL_LIST.slice(0, 3) })
    await expect(helper(onlyCloud.f).run(req())).rejects.toThrow(
      'LLM Suite has no local model loaded. Load one in LLM Suite, or pick a model in Settings.'
    )
    expect(onlyCloud.seen.map((s) => s.url)).toEqual([`${URL}/v1/models`]) // no chat request, so nothing left the PC
  })
  it('uses a cloud model only when it is picked in Settings', async () => {
    const { f, seen } = fakeSuite({ entries: REAL_LIST })
    await helper(f, { url: URL, model: 'openrouter/vendor/free-a' }).run(req())
    expect(seen).toHaveLength(1)
    expect(seen[0].body?.model).toBe('openrouter/vendor/free-a')
  })
  it('refuses a redirect on the model list and on the chat request, and asks with redirect manual', async () => {
    const a = fakeSuite({ modelsStatus: 307 })
    expect((await helper(a.f).status()).message).toContain('redirect')
    await expect(helper(a.f).run(req())).rejects.toThrow('redirect to another address')
    expect(a.redirects.every((r) => r === 'manual')).toBe(true)
    const b = fakeSuite({ redirectChat: true })
    await expect(helper(b.f, { url: URL, model: 'm' }).run(req())).rejects.toThrow('redirect to another address')
    expect(b.redirects).toEqual(['manual'])
  })
  it('a cancel or timeout while the model list body is read is not a malformed answer', async () => {
    const a = fakeSuite({ modelsBodyHangs: true })
    const h = helper(a.f)
    const p = h.run(req({ id: 'body-cancel' })).catch((e: Error) => e.message)
    await new Promise((r) => setTimeout(r, 5))
    h.cancel('body-cancel')
    expect(await p).toBe('Cancelled.')
    await expect(helper(fakeSuite({ modelsBodyHangs: true }).f, { url: URL, model: '' }, { timeoutMs: 30 }).run(req())).rejects.toThrow('took longer than 2 minutes')
    const s = await createPromptHelper({ getSettings: () => ({ url: URL, model: '' }), fetch: fakeSuite({ modelsBodyHangs: true }).f, statusTimeoutMs: 30 }).status()
    expect(s.state).toBe('not-running')
    expect(s.message).not.toContain('OpenAI-style')
  })
  it('reports not running when nothing answers, and no model when the list is empty', async () => {
    expect((await helper(fakeSuite({ down: true }).f).status())).toEqual({
      state: 'not-running',
      models: [],
      message: 'LLM Suite is not running at http://127.0.0.1:1234. Start it and share a model in its Developer tab.'
    })
    const none = await helper(fakeSuite({ models: [] }).f).status()
    expect(none.state).toBe('no-model')
    expect(none.message).toBe('LLM Suite has no model shared. Share one in its Developer tab.')
  })
  it('asks only the configured address, non-streaming, with the first model when none is chosen', async () => {
    const { f, seen } = fakeSuite({ chat: () => '"A cat on a roof at dusk."' })
    const out = await helper(f, { url: 'http://localhost:4321', model: '' }).run(req())
    expect(out).toEqual({ prompts: ['A cat on a roof at dusk.'] })
    expect(seen.map((s) => s.url)).toEqual(['http://localhost:4321/v1/models', 'http://localhost:4321/v1/chat/completions'])
    expect(seen[1].method).toBe('POST')
    expect(seen[1].body).toMatchObject({ model: 'model-a', stream: false })
  })
  it('uses the chosen model without asking for the list', async () => {
    const { f, seen } = fakeSuite()
    await helper(f, { url: URL, model: 'model-b' }).run(req({ action: 'rewrite' }))
    expect(seen).toHaveLength(1)
    expect(seen[0].body?.model).toBe('model-b')
  })
  it('returns the variations as a list', async () => {
    const { f } = fakeSuite({ chat: () => '1. one\n2. two\n3. three' })
    expect(await helper(f).run(req({ action: 'variations', count: 2 }))).toEqual({ prompts: ['one', 'two'] })
  })
  it('says LLM Suite is not running, or has no model, in one sentence', async () => {
    await expect(helper(fakeSuite({ down: true }).f).run(req())).rejects.toThrow(
      'LLM Suite is not running at http://127.0.0.1:1234. Start it and share a model in its Developer tab.'
    )
    await expect(helper(fakeSuite({ models: [] }).f).run(req())).rejects.toThrow('LLM Suite has no model shared. Share one in its Developer tab.')
    await expect(helper(fakeSuite({ chatStatus: 404 }).f, { url: URL, model: 'gone' }).run(req())).rejects.toThrow('could not use the model "gone"')
    await expect(helper(fakeSuite({ chatStatus: 500 }).f).run(req())).rejects.toThrow('answered with an error (500)')
  })
  it('refuses an answer with no text, or only thinking', async () => {
    await expect(helper(fakeSuite({ chat: () => '<think>x</think>' }).f).run(req())).rejects.toThrow('empty answer')
    await expect(helper(fakeSuite({ chat: () => 42 }).f).run(req())).rejects.toThrow('without text')
  })
  it('gives up after the timeout with a plain sentence', async () => {
    const { f } = fakeSuite({ hang: true })
    await expect(helper(f, { url: URL, model: 'm' }, { timeoutMs: 30 }).run(req())).rejects.toThrow('took longer than 2 minutes')
  })
  it('cancels a running request', async () => {
    const { f } = fakeSuite({ hang: true })
    const h = helper(f, { url: URL, model: 'm' })
    const p = h.run(req({ id: 'cancel-me' }))
    const caught = p.catch((e: Error) => e.message)
    await new Promise((r) => setTimeout(r, 5))
    h.cancel('cancel-me')
    expect(await caught).toBe('Cancelled.')
    // the id can be used again afterwards
    const again = helper(fakeSuite().f, { url: URL, model: 'm' })
    expect((await again.run(req({ id: 'cancel-me' }))).prompts).toHaveLength(1)
  })
})
