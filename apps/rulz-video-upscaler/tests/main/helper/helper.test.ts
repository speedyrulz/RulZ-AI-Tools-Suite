// The helper through the whole app, with a real server in place of the model. The window is a stand-in that does to the project what the
// real one does, with the real one's own code.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { HelperEntry, HelperState } from '@shared/helper'
import { NO_TAOMATE, type Project } from '@shared/types'
import { Refused, STEPS, viewOf } from '../../../src/renderer/src/lib/perform'
import { LANGUAGE } from '../../../src/main/helper/memory'
import { PROMPT } from '../../../src/main/helper/prompt'
import { clip, put, startApp, until, type TestApp, type TestAppOptions } from '../helpers'
import { calls, fakeModel, lines, says, sends, storage, thinks, wait, type FakeModel, type Reply } from './fakeModel'

vi.mock('../../../src/main/files', async (load) => ({ ...(await load<typeof import('../../../src/main/files')>()), freeBytes: async () => 500e9 }))

const HERE = { state: 'ready', missing: [], hdr: [], taomate: [] }
const KEY = 'sk-or-v1-0123456789abcdef'
const PNG = Buffer.from('89504e470d0a1a0a0000000049454e44ae426082', 'hex')
const LIMITS = { connectMs: 1500, silentMs: 3000, writeMs: 5, breakMs: 5 }

/** Does what the real window does with a command, one step of Undo for each change. */
function realWindow(a: TestApp): void {
  const [undo, redo]: { n: number; was: Project }[][] = [[], []]
  let count = 0
  a.window.does = async ({ cmd, args }) => {
    const app = a.state()
    if (!app.source) return { ok: false, message: 'No video or picture is open. Open one first.' }
    const scene = { app, project: app.source.project, info: app.source.info, frame: 30 }
    try {
      let said: string | undefined
      if (cmd === 'undo' || cmd === 'redo') {
        const [from, to] = cmd === 'undo' ? [undo, redo] : [redo, undo]
        const other = from.pop()
        said = other ? `${cmd} was done.` : `Nothing changed: there is nothing to ${cmd}.`
        if (other) {
          to.push({ n: other.n, was: scene.project })
          await a.call('saveProject', other.was)
        }
      } else if (cmd !== 'show') {
        const step = STEPS[cmd]!(scene, args)
        said = step.said
        if (step.project !== scene.project) {
          undo.push({ n: ++count, was: scene.project })
          await a.call('saveProject', step.project)
        }
      }
      const now = a.state()
      return { ok: true, value: { ...(said && { said }), ...viewOf({ ...scene, app: now, project: now.source!.project }, undo.length > 0, redo.length > 0, undo.at(-1)?.n ?? null) } }
    } catch (e) {
      if (e instanceof Refused) return { ok: false, message: e.message }
      throw e
    }
  }
}

const state = (a: TestApp): HelperState => a.state().helper
const quiet = (a: TestApp): Promise<unknown> => until(() => state(a).busy === null)
const card = (a: TestApp): Promise<NonNullable<HelperState['card']>> => until(() => state(a).card)
const UNCHANGED = 'Nothing was changed.'
/** Without the one behind every answer that changed nothing. */
const notes = (a: TestApp): string[] => state(a).talk.flatMap((e) => (e.kind === 'note' && e.text !== UNCHANGED ? [e.text] : []))
/** The last words of the model. */
const answered = (a: TestApp): HelperEntry | undefined => state(a).talk.findLast((e) => e.kind !== 'note')
const steps = (a: TestApp): Extract<HelperEntry, { kind: 'step' }>[] => state(a).talk.filter((e) => e.kind === 'step')
/** What the model was told about its last commands. */
const answers = (m: FakeModel, ask = -1): any[] => m.chats().at(ask)!.body.messages.filter((x: any) => x.role === 'tool').map((x: any) => JSON.parse(x.content))

async function say(a: TestApp, text: string): Promise<void> {
  expect(await a.call('helperSend', text)).toEqual({ ok: true, value: null })
  await quiet(a)
}

/** An app with an open video and a model on this PC. */
async function talking(replies: Reply[] = [], o: TestAppOptions & { server?: string; shares?: boolean; closed?: boolean } = {}): Promise<{ a: TestApp; m: FakeModel }> {
  const m = await fakeModel(...replies)
  const a = await startApp({ ...o, how: { models: HERE, ...o.how }, deps: { nearFetch: fetch, safeStorage: storage, helperLimits: LIMITS, ...o.deps } })
  realWindow(a)
  if (!o.closed) expect((await a.command('open', { path: clip(a.root, 'Anna at home.mp4') })).message).toBeUndefined()
  expect(await a.call('helperSetup', { server: o.server ?? 'other', url: m.url, model: 'small', sharesCard: o.shares ?? false })).toEqual({ ok: true, value: null })
  a.toWindow.length = 0
  return { a, m }
}

describe('setting it up', () => {
  it('is off at first, and nothing is sent', async () => {
    const a = await startApp()
    expect(state(a)).toEqual({ setup: { server: null, url: '', model: '', sharesCard: false, agreed: null }, place: null, hasKey: false, models: null, looking: false, busy: null, talk: [], card: null, problem: { text: expect.stringMatching(/Choose first/), fix: 'setup' } })
    expect((await a.call('helperSend', 'Hello')).message).toMatch(/Choose first/)
    expect((await a.call('helperModels')).message).toMatch(/server first/)
    expect(state(a).talk).toEqual([])
  })

  it('finds the models, and keeps what was chosen', async () => {
    const { a, m } = await talking()
    expect(m.asks).toEqual([])
    expect(state(a)).toMatchObject({ place: 'pc', models: null, problem: null })
    expect((await a.call('helperModels')).ok).toBe(true)
    expect(state(a)).toMatchObject({ models: ['big', 'small'], looking: false })
    expect(m.asks.map((q) => [q.method, q.path, q.text])).toEqual([['GET', '/v1/models', '']])
    m.models = sends(200, { data: [{ id: 'with', supported_parameters: ['tools'] }, { id: 'without', supported_parameters: [] }] })
    await a.call('helperModels')
    expect(state(a).models).toEqual(['with'])
    m.models = sends(200, { data: [] })
    expect((await a.call('helperModels')).message).toMatch(/no model that can be used/)
    m.models = sends(200, '<html>')
    expect((await a.call('helperModels')).message).toMatch(/ends with \/v1/)
    await a.app.shutdown()
    const again = await startApp({ root: a.root })
    expect(state(again)).toMatchObject({ setup: { server: 'other', url: m.url, model: 'small', sharesCard: false }, models: null, talk: [] })
  })

  it('refuses what does not belong in a call', async () => {
    const { a, m } = await talking()
    for (const [name, ...args] of [['helperSetup', null], ['helperSetup', { agreed: m.origin }], ['helperSetup', { url: 'http://example.com/v1' }], ['helperKey', 5], ['helperKey'], ['helperAgree', m.origin], ['helperAgree', 5], ['helperSend', ''], ['helperSend', 5], ['helperSend', 'x'.repeat(4001)], ['helperAnswer', 1, true], ['helperAnswer', '1', true], ['helperAnswer', 1, 'yes']] as [string, ...unknown[]][])
      expect((await a.call(name, ...args)).ok, name + JSON.stringify(args)).toBe(false)
    expect(m.asks).toEqual([])
  })

  it('needs an agreement for a server online, for that server only, and looks at it before every request', async () => {
    const online = vi.fn(async (_url: unknown, _init: unknown) => new Response(JSON.stringify({ data: [{ id: 'm' }] }), { headers: { 'content-type': 'application/json' } }))
    const a = await startApp({ deps: { fetch: online as unknown as typeof fetch, safeStorage: storage, helperLimits: LIMITS } })
    await a.call('helperSetup', { server: 'openrouter' })
    await a.call('helperSetup', { model: 'm' })
    expect(state(a)).toMatchObject({ place: 'online', setup: { url: 'https://openrouter.ai/api/v1' }, problem: { fix: 'agree', text: expect.stringContaining('openrouter.ai') } })
    for (const call of [['helperSend', 'Hello'], ['helperModels']]) expect((await a.call(...(call as [string]))).message).toMatch(/gree/)
    for (const other of ['https://example.com', 'https://openrouter.ai/', 'http://openrouter.ai', null]) expect((await a.call('helperAgree', other)).ok).toBe(false)
    expect(online).not.toHaveBeenCalled()

    expect((await a.call('helperAgree', 'https://openrouter.ai')).ok).toBe(true)
    expect(state(a)).toMatchObject({ setup: { agreed: 'https://openrouter.ai' }, problem: { fix: 'key' } })
    await a.call('helperKey', KEY)
    expect(state(a)).toMatchObject({ hasKey: true, problem: null })
    await a.call('helperModels')
    expect(online.mock.calls[0]).toMatchObject(['https://openrouter.ai/api/v1/models', { redirect: 'manual', credentials: 'omit', headers: { authorization: `Bearer ${KEY}` } }])

    // Another one asks again, and does not get the key.
    await a.call('helperSetup', { server: 'other', url: 'https://example.com/v1', model: 'm' })
    expect(state(a)).toMatchObject({ hasKey: false, models: null, problem: { fix: 'agree' } })
    expect((await a.call('helperSend', 'Hello')).ok).toBe(false)
    expect(online).toHaveBeenCalledTimes(1)
    await a.call('helperAgree', 'https://example.com')
    await a.call('helperModels')
    expect(JSON.stringify(online.mock.calls[1])).not.toMatch(/authorization|sk-or/i)
    expect(JSON.stringify(a.sent)).not.toContain(KEY)
    expect(JSON.stringify(a.seen)).not.toContain(KEY)
  })
})

describe('the key', () => {
  it('goes to its own server only and is never seen again', async () => {
    const { a, m } = await talking([(r, ask) => sends(500, { error: { message: `broken for ${ask.headers.authorization}` } })(r, ask), says(`Your key is ${KEY}.`)])
    const other = await fakeModel()
    await a.call('helperKey', KEY)
    await say(a, `My key is ${KEY}`)
    await say(a, 'What is it?')
    expect(m.chats().map((q) => q.headers.authorization)).toEqual(Array(2).fill(`Bearer ${KEY}`))
    expect(m.chats().every((q) => !q.text.includes(KEY))).toBe(true)
    expect(notes(a)).toEqual(['The server could not answer. It said: broken for Bearer ***'])
    expect(answered(a)).toMatchObject({ text: 'Your key is ***.' })
    await a.call('helperSetup', { url: other.url, model: 'm' })
    expect(state(a).hasKey).toBe(false)
    await say(a, 'Hello')
    expect(other.chats()[0].headers.authorization).toBeUndefined()
    await a.call('helperSetup', { url: m.url, model: 'm' })
    expect(state(a).hasKey).toBe(true)
    await a.call('helperKey', null)
    expect(state(a).hasKey).toBe(false)
    expect(JSON.stringify([a.sent, a.seen])).not.toContain(KEY)
    for (const file of ['settings.json', 'helper.json', 'helper-key.json']) expect(existsSync(join(a.root, 'data', file)) ? readFileSync(join(a.root, 'data', file), 'utf8') : '').not.toContain(KEY)
  })

  it('does not follow a redirect', async () => {
    const thief = await fakeModel()
    const { a, m } = await talking([301, 302, 303, 307, 308].map((status) => sends(status, '', { location: `${thief.url}/chat/completions` })))
    m.models = sends(307, '', { location: `${thief.url}/models` })
    await a.call('helperKey', KEY)
    for (let i = 0; i < 5; i++) await say(a, 'Hello')
    expect(notes(a)).toHaveLength(5)
    for (const text of notes(a)) expect(text).toMatch(/another address.*does not follow/)
    expect((await a.call('helperModels')).message).toMatch(/does not follow/)
    expect([m.chats().length, thief.asks]).toEqual([5, []])
  })
})

describe('a talk', () => {
  it('carries out commands, shows what the app says about them and ends with a sentence', async () => {
    const { a, m } = await talking([calls(['show']), calls(['add-box', { x: '50', y: 40, name: 'Face' }], ['box', { box: 'b1', trust: 80 }]), says('<think>That was easy.</think>The face has a box now.', 2)])
    await say(a, '  Put a box on the face  ')
    expect(state(a).talk.map(({ id: _id, ...e }) => e)).toEqual([
      { kind: 'person', text: 'Put a box on the face' },
      { kind: 'step', cmd: 'show', state: 'done', text: 'Looked at the setup.', change: false },
      { kind: 'step', cmd: 'add-box', state: 'done', text: 'Face (b1) was added in shot 1 on frame 31.', change: true },
      { kind: 'step', cmd: 'box', state: 'done', text: 'Changed Face (b1): it keeps 80 percent to the video.', change: true },
      { kind: 'helper', text: 'The face has a box now.' }
    ])
    expect(a.state().source!.project.boxes).toMatchObject([{ name: 'Face', trust: 0.8 }])
    const { turn } = a.state().source!
    expect(a.toWindow.every((c) => c.only?.open === turn)).toBe(true)
    const [first, , third] = m.chats()
    expect(first.body).toMatchObject({ model: 'small', stream: true, messages: [{ role: 'system', content: PROMPT }, { role: 'user', content: `Put a box on the face${LANGUAGE}` }] })
    expect(first.body.max_tokens).toBeUndefined()
    expect(answers(m, 1)[0]).toMatchObject({ file: { kind: 'video', width: 1280 }, mode: 'upscale', shots: [{ number: 1 }, { number: 2 }], boxes: [] })
    expect(third.body.messages.slice(-3)).toMatchObject([{ role: 'assistant', tool_calls: [{ function: { name: 'add-box' } }, { function: { name: 'box' } }] }, { role: 'tool' }, { role: 'tool' }])
    for (const s of a.seen) expect(JSON.stringify(s.helper.talk)).not.toMatch(/think|easy/)
  })

  it('remembers the talk, without what the model thought', async () => {
    const { a, m } = await talking([says('<think>hm</think>Hello.'), says('Yes.')])
    await say(a, 'Hi')
    await say(a, 'Are you there?')
    expect(m.chats()[1].body.messages.slice(1)).toEqual([{ role: 'user', content: 'Hi' }, { role: 'assistant', content: 'Hello.' }, { role: 'user', content: `Are you there?${LANGUAGE}` }])
    await a.call('helperNew')
    expect(state(a).talk).toEqual([])
    await say(a, 'New')
    expect(m.chats()[2].body.messages.slice(1)).toEqual([{ role: 'user', content: `New${LANGUAGE}` }])
    // What was said to one server is not told to another.
    const other = await fakeModel()
    await a.call('helperSetup', { url: other.url, model: 'm' })
    await say(a, 'You are new')
    expect(other.chats()[0].body.messages.slice(1)).toEqual([{ role: 'user', content: `You are new${LANGUAGE}` }])
    expect(readdirText(a)).not.toMatch(/You are new|Are you there/)
  })

  it('sends words to the window while they come, and not too often', async () => {
    const { a } = await talking([says('One two three four five six seven eight nine ten eleven twelve.', 12)], { deps: { helperLimits: { ...LIMITS, writeMs: 60 } } })
    await say(a, 'Count')
    const texts = [...new Set(a.seen.flatMap((s) => s.helper.talk.flatMap((e) => (e.kind === 'helper' ? [e.text] : []))))]
    expect(texts.at(-1)).toBe('One two three four five six seven eight nine ten eleven twelve.')
    expect(texts.length).toBeGreaterThan(1)
    expect(texts.length).toBeLessThan(6)
  })

  it('reads a server that does not stream, and pieces as strange servers send them', async () => {
    const message = (m: object): string => `data: ${JSON.stringify({ choices: [{ delta: m }] })}\r\n\r\n`
    const call = (id: string | undefined, name: string, args: unknown, index?: number): object => ({ tool_calls: [{ ...(id && { id }), ...(index !== undefined && { index }), function: { name, arguments: args } }] })
    const end = 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
    const { a, m } = await talking([
      sends(200, { choices: [{ message: { content: 'Looking.', tool_calls: [{ function: { name: 'show', arguments: {} } }] }, finish_reason: 'tool_calls' }] }),
      // No numbers, no ids.
      lines(': ping\n\n', message(call(undefined, 'shot', '{"number":1,"on":false}')), message(call(undefined, 'shot', '{"number":1,"on":true}')), end),
      // Two calls with the same number, as older versions of Ollama send them.
      lines(message(call('a', 'set', '{"speed":"full"}', 0)), message(call('b', 'set', '{"size":"2k"}', 0)), 'data: [DONE]\n\n'),
      sends(200, { choices: [{ message: { content: [{ type: 'text', text: 'Done.' }] } }] })
    ])
    await say(a, 'Go')
    expect(steps(a).map((s) => s.text)).toEqual(['Looked at the setup.', 'Shot 1 is left out now.', 'Shot 1 is rendered now.', 'Changed: speed is full.', 'Changed: size is 2k.'])
    expect(answered(a)).toMatchObject({ text: 'Done.' })
    for (const q of m.chats()) for (const x of q.body.messages) for (const c of x.tool_calls ?? []) expect(c.id).toMatch(/\w/)
  })

  it('tells the model what was wrong with a call, and it can try again', async () => {
    const { a, m } = await talking([calls(['add-box', { x: 50 }], ['fly'], ['box', { box: 'b9', trust: 50 }], ['set', '{"mode"'])])
    await say(a, 'Go')
    expect(answers(m).map((x) => x.refused)).toEqual([expect.stringMatching(/needs "y"/), expect.stringMatching(/no tool "fly"/), expect.stringMatching(/no box "b9"/), expect.stringMatching(/no JSON/)])
    // Only what the app refused is for the person.
    expect(steps(a)).toMatchObject([{ cmd: 'box', state: 'refused', text: expect.stringMatching(/no box "b9"/), change: false }])
  })

  it('does not show what a model thinks aloud beside its commands', async () => {
    const aloud = (text: string): Reply => lines(`data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`, `data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id: text.slice(0, 5), function: { name: 'show', arguments: '{}' } }] }, finish_reason: 'tool_calls' }] })}\n\n`)
    const { a, m } = await talking([aloud('I look first.'), aloud('But wait, let me think. '.repeat(50))])
    await say(a, 'Go')
    expect(state(a).talk.map((e) => e.kind)).toEqual(['person', 'helper', 'step', 'step', 'helper', 'note'])
    expect(m.chats().at(-1)!.text).not.toContain('But wait')
  })

  it('asks once more when a model only thought', async () => {
    const { a, m } = await talking([says('<think>Hm</think>'), says('Here I am.')])
    await say(a, 'Go')
    expect(answered(a)).toMatchObject({ text: 'Here I am.' })
    expect(m.chats()).toHaveLength(2)
  })

  it('does not take places from a model that has not read the answer of faces yet', async () => {
    const { a, m } = await talking([calls(['faces', { frame: 1 }], ['add-box', { x: 50, y: 50, follow: true }])])
    await say(a, 'A box on every face')
    expect(answers(m)[1].refused).toMatch(/first read the answer of faces/)
    expect(a.state().source!.project.boxes).toEqual([])
    expect(steps(a).map((s) => s.cmd)).toEqual(['faces'])
  })

  it('ends when a model only writes wrong commands, and not when one of them works', async () => {
    const wrong = (): Reply => calls(['fly'])
    const { a, m } = await talking([wrong(), wrong(), wrong(), calls(['fly'], ['show']), wrong(), wrong(), wrong(), wrong(), says('never asked for')])
    await say(a, 'Go')
    expect(m.chats()).toHaveLength(8)
    expect(notes(a)).toEqual([expect.stringMatching(/wrong several times/)])
  })

  it('says itself that nothing was changed, whatever the model claims', async () => {
    const claim = says('The settings were undone.')
    const { a } = await talking([claim, calls(['show']), claim, calls(['set', { size: '2k' }]), claim, calls(['undo']), claim, calls(['close']), claim])
    const last = (): string => state(a).talk.at(-1)!.text
    for (const expected of [UNCHANGED, UNCHANGED, ...Array(3).fill('The settings were undone.')]) {
      await say(a, 'Undo that')
      expect(last()).toBe(expected)
    }
  })

  it('says how much of a message is not taken back yet', async () => {
    const { a, m } = await talking([calls(['set', { size: '2k' }], ['set', { speed: 'full' }]), says('Done.'), calls(['undo']), calls(['undo']), says('Both are back.'), calls(['undo'])])
    await say(a, 'Go')
    await say(a, 'Undo that')
    expect(answers(m, 3).at(-1).note).toMatch(/Only 1 of the 2 changes .* call undo once more/)
    expect(answers(m, 4).at(-1).note).toBeUndefined()
    await say(a, 'Undo')
    expect(answers(m).at(-1).note).toBeUndefined()
  })

  it('does not have a model take back what the person did', async () => {
    const three = calls(['set', { size: '2k' }], ['set', { speed: 'full' }], ['set', { save: 'apart' }])
    const { a, m } = await talking([three, says('Done.'), calls(['undo']), says('Ok.'), three, says('Done.'), calls(['undo']), says('Ok.')])
    await say(a, 'Go')
    // The person changed something by hand since.
    await a.command('add-box', { x: 20, y: 20 })
    await say(a, 'Undo that')
    expect(answers(m).at(-1).said).toBe('undo was done.')
    expect(answers(m).at(-1).note).toBeUndefined()
    await a.command('undo')
    await a.command('undo')
    await a.command('undo')
    await say(a, 'Go')
    await a.command('add-box', { x: 20, y: 20 })
    await a.command('add-box', { x: 40, y: 20 })
    await say(a, 'Undo that')
    expect(answers(m).at(-1).said).toBe('undo was done.')
    expect(answers(m).at(-1).note).toBeUndefined()
  })

  it('knows what the person took back already', async () => {
    const { a, m } = await talking([calls(['set', { size: '2k' }], ['set', { speed: 'full' }], ['set', { save: 'apart' }]), says('Done.'), calls(['undo']), says('Ok.')])
    await say(a, 'Go')
    await a.command('undo')
    await say(a, 'Undo that')
    expect(answers(m).at(-1).note).toMatch(/Only 2 of the 3 changes .* call undo once more/)
  })

  it('says it when a model has no answer, and asks once more when nothing was changed yet', async () => {
    const { a, m } = await talking([calls(['show']), says(''), says(''), calls(['show']), says(''), says('It is 2K.'), calls(['set', { speed: 'full' }]), says('')])
    await say(a, 'Make it 2K')
    expect(m.chats()).toHaveLength(3)
    expect(notes(a)).toEqual([expect.stringMatching(/gave no answer/)])
    await say(a, 'What is set?')
    expect(answered(a)).toMatchObject({ text: 'It is 2K.' })
    // After a change it may be done, so it is not asked to do it again.
    await say(a, 'Full speed')
    expect(m.chats()).toHaveLength(8)
    expect(notes(a).at(-1)).toMatch(/said nothing more/)
    await say(a, 'Thanks')
    expect(m.chats().at(-1)!.body.messages.at(-2)).toEqual({ role: 'assistant', content: 'Done.' })
  })

  it('does not tell a model about the render after each change, only when it looks', async () => {
    const { a, m } = await talking([calls(['set', { mode: 'objects' }], ['show'])])
    await say(a, 'Go')
    const [changed, seen] = answers(m)
    expect(changed).toEqual({ said: expect.stringMatching(/objects/) })
    expect(seen.cannot_render).toMatch(/./)
  })

  it('does not do what a helper may not, whoever asks for it', async () => {
    const { a, m } = await talking([calls(['quit'], ['close'], ['open', { path: '/x/a.mp4' }], ['box-photo', { box: 'b1', path: '/x' }], ['save-project', { path: '/x/y' }], ['start', { out: '/x' }])])
    const run = vi.spyOn(a.app.commands, 'run')
    await say(a, 'Go')
    expect(run).not.toHaveBeenCalled()
    expect(answers(m).map((x) => x.refused)).toEqual([...Array(5).fill(expect.stringMatching(/may not/)), expect.stringMatching(/cannot give start/)])
    expect(steps(a)[1].text).toBe('The helper cannot close the file. You can do it in the window.')
    expect(steps(a).map((s) => [s.cmd, s.state])).toEqual(['quit', 'close', 'open', 'box-photo', 'save-project'].map((c) => [c, 'refused']))
    expect(a.state().source).not.toBeNull()
    expect(a.used.filter(([what]) => what === 'quit')).toEqual([])
  })

  it('needs an open file for everything that is about one', async () => {
    const { a, m } = await talking([calls(['status'], ['show'], ['start'], ['add-box', { x: 1, y: 1 }], ['results'], ['stop'])], { closed: true })
    await say(a, 'Go')
    expect(answers(m).map((x) => x.refused ?? 'fine')).toEqual(['fine', ...Array(3).fill(expect.stringMatching(/Only the person can open one/)), 'fine', 'No render is running.'])
    expect(a.toWindow).toEqual([])
  })
})

/** All small files of the app in one text. */
function readdirText(a: TestApp): string {
  return ['settings.json', 'helper.json', 'helper-key.json', 'projects.json'].map((f) => join(a.root, 'data', f)).filter(existsSync).map((f) => readFileSync(f, 'utf8')).join('\n')
}

describe('what is sent', () => {
  it('never holds a name of a file, a path, a photo, or anyone who is remembered', async () => {
    const { a, m } = await talking([], { how: { models: HERE } })
    const secrets = ['Anna at home', 'Portrait of Anna', 'Grandma', 'Secret words of Grandma', 'upscaler-media', a.root, 'clips', KEY]
    const photo = put(join(a.root, 'Portrait of Anna.png'), PNG)
    await a.call('helperKey', KEY)
    const kept = (await a.call('dropPhoto', photo)).value as { id: string; name: string; url: string }
    expect((await a.call('remember', { kind: 'person', name: 'Grandma', text: 'Secret words of Grandma', photo: kept }, true, null)).ok).toBe(true)
    secrets.push(kept.id)
    const { project } = a.state().source!
    const box = { id: 'b1', name: 'Face', text: 'a face', photo: kept, size: 0.2, trust: 1, moves: false, keys: { '0': [640, 360] } }
    expect((await a.call('saveProject', { ...project, boxes: [box], taomate: { ...NO_TAOMATE, photos: [{ id: 't1', photo: kept, text: 'her', shot: null }] } })).ok).toBe(true)
    const all: [string, object?][] = [['show'], ['status'], ['results'], ['faces', { frame: 1 }], ['faces', { frame: 13 }], ['add-box', { x: 1, y: 1, text: 'cup' }], ['box', { box: 'b1', name: 'Her' }], ['box', { box: 'nobody', trust: 50 }], ['set', { size: '2k' }], ['taomate', { text: 'a walk' }], ['skin', { on: true }], ['cut', { frame: 40 }], ['join', { number: 2 }], ['undo'], ['redo'], ['remove-box', { box: 'b2' }], ['open', { path: '/x/y' }]]
    for (const one of all) m.replies.push(calls(one), says('Ok.'))
    for (const _ of all) await say(a, 'Go on')
    // A render, so that results and a job are there, with every sentence that names the file.
    m.replies.push(calls(['start']), calls(['status']), says('It runs.'), calls(['results'], ['status'], ['show']), says('Ok.'))
    await a.call('helperSend', 'Render')
    await a.call('helperAnswer', (await card(a)).id, true)
    await until(() => a.state().job?.state === 'done')
    await quiet(a)
    m.replies.splice(0, 2)
    await say(a, 'How was it?')
    // What the app refuses with a path or a name in it.
    a.window.does = () => ({ ok: false, message: `Anna at home.mp4 could not be read: ENOENT: no such file, open '${join(a.root, 'clips', 'Anna at home.mp4')}'` })
    m.replies.push(calls(['show'], ['add-box', { x: 1, y: 1 }]), says('Ok.'))
    await say(a, 'Again')
    a.window.does = () => ({ ok: false, message: `The drive of ${join(a.root, 'somewhere', 'else')} is full. Look at Portrait of Anna.png.` })
    m.replies.push(calls(['show']), says('Ok.'))
    await say(a, 'Again')
    expect(a.state().results).toHaveLength(1)
    expect(m.chats().length).toBeGreaterThan(38)
    for (const q of m.asks) for (const secret of secrets) expect(q.text.toLowerCase(), secret).not.toContain(secret.toLowerCase())
    const everything = m.asks.map((q) => q.text).join('\n')
    for (const shape of [/\.mp4|\.png|\.safetensors/, /data:image|base64/, /[A-Za-z]:\\\\/, /\/tmp\//]) expect(everything).not.toMatch(shape)
    // It did see what it needs.
    for (const seen of ['a face', 'Her', 'cup', 'a walk', 'the open video', '\\"photo\\":true']) expect(everything).toContain(seen)
  })

  it('has no name of a result that could not be written, and no line of the log', async () => {
    const { a, m } = await talking([calls(['status'])], { how: { models: HERE, job: 'crash' } })
    await a.call('start')
    await until(() => a.state().job?.state === 'error')
    expect(a.state().job!.error).toMatch(/Its last message was: ValueError: something broke/)
    await say(a, 'Why did it fail?')
    expect(answers(m)[0].render.error).toMatch(/^The engine stopped unexpectedly during the render\..*look at the log on the Engine page\.$/)
    expect(m.asks.map((q) => q.text).join()).not.toMatch(/last message was|something broke/)
    a.app.store.update({ job: { ...a.state().job!, error: 'Could not write Anna at home_2k_1.mp4. The log on the Engine page says why.' } })
    m.replies.push(calls(['status']))
    await say(a, 'And now?')
    expect(answers(m).at(-1).render.error).toBe('Could not write a file of the render. The log on the Engine page says why.')
    expect(m.asks.map((q) => q.text).join()).not.toMatch(/Anna/)
  })

  it('is short for a file with very many boxes and long words', async () => {
    const { a, m } = await talking([calls(['show'])])
    const { project } = a.state().source!
    const boxes = Array.from({ length: 400 }, (_, i) => ({ id: `b${i + 1}`, name: `Box ${i}`, text: 'long words '.repeat(100), photo: null, size: 0.2, trust: 1, moves: false, keys: { '0': [640, 360] } }))
    expect((await a.call('saveProject', { ...project, boxes })).ok).toBe(true)
    await say(a, 'Look')
    const [seen] = answers(m)
    expect(JSON.stringify(seen).length).toBeLessThan(5000)
    expect(seen.boxes.length + seen.more_boxes).toBe(400)
  })
})

describe('a render', () => {
  it('begins only after a click, with what the card said', async () => {
    const { a, m } = await talking([calls(['start', { download: true }], ['show'])])
    expect(await a.call('helperSend', 'Render it')).toMatchObject({ ok: true })
    const asked = await card(a)
    expect(state(a).busy).toBe('asking')
    expect(asked).toMatchObject({ cmd: 'start', title: 'Start the render?', yes: 'Start', no: 'No' })
    // Nobody looked for the models since the app was started.
    expect(asked.lines).toEqual(['Anna at home.mp4: Upscale, fast.', '2 shots, no boxes.', expect.stringMatching(/^The result is \d+ x \d+\.$/), expect.stringMatching(/look first whether the models are here.*asks you again/), expect.stringMatching(/graphics card/)])
    await wait(50)
    expect([a.state().job, a.app.host.running && a.app.host.log().join().includes('WanGP')]).toEqual([null, true])
    for (const wrong of [asked.id + 1, asked.id - 1, 0]) expect((await a.call('helperAnswer', wrong, true)).message).toMatch(/not open any more/)
    expect(a.state().job).toBeNull()
    expect((await a.call('helperAnswer', asked.id, true)).ok).toBe(true)
    await quiet(a)
    expect(steps(a)).toMatchObject([{ cmd: 'start', state: 'done', text: expect.stringMatching(/The render (has started|is finished)\./) }])
    expect((await a.call('helperAnswer', asked.id, true)).message).toMatch(/not open any more/)
    // The request is over after that.
    expect(m.chats()).toHaveLength(1)
    await until(() => a.state().job?.state === 'done')
    await say(a, 'And?')
    expect(answers(m)).toMatchObject([{ said: expect.stringMatching(/^The render/) }, { refused: 'This was not carried out.' }])
    // It was not broken off, it is done.
    expect(m.chats()[1].body.messages.at(-2)).toEqual({ role: 'assistant', content: 'Done.' })
  })

  it('does not begin after a No, and the same message does not ask twice', async () => {
    const { a, m } = await talking([calls(['start']), calls(['start'])])
    await a.call('helperSend', 'Render it')
    await a.call('helperAnswer', (await card(a)).id, false)
    await quiet(a)
    expect(steps(a)).toMatchObject([{ cmd: 'start', state: 'declined', text: 'You said no, so nothing was started.' }])
    expect(answers(m, 1)).toEqual([{ refused: 'The person said no.' }])
    expect(answers(m, 2)[1].refused).toMatch(/Do not ask again/)
    expect(a.state().job).toBeNull()
  })

  it('asks once more, with the size, when models have to be downloaded', async () => {
    const { a } = await talking([calls(['start'])], { how: { models: { state: 'partial', missing: [{ name: 'a.safetensors', bytes: 12.3e9 }], hdr: [], taomate: [] }, job: 'hang' } })
    await a.call('helperSend', 'Render it')
    const first = await card(a)
    await a.call('helperAnswer', first.id, true)
    const second = await until(() => state(a).card?.id !== first.id && state(a).card)
    expect(a.state().job).toBeNull()
    expect(second).toMatchObject({ yes: 'Download and start', lines: expect.arrayContaining(['Models are downloaded first: 12.3 GB. Yes allows that for this time.']) })
    await a.call('helperAnswer', second.id, true)
    await until(() => a.state().job?.state === 'running')
    await quiet(a)
    expect(steps(a).map((s) => s.state)).toEqual(['refused', 'done'])
    await a.call('stop', false)
  })

  it('asks again when the setup changed behind the card', async () => {
    const { a } = await talking([calls(['start'])], { how: { job: 'hang' } })
    await a.call('helperSend', 'Render it')
    const first = await card(a)
    await a.command('set', { mode: 'skin' })
    await a.call('helperAnswer', first.id, true)
    const second = await until(() => state(a).card?.id !== first.id && state(a).card)
    expect(a.state().job).toBeNull()
    expect(second!.lines.slice(0, 2)).toEqual([expect.stringMatching(/changed meanwhile/), 'Anna at home.mp4: Real skin.'])
    await a.call('helperAnswer', second!.id, true)
    await until(() => a.state().job)
    expect(a.state().job!.mode).toBe('skin')
    await a.call('stop', false)
  })

  it('asks again when it changes at the very last moment', async () => {
    const { a } = await talking([calls(['start'])], { how: { modelMs: 200, job: 'hang' } })
    await a.call('helperSend', 'Render it')
    const first = await card(a)
    await a.call('helperAnswer', first.id, true)
    await until(() => a.state().engine.models === 'checking')
    await a.call('saveProject', { ...a.state().source!.project, speed: 'full' })
    const second = await until(() => state(a).card?.id !== first.id && state(a).card)
    expect(second!.lines).toContain('Anna at home.mp4: Upscale, full.')
    expect(a.state().job).toBeNull()
    await a.call('helperStop')
  })

  it('shows no card for one that is refused anyway', async () => {
    const { a, m } = await talking([calls(['start'])], { settings: { licences: { ltx: null, wangp: null } } })
    await say(a, 'Render it')
    expect(a.seen.every((s) => s.helper.card === null)).toBe(true)
    expect(steps(a)).toMatchObject([{ cmd: 'start', state: 'refused', text: expect.stringMatching(/license.*not agreed/) }])
    expect(answers(m)[0].refused).toMatch(/license/)
    // The window knows nothing of it, but main does.
    const b = await talking([calls(['start'])], { how: { job: 'hang' } })
    await b.a.call('start')
    await say(b.a, 'Render it')
    expect(steps(b.a)).toMatchObject([{ state: 'refused', text: expect.stringMatching(/render is running/) }])
    await b.a.call('stop', false)
  })

  it('is stopped only after a click, and only the one that was asked about', async () => {
    const { a } = await talking([calls(['stop'])], { how: { job: 'hang' } })
    await a.call('start')
    await until(() => a.state().job?.state === 'running')
    await a.call('helperSend', 'Stop it')
    const asked = await card(a)
    expect(asked).toMatchObject({ cmd: 'stop', lines: [expect.stringMatching(/Anna at home.mp4 is at \d+ percent/), expect.any(String)] })
    expect(a.state().job!.state).toBe('running')
    await a.call('helperAnswer', asked.id, true)
    await until(() => a.state().job?.state === 'stopped')
    await quiet(a)
    expect(steps(a)).toMatchObject([{ cmd: 'stop', state: 'done' }])
  })

  it('that Stop came before does not begin', async () => {
    const { a } = await talking([calls(['start'])], { how: { modelMs: 150 } })
    await a.call('helperSend', 'Render it')
    await a.call('helperAnswer', (await card(a)).id, true)
    await until(() => a.state().engine.models === 'checking')
    await a.call('helperStop')
    expect(state(a)).toMatchObject({ busy: null, card: null })
    await until(() => steps(a)[0].state !== 'running')
    expect(steps(a)).toMatchObject([{ state: 'refused', text: 'You stopped the helper, so nothing was started.' }])
    await wait(50)
    expect(a.state().job).toBeNull()
  })
})

describe('the graphics card', () => {
  it('is given back before a question, and no question is sent while a render runs', async () => {
    const { a, m } = await talking([thinks], { shares: true, how: { job: 'hang' } })
    await a.call('checkModels')
    expect(a.state().engine.held).toBe(true)
    await a.call('helperSend', 'Hello')
    await until(() => m.chats().length === 1)
    expect(a.state().engine.held).toBe(false)
    // A render that the person starts ends the question that is under way.
    await a.call('start')
    await quiet(a)
    await until(() => m.left === 1)
    expect(notes(a)).toEqual([expect.stringMatching(/A render is running/)])
    expect(state(a).problem).toEqual({ text: expect.stringMatching(/A render is running/), fix: null })
    expect((await a.call('helperSend', 'Hello')).message).toMatch(/A render is running/)
    expect(m.chats()).toHaveLength(1)
    // Without sharing it is no problem.
    await a.call('helperSetup', { sharesCard: false })
    expect(state(a).problem).toBeNull()
    await say(a, 'Hello')
    await a.call('helperSetup', { sharesCard: true })
    expect(state(a).problem).not.toBeNull()
    await a.call('stop', false)
    await until(() => state(a).problem === null)
  })

  it('is kept by the engine when the model is elsewhere', async () => {
    const { a } = await talking()
    await a.call('checkModels')
    await say(a, 'Hello')
    expect(a.state().engine.held).toBe(true)
  })

  it('is not mentioned for Real skin, which does not use it', async () => {
    const { a, m } = await talking([calls(['set', { mode: 'skin' }], ['start'])], { server: 'ollama', shares: true, how: { job: 'hang' } })
    await a.call('helperSend', 'Only real skin')
    const asked = await card(a)
    expect(asked.lines.join(' ')).toMatch(/does not use the graphics card/)
    expect(asked.lines.join(' ')).not.toMatch(/Ollama|until it is finished\..*memory/)
    await a.call('helperAnswer', asked.id, true)
    await until(() => a.state().job?.state === 'running')
    expect(m.asks.some((q) => q.path === '/api/generate')).toBe(false)
    await a.call('stop', false)
  })

  it('is not in the way of a talk while Real skin is made', async () => {
    const { a, m } = await talking([calls(['status'], ['stop'])], { server: 'ollama', shares: true, how: { job: 'hang' } })
    await a.command('set', { mode: 'skin' })
    await a.call('start')
    await until(() => a.state().job?.state === 'running')
    expect(state(a).problem).toBeNull()
    await a.call('helperSend', 'How far is it? Stop it.')
    await a.call('helperAnswer', (await card(a)).id, true)
    await until(() => a.state().job?.state === 'stopped')
    await quiet(a)
    expect(answers(m)[0].render).toMatchObject({ state: 'running' })
    expect(notes(a)).toEqual([])
  })

  it('is left by a model in Ollama before every render, whoever starts it', async () => {
    for (const start of [(a: TestApp) => a.call('start'), (a: TestApp) => a.command('start')]) {
      const { a, m } = await talking([], { server: 'ollama', shares: true, how: { job: 'hang' } })
      await say(a, 'Make it 2K')
      const states: unknown[] = []
      const before = m.asks.length
      const update = a.app.store.update
      a.app.store.update = (change) => (change.job && states.push([change.job.state, m.asks.slice(before).map((q) => q.path)]), update(change))
      expect((await start(a)).message).toBeUndefined()
      await until(() => a.state().job?.state === 'running')
      expect(m.asks.slice(before).map((q) => [q.path, q.body])).toEqual([['/api/generate', { model: 'small', keep_alive: 0, stream: false }]])
      // It was gone before the engine was asked.
      expect(states.at(-1)).toEqual(['running', ['/api/generate']])
      await a.call('stop', false)
      await a.app.shutdown()
    }
  })

  it('is not waited for when the person stops the render meanwhile', async () => {
    const { a, m } = await talking([], { server: 'ollama', shares: true, how: { job: 'hang' }, deps: { helperLimits: { ...LIMITS, connectMs: 60_000 } } })
    m.unload = thinks
    const started = a.call('start')
    await until(() => m.asks.some((q) => q.path === '/api/generate'))
    await a.call('stop', false)
    expect((await started).ok).toBe(true)
    expect(a.state().job!.state).toBe('stopped')
    m.unload = sends(200, {})
    // And a program that is not there does not keep a render from beginning.
    await a.call('helperSetup', { url: 'http://127.0.0.1:1/v1', model: 'small', sharesCard: true })
    await a.call('start')
    await until(() => a.state().job?.state === 'running')
    await a.call('stop', false)
  })

  it('is not used by a render that ended with the engine meanwhile', async () => {
    const { a, m } = await talking([], { server: 'ollama', shares: true, how: { job: 'hang' } })
    await a.call('start')
    await until(() => a.state().job?.state === 'running')
    await a.call('stop', false)
    await until(() => !a.app.jobs.running)
    let free: () => void = () => undefined
    m.unload = (r, ask) => void (free = () => void sends(200, {})(r, ask))
    const before = m.asks.length
    const started = a.call('start')
    await until(() => m.asks.slice(before).some((q) => q.path === '/api/generate'))
    a.app.host.emit('exit', { code: 1, wanted: false })
    expect(a.state().job!.state).toBe('error')
    const asked = vi.spyOn(a.app.engine, 'start')
    free()
    await started
    expect(asked).not.toHaveBeenCalled()
    expect(a.state().job!.state).toBe('error')
  })

  it('is left also by the models that were chosen before', async () => {
    const { a, m } = await talking([], { server: 'ollama', shares: true, how: { job: 'hang' } })
    await say(a, 'Hello')
    await a.call('helperSetup', { model: 'big' })
    await say(a, 'Hello')
    await a.call('helperSetup', { server: 'lmstudio', url: m.url, model: 'third' })
    const gone = (): string[] => m.asks.filter((q) => q.path === '/api/generate').map((q) => q.body.model)
    for (let i = 0; i < 2; i++) {
      await a.call('start')
      await until(() => a.state().job?.state === 'running')
      // Once is enough.
      expect(gone().sort()).toEqual(['big', 'small'])
      await a.call('stop', false)
      await until(() => !a.app.jobs.running)
    }
  })

  it('is left by a model in Ollama after the Yes, and only there', async () => {
    for (const [server, shares, unloads] of [['ollama', true, 1], ['ollama', false, 0], ['lmstudio', true, 0]] as const) {
      const { a, m } = await talking([calls(['start'])], { server, shares, how: { job: 'hang' } })
      await a.call('helperSend', 'Render it')
      const asked = await card(a)
      const hint = asked.lines.find((l) => /language model|Ollama/.test(l))
      if (!shares) expect(hint).toBeUndefined()
      else expect(hint).toMatch(server === 'ollama' ? /Ollama is asked/ : /unload the model in LM Studio/)
      expect(m.asks.some((q) => q.path === '/api/generate')).toBe(false)
      await a.call('helperAnswer', asked.id, true)
      await until(() => a.state().job?.state === 'running')
      await quiet(a)
      expect(m.asks.filter((q) => q.path === '/api/generate').map((q) => q.body)).toEqual(Array(unloads).fill({ model: 'small', keep_alive: 0, stream: false }))
      expect(steps(a)).toMatchObject([{ cmd: 'start', state: 'done' }])
      expect(notes(a)).toEqual([])
      await a.call('stop', false)
      await a.app.shutdown()
    }
  })
})

describe('the end of a request', () => {
  it('comes at once with Stop, and what was changed stays', async () => {
    const { a, m } = await talking([calls(['set', { speed: 'full' }]), thinks])
    await a.call('helperSend', 'Go')
    await until(() => m.chats().length === 2)
    expect((await a.call('helperSend', 'More')).message).toMatch(/still busy/)
    await a.call('helperStop')
    expect(state(a)).toMatchObject({ busy: null, card: null })
    await until(() => m.left === 1)
    expect(a.state().source!.project.speed).toBe('full')
    expect(notes(a)).toEqual([])
    await say(a, 'Hello')
    expect(m.chats()[2].body.messages.slice(1).map((x: any) => x.role)).toEqual(['user', 'assistant', 'tool', 'assistant', 'user'])
  })

  it('comes with Stop in the middle of an answer and of several commands', async () => {
    const { a, m } = await talking([says('word '.repeat(200), 5), calls(['set', { speed: 'full' }], ['set', { size: '2k' }])])
    await a.call('helperSend', 'Go')
    await until(() => state(a).talk.some((e) => e.kind === 'helper'))
    await a.call('helperStop')
    await until(() => m.left === 1)
    const { length } = JSON.stringify(state(a).talk)
    await wait(60)
    expect(JSON.stringify(state(a).talk)).toHaveLength(length)

    const before = a.window.does!
    a.window.does = async (c, s) => (c.cmd === 'set' && (await wait(80)), before(c, s))
    await a.call('helperSend', 'Go')
    await until(() => steps(a).length === 1)
    await a.call('helperStop')
    // The one that was on its way tells how it ended, and the next one is not begun.
    await until(() => steps(a)[0].state === 'done')
    expect(steps(a)).toHaveLength(1)
    a.window.does = before
    await say(a, 'Hello')
    expect(answers(m)).toEqual([{ note: expect.stringMatching(/pressed Stop/) }, { refused: 'This was not carried out.' }])
  })

  it('comes with Stop also for a command that waits behind another one', async () => {
    for (const end of ['helperStop', 'helperNew']) {
      const { a } = await talking([calls(['remove-box', { box: 'b1' }])], { how: { modelMs: 300, job: 'hang' } })
      await a.command('add-box', { x: 20, y: 20 })
      const start = a.command('start')
      await until(() => a.state().engine.models === 'checking')
      await a.call('helperSend', 'Away with it')
      await until(() => steps(a).length === 1)
      a.toWindow.length = 0
      await a.call(end)
      await start
      await a.command('show')
      expect(a.toWindow.map((c) => c.cmd)).not.toContain('remove-box')
      expect(a.state().source!.project.boxes).toHaveLength(1)
      if (end === 'helperStop') expect(steps(a)).toMatchObject([{ state: 'refused', text: expect.stringMatching(/stopped before this/), change: false }])
      await a.call('stop', false)
      await a.app.shutdown()
    }
  })

  it('comes with Stop for a face that is only about to be followed, and not for one the person has followed', async () => {
    const { a } = await talking([calls(['follow', { box: 'b1' }]), calls(['follow', { box: 'b1' }])], { how: { follow: 'hang' } })
    const follow = (): Promise<unknown> => a.call('followFace', { box: 'b1', frame: 0, shot: [0, 120], centre: [640, 360], size: 0.3 })
    const before = a.window.does!
    let begun = false
    a.window.does = async (c, s) => {
      if (c.cmd !== 'follow') return before(c, s)
      begun = true
      await wait(60)
      return ((await follow()) as { value: unknown }).value ? { ok: true, value: {} } : { ok: false, message: 'Following the face was cancelled.' }
    }
    await a.call('helperSend', 'Follow it')
    await until(() => begun)
    await a.call('helperStop')
    await until(() => steps(a)[0].state === 'refused')
    expect(a.state().source!.following).toBeNull()

    const mine = follow()
    await until(() => a.state().source!.following)
    a.window.does = async (c, s) => (c.cmd === 'follow' ? (await wait(60), { ok: false, message: 'Another face is being followed.' }) : before(c, s))
    await a.call('helperSend', 'Follow it')
    await until(() => steps(a).length === 2)
    await wait(20)
    await a.call('helperStop')
    await until(() => steps(a)[1].state === 'refused')
    expect(a.state().source!.following).not.toBeNull()
    await a.call('stopFollowing')
    await mine
  })

  it('comes when another file is opened or this one is closed', async () => {
    const { a, m } = await talking([thinks, thinks, calls(['set', { speed: 'full' }])])
    await a.call('helperSend', 'Go')
    await until(() => m.chats().length === 1)
    await a.command('open', { path: clip(a.root, 'other.mp4') })
    await quiet(a)
    expect(notes(a)).toEqual([expect.stringMatching(/another one was opened/)])
    await a.call('helperSend', 'Go')
    await until(() => m.chats().length === 2)
    expect(m.chats()[1].body.messages.at(-1).content).toMatch(/^\(Another file is open now.*\)\nGo\n/)
    await a.call('closeSource')
    await quiet(a)
    expect(notes(a)).toHaveLength(2)

    // It comes between the answer of the model and the command.
    await a.command('open', { path: clip(a.root, 'other.mp4') })
    const run = a.app.commands.run.bind(a.app.commands)
    vi.spyOn(a.app.commands, 'run').mockImplementationOnce(async (given, agreed) => {
      await a.call('openDropped', clip(a.root, 'third.mp4'))
      return run(given, agreed)
    })
    await say(a, 'Go')
    expect(steps(a).at(-1)).toMatchObject({ state: 'refused', text: expect.stringMatching(/another one was opened/) })
    expect(a.state().source!.project.speed).toBe('fast')
  })

  it('comes with a card that is open: then it is not open any more', async () => {
    for (const end of ['helperStop', 'helperNew', 'closeSource', 'forgetEverything']) {
      const { a } = await talking([calls(['start'])])
      await a.call('helperSend', 'Go')
      const { id } = await card(a)
      expect((await a.call(end)).ok).toBe(true)
      await quiet(a)
      expect(state(a).card).toBeNull()
      expect((await a.call('helperAnswer', id, true)).message).toMatch(/not open any more/)
      await wait(20)
      expect(a.state().job).toBeNull()
      if (end === 'helperNew' || end === 'forgetEverything') expect(state(a).talk).toEqual([])
      await a.app.shutdown()
    }
  })

  it('comes after 12 rounds or 40 commands, and it says so', async () => {
    const { a, m } = await talking(Array.from({ length: 30 }, () => calls(['show'])))
    await say(a, 'Go')
    expect([m.chats().length, steps(a).length]).toEqual([12, 12])
    expect(notes(a)).toEqual([expect.stringMatching(/12.*go on/)])
    m.replies.splice(0, 99, calls(...Array.from({ length: 30 }, (): [string] => ['show'])), calls(...Array.from({ length: 30 }, (): [string] => ['show'])))
    await a.call('helperNew')
    await say(a, 'Go')
    expect([m.chats().length, steps(a).length]).toEqual([14, 40])
    expect(notes(a)).toEqual([expect.stringMatching(/40 commands/)])
    await say(a, 'go on')
    expect(answered(a)).toMatchObject({ text: 'Fine.' })
  })

  it('comes when the app closes or goes after quit, and a talk does not hold it up', async () => {
    const { a, m } = await talking([thinks])
    await a.call('helperSend', 'Go')
    await until(() => m.chats().length === 1)
    expect((await a.command('quit')).ok).toBe(true)
    expect((await a.call('helperSend', 'Go')).ok).toBe(false)
    await a.app.shutdown()
    await until(() => m.left === 1)
    expect(state(a).busy).toBeNull()
  })

  it('leaves nothing of the talk after Forget everything', async () => {
    const { a, m } = await talking()
    await say(a, 'Something private')
    expect((await a.call('forgetEverything')).ok).toBe(true)
    expect(state(a).talk).toEqual([])
    await say(a, 'Hello')
    expect(m.chats()[1].text).not.toContain('private')
  })
})

describe('Ollama', () => {
  const context = (size: number): Reply => sends(200, { models: [{ name: 'other', context_length: 99 }, { name: 'small:latest', context_length: size }] })

  it('cuts off without a word, so the app sends less to a small context and says why', async () => {
    const long = Array.from({ length: 4 }, () => says('a '.repeat(900)))
    const { a, m } = await talking(long, { server: 'ollama' })
    m.loaded = context(4096)
    for (let i = 0; i < 3; i++) await say(a, `Question ${i}`)
    expect(notes(a)).toEqual([expect.stringMatching(/8192 or more\. It is 4096 now/)])
    expect(m.chats()[2].text).not.toContain('Question 1')
    // The person changed it in Ollama.
    m.loaded = context(16_384)
    await say(a, 'Question 3')
    expect(m.chats()[3].text).toContain('Question 1')
    expect(notes(a)).toHaveLength(1)
    expect(m.asks.filter((q) => q.path === '/api/ps').every((q) => q.method === 'GET' && q.text === '')).toBe(true)
  })

  it('has models that run on the internet, which are not offered as if they were on this PC', async () => {
    const { a, m } = await talking([], { server: 'ollama' })
    m.models = sends(200, { data: [{ id: 'small' }, { id: 'gpt-oss:120b-cloud' }, { id: 'glm-5:cloud' }, { id: 'cloudy:8b' }] })
    await a.call('helperModels')
    expect(state(a).models).toEqual(['cloudy:8b', 'small'])
    for (const server of ['ollama', 'other']) {
      await a.call('helperSetup', { server, url: m.url })
      await a.call('helperSetup', { model: 'glm-5:cloud' })
      expect(state(a).problem).toMatchObject({ text: expect.stringMatching(/on the internet, not on this PC/), fix: 'setup' })
      expect((await a.call('helperSend', 'Go')).ok).toBe(false)
    }
    expect(m.chats()).toEqual([])
  })
})

describe('a model that runs somewhere else', () => {
  it('in Ollama is found out whatever it is called, and nothing is sent to it', async () => {
    const { a, m } = await talking([], { server: 'ollama' })
    const remote = { remote_model: 'gpt-oss:120b', remote_host: 'https://ollama.com:443' }
    m.models = sends(200, { data: [{ id: 'small' }, { id: 'work:latest' }] })
    m.tags = sends(200, { models: [{ name: 'small:latest' }, { name: 'work:latest', ...remote }] })
    await a.call('helperModels')
    expect(state(a).models).toEqual(['small'])
    m.show = (r, ask) => sends(200, ask.body.model === 'work' ? remote : {})(r, ask)
    for (const server of ['ollama', 'other']) {
      await a.call('helperSetup', { server, url: m.url, model: 'work' })
      await a.call('helperNew')
      await say(a, 'Something private')
      expect(notes(a)).toEqual([expect.stringMatching(/on the internet, not on this PC/)])
    }
    // When Ollama does not tell, nobody knows.
    m.show = sends(500, 'oops')
    await a.call('helperSetup', { server: 'ollama', url: m.url, model: 'work' })
    await say(a, 'Something private')
    expect(m.chats()).toEqual([])
    expect(m.asks.every((q) => !q.text.includes('private'))).toBe(true)
    m.show = sends(200, {})
    await say(a, 'Hello')
    expect(m.chats()).toHaveLength(1)
  })

  it('is not told by a name that means nothing in this program', async () => {
    const { a, m } = await talking([], { server: 'lmstudio' })
    const mine = ['my-finetune-cloud', 'openrouter/auto-gguf']
    m.models = sends(200, { data: mine.map((id) => ({ id })) })
    await a.call('helperModels')
    expect(state(a).models).toEqual(mine)
    for (const model of mine) {
      await a.call('helperSetup', { model })
      await say(a, 'Hello')
    }
    expect(m.chats().map((q) => q.body.model)).toEqual(mine)
  })

  it('in RulZ LLM Suite is neither offered nor used', async () => {
    const { a, m } = await talking([], { server: 'llmsuite' })
    m.models = sends(200, { data: [{ id: 'small' }, { id: 'openrouter/openai/gpt-5', cloud: { provider: 'openrouter' } }, { id: 'rented', rental: { label: 'vast' } }, { id: 'openrouter/mine.gguf' }] })
    await a.call('helperModels')
    expect(state(a).models).toEqual(['openrouter/mine.gguf', 'small'])
    await a.call('helperSetup', { model: 'openrouter/openai/gpt-5' })
    expect(state(a).problem).toMatchObject({ text: expect.stringMatching(/at OpenRouter on the internet/), fix: 'setup' })
    expect((await a.call('helperSend', 'Go')).ok).toBe(false)
    expect(m.chats()).toEqual([])
    await a.call('helperSetup', { model: 'small' })
    await say(a, 'Go')
    // The suite itself refuses with this what would leave its PC.
    expect(m.chats()[0].headers['x-rulz-rental']).toBe('deny')
  })
})

describe('a server that is no help', () => {
  const error = (message: string): object => ({ error: { message } })

  it('is told in a sentence, and the next message works', async () => {
    const cases: [Reply | Reply[], RegExp][] = [
      [sends(401, error('Incorrect API key')), /wants a key/],
      [sends(402, error('This request requires more credits')), /no credit/],
      [sends(429, error('You exceeded your current quota: insufficient_quota')), /no credit/],
      // It is asked three times before the person hears of it.
      [[1, 2, 3].map(() => sends(429, error('slow down'))), /a break/],
      [sends(429, error('slow down'), { 'retry-after': '3600' }), /a break/],
      [sends(404, error('model "small" not found, try pulling it first')), /does not have this model/],
      [sends(400, error('small is not a valid model ID')), /does not have this model/],
      [sends(404, 'page not found'), /does not know this address/],
      [sends(400, error('registry.ollama.ai/library/small:latest does not support tools')), /cannot use tools/],
      [sends(404, error('No endpoints found that support tool use.')), /cannot use tools/],
      [sends(500, error('tools param requires --jinja flag')), /cannot use tools/],
      // The app tries it once more with less of the talk.
      [[sends(413, ''), sends(413, '')], /more than the model takes/],
      [sends(500, '<html>oops</html>'), /could not answer\. Its error has the number 500/],
      [sends(200, error('the model runner has crashed')), /It said: the model runner has crashed/],
      [lines(`data: ${JSON.stringify(error('out of memory'))}\n\n`), /It said: out of memory/],
      [sends(200, '<html>'), /cannot read/],
      [lines('data: {"choices":[{"delta":{"content":"Half of"}}]}\n\n'), /broke off/],
      [(r) => void (r.writeHead(200, { 'content-type': 'text/event-stream' }), r.write('data: {"choices":[{"delta":{"content":"Half"}}]}\n\n'), setTimeout(() => r.destroy(), 20)), /broke off/],
      [says('```json\n{"name": "add-box", "arguments": {"x": 1, "y": 1}}\n```'), /commands as text/],
      [says('<tool_call>{"name":"show"}</tool_call>'), /commands as text/],
      // Once more, because small models do this now and then.
      [[says('<think>nothing but thoughts</think>'), says('')], /gave no answer/],
      [says('x'.repeat(61_000)), /did not stop writing/]
    ]
    const { a } = await talking(cases.flatMap(([r]) => r))
    for (const [, why] of cases) {
      await a.call('helperNew')
      await say(a, 'Go')
      expect(notes(a), String(why)).toEqual([expect.stringMatching(why)])
      expect(steps(a)).toEqual([])
    }
    await say(a, 'Go')
    expect(answered(a)).toMatchObject({ text: 'Fine.' })
  })

  it('that wants a break gets one, and the message goes on', async () => {
    const busy = sends(429, { error: { message: 'slow down' } })
    const { a, m } = await talking([calls(['set', { size: '2k' }]), busy, sends(429, { error: { message: 'slow down' } }, { 'retry-after': '0' }), says('It is 2K now.')])
    await say(a, 'Go')
    expect(notes(a)).toEqual([])
    expect(steps(a)).toMatchObject([{ cmd: 'set', state: 'done' }])
    expect(answered(a)).toMatchObject({ text: 'It is 2K now.' })
    expect(m.chats()).toHaveLength(4)
    // Stop does not wait for the end of it.
    m.replies.push(sends(429, { error: { message: 'slow down' } }, { 'retry-after': '20' }))
    await a.call('helperSend', 'Go')
    await until(() => m.chats().length === 5)
    await a.call('helperStop')
    expect(state(a).busy).toBeNull()
  })

  it('that cuts an answer off says so, and half a command is not carried out', async () => {
    const cut = (delta: object): Reply => lines(`data: ${JSON.stringify({ choices: [{ delta, finish_reason: 'length' }] })}\n\n`, 'data: [DONE]\n\n')
    const half = cut({ tool_calls: [{ index: 0, id: 'c', function: { name: 'set', arguments: '{"size":"2' } }] })
    const { a } = await talking([half, half, cut({ content: '<think>I have to' }), cut({ content: '<think>I have to' }), cut({ content: 'A long answer' })])
    for (let i = 0; i < 2; i++) {
      await a.call('helperNew')
      await say(a, 'Go')
      expect(notes(a)).toEqual([expect.stringMatching(/no room left/)])
      expect(steps(a)).toEqual([])
    }
    await a.call('helperNew')
    await say(a, 'Go')
    expect(answered(a)).toMatchObject({ text: 'A long answer' })
  })

  it('gets less of the talk when it was too much, and then a sentence', async () => {
    const full = sends(400, error("This model's maximum context length is 4096 tokens"))
    const { a, m } = await talking([says('a '.repeat(900)), says('b '.repeat(900)), says('c '.repeat(900)), full, says('Now it fits.'), full, full])
    for (let i = 0; i < 3; i++) await say(a, 'Go '.repeat(200))
    await say(a, 'Go')
    expect(answered(a)).toMatchObject({ text: 'Now it fits.' })
    expect(m.chats()[4].text.length).toBeLessThan(m.chats()[3].text.length)
    await say(a, 'Go')
    expect(notes(a)).toEqual([expect.stringMatching(/New talk.*8192/)])
  })

  it('that is not there, or says nothing, is not waited for for ever', async () => {
    const { a, m } = await talking([thinks], { server: 'ollama', deps: { helperLimits: { ...LIMITS, silentMs: 150 } } })
    await say(a, 'Go')
    expect(notes(a)).toEqual([expect.stringMatching(/^Ollama said nothing for a long time/)])
    await until(() => m.left === 1)
    const gone = await fakeModel()
    await a.call('helperSetup', { url: 'http://127.0.0.1:1/v1', model: 'm' })
    await a.call('helperNew')
    await say(a, 'Go')
    expect(notes(a)).toEqual(['Ollama does not answer at 127.0.0.1:1. Start it on this PC, then try again.'])
    expect((await a.call('helperModels')).message).toMatch(/does not answer/)
    expect(gone.asks).toEqual([])
  })
})
