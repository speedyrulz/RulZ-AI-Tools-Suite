// The parts of the helper by themselves: addresses, the key, the setup, tools, what a model sees, and what it is reminded of.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { COMMAND_NAMES, COMMANDS } from '@shared/commands'
import type { AppState } from '@shared/types'
import { noCard } from '../../../src/main/engine/control'
import { explainExit } from '../../../src/main/engine/failure'
import { shown } from '../../../src/main/helper/client'
import { HelperKey } from '../../../src/main/helper/key'
import { LANGUAGE, messagesFor, type Turn } from '../../../src/main/helper/memory'
import { readAddress } from '../../../src/main/helper/place'
import { PROMPT } from '../../../src/main/helper/prompt'
import { change, checkPatch, HelperSetupFile, NOT_SET, USUAL } from '../../../src/main/helper/setup'
import { readCall, TOOLS } from '../../../src/main/helper/tools'
import { sentenceFor } from '../../../src/main/helper/view'
import { importProblem } from '../../../src/main/wangp/install'
import { put, ran, tempFolder } from '../helpers'
import { storage } from './fakeModel'

describe('an address', () => {
  const place = (text: string): string => readAddress(text).place

  it('is on this PC, in the own network or online', () => {
    for (const pc of ['http://127.0.0.1:11434/v1', 'http://localhost:1234', 'http://LOCALHOST.:1/v1', 'http://[::1]:8080', 'http://127.9.9.9', 'http://2130706433/v1', 'http://0x7f.1/v1', 'http://0177.0.0.1', 'http://127.1', 'http://[::ffff:127.0.0.1]:80', 'http://[0:0:0:0:0:0:0:1]']) expect(place(pc), pc).toBe('pc')
    for (const near of ['http://10.0.0.5', 'http://172.16.0.1', 'http://172.31.255.1', 'http://192.168.1.20:11434', 'http://169.254.3.4', 'http://[fd12:3456::1]', 'http://[fc00::1]', 'http://[fe80::1]', 'http://[febf::1]', 'http://[::ffff:192.168.1.2]']) expect(place(near), near).toBe('network')
    for (const far of ['https://openrouter.ai/api/v1', 'https://8.8.8.8', 'https://172.32.0.1', 'https://172.15.0.1', 'https://192.169.1.1', 'https://11.0.0.1', 'https://[2001:db8::1]', 'https://[::ffff:8.8.8.8]', 'https://[fec0::1]', 'https://localhost.example.com', 'https://127.0.0.1.example.com', 'https://local', 'https://nas.local:1234', 'https://10.0.0.1.nip.io', 'https://[::7f00:1]']) expect(place(far), far).toBe('online')
  })

  it('is written in one way', () => {
    const url = (text: string): string => readAddress(text).url
    expect(['http://127.0.0.1:11434', 'http://127.0.0.1:11434/', ' http://127.0.0.1:11434/v1/ ', '127.0.0.1:11434', 'http://127.0.0.1:11434/v1/chat/completions', 'http://127.0.0.1:11434/v1/models'].map(url)).toEqual(Array(6).fill('http://127.0.0.1:11434/v1'))
    expect(url('openrouter.ai/api/v1')).toBe('https://openrouter.ai/api/v1')
    expect(url('localhost:1234')).toBe('http://localhost:1234/v1')
    expect(readAddress('http://localhost.:1234/v1').origin).toBe('http://localhost:1234')
    expect(readAddress('https://Example.com:443/a/v1')).toEqual({ url: 'https://example.com/a/v1', origin: 'https://example.com', place: 'online' })
  })

  it('is refused when it is none, leads nowhere or carries something', () => {
    for (const [text, why] of [
      ['', /not an address/], [5, /not an address/], ['http://', /not an address/], ['javascript:alert(1)', /not an address/], ['a'.repeat(3000), /not an address/],
      ['file:///C:/x', /begin with http/], ['ftp://127.0.0.1', /begin with http/], ['ws://127.0.0.1', /begin with http/],
      ['http://me:secret@127.0.0.1', /name and password/], ['user@example.com', /name and password/], ['http://127.0.0.1/v1?key=1', /after \?/], ['http://127.0.0.1/v1#x', /after \?/],
      ['http://0.0.0.0:11434', /127\.0\.0\.1/], ['http://0:11434', /127\.0\.0\.1/], ['http://[::]:11434', /127\.0\.0\.1/], ['http://[::ffff:0.0.0.0]', /127\.0\.0\.1/],
      ['http://nas.local:1234/v1', /number of that PC/], ['nas.local:1234', /number of that PC/], ['http://NAS.local./v1', /number of that PC/],
      ['http://example.com/v1', /https/], ['http://8.8.8.8', /https/], ['http://127.0.0.1.example.com', /https/]
    ] as const) expect(() => readAddress(text), String(text)).toThrow(why)
  })
})

describe('the key', () => {
  const KEY = 'sk-or-v1-0123456789abcdef'
  const file = (root: string): string => join(root, 'helper-key.json')

  it('is kept encrypted, belongs to one server and comes back', async () => {
    const root = tempFolder()
    const key = new HelperKey(file(root), storage)
    await key.set('https://a.example', ` ${KEY}\n`)
    expect([key.for('https://a.example'), key.for('https://b.example'), key.for('http://a.example')]).toEqual([KEY, null, null])
    expect(readFileSync(file(root), 'utf8')).not.toContain(KEY)
    const again = new HelperKey(file(root), storage)
    expect(again.for('https://a.example')).toBe(KEY)
    await again.forget('https://a.example')
    expect(again.for('https://a.example')).toBeNull()
    expect(JSON.parse(readFileSync(file(root), 'utf8'))).toEqual({})
    expect(new HelperKey(file(root), storage).for('https://a.example')).toBeNull()
  })

  it('of one server stays when another one gets its own', async () => {
    const root = tempFolder()
    const key = new HelperKey(file(root), storage)
    await key.set('https://a.example', KEY)
    await key.set('https://b.example', 'another-key')
    for (const k of [key, new HelperKey(file(root), storage)]) expect([k.for('https://a.example'), k.for('https://b.example')]).toEqual([KEY, 'another-key'])
    await key.forget('https://b.example')
    for (const k of [key, new HelperKey(file(root), storage)]) expect([k.for('https://a.example'), k.for('https://b.example')]).toEqual([KEY, null])
  })

  it('is refused when Windows cannot encrypt or when it is none', async () => {
    const root = tempFolder()
    await expect(new HelperKey(file(root), { ...storage, isEncryptionAvailable: () => false }).set('https://a.example', KEY)).rejects.toThrow(/cannot encrypt/)
    const key = new HelperKey(file(root), storage)
    for (const wrong of ['', '  ', 'two words', 'line\nbreak', 'größe', 'x'.repeat(1001)]) await expect(key.set('https://a.example', wrong)).rejects.toThrow(/not a key/)
    expect(existsSync(file(root))).toBe(false)
  })

  it('of another PC, or a damaged file, is the same as none', () => {
    for (const content of ['{', '[]', '{"https://a.example":5}', `{"https://a.example":"${Buffer.from('other').toString('base64')}"}`]) {
      const root = tempFolder()
      put(file(root), content)
      expect(new HelperKey(file(root), storage).for('https://a.example')).toBeNull()
    }
  })

  it('is taken out of every text, also one that was there before', async () => {
    const key = new HelperKey(file(tempFolder()), storage)
    await key.set('https://a.example', 'first-secret')
    await key.set('https://a.example', 'first-secret-and-more')
    expect(key.scrub('a first-secret-and-more b first-secret c sk-abcdefghijkl d Bearer abcdefgh12345678')).toBe('a *** b *** c *** d Bearer ***')
    // A bearer is a person too.
    expect(key.scrub('The ring bearer on the left, called "bearer 2"')).toBe('The ring bearer on the left, called "bearer 2"')
    await key.set('https://a.example', 'ollama')
    expect(key.scrub('start ollama')).toBe('start ollama')
  })
})

describe('the setup', () => {
  it('takes the usual address of a server and forgets the model', () => {
    const ollama = change(NOT_SET, { server: 'ollama' })
    expect(ollama).toEqual({ server: 'ollama', url: 'http://127.0.0.1:11434/v1', model: '', sharesCard: true, agreed: null })
    const chosen = change(ollama, { model: ' small ', sharesCard: false })
    expect(chosen).toMatchObject({ model: 'small', sharesCard: false })
    expect(change(chosen, { server: 'ollama' })).toEqual(chosen)
    expect(change({ ...chosen, agreed: 'https://openrouter.ai' }, { server: 'openrouter' })).toEqual({ server: 'openrouter', url: 'https://openrouter.ai/api/v1', model: '', sharesCard: false, agreed: 'https://openrouter.ai' })
    expect(change(chosen, { server: null })).toMatchObject({ server: null, url: '', model: '' })
    expect(change(chosen, { url: '127.0.0.1:11434/other' })).toMatchObject({ url: 'http://127.0.0.1:11434/other', model: 'small' })
    expect(change(chosen, { url: 'http://192.168.1.2:11434' })).toMatchObject({ model: '', sharesCard: false })
    expect(USUAL.llmsuite).toBe('http://127.0.0.1:1234/v1')
    expect(() => change(NOT_SET, { url: 'http://127.0.0.1' })).toThrow(/server first/)
    expect(() => change(change(NOT_SET, { server: 'openrouter' }), { url: 'https://example.com/v1' })).toThrow(/only this address/)
    expect(() => change(chosen, { url: 'http://example.com' })).toThrow(/https/)
  })

  it('brings back what was chosen for a server, also after a restart', async () => {
    const path = join(tempFolder(), 'helper.json')
    const file = new HelperSetupFile(path)
    const mine = { server: 'other', url: 'http://192.168.1.5:9000/v1', model: 'mine', sharesCard: true } as const
    await file.set(change(NOT_SET, mine))
    await file.set(change(file.get(), { server: 'openrouter' }, file.kept))
    expect(file.get()).toMatchObject({ server: 'openrouter', url: USUAL.openrouter, model: '', sharesCard: false })
    for (const f of [file, new HelperSetupFile(path)]) expect(change(f.get(), { server: 'other' }, f.kept)).toEqual({ ...mine, agreed: null })
    // Another address at once: the model of the old one does not belong to it.
    expect(change(file.get(), { server: 'other', url: 'http://10.0.0.1/v1' }, file.kept)).toMatchObject({ model: '', sharesCard: false })
    put(path, JSON.stringify({ kept: { other: { url: 'http://example.com/v1', model: 'm' }, x: {}, ollama: 5 } }))
    expect(new HelperSetupFile(path).kept).toEqual({ other: { url: '', model: '', sharesCard: false } })
  })

  it('takes nothing else from the window', () => {
    for (const wrong of [null, 'ollama', [], { server: 'claude' }, { agreed: 'https://openrouter.ai' }, { url: 5 }, { model: null }, { model: 'a\nb' }, { model: 'x'.repeat(301) }, { sharesCard: 'yes' }, { constructor: 1 }]) expect(checkPatch(wrong), JSON.stringify(wrong)).toBeNull()
    expect(checkPatch({ server: null, url: '', model: '', sharesCard: true })).not.toBeNull()
  })

  it('checks every field of its file', async () => {
    const read = (content: unknown): unknown => {
      const path = put(join(tempFolder(), 'helper.json'), typeof content === 'string' ? content : JSON.stringify(content))
      return new HelperSetupFile(path).get()
    }
    const fine = { server: 'other', url: 'https://example.com/v1', model: 'm', sharesCard: false, agreed: 'https://example.com' }
    expect(read(fine)).toEqual(fine)
    for (const none of ['{', [], { ...fine, server: 'x' }, {}]) expect(read(none)).toEqual(NOT_SET)
    expect(read({ ...fine, url: 'http://example.com/v1' })).toMatchObject({ url: '', model: '' })
    expect(read({ ...fine, server: 'openrouter' })).toMatchObject({ url: USUAL.openrouter, model: '' })
    expect(read({ ...fine, agreed: 'https://example.com/v1' })).toMatchObject({ agreed: null })
    expect(read({ server: 'ollama', url: 5, model: 5, sharesCard: 5, agreed: 5 })).toEqual(change(NOT_SET, { server: 'ollama' }))
    const path = join(tempFolder(), 'helper.json')
    await new HelperSetupFile(path).set(change(NOT_SET, { server: 'lmstudio', model: 'q' }))
    expect(new HelperSetupFile(path).get()).toMatchObject({ server: 'lmstudio', model: 'q' })
  })
})

describe('the tools', () => {
  const names = TOOLS.map((t) => t.function.name)

  it('are the commands the helper may use, without paths', () => {
    expect(names).toEqual(COMMAND_NAMES.filter((n) => COMMANDS[n].helper !== 'no'))
    for (const no of ['open', 'close', 'box-photo', 'save-project', 'quit']) expect(names).not.toContain(no)
    const start = TOOLS.find((t) => t.function.name === 'start')!
    expect(start.function.parameters.properties).toEqual({})
    expect(JSON.stringify(TOOLS)).not.toMatch(/"(path|out|download)":/)
    expect(TOOLS.find((t) => t.function.name === 'add-box')!.function.parameters).toMatchObject({ required: ['x', 'y'], properties: { x: { type: 'number' }, frame: { type: 'integer' }, follow: { type: 'boolean' } } })
  })

  it('and the rules leave room for a talk on a small context', () => {
    // About four letters are a token: 2500 of 4096.
    expect(JSON.stringify(TOOLS).length + PROMPT.length).toBeLessThan(11_000)
  })

  it('read numbers and switches that came as text', () => {
    expect(readCall('add_box', '{"x":"50","y":"12.5 %","follow":"yes","name":7,"width":null}')).toEqual({ ok: true, cmd: 'add-box', args: { x: 50, y: 12.5, follow: true, name: '7' } })
    expect(readCall('shot', '{"number":"2","on":"off"}')).toMatchObject({ args: { number: 2, on: false } })
    expect(readCall('set', '{"mode":" Upscale ","faithful":0}')).toMatchObject({ args: { mode: 'upscale', faithful: false } })
    for (const none of ['', '{}', 'null']) expect(readCall('show', none)).toEqual({ ok: true, cmd: 'show', args: {} })
    expect(readCall('start', '{"download":true}')).toEqual({ ok: true, cmd: 'start', args: {} })
  })

  it('pass over values that say nothing, as small models send them', () => {
    const args = (name: string, given: object): unknown => {
      const r = readCall(name, JSON.stringify(given))
      return r.ok ? r.args : r.message
    }
    expect(args('faces', { frame: 1, second: 0 })).toEqual({ frame: 1 })
    expect(args('faces', { frame: 57, second: 0 })).toEqual({ frame: 57 })
    expect(args('faces', { frame: 1, second: 2.5 })).toEqual({ second: 2.5 })
    expect(args('faces', { frame: 0, second: 2.5 })).toEqual({ second: 2.5 })
    // Nobody knows which of the two is meant.
    expect(args('faces', { frame: 57, second: 2.5 })).toMatch(/not both/)
    expect(args('show', { frame: 1 })).toEqual({})
    expect(args('set', { size: '2k', mode: '', faithful: null })).toEqual({ size: '2k' })
    expect(args('box', { box: 'b1', text: '' })).toEqual({ box: 'b1', text: '' })
    expect(args('add-box', { x: 1, y: 2, box: 'face1' })).toEqual({ x: 1, y: 2, name: 'face1' })
    expect(args('add-box', { x: 1, y: 2, box: 'b1', name: 'Face' })).toEqual({ x: 1, y: 2, name: 'Face' })
  })

  it('say what is wrong', () => {
    for (const [name, args, why] of [
      ['fly', '{}', /no tool "fly".*show/], ['constructor', '{}', /no tool/], ['quit', '{}', /may not/], ['open', '{"path":"C:\\\\a.mp4"}', /may not/],
      ['show', '{"a"', /no JSON/], ['show', '[1]', /by name/], ['add-box', '{"x":50}', /needs "y"/], ['add-box', '{"x":"left","y":1}', /number from 0 to 100/], ['add-box', '{"x":500,"y":1}', /number from 0 to 100/],
      ['start', '{"out":"C:\\\\x"}', /cannot give start a "out"/], ['set', '{"__proto__":{"mode":"hdr"}}', /has no "__proto__"/]
    ] as const) {
      const r = readCall(name, args)
      expect(!r.ok && r.message, name + args).toMatch(why)
    }
    expect(readCall('quit', '{}')).toMatchObject({ cmd: 'quit' })
  })
})

describe('what a model sees of a sentence', () => {
  const state = {
    source: { info: { name: 'My trip (1).mp4', path: 'D:\\Private\\My trip (1).mp4', kind: 'video' }, project: { boxes: [], taomate: { photos: [] } } },
    job: { sourceName: 'old.mov' }, results: [], known: [], engine: { folder: null },
    settings: { outputDir: 'D:\\Out Folder', engineDir: '/home/me/engine', ownWangp: null, extraModels: null }
  } as unknown as AppState

  it('has no name of a file and no path', () => {
    expect(sentenceFor('my trip (1).MP4 was changed since you opened it. Open it again.', state)).toBe('the open video was changed since you opened it. Open it again.')
    expect(sentenceFor('Less than 2 GB are free on the drive of D:\\Out Folder. Free some space.', state)).toBe('Less than 2 GB are free on the drive of a folder of the person. Free some space.')
    expect(sentenceFor('old.mov is at work.', state)).toBe('the file of the render is at work.')
    for (const path of ['The drive X: with X:\\St. Anna\\x is gone. Connect it.', 'D:/a', '\\\\server\\share', 'see /home/anna/x.', 'ENOENT: open "/root/a/b"', 'file:///C:/x', '~/a/b']) expect(sentenceFor(path, state), path).toMatch(/^The app gave a reason that names a file/)
    // What the engine makes is named after the source and is in no list.
    for (const made of ['My trip (1)_2k_1.mp4', 'my trip (1)_2k_hdr (2).mkv', 'My_trip_1_ab12_whole.mkv', 'old_objects.png']) expect(sentenceFor(`Could not write ${made}. The log on the Engine page says why.`, state), made).toBe('Could not write a file of the render. The log on the Engine page says why.')
    for (const unknown of ['Could not write Anna privat.MP4.', 'RuntimeError: anna_private.safetensors']) expect(sentenceFor(unknown, state)).toMatch(/^The app gave a reason that names a file/)
    for (const fine of ['Denoising 3/8', 'x 50, y 20 and/or 3', 'Look at https://example.com/a/b.', 'Nothing changed: it was set.']) expect(sentenceFor(fine, state)).toBe(fine)
  })
})

describe('the log', () => {
  const state = { source: null, job: null, results: [], known: [], engine: { folder: null }, settings: {} } as unknown as AppState
  it('is for the person and not for a model', () => {
    const all = explainExit(5, ['RuntimeError: Anna and her words'], 'during the render')
    expect(all).toContain('Anna and her words')
    expect(sentenceFor(all, state)).toMatch(/stopped unexpectedly during the render.*Engine page\.$/)
    expect(sentenceFor('WanGP stopped with an error: Anna: 5. 7. The log on the Engine page has the details.', state)).toBe('WanGP stopped with an error. The log on the Engine page has the details.')
    expect(sentenceFor(`The engine's Python does not work. ${importProblem(ran('ImportError: Anna'))}`, state)).toBe("The engine's Python does not work.")
    expect(sentenceFor(noCard('Anna'), state)).toMatch(/then check again\.$/)
    // As engine/upscaler/wangp.py says it.
    expect(sentenceFor('There is not enough space for the models. Anna. 5 GB', state)).toBe('There is not enough space for the models.')
    expect(sentenceFor('A part of WanGP is missing or does not start (Anna (5)). Set the engine up again on the Engine page.', state)).toBe('A part of WanGP is missing or does not start. Set the engine up again on the Engine page.')
    expect(sentenceFor('WanGP did not start: Anna. The log has the details.', state)).toBe('WanGP did not start. The log has the details.')
  })
})

describe('what a model thinks', () => {
  it('is not shown, not even for a moment', () => {
    expect(shown('<think>a\nb</think>\n\nDone.')).toBe('Done.')
    expect(shown('<think>still at it')).toBe('')
    expect(shown('no beginning</think>Done.')).toBe('Done.')
    expect(shown('Yes <thi')).toBe('Yes')
    expect(shown('a < b and a <b')).toBe('a < b and a <b')
    expect(shown('<THINKING>x</THINKING>Ok<think>y')).toBe('Ok')
  })
})

describe('what a model is reminded of', () => {
  const round = (n: number, size = 20): Turn['rounds'][number] => ({ text: '', calls: [{ id: `a${n}`, name: 'show', args: '{}' }, { id: `b${n}`, name: 'faces', args: '{"frame":1}' }], answers: [JSON.stringify({ said: `s${n}`, more: 'x'.repeat(size) }), 'y'.repeat(size)] })
  const turn = (n: number, rounds: number, size?: number): Turn => ({ asked: `q${n}`, rounds: Array.from({ length: rounds }, (_, i) => round(n * 100 + i, size)), answer: n % 2 ? `a${n}` : null })

  /** As the servers want it: every call is followed by its answers, and the sides take turns. */
  function mustBeWhole(turns: Turn[], room: number): ReturnType<typeof messagesFor> {
    const all = messagesFor(turns, room)
    expect(all[0].role).toBe('user')
    let open: string[] = []
    let last = ''
    for (const m of all) {
      if (m.role === 'tool') expect(open.shift()).toBe(m.tool_call_id)
      else {
        expect(open).toEqual([])
        expect(m.role).not.toBe(last)
      }
      last = m.role
      open = m.tool_calls?.map((c) => c.id) ?? open
    }
    expect(open).toEqual([])
    return all
  }

  it('fits, and a call and its answers stay together', () => {
    const turns = [turn(1, 3, 3000), turn(2, 1, 3000), turn(3, 0), turn(4, 12, 3000)]
    for (const room of [100, 3000, 9000, 20_000, 1e6]) {
      const all = mustBeWhole(turns, room)
      expect(all.filter((m) => m.role === 'user').at(-1)!.content).toBe(`q4${LANGUAGE}`)
      expect(all.at(-1)!.content).toHaveLength(3000)
      // The last round is always whole, whatever it takes.
      expect(JSON.stringify(all).length).toBeLessThan(Math.max(room, 6000) * 1.3 + 500)
    }
    const all = mustBeWhole(turns, 1e6)
    // With room enough every answer to the newest message is whole, and only the last two rounds without it.
    expect(all.filter((m) => m.content.length > 2000)).toHaveLength(24)
    expect(mustBeWhole(turns, 20_000).filter((m) => m.content.length > 2000)).toHaveLength(4)
    expect(all[2].content).toBe('{"said":"s100"}')
    expect(all.filter((m) => m.role === 'user').map((m) => m.content)).toEqual(['q1', 'q2', 'q3', `q4${LANGUAGE}`])
  })

  it('has an answer for a call that was not carried out, and no broken JSON', () => {
    const broken: Turn = { asked: 'q', rounds: [{ text: '', calls: [{ id: '1', name: 'a b', args: '{"x' }, { id: '2', name: 'show', args: '[]' }], answers: ['one'] }], answer: null }
    const [, asked, , second] = mustBeWhole([broken], 1e5)
    expect(asked.tool_calls!.map((c) => c.function)).toEqual([{ name: 'a_b', arguments: '{}' }, { name: 'show', arguments: '{}' }])
    expect(second.content).toMatch(/not carried out/)
  })
})
