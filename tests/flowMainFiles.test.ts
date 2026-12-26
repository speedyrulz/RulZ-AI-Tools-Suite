import { mkdirSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  CAPTION_MAX, findPicture, folderOf, itemsOf, loadRun, readLog, REPORT_TAIL, ResultCache, rowOf, RunCache, runIdOf, stateOf, stepReportOf, ThumbCache,
  type PictureDeps
} from '../src/main/flowFiles'
import { makeRun, picture, PNG, tempDir, type TestRun } from './flowMainRun'

// The run folders as the Workflows window sees them, and the pictures it is sent (src/main/flowFiles.ts).

let dir = ''
let run: TestRun
const TOKEN = 'a'.repeat(32)

beforeEach(() => {
  dir = tempDir()
  run = makeRun(join(dir, 'runs'))
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

describe('run ids', () => {
  it('are 16 hex characters of the folder, the same however the folder is written', () => {
    const id = runIdOf(run.folder)
    expect(id).toMatch(/^[0-9a-f]{16}$/)
    expect(runIdOf(run.folder.toUpperCase())).toBe(id)
    expect(runIdOf(join(run.folder, '..', 'mira'))).toBe(id)
    expect(runIdOf(join(dir, 'runs', 'other'))).not.toBe(id)
  })

  it('lead back to a folder only among the launcher\'s own run folders', () => {
    const id = runIdOf(run.folder)
    expect(folderOf(id, [join(dir, 'x'), run.folder])).toBe(run.folder)
    expect(folderOf(id, [join(dir, 'x')])).toBeNull()
    for (const bad of [run.folder, `${id}0`, '../../x', null, 5, { id }]) expect(folderOf(bad, [run.folder])).toBeNull()
  })

  it('do not match when written in capitals', () => {
    // An id can be all digits (about 1 in 1,800), and then capitals change nothing: take a folder whose id has a letter.
    const folder = Array.from({ length: 20 }, (_, n) => join(dir, 'runs', `r${n}`)).find((f) => /[a-f]/.test(runIdOf(f)))!
    const id = runIdOf(folder)
    expect(folderOf(id, [folder])).toBe(folder)
    expect(folderOf(id.toUpperCase(), [folder])).toBeNull()
  })
})

describe('the state the window is given', () => {
  it('is the runner\'s, or a stopped one before the runner took the start, or a failed one when it is damaged', async () => {
    let r = (await loadRun(run.folder))!
    expect(stateOf(r).status).toBe('done')
    rmSync(join(run.folder, 'state.json'))
    r = (await loadRun(run.folder))!
    expect(r).toMatchObject({ state: null, damaged: false })
    expect(stateOf(r)).toMatchObject({ status: 'stopped', step: '1-collect' })
    writeFileSync(join(run.folder, 'state.json'), '{ half')
    r = (await loadRun(run.folder))!
    expect(r.damaged).toBe(true)
    expect(stateOf(r)).toMatchObject({ status: 'failed', steps: { '1-collect': { state: 'failed' } } })
    writeFileSync(join(run.folder, 'state.json'), JSON.stringify({ ...run.state, version: 9 }))
    expect(stateOf((await loadRun(run.folder))!).status).toBe('failed')
  })

  it('is no run at all without a workflow', async () => {
    rmSync(join(run.folder, 'workflow.json'))
    expect(await loadRun(run.folder)).toBeNull()
  })

  it('makes the row of the Runs page', async () => {
    const row = rowOf((await loadRun(run.folder))!, false)
    expect(row).toMatchObject({ id: runIdOf(run.folder), name: 'mira', shown: 'done', step: '4-caption', stepNumber: 4, steps: 4, startedAt: 1000, endedAt: 2000 })
  })

  it('says in it that every step is done, also when the workflow did not come to a good end', async () => {
    const row = async (): Promise<unknown> => rowOf((await loadRun(run.folder))!, false)
    run.state.status = 'failed'
    run.save()
    expect(await row()).toMatchObject({ shown: 'failed', allDone: true })
    run.state.steps['4-caption'].state = 'failed'
    run.save()
    expect(await row()).not.toHaveProperty('allDone')
    writeFileSync(join(run.folder, 'state.json'), '{')
    expect(await row()).not.toHaveProperty('allDone')
  })
})

describe('the log', () => {
  it('is the newest lines first, waiting shown as info, and lines that are not events left out', async () => {
    run.event({ at: 1, step: null, level: 'info', text: 'first' })
    run.event({ at: 2, step: '2-review', level: 'waiting', text: 'look' })
    writeFileSync(join(run.folder, 'events.jsonl'), 'not json\n{"at":3}\n', { flag: 'a' })
    run.event({ at: 4, step: '4-caption', level: 'error', text: 'broke' })
    expect(await readLog(run.folder)).toEqual([
      { at: 4, level: 'error', text: 'broke', step: '4-caption' },
      { at: 2, level: 'info', text: 'look', step: '2-review' },
      { at: 1, level: 'info', text: 'first', step: null }
    ])
    expect(await readLog(run.folder, 1)).toHaveLength(1)
  })

  it('is empty when there is none yet', async () => {
    expect(await readLog(run.folder)).toEqual([])
  })

  it('reads only the end of a large file', async () => {
    const line = JSON.stringify({ at: 1, step: null, level: 'info', text: 'x'.repeat(1000) }) + '\n'
    writeFileSync(join(run.folder, 'events.jsonl'), line.repeat(2000))
    const log = await readLog(run.folder, 1000)
    expect(log.length).toBeGreaterThan(200)
    expect(log.length).toBeLessThan(300)
  })
})

describe('the items of a step', () => {
  it('come from a result that is read again once the cache was cleared', async () => {
    run.result([picture(run, 'a1')])
    const cache = new ResultCache()
    const out = join(run.folder, 'steps', '4-caption')
    const first = await cache.get(out)
    expect(first?.items).toHaveLength(1)
    expect(await cache.get(out)).toBe(first)
    cache.clear()
    const again = await cache.get(out)
    expect(again).not.toBe(first)
    expect(again).toEqual(first)
  })

  it('have their caption, with the user\'s corrections, cut at 4,000 characters, and their problems', async () => {
    const long = 'é'.repeat(CAPTION_MAX + 50)
    run.result([picture(run, 'a1'), picture(run, 'b2', long, 'b2.png', ['Too short.']), { id: 'c3', state: 'left-out', reason: 'blurred', from: 'c3' }])
    run.state.corrections['4-caption'] = { leaveOut: [], captions: { a1: 'fixed by hand' } }
    run.save()
    const items = await itemsOf((await loadRun(run.folder))!, '4-caption', TOKEN, new ResultCache())
    expect(Array.isArray(items)).toBe(true)
    const [a, b, c] = items as Exclude<typeof items, string>
    expect(a).toMatchObject({ id: 'a1', state: 'done', caption: 'fixed by hand', problems: [], more: { size: 1 } })
    expect(a.more).not.toHaveProperty('caption')
    expect(a.more).not.toHaveProperty('file')
    expect(a.more).not.toHaveProperty('sha256')
    expect(a.thumb).toBe(`rulz://flow/${TOKEN}/${runIdOf(run.folder)}/4-caption/1/a1/thumb?v=${a.thumb.split('?v=')[1]}`)
    expect([...b.caption!]).toHaveLength(CAPTION_MAX)
    expect(b.problems).toEqual(['Too short.'])
    expect(c).toMatchObject({ id: 'c3', state: 'left-out', reason: 'blurred', caption: null, problems: [], thumb: '', full: '' })
  })

  it('are a sentence for a step without a result, or no such step', async () => {
    const r = (await loadRun(run.folder))!
    expect(await itemsOf(r, '4-caption', TOKEN, new ResultCache())).toBe('This step has no result yet.')
    expect(await itemsOf(r, '2-review', TOKEN, new ResultCache())).toBe('There is no such step.')
    expect(await itemsOf(r, 'nope', TOKEN, new ResultCache())).toBe('There is no such step.')
  })
})

describe('rulz://flow pictures', () => {
  const thumbs: string[] = []
  const deps = (over: Partial<PictureDeps> = {}): PictureDeps => ({
    token: TOKEN,
    runs: async () => [run.folder],
    results: new ResultCache(),
    thumb: async (file) => {
      thumbs.push(file)
      return { type: 'image/png', body: Buffer.from('small') }
    },
    ...over
  })
  const url = (rest: string, size = 'full', token = TOKEN): URL => new URL(`rulz://flow/${token}/${runIdOf(run.folder)}/4-caption/1/${rest}/${size}`)

  it('serves a finished picture of the step, the copy for the grid made smaller', async () => {
    run.result([picture(run, 'a1')])
    expect(await findPicture(url('a1'), deps())).toEqual({ status: 200, type: 'image/png', file: realpathSync.native(join(run.out, 'a1.png')) })
    const small = await findPicture(url('a1', 'thumb'), deps())
    expect(small).toMatchObject({ status: 200, body: Buffer.from('small') })
    // (the original when no smaller copy can be made)
    expect(await findPicture(url('a1', 'thumb'), deps({ thumb: async () => null }))).toMatchObject({ status: 200, file: expect.stringMatching(/a1\.png$/) })
  })

  it('is a 404 for a wrong token, run, step, attempt, size or item', async () => {
    run.result([picture(run, 'a1'), { id: 'c3', state: 'left-out', reason: 'x', from: 'c3' }])
    const id = runIdOf(run.folder)
    for (const u of [
      url('a1', 'full', 'b'.repeat(32)),
      url('a1', 'full', 'a'.repeat(31)),
      new URL(`rulz://flow/${TOKEN}/${'0'.repeat(16)}/4-caption/1/a1/full`),
      new URL(`rulz://flow/${TOKEN}/${id}/3-prepare/1/a1/full`),
      new URL(`rulz://flow/${TOKEN}/${id}/4-caption/2/a1/full`),
      new URL(`rulz://catalog/${TOKEN}/${id}/4-caption/1/a1/full`),
      url('a1', 'big'),
      url('zz'),
      url('c3')
    ]) {
      expect(await findPicture(u, deps()), u.href).toEqual({ status: 404 })
    }
  })

  it('is a 404 for a way out of the folder with ..', async () => {
    run.result([picture(run, 'a1')])
    writeFileSync(join(run.folder, 'secret.png'), PNG)
    const id = runIdOf(run.folder)
    for (const u of [
      `rulz://flow/${TOKEN}/${id}/4-caption/1/a1/../../../secret.png/full`,
      `rulz://flow/${TOKEN}/${id}/4-caption/1/%2e%2e/full`,
      `rulz://flow/${TOKEN}/${id}/4-caption/1/..%2F..%2Fsecret/full`,
      `rulz://flow/${TOKEN}/${id}/..%5C..%5Csecret.png/1/a1/full`
    ]) {
      expect(await findPicture(new URL(u), deps()), u).toEqual({ status: 404 })
    }
    // a result.json that names a file outside, or an absolute path, is not one the runner accepts: nothing is served
    run.result([{ ...(picture(run, 'b2') as object), file: '../../secret.png' }])
    expect(await findPicture(url('b2'), deps())).toEqual({ status: 404 })
    run.result([{ ...(picture(run, 'b2') as object), file: 'C:/Windows/win.ini' }])
    expect(await findPicture(url('b2'), deps())).toEqual({ status: 404 })
  })

  it('is a 404 for a link that leads out of the step\'s folder, or a step folder that leads out of the run', async () => {
    const outside = join(dir, 'outside')
    mkdirSync(outside)
    writeFileSync(join(outside, 'p.png'), PNG)
    symlinkSync(outside, join(run.out, 'link'), 'junction')
    run.result([{ ...(picture(run, 'a1') as object), file: 'link/p.png' }])
    expect(await findPicture(url('a1'), deps())).toEqual({ status: 404 })
    // the step's folder itself
    rmSync(run.out, { recursive: true })
    const elsewhere = join(dir, 'elsewhere')
    mkdirSync(elsewhere)
    symlinkSync(elsewhere, run.out, 'junction')
    run.result([picture(run, 'a1')])
    expect(await findPicture(url('a1'), deps())).toEqual({ status: 404 })
  })

  it('serves only PNG, JPEG, WebP, GIF and BMP: never SVG', async () => {
    writeFileSync(join(run.out, 'x.svg'), '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>')
    writeFileSync(join(run.out, 'x.html'), '<script>alert(1)</script>')
    run.result([
      { ...(picture(run, 'a1') as object), file: 'x.svg' },
      { ...(picture(run, 'b2') as object), file: 'x.html' },
      picture(run, 'c3', 'c', 'c3.webp'),
      picture(run, 'd4', 'd', 'd4.JPG')
    ])
    writeFileSync(join(run.out, 'c3.webp'), Buffer.concat([Buffer.from('RIFF'), Buffer.alloc(4), Buffer.from('WEBPVP8 ')]))
    writeFileSync(join(run.out, 'd4.JPG'), Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0, 0x10]))
    expect(await findPicture(url('a1'), deps())).toEqual({ status: 404 })
    expect(await findPicture(url('b2'), deps())).toEqual({ status: 404 })
    expect(await findPicture(url('c3'), deps())).toMatchObject({ status: 200, type: 'image/webp' })
    expect(await findPicture(url('d4'), deps())).toMatchObject({ status: 200, type: 'image/jpeg' })
  })

  it('is a 404 when the bytes are not of the kind the name says', async () => {
    run.result([picture(run, 'a1'), picture(run, 'b2', 'b', 'b2.gif'), picture(run, 'c3', 'c', 'c3.bmp'), picture(run, 'd4', 'd', 'd4.webp'), picture(run, 'e5')])
    // (a page dressed as a picture, a PNG named .gif, a file too short, a RIFF that is not WebP)
    writeFileSync(join(run.out, 'a1.png'), '<html><script>alert(1)</script></html>')
    writeFileSync(join(run.out, 'c3.bmp'), 'B')
    writeFileSync(join(run.out, 'd4.webp'), Buffer.concat([Buffer.from('RIFF'), Buffer.alloc(4), Buffer.from('WAVEfmt ')]))
    writeFileSync(join(run.out, 'e5.png'), '')
    for (const id of ['a1', 'b2', 'c3', 'd4', 'e5']) for (const size of ['full', 'thumb'] as const) expect(await findPicture(url(id, size), deps()), id).toEqual({ status: 404 })
    writeFileSync(join(run.out, 'b2.gif'), 'GIF89a\x01\x00')
    writeFileSync(join(run.out, 'c3.bmp'), 'BM\x00\x00')
    expect(await findPicture(url('b2'), deps())).toMatchObject({ status: 200, type: 'image/gif' })
    expect(await findPicture(url('c3'), deps())).toMatchObject({ status: 200, type: 'image/bmp' })
  })

  it('reads a run again only when its files changed, with a RunCache', async () => {
    run.result([picture(run, 'a1')])
    const loaded = new RunCache()
    expect(await findPicture(url('a1'), deps({ loaded }))).toMatchObject({ status: 200 })
    // a new attempt of the step: the old address is gone
    const state = JSON.parse(readFileSync(join(run.folder, 'state.json'), 'utf8'))
    state.steps['4-caption'].attempt = 2
    writeFileSync(join(run.folder, 'state.json'), JSON.stringify(state, null, 2) + '  ')
    expect(await findPicture(url('a1'), deps({ loaded }))).toEqual({ status: 404 })
  })

  it('is a 404 for a run that is not in the launcher\'s list', async () => {
    run.result([picture(run, 'a1')])
    expect(await findPicture(url('a1'), deps({ runs: async () => [] }))).toEqual({ status: 404 })
  })
})

describe('the thumbnail cache', () => {
  const thumb = (n: number): { type: string; body: Buffer } => ({ type: 'image/png', body: Buffer.alloc(n) })

  it('makes one picture once when two ask for it together', async () => {
    run.result([picture(run, 'a1')])
    const file = join(run.out, 'a1.png')
    const cache = new ThumbCache()
    let made = 0
    const make = async (): Promise<{ type: string; body: Buffer }> => {
      made++
      await new Promise((r) => setTimeout(r, 10))
      return thumb(10)
    }
    const [a, b] = await Promise.all([cache.get(file, make), cache.get(file, make)])
    expect(made).toBe(1)
    expect(a).toBe(b)
    expect(cache.size).toBe(10)
    await cache.get(file, make)
    expect(made).toBe(1)
  })

  it('makes only a few at a time, and keeps no more than its bytes', async () => {
    const files = ['a1', 'b2', 'c3', 'd4', 'e5', 'f6']
    run.result(files.map((id) => picture(run, id)))
    const cache = new ThumbCache(25, 2)
    let now = 0
    let most = 0
    const make = async (): Promise<{ type: string; body: Buffer }> => {
      most = Math.max(most, ++now)
      await new Promise((r) => setTimeout(r, 5))
      now--
      return thumb(10)
    }
    await Promise.all(files.map((id) => cache.get(join(run.out, `${id}.png`), make)))
    expect(most).toBe(2)
    expect(cache.size).toBe(20)
  })

  it('does not stall on a making that fails', async () => {
    run.result([picture(run, 'a1'), picture(run, 'b2')])
    const cache = new ThumbCache(1000, 1)
    await expect(cache.get(join(run.out, 'a1.png'), () => Promise.reject(new Error('bad')))).rejects.toThrow('bad')
    expect(await cache.get(join(run.out, 'b2.png'), async () => thumb(3))).toEqual(thumb(3))
  })
})

describe('why a step stopped', () => {
  const HOME = 'C:\\Users\\Jeff'
  const logs = (name: string, data: string | Buffer): void => {
    mkdirSync(join(run.folder, 'logs'), { recursive: true })
    writeFileSync(join(run.folder, 'logs', name), data)
  }
  const report = async () => {
    run.save()
    const r = await stepReportOf((await loadRun(run.folder))!, '4-caption', HOME)
    if (typeof r === 'string') throw new Error(r)
    return r
  }

  it('reads the file of the attempt the state names', async () => {
    logs('4-caption.log', 'first\n')
    logs('4-caption-3.log', 'third\n')
    expect(await report()).toMatchObject({ attempt: 1, log: ['first'], logCut: false, logState: 'ok', error: null, runner: [] })
    run.state.steps['4-caption'].attempt = 3
    expect((await report()).log).toEqual(['third'])
  })

  it('does not show the log of the attempt before for one that failed before it began', async () => {
    logs('4-caption.log', 'it all went well\n')
    Object.assign(run.state.steps['4-caption'], { out: null, startedAt: null, error: { code: 'old', message: 'Update the app first.' } })
    expect(await report()).toMatchObject({ attempt: 2, error: 'Update the app first.', log: [], logState: 'none', runner: [] })
  })

  it('gives the error, else what the check said', async () => {
    run.state.steps['4-caption'].verdict = { verdict: 'stop', reasons: ['Too few.', 'Twice the same.'] }
    expect((await report()).error).toBe('Too few. Twice the same.')
    run.state.steps['4-caption'].error = { code: 'failed', message: 'No room in C:\\Users\\Jeff\\x' }
    expect((await report()).error).toBe('No room in %USERPROFILE%\\x')
  })

  it('keeps the last 60 lines of the last 64 KB and drops a cut first line', async () => {
    logs('4-caption.log', Array.from({ length: 5000 }, (_, i) => `line ${i} ${'.'.repeat(20)}`).join('\n') + '\n\n\n')
    const r = await report()
    expect(r.log).toHaveLength(60)
    expect(r.log[59]).toMatch(/^line 4999 /)
    expect(r.logCut).toBe(true)
    // (few lines, long ones: the first is cut and goes, a whole one right at the edge stays)
    const whole = 'z '.repeat(50) + 'end'
    logs('4-caption.log', `${'a '.repeat(REPORT_TAIL)}\n${whole}\n`)
    expect(await report()).toMatchObject({ log: [whole], logCut: true })
  })

  it('uses the end of one huge line, marked as cut', async () => {
    logs('4-caption.log', `${'word '.repeat(40_000)}the end\n`)
    const r = await report()
    expect(r.log).toHaveLength(1)
    expect(r.log[0].startsWith('…')).toBe(true)
    expect(r.log[0].endsWith('word the end')).toBe(true)
    expect(r.log[0].length).toBeLessThanOrEqual(501)
    expect(r.logCut).toBe(true)
  })

  it('keeps the last state of a progress bar and drops colour codes', async () => {
    logs('4-caption.log', '\u001b[32mok\u001b[0m\r\n 10%\r 50%\r100%\r\nlast\r')
    expect((await report()).log).toEqual(['ok', '100%', 'last'])
    // (also a bar longer than all that is read)
    logs('4-caption.log', `${' 1%\r'.repeat(30_000)}99%`)
    expect((await report()).log).toEqual(['99%'])
  })

  it('takes bytes that are no UTF-8', async () => {
    logs('4-caption.log', Buffer.from([0x61, 0xff, 0xfe, 0xc3, 0x0a, 0x62]))
    const r = await report()
    expect(r.log).toHaveLength(2)
    expect(r.log[1]).toBe('b')
  })

  it('says when there is no log, and reads nothing from outside the run folder', async () => {
    expect(await report()).toMatchObject({ log: [], logState: 'none', logCut: false, runner: [] })
    const outside = join(dir, 'outside')
    mkdirSync(outside)
    writeFileSync(join(outside, '4-caption.log'), 'private\n')
    symlinkSync(outside, join(run.folder, 'logs'), 'junction')
    expect(await report()).toMatchObject({ log: [], logState: 'unreadable' })
    rmSync(join(run.folder, 'logs'))
    mkdirSync(join(run.folder, 'logs', '4-caption.log'), { recursive: true })
    expect(await report()).toMatchObject({ log: [], logState: 'unreadable' })
  })

  it('takes the runner\'s lines from the start of the attempt, a stack trace with its entry', async () => {
    const at = (ms: number): string => new Date(ms).toISOString()
    run.state.steps['4-caption'].startedAt = 5000
    writeFileSync(join(run.folder, 'runner.log'), [`${at(4000)} old`, '    at old (a.js:1)', `${at(5000)} Ended by an error: Error: no`, '    at C:\\Users\\Jeff\\b.js:2', `${at(6000)} after`].join('\n') + '\n')
    expect((await report()).runner).toEqual([`${at(5000)} Ended by an error: Error: no`, '    at %USERPROFILE%\\b.js:2', `${at(6000)} after`])
    writeFileSync(join(run.folder, 'runner.log'), Array.from({ length: 100 }, (_, i) => `${at(6000)} n${i}`).join('\n'))
    const r = await report()
    expect(r.runner).toHaveLength(40)
    expect(r.runner[39]).toBe(`${at(6000)} n99`)
  })

  it('is refused for a review step and a step never begun', async () => {
    const loaded = (await loadRun(run.folder))!
    expect(await stepReportOf(loaded, '2-review', HOME)).toMatch(/review step/)
    expect(await stepReportOf(loaded, '9-none', HOME)).toMatch(/no such step/)
    loaded.state!.steps['4-caption'].attempt = 0
    expect(await stepReportOf(loaded, '4-caption', HOME)).toMatch(/not begun/)
  })
})
