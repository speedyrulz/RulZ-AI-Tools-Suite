// The rules of the Datasets pages that need no browser: the caption saver, the upload in pieces, addresses, plans.
import { describe, expect, it } from 'vitest'
import { ApiError } from './api'
import {
  CaptionSaver, FINDING_LABEL, SAVE_MS, UploadCancelled, refLineMatches, tick, UPLOAD_PIECE, UPLOAD_RETRIES, UploadFailed, bulkBody, bulkReady, countOf, parseDatasetPath, picturePath, planLines, skippedText,
  thumbUrl, undoText, uploadFile, worstFirst, type CaptionBody, type SaverEnv, type UploadSource
} from './datasetModel'
import { SaverRegistry } from './datasetStore'

/** A clock the test turns by hand, and a server that answers each PUT when the test says. */
function harness(initial = { text: 'a', stamp: 's0', file: 'a.txt' }) {
  const timers = new Map<number, { at: number; fn: () => void }>()
  let now = 0
  let next = 1
  const puts: { body: CaptionBody; resolve: (r: { stamp: string; warning?: string }) => void; reject: (e: unknown) => void }[] = []
  const env: SaverEnv = {
    put: (body) => new Promise((resolve, reject) => { puts.push({ body, resolve, reject }) }),
    setTimer: (fn, ms) => { const id = next++; timers.set(id, { at: now + ms, fn }); return id },
    clearTimer: (h) => { timers.delete(h as number) }
  }
  const advance = (ms: number) => {
    now += ms
    for (const [id, t] of [...timers]) if (t.at <= now) { timers.delete(id); t.fn() }
  }
  const settle = () => new Promise<void>((r) => setTimeout(r, 0))
  return { saver: new CaptionSaver(env, initial), puts, advance, settle, timers }
}

describe('the caption saver', () => {
  it('saves 600 ms after the last key, not before', async () => {
    const h = harness()
    h.saver.edit('ab')
    h.advance(SAVE_MS - 1)
    expect(h.puts).toHaveLength(0)
    h.saver.edit('abc')
    h.advance(SAVE_MS - 1)
    expect(h.puts).toHaveLength(0)
    h.advance(1)
    expect(h.puts).toHaveLength(1)
    expect(h.puts[0].body).toEqual({ text: 'abc', stamp: 's0', file: 'a.txt' })
    expect(h.saver.getSnapshot().state).toBe('saving')
    h.puts[0].resolve({ stamp: 's1' })
    await h.settle()
    expect(h.saver.getSnapshot().state).toBe('saved')
  })

  it('never has two saves in flight: the latest text is sent after the first answer, on its stamp', async () => {
    const h = harness()
    h.saver.edit('one')
    h.advance(SAVE_MS)
    expect(h.puts).toHaveLength(1)
    // typing goes on while the first save is out, and its timer fires
    h.saver.edit('two')
    h.advance(SAVE_MS)
    h.saver.edit('three')
    h.advance(SAVE_MS)
    h.saver.flush()
    expect(h.puts).toHaveLength(1)
    h.puts[0].resolve({ stamp: 's1' })
    await h.settle()
    expect(h.puts).toHaveLength(2)
    expect(h.puts[1].body).toEqual({ text: 'three', stamp: 's1', file: 'a.txt' })
    h.puts[1].resolve({ stamp: 's2' })
    await h.settle()
    expect(h.saver.getSnapshot().state).toBe('saved')
    expect(h.saver.sent).toBe(2)
  })

  it('sends nothing when the text is back to what is saved', async () => {
    const h = harness()
    h.saver.edit('x')
    h.saver.edit('a')
    h.advance(SAVE_MS)
    expect(h.puts).toHaveLength(0)
    expect(h.saver.getSnapshot().state).toBe('saved')
  })

  it('stops on 409 changed and keeps the typed text; Use mine sends it again with force on their stamp', async () => {
    const h = harness()
    h.saver.edit('mine')
    h.advance(SAVE_MS)
    h.puts[0].reject(new ApiError(409, 'changed', 'It changed.', { theirs: 'theirs', stamp: 'T1' }))
    await h.settle()
    let v = h.saver.getSnapshot()
    expect(v.state).toBe('changed')
    expect(v.text).toBe('mine')
    expect(v.theirs).toEqual({ text: 'theirs', stamp: 'T1' })
    // more typing does not send over theirs
    h.saver.edit('mine more')
    h.advance(SAVE_MS)
    expect(h.puts).toHaveLength(1)
    h.saver.useMine()
    expect(h.puts[1].body).toEqual({ text: 'mine more', stamp: 'T1', file: 'a.txt', force: true })
    h.puts[1].resolve({ stamp: 'T2' })
    await h.settle()
    v = h.saver.getSnapshot()
    expect(v.state).toBe('saved')
    h.saver.edit('next')
    h.advance(SAVE_MS)
    expect(h.puts[2].body.stamp).toBe('T2')
    expect(h.puts[2].body.force).toBeUndefined()
  })

  it('Load theirs replaces the text and takes their stamp for the next save', async () => {
    const h = harness()
    h.saver.edit('mine')
    h.advance(SAVE_MS)
    h.puts[0].reject(new ApiError(409, 'changed', 'It changed.', { theirs: 'on disk', stamp: 'T1' }))
    await h.settle()
    h.saver.loadTheirs()
    const v = h.saver.getSnapshot()
    expect(v.text).toBe('on disk')
    expect(v.state).toBe('saved')
    h.saver.edit('on disk!')
    h.advance(SAVE_MS)
    expect(h.puts[1].body).toEqual({ text: 'on disk!', stamp: 'T1', file: 'a.txt' })
  })

  it('409 target says the caption file changed and stops; any other failure is an error that Try again retries', async () => {
    const h = harness()
    h.saver.edit('x')
    h.advance(SAVE_MS)
    h.puts[0].reject(new ApiError(409, 'target', 'The caption file for this picture changed. Reload the dataset.'))
    await h.settle()
    expect(h.saver.getSnapshot()).toMatchObject({ state: 'target', message: 'The caption file for this picture changed. Reload the dataset.' })
    const g = harness()
    g.saver.edit('y')
    g.advance(SAVE_MS)
    g.puts[0].reject(new ApiError(500, 'boom', 'The server broke.'))
    await g.settle()
    expect(g.saver.getSnapshot()).toMatchObject({ state: 'error', message: 'The server broke.' })
    g.saver.retry()
    expect(g.puts).toHaveLength(2)
    g.puts[1].resolve({ stamp: 's9', warning: 'This is not valid JSON.' })
    await g.settle()
    expect(g.saver.getSnapshot()).toMatchObject({ state: 'saved', warning: 'This is not valid JSON.' })
  })
})

// ---------------------------------------------------------------- upload

function fakeFile(size: number, name = 'big.png'): UploadSource {
  return { name, size, slice: (a, b) => ({ size: b - a, __a: a } as unknown as Blob) }
}

describe('upload in pieces', () => {
  it('sends 8 MiB pieces with offset and total, and reports the last answer\'s replaced', async () => {
    const calls: [number, number, number][] = []
    const size = UPLOAD_PIECE * 2 + 5
    const progress: number[] = []
    const r = await uploadFile(fakeFile(size), {
      put: async (_n, off, total, piece) => { calls.push([off, total, piece.size]); return off + piece.size >= total ? { replaced: true } : {} },
      sleep: async () => undefined,
      onProgress: (n) => progress.push(n)
    })
    expect(calls).toEqual([[0, size, UPLOAD_PIECE], [UPLOAD_PIECE, size, UPLOAD_PIECE], [UPLOAD_PIECE * 2, size, 5]])
    expect(progress).toEqual([UPLOAD_PIECE, UPLOAD_PIECE * 2, size])
    expect(r.replaced).toBe(true)
  })

  it('sends one empty piece for an empty file', async () => {
    const calls: number[] = []
    const r = await uploadFile(fakeFile(0, 'empty.txt'), { put: async (_n, off) => { calls.push(off); return null }, sleep: async () => undefined, onProgress: () => undefined })
    expect(calls).toEqual([0])
    expect(r.replaced).toBe(false)
  })

  it('tries a failed piece again (3 retries), then gives up with the offset; calling again resumes there', async () => {
    const size = UPLOAD_PIECE + 10
    let failing = true
    const attempts: number[] = []
    const env = {
      put: async (_n: string, off: number) => { attempts.push(off); if (off === UPLOAD_PIECE && failing) throw new Error('network down'); return {} },
      sleep: async () => undefined, onProgress: () => undefined
    }
    const err = await uploadFile(fakeFile(size), env).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(UploadFailed)
    expect((err as UploadFailed).offset).toBe(UPLOAD_PIECE)
    expect(attempts).toEqual([0, ...Array(UPLOAD_RETRIES + 1).fill(UPLOAD_PIECE)])
    failing = false
    attempts.length = 0
    await uploadFile(fakeFile(size), env, UPLOAD_PIECE)
    expect(attempts).toEqual([UPLOAD_PIECE])
  })

  it('sends the file\'s uid with every piece, the same across retries', async () => {
    const uids: string[] = []
    let n = 0
    await uploadFile(fakeFile(UPLOAD_PIECE + 1), { put: async (_n, _o, _t, _p, uid) => { uids.push(uid); if (n++ === 1) throw new ApiError(408, 'partial', 'Cut off.'); return {} }, sleep: async () => undefined, onProgress: () => undefined })
    expect(uids).toHaveLength(3)
    expect(new Set(uids).size).toBe(1)
    expect(uids[0]).toMatch(/^[a-z0-9]{6,40}$/)
  })

  it('goes on from `have` on a 409 offset, and starts the file again under a new uid when have is 0', async () => {
    const seen: [number, string][] = []
    let n = 0
    const r = await uploadFile(fakeFile(UPLOAD_PIECE * 2), {
      put: async (_n, off, _t, _p, uid) => {
        seen.push([off, uid])
        if (n++ === 1) throw new ApiError(409, 'offset', 'Not the next piece.', { have: 0 })
        return off + UPLOAD_PIECE >= UPLOAD_PIECE * 2 ? { replaced: false } : {}
      },
      sleep: async () => undefined, onProgress: () => undefined
    })
    expect(seen.map((s) => s[0])).toEqual([0, UPLOAD_PIECE, 0, UPLOAD_PIECE])
    expect(seen[2][1]).not.toBe(seen[0][1])
    expect(r.replaced).toBe(false)
    const have: number[] = []
    let k = 0
    await uploadFile(fakeFile(UPLOAD_PIECE * 2), { put: async (_n, off) => { have.push(off); if (k++ === 0) throw new ApiError(409, 'offset', 'x', { have: UPLOAD_PIECE }); return {} }, sleep: async () => undefined, onProgress: () => undefined })
    expect(have).toEqual([0, UPLOAD_PIECE])
  })

  it('does not retry a lasting write error (fatal) or a too large piece', async () => {
    let n = 0
    const fatal = await uploadFile(fakeFile(3), { put: async () => { n++; throw new ApiError(500, 'write', 'The disk is full.', { fatal: true }) }, sleep: async () => undefined, onProgress: () => undefined }).catch((e: unknown) => e)
    expect(n).toBe(1)
    expect((fatal as UploadFailed).message).toBe('The disk is full.')
    n = 0
    await uploadFile(fakeFile(3), { put: async () => { n++; throw new ApiError(413, 'too_large', 'Too large.') }, sleep: async () => undefined, onProgress: () => undefined }).catch(() => undefined)
    expect(n).toBe(1)
  })

  it('does not retry a refusal', async () => {
    let n = 0
    const err = await uploadFile(fakeFile(3), { put: async () => { n++; throw new ApiError(400, 'name', 'Not an allowed file type.') }, sleep: async () => undefined, onProgress: () => undefined }).catch((e: unknown) => e)
    expect(n).toBe(1)
    expect((err as UploadFailed).message).toBe('Not an allowed file type.')
  })

  it('a piece that fails once is retried and the file arrives', async () => {
    let n = 0
    const r = await uploadFile(fakeFile(3), { put: async () => { if (n++ === 0) throw new ApiError(503, 'busy', 'Busy.'); return { replaced: false } }, sleep: async () => undefined, onProgress: () => undefined })
    expect(n).toBe(2)
    expect(r.replaced).toBe(false)
  })
})

// ---------------------------------------------------------------- the rest

describe('addresses, plans and words', () => {
  it('reads a dataset page address and never builds one from a path', () => {
    expect(parseDatasetPath('/app/datasets/0123456789abcdef')).toBe('0123456789abcdef')
    expect(parseDatasetPath('/app/datasets')).toBeNull()
    expect(parseDatasetPath('/app/datasets/')).toBeNull()
    expect(thumbUrl('abc', 'sub/a b.png')).toBe('/api/v1/datasets/abc/thumb/sub/a%20b.png')
  })
  it('joins a picture path with the dataset path', () => {
    expect(picturePath('D:\\data\\elena\\', 'a.png')).toBe('D:\\data\\elena/a.png')
  })
  it('says a delete plan in the plan\'s own words', () => {
    expect(planLines({ token: 't', images: 3, captions: 2, bytes: 5 * 1024 * 1024, disposal: 'recycle', why: 'It is in your Datasets folder.' })).toEqual([
      'It is in your Datasets folder.', '3 pictures and 2 caption files (5.0 MB).', 'They go to the Recycle Bin, so you can bring them back from there.'
    ])
    expect(planLines({ token: 't', images: 1, captions: 1, disposal: 'permanent' })).toContain('They are deleted for good. This cannot be undone.')
  })
  it('puts the worst scores first and the unscored last', () => {
    expect(worstFirst({ a: 0.9, b: 0.2, c: null, d: 0.5 }, ['a', 'b', 'c', 'd'])).toEqual(['b', 'd', 'a', 'c'])
  })
  it('builds the bulk request: the token only with apply', () => {
    const f = { find: 'x', replace: 'y', match_case: true, whole_word: false, trigger: ' ohwx ', where: 'end' as const }
    expect(bulkBody(f, false)).toEqual({ find: 'x', replace: 'y', match_case: true, whole_word: false, trigger: 'ohwx', where: 'end', apply: false })
    expect(bulkBody(f, true, 'tok')).toMatchObject({ apply: true, token: 'tok' })
    expect(bulkReady({ ...f, find: '', trigger: ' ' })).toBe(false)
    expect(bulkReady({ ...f, find: '' })).toBe(true)
  })
  it('words the skipped counts and the undo answer', () => {
    expect(skippedText({ json_skipped: 2, no_caption: 1 })).toBe('2 JSON captions left alone; 1 picture without a caption skipped')
    expect(undoText({ restored: 3, skipped: ['a'] })).toBe('Restored 3 captions. Skipped 1 caption that changed since.')
    expect(countOf(['a', 'b'])).toBe(2)
  })
})

describe('review fixes: the model', () => {
  it('matches a reference line to a picture by the dataset path, with slashes, case and a relative listed path', () => {
    expect(refLineMatches('D:\\Data\\Elena\\a.png', 'D:/data/elena', 'a.png')).toBe(true)
    expect(refLineMatches('/mnt/x/data/elena/a.png', './data/elena', 'A.png')).toBe(true)
    expect(refLineMatches('D:/data/elena/b.png', 'D:/data/elena', 'a.png')).toBe(false)
    expect(refLineMatches('D:/data/elena2/a.png', 'D:/data/elena', 'a.png')).toBe(false)
  })

  it('has plain words for finding kinds, and none for a warning', () => {
    expect(FINDING_LABEL.no_face).toBe('No face found')
    expect(FINDING_LABEL.ambiguous).toBe('More than one face')
    expect(FINDING_LABEL.too_small).toBe('Face too small')
    expect(FINDING_LABEL.cut_off).toBe('Face cut off')
    expect(FINDING_LABEL.upscaled).toBe('Upscaled a lot')
    expect(FINDING_LABEL.unreadable).toBe('Cannot be read')
    expect(FINDING_LABEL.warning).toBe('')
  })

  it('a saver that saved after a pictures request keeps its text; one that did not takes the answer', async () => {
    const mk = (text: string) => ({ name: 'a.png', caption: { file: 'a.txt', kind: 'txt' as const, text, stamp: 's0' } })
    const reg = new SaverRegistry('d1', () => ({ put: async () => ({ stamp: 's1' }), setTimer: (fn) => setTimeout(fn, 0), clearTimer: (h) => clearTimeout(h as ReturnType<typeof setTimeout>) }))
    const s = reg.get(mk('old'))
    const asked = tick()
    s.edit('mine')
    await s.idle().catch(() => undefined)
    s.flush()
    await s.idle()
    // the answer was requested before the save: it is older than the saver
    reg.sync([{ ...mk('older text'), bytes: 1, refs: { face: false, body: false }, look: null }], asked)
    expect(s.getSnapshot().text).toBe('mine')
    reg.sync([{ ...mk('newer text'), bytes: 1, refs: { face: false, body: false }, look: null }], tick())
    expect(s.getSnapshot().text).toBe('newer text')
  })

  it('stops an upload that was cancelled, and treats a same-size file as done after a lost last answer', async () => {
    const file = (n: number): UploadSource => ({ name: 'p.png', size: n, slice: () => new Blob(['x']) })
    let calls = 0
    const gone = uploadFile(file(3), {
      put: async () => { calls++; return null },
      sleep: async () => undefined,
      onProgress: () => undefined,
      cancelled: () => true
    })
    await expect(gone).rejects.toBeInstanceOf(UploadCancelled)
    expect(calls).toBe(0)
    // the last piece's answer was lost: the resend gets 409 offset with have 0, and the file is there whole
    const r = await uploadFile(file(3), {
      put: async () => { throw new ApiError(409, 'offset', 'offset', { have: 0 }) },
      sleep: async () => undefined,
      onProgress: () => undefined,
      alreadyThere: async (name, size) => name === 'p.png' && size === 3
    }, 2)
    expect(r.replaced).toBeFalsy()
  })
})
