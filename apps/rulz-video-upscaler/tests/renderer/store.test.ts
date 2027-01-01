import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MAX_BOXES } from '@shared/geometry'
import type { AppState, Project } from '@shared/types'
import { Store } from '@renderer/store'
import { app, box, engine, fakeApi, info, job, project, result, settle, source, type FakeApi } from './make'

let fake: FakeApi
let store: Store
let now: number

function begin(first: AppState): void {
  now = 0
  fake = fakeApi(first)
  store = new Store(fake.api, first, () => now)
  store.listen()
}
const saved = (): Project[] => fake.calls.filter((c) => c[0] === 'saveProject').map((c) => c[1] as Project)
const texts = (): string[] => store.getState().toasts.map((t) => t.text)

beforeEach(() => {
  vi.useFakeTimers()
  begin(app())
})
afterEach(() => vi.useRealTimers())

describe('states from main', () => {
  it('never lets an old state replace a newer one', () => {
    fake.push(app({ seq: 5, job: job({ progress: 0.5 }) }))
    fake.push(app({ seq: 4, job: job({ progress: 0.4 }) }))
    expect(store.getState().app.job?.progress).toBe(0.5)
  })
  it('asks once more after it started to listen, so nothing is missed', async () => {
    const first = app()
    fake = fakeApi(app({ seq: 3, results: [result()] }))
    store = new Store(fake.api, first)
    store.listen()
    await settle()
    expect(store.getState().app.results).toHaveLength(1)
  })
  it('keeps the own copy of the project while only other things change', () => {
    store.choose({ size: '2k' })
    fake.push(app({ seq: 2, job: job(), source: source({ url: 'upscaler://preview' }) }))
    expect(store.getState().project?.size).toBe('2k')
    expect(store.getState().app.source?.url).toBe('upscaler://preview')
  })
  it('takes the project over when main changed it', () => {
    fake.push(app({ seq: 2, source: source({ revision: 2, project: project({ cuts: [0, 72] }) }) }))
    expect(store.getState().project?.cuts).toEqual([0, 72])
    store.undo()
    expect(store.getState().project?.cuts).toEqual([0, 60, 108])
  })
  it('knows the frames that were counted while looking for the cuts', () => {
    fake.push(app({ seq: 2, source: source({ revision: 2, info: info({ frames: 130 }), project: project({ cuts: [0, 72] }) }) }))
    store.player.seek(9999)
    expect(store.player.getState().frame).toBe(129)
    expect(store.shots().at(-1)).toEqual({ start: 72, end: 130 })
  })
  it('keeps what was just typed when the cuts are found in the same moment', () => {
    begin(app({ source: source({ looking: true, project: project({ cuts: null }) }) }))
    store.addBoxAt([640, 360])
    fake.push(app({ seq: 2, source: source({ revision: 2, project: project({ cuts: [0, 72] }) }) }))
    expect(store.getState().project).toMatchObject({ cuts: [0, 72], boxes: [{ name: 'Box 1' }] })
  })
  it('keeps everything at its picture when the frames of the video got other numbers', async () => {
    const early = { frames: 72, fps: 12, start: 0, counted: false }
    begin(app({ source: source({ looking: true, info: info(early), project: project({ clock: early, cuts: null, boxes: [box({ moves: true, keys: { '30': [1, 1] } })] }) }) }))
    store.player.seek(30)
    store.patchBox('b1', { name: 'Sail' })
    store.moveBox('b1', [640, 360], null)
    const counted = source({ revision: 2, project: project({ boxes: [box({ moves: true, keys: { '61': [1, 1] } })] }) })
    fake.push(app({ seq: 2, source: counted }))
    const { project: now } = store.getState()
    expect(now).toMatchObject({ clock: { frames: 144, fps: 24, counted: true }, cuts: [0, 60, 108], boxes: [{ name: 'Sail', keys: { '61': [640, 360] } }] })
    expect(store.player.getState().frame).toBe(61)
    store.undo()
    expect(store.getState().project!.boxes[0]!.keys).toEqual({ '61': [1, 1] })
    store.undo()
    expect(store.getState().project).toMatchObject({ cuts: [0, 60, 108], boxes: [{ name: 'Boat', keys: { '61': [1, 1] } }] })
    store.redo()
    expect(store.getState().project!.boxes[0]).toMatchObject({ name: 'Sail', keys: { '61': [1, 1] } })
  })
  it('asks for the pictures of the shots again when their frames got other numbers', async () => {
    let first: (a: { ok: true; value: string[] }) => void = () => undefined
    fake.answers.thumbs = () => new Promise((done) => (first = done))
    fake.push(app({ seq: 2, source: source({ revision: 2, project: project({ cuts: [0, 72] }) }) }))
    delete fake.answers.thumbs
    const clock = { frames: 288, fps: 48, start: 0, counted: true }
    fake.push(app({ seq: 3, source: source({ revision: 3, info: info(clock), project: project({ clock, cuts: [0, 72] }) }) }))
    await settle()
    first({ ok: true, value: ['old', 'old'] })
    await settle()
    expect(store.getState().thumbs).toEqual({ 36: 't36', 180: 't180' })
  })
  it('keeps a shot left out that was switched off while its known cuts were looked at once more', () => {
    begin(app({ source: source({ looking: true }) }))
    store.toggleShot(60)
    fake.push(app({ seq: 2, source: source({ revision: 2 }) }))
    expect(store.getState().project).toMatchObject({ cuts: [0, 60, 108], skipped: [60] })
  })
  it('can take back "Look for cuts again", and a step from before the cuts were found leaves them there', () => {
    begin(app({ source: source({ looking: true, project: project({ cuts: null }) }) }))
    store.addBoxAt([640, 360])
    fake.push(app({ seq: 2, source: source({ revision: 2 }) }))
    store.undo()
    expect(store.getState().project).toMatchObject({ cuts: [0, 60, 108], boxes: [] })
    store.toggleShot(60)
    // Looking again: first the cuts are gone, then there are others.
    fake.push(app({ seq: 3, source: source({ looking: true, revision: 3, project: project({ cuts: null }) }) }))
    fake.push(app({ seq: 4, source: source({ revision: 4, project: project({ cuts: [0, 72] }) }) }))
    expect(store.getState().project).toMatchObject({ cuts: [0, 72], skipped: [] })
    store.undo()
    expect(store.getState().project).toMatchObject({ cuts: [0, 60, 108], skipped: [60] })
  })
  it('starts clean with another file', () => {
    store.addBoxAt([640, 360])
    store.player.seek(70)
    store.go('results')
    fake.push(app({ seq: 2, source: source({ info: info({ stamp: 'other' }), project: project({ stamp: 'other' }) }) }))
    expect(store.getState()).toMatchObject({ page: 'upscale', boxId: null, canUndo: false, project: { stamp: 'other', boxes: [] } })
    expect(store.player.getState().frame).toBe(0)
  })
  it('sends a change that still waits when main opens another file by itself', async () => {
    store.choose({ size: '2k' })
    fake.push(app({ seq: 2, source: source({ info: info({ stamp: 'other' }), project: project({ stamp: 'other' }) }) }))
    await vi.advanceTimersByTimeAsync(400)
    expect(saved()).toEqual([project({ size: '2k' })])
    expect(store.getState().project?.stamp).toBe('other')
  })
  it('stops listening', () => {
    store.dispose()
    fake.push(app({ seq: 9 }))
    expect(store.getState().app.seq).toBe(1)
  })
})

describe('a project file', () => {
  const theirs = project({ cuts: [0, 72], mode: 'objects', boxes: [box({ name: 'Theirs' })] })
  const mine = project({ boxes: [box({ name: 'Mine' })] })
  const names = (): string[] => store.getState().project!.boxes.map((b) => b.name)

  it('takes the place of the open project, one Undo away, and that only once', async () => {
    begin(app({ source: source({ project: mine }) }))
    store.chooseBox('b1')
    store.go('results')
    store.patchBox('b1', { name: 'Just typed' })
    // What main knew of it is older than what the window shows.
    const opened = { revision: 2, before: mine }
    fake.push(app({ seq: 2, source: source({ revision: 2, looking: true, project: theirs, opened }) }))
    expect(store.getState()).toMatchObject({ page: 'upscale', boxId: null, project: theirs })
    store.patchBox('b1', { text: 'typed after it' })
    // The cuts are found a little later: `opened` is still there.
    fake.push(app({ seq: 3, source: source({ revision: 3, project: theirs, opened }) }))
    expect(store.getState().project!.boxes[0]).toMatchObject({ name: 'Theirs', text: 'typed after it' })
    store.undo()
    store.undo()
    expect(names()).toEqual(['Just typed'])
    store.undo()
    expect([names(), store.getState().canUndo]).toEqual([['Mine'], false])
    store.redo()
    store.redo()
    expect(store.getState().project).toMatchObject({ cuts: [0, 72], boxes: [{ name: 'Theirs' }] })
    await vi.advanceTimersByTimeAsync(400)
    expect(saved().at(-1)).toMatchObject({ mode: 'objects', boxes: [{ name: 'Theirs' }] })
  })

  it('counts also when the window only hears of it together with the cuts', () => {
    begin(app({ source: source({ project: mine }) }))
    store.patchBox('b1', { name: 'Just typed' })
    fake.push(app({ seq: 5, source: source({ revision: 3, project: theirs, opened: { revision: 2, before: mine } }) }))
    expect(names()).toEqual(['Theirs'])
    store.undo()
    expect(names()).toEqual(['Just typed'])
  })

  it('with its own copy of the open video keeps what was not sent yet as an undo step, and out of main', async () => {
    begin(app({ source: source({ project: mine }) }))
    store.patchBox('b1', { name: 'Just typed' })
    fake.push(app({ seq: 2, source: source({ info: info({ path: 'D:\\given\\clip.mp4' }), project: theirs, opened: { revision: 1, before: mine } }) }))
    await vi.advanceTimersByTimeAsync(400)
    expect(saved().every((p) => p.boxes[0]!.name === 'Theirs')).toBe(true)
    store.undo()
    expect(names()).toEqual(['Just typed'])
  })

  it('brings older undo steps to its frame numbers', () => {
    begin(app({ source: source({ project: project({ boxes: [box({ moves: true, keys: { '70': [5, 5] } })] }) }) }))
    store.patchBox('b1', { name: 'One' })
    store.patchBox('b1', { text: 'two' })
    const clock = { frames: 72, fps: 12, start: 0, counted: false }
    fake.push(app({ seq: 2, source: source({ info: info(clock), revision: 2, project: { ...theirs, clock }, opened: { revision: 2, before: null } }) }))
    for (let i = 0; i < 3; i++) store.undo()
    expect(store.getState().project!.boxes[0]).toMatchObject({ name: 'Boat', keys: { '35': [5, 5] } })
  })

  it('does not get a photo that was chosen for the one before', async () => {
    begin(app({ source: source({ project: mine }) }))
    let answer: (v: unknown) => void = () => undefined
    fake.answers.pickPhoto = () => new Promise((r) => (answer = (value) => r({ ok: true, value })))
    const asked = store.pickPhoto('b1')
    fake.push(app({ seq: 2, source: source({ revision: 2, project: theirs, opened: { revision: 2, before: mine } }) }))
    answer({ id: 'p1', name: 'ana.jpg', url: 'photo://p1' })
    await asked
    expect(store.getState().project!.boxes[0]!.photo).toBeNull()
  })

  it('of another video can be taken back to what that video had, at its pictures', () => {
    const clock = { frames: 72, fps: 12, start: 0, counted: false }
    const before = project({ stamp: 'other', clock, cuts: [0, 30], boxes: [box({ name: 'Before', keys: { '35': [5, 5] } })] })
    fake.push(app({ seq: 2, source: source({ info: info({ stamp: 'other' }), project: { ...theirs, stamp: 'other' }, opened: { revision: 1, before } }) }))
    expect([names(), store.getState().canUndo]).toEqual([['Theirs'], true])
    store.undo()
    expect(store.getState().project).toMatchObject({ cuts: [0, 60], boxes: [{ name: 'Before', keys: { '71': [5, 5] } }] })
    fake.push(app({ seq: 3, source: source({ info: info({ stamp: 'third' }), project: project({ stamp: 'third' }), opened: { revision: 2, before: null } }) }))
    expect(store.getState().canUndo).toBe(false)
  })

  it('is saved with the last change in it, and says what is inside', async () => {
    store.choose({ size: '2k' })
    fake.answers['saveProjectFile'] = () => Promise.resolve({ ok: true, value: { name: 'Anna.rulzupscale', photos: 2, noted: [] } })
    const saving = store.saveFile()
    void store.saveFile()
    await saving
    expect(fake.names().filter((n) => n.startsWith('save'))).toEqual(['saveProject', 'saveProjectFile'])
    expect(texts()).toEqual(['Saved as Anna.rulzupscale. It holds your setup with all names, words and photos, and the name and date of the video, not the video itself. Share it only with people who may see the photos.'])
    fake.answers['saveProjectFile'] = () => Promise.resolve({ ok: true, value: { name: 'b.rulzupscale', photos: 1, noted: ['ana.jpg'] } })
    await store.saveFile()
    expect(store.getState().toasts.at(-1)).toMatchObject({ tone: 'error', text: expect.stringContaining('The notes in ana.jpg could not be taken out.') })
    fake.answers['saveProjectFile'] = () => Promise.resolve({ ok: true, value: null })
    const said = texts().length
    await store.saveFile()
    expect([texts().length, store.getState().savingFile]).toEqual([said, false])
  })

  it('is not saved while the cuts are looked for', async () => {
    begin(app({ source: source({ looking: true }) }))
    await store.saveFile()
    expect(fake.names()).not.toContain('saveProjectFile')
    expect(texts()[0]).toMatch(/cuts are still being looked for/)
  })
})

describe('what main has to say by itself', () => {
  it('is shown once, also when it was said before the window was there', () => {
    const notice = { id: 1, tone: 'error' as const, text: 'Anna.rulzupscale could not be opened.' }
    begin(app({ notice }))
    expect(store.getState().toasts).toMatchObject([{ tone: 'error', text: notice.text }])
    store.closeToast(store.getState().toasts[0]!.id)
    fake.push(app({ seq: 2, notice }))
    expect(texts()).toEqual([])
    fake.push(app({ seq: 3, notice: { ...notice, id: 2 } }))
    expect(texts()).toEqual([notice.text])
  })
})

describe('saving', () => {
  it('waits a moment after a change and sends the newest project', async () => {
    store.choose({ size: '2k' })
    store.choose({ speed: 'full' })
    await vi.advanceTimersByTimeAsync(299)
    expect(saved()).toEqual([])
    await vi.advanceTimersByTimeAsync(1)
    expect(saved()).toEqual([project({ size: '2k', speed: 'full' })])
  })
  it('saves before the render starts', async () => {
    store.choose({ size: '2k' })
    await store.start()
    expect(fake.names().filter((n) => n !== 'thumbs')).toEqual(['saveProject', 'start'])
  })
  it('saves before another file is opened, and when the window goes away', async () => {
    store.choose({ size: '2k' })
    await store.open()
    expect(fake.names().filter((n) => n !== 'thumbs')).toEqual(['saveProject', 'openDialog'])
    store.choose({ size: 'fullhd' })
    store.leave()
    expect(saved()).toHaveLength(2)
  })
})

describe('boxes', () => {
  it('are made on the frame that is shown and chosen at once', () => {
    store.player.seek(70)
    store.arm(true)
    store.addBoxAt([640, 360])
    const s = store.getState()
    expect(s).toMatchObject({ adding: false, boxId: s.project!.boxes[0]!.id })
    expect(s.project!.boxes[0]!.keys).toEqual({ '70': [640, 360] })
  })
  it('move with the arrow keys, but only while their shot is shown', () => {
    begin(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    store.chooseBox('b1')
    store.command({ do: 'nudge', dx: 1, dy: 0, far: false })
    expect(store.getState().project!.boxes[0]!.keys).toEqual({ '0': [643, 360] })
    store.player.seek(70)
    expect(store.boxOnStage()).toBeNull()
    store.command({ do: 'nudge', dx: 1, dy: 0, far: false })
    store.command({ do: 'removeBox' })
    expect(store.getState().project!.boxes[0]!.keys).toEqual({ '0': [643, 360] })
  })
  it('bring their shot on the stage when they are chosen in the list', () => {
    begin(app({ source: source({ project: project({ boxes: [box(), box({ id: 'b2', keys: { '80': [1, 1] } })] }) }) }))
    store.showBox('b2')
    expect(store.player.getState().frame).toBe(80)
    store.player.seek(90)
    store.showBox('b2')
    expect(store.player.getState().frame).toBe(90)
  })
  it('cannot get a size the picture has no room for', () => {
    begin(app({ source: source({ info: info({ width: 2400, height: 600 }), project: project({ boxes: [box()] }) }) }))
    store.patchBox('b1', { size: 1 })
    expect(store.getState().project!.boxes[0]!.size).toBe(0.45)
  })
  it('come back with undo and go again with redo', () => {
    begin(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    store.chooseBox('b1')
    store.command({ do: 'removeBox' })
    expect(store.getState()).toMatchObject({ boxId: null, canUndo: true, project: { boxes: [] } })
    store.undo()
    expect(store.getState()).toMatchObject({ canUndo: false, canRedo: true, project: { boxes: [{ id: 'b1' }] } })
    store.redo()
    expect(store.getState().project!.boxes).toEqual([])
  })
  it('leave the choices of the render alone when a step is taken back', () => {
    store.addBoxAt([640, 360])
    store.choose({ size: '2k' })
    store.undo()
    expect(store.getState().project).toMatchObject({ size: '2k', boxes: [] })
  })
  it('take one step for typing a name', () => {
    begin(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    for (const [i, name] of ['F', 'Fa', 'Fac', 'Face'].entries()) {
      now = i * 200
      store.patchBox('b1', { name })
    }
    store.undo()
    expect(store.getState().project!.boxes[0]!.name).toBe('Boat')
  })
  it('are out of the way for HDR, but not lost', () => {
    begin(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    store.chooseBox('b1')
    store.choose({ mode: 'hdr' })
    expect(store.getState()).toMatchObject({ boxId: null, project: { boxes: [{ id: 'b1' }] } })
    store.arm(true)
    store.addBoxAt([1, 1])
    expect(store.getState()).toMatchObject({ adding: false, project: { boxes: [{ id: 'b1' }] } })
  })
  it('get the photo that was chosen', async () => {
    begin(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    const photo = { id: 'p1.png', name: 'boat.png', url: 'upscaler://p1' }
    fake.answers.pickPhoto = () => Promise.resolve({ ok: true, value: photo })
    await store.pickPhoto('b1')
    expect(store.getState().project!.boxes[0]!.photo).toEqual(photo)
    fake.answers.pickPhoto = () => Promise.resolve({ ok: true, value: null })
    await store.pickPhoto('b1')
    expect(store.getState().project!.boxes[0]!.photo).toEqual(photo)
  })
  it('do not get a photo that was chosen for another file', async () => {
    begin(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    fake.answers.pickPhoto = () => {
      fake.push(app({ seq: 2, source: source({ info: info({ stamp: 'other' }), project: project({ stamp: 'other', boxes: [box()] }) }) }))
      return Promise.resolve({ ok: true, value: { id: 'p1.png', name: 'boat.png', url: 'upscaler://p1' } })
    }
    await store.pickPhoto('b1')
    expect(store.getState().project).toMatchObject({ stamp: 'other', boxes: [{ photo: null }] })
  })
  it('can be made without a mouse', () => {
    store.pressAdd(false)
    expect(store.getState()).toMatchObject({ adding: true, project: { boxes: [] } })
    store.command({ do: 'placeBox' })
    store.pressAdd(true)
    const { adding, boxId, project: now } = store.getState()
    expect({ adding, boxId }).toEqual({ adding: false, boxId: 'b2' })
    // The second one lies beside the first, so that both can be seen.
    expect(now!.boxes.map((b) => b.keys['0'])).toEqual([[640, 360], [693, 360]])
    store.pressAdd(false)
    store.pressAdd(true) // "Cancel"
    expect(store.getState()).toMatchObject({ adding: false, project: { boxes: [{}, {}] } })
  })
  it('say when there are as many as a project holds', () => {
    const boxes = Array.from({ length: MAX_BOXES }, (_v, i) => box({ id: `b${i + 1}` }))
    begin(app({ source: source({ project: project({ boxes }) }) }))
    store.addBoxAt([640, 360])
    store.copyBox('b1', 1)
    expect(store.getState().project!.boxes).toHaveLength(MAX_BOXES)
    expect(texts()).toEqual([`A project holds up to ${MAX_BOXES} boxes. Remove one first.`])
  })
  it('are copied to another shot and say so', () => {
    begin(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    store.copyBox('b1', 1)
    expect(store.getState().project!.boxes[1]!.keys).toEqual({ '60': [640, 360] })
    expect(texts()).toEqual(['Boat is now in shot 2 too.'])
  })
})

describe('following a face', () => {
  const answer = { keys: { '0': [400, 300], '59': [700, 300] }, size: 0.3, from: 0, to: 59, tooLarge: false, ends: [null, null] }
  const wait = (): ((value: unknown) => void) => {
    let done: (value: unknown) => void = () => undefined
    fake.answers.followFace = () => new Promise((r) => (done = (value) => r({ ok: true, value })))
    return (value) => done(value)
  }
  beforeEach(() => begin(app({ source: source({ project: project({ boxes: [box()] }) }) })))
  const now = (): unknown => store.getState().project!.boxes[0]

  it('asks for the box as it is drawn, and is one step to take back', async () => {
    fake.answers.followFace = () => Promise.resolve({ ok: true, value: answer })
    store.player.seek(20)
    await store.followFace('b1')
    expect(fake.calls.find((c) => c[0] === 'followFace')![1]).toEqual({ box: 'b1', frame: 20, shot: [0, 60], centre: [640, 360], size: 0.25 })
    expect(now()).toMatchObject({ moves: true, size: 0.3, keys: answer.keys })
    const text = 'The face is followed through the whole shot. The box was made larger so that the whole face fits.'
    expect([store.getState().followNote, texts()]).toEqual([{ box: 'b1', text }, [text]])
    store.undo()
    expect(store.getState().followNote).toBeNull()
    expect(now()).toEqual(box())
    expect(store.getState().canUndo).toBe(false)
  })
  it('does not touch a box that was changed meanwhile, or whose shot was cut', async () => {
    for (const meanwhile of [() => store.moveBox('b1', [300, 300], null), () => (store.player.seek(30), store.cutHere())]) {
      begin(app({ source: source({ project: project({ boxes: [box()] }) }) }))
      const done = wait()
      const asked = store.followFace('b1')
      meanwhile()
      const before = now()
      done(answer)
      await asked
      expect(now()).toBe(before)
      expect(texts().at(-1)).toMatch(/changed meanwhile/)
    }
  })
  it('says nothing when it is cancelled or the box is gone', async () => {
    for (const [meanwhile, value] of [[() => store.stopFollowing(), null], [() => store.removeBox('b1'), answer]] as const) {
      const done = wait()
      const asked = store.followFace('b1')
      meanwhile()
      done(value)
      await asked
      expect(texts().filter((t) => !t.includes('changed'))).toEqual([])
    }
  })
  it('says it only in the box when that is open', async () => {
    fake.answers.followFace = () => Promise.resolve({ ok: true, value: answer })
    store.chooseBox('b1')
    await store.followFace('b1')
    expect([store.getState().followNote?.box, texts()]).toEqual(['b1', []])
  })
  it('ends with its box, and when boxes do not count any more', () => {
    const ended = (): number => fake.names().filter((n) => n === 'stopFollowing').length
    for (const change of [() => store.removeBox('b1'), () => store.choose({ mode: 'skin' })]) {
      begin(app({ source: source({ following: { box: 'b1', share: 0.4 }, project: project({ boxes: [box()] }) }) }))
      store.patchBox('b1', { name: 'Sail' })
      expect(ended()).toBe(0)
      change()
      expect(ended()).toBe(1)
    }
  })
  it('can go back to one place', async () => {
    fake.answers.followFace = () => Promise.resolve({ ok: true, value: answer })
    await store.followFace('b1')
    store.player.seek(59)
    store.keepPlace('b1')
    expect(now()).toMatchObject({ moves: true, keys: { '0': [700, 300] } })
  })
})

describe('shots', () => {
  it('are cut and joined at the frame that is shown', () => {
    store.player.seek(30)
    store.cutHere()
    expect(store.getState().project!.cuts).toEqual([0, 30, 60, 108])
    store.removeCut()
    expect(store.getState().project!.cuts).toEqual([0, 60, 108])
  })
  it('say why a cut is not possible', () => {
    store.player.seek(3)
    store.cutHere()
    expect(store.getState().project!.cuts).toEqual([0, 60, 108])
    expect(texts()[0]).toContain('too close')
  })
  it('ask for each small picture once', async () => {
    await settle()
    expect(fake.calls.filter((c) => c[0] === 'thumbs').map((c) => c[1])).toEqual([[30, 84, 126]])
    expect(store.getState().thumbs).toEqual({ 30: 't30', 84: 't84', 126: 't126' })
    store.player.seek(30)
    store.cutHere()
    await settle()
    expect(fake.calls.filter((c) => c[0] === 'thumbs').at(-1)![1]).toEqual([15, 45])
  })
  it('come in groups for a video with many shots', async () => {
    const cuts = Array.from({ length: 60 }, (_v, i) => i * 20)
    begin(app({ source: source({ info: info({ frames: 1200 }), project: project({ cuts }) }) }))
    for (let i = 0; i < 5; i++) await settle()
    expect(fake.calls.filter((c) => c[0] === 'thumbs').map((c) => (c[1] as number[]).length)).toEqual([24, 24, 12])
    expect(Object.keys(store.getState().thumbs)).toHaveLength(60)
  })
  it('do not show the pictures of a file that was closed', async () => {
    fake.push(app({ seq: 2, source: null }))
    await settle()
    expect(store.getState().thumbs).toEqual({})
  })
})

describe('starting', () => {
  const unread = (): AppState => app({ settings: { ...app().settings, licences: { ltx: null, wangp: null } } })
  it('asks for the license first and goes on by itself', async () => {
    begin(unread())
    await store.start()
    expect(store.getState().dialog).toEqual({ kind: 'license', which: 'ltx', busy: false })
    expect(fake.names()).not.toContain('start')
    await store.agree('ltx')
    expect(store.getState().dialog).toBeNull()
    expect(fake.names().slice(-2)).toEqual(['agree', 'start'])
  })
  it('asks again when the license has a new version', async () => {
    begin(app({ settings: { ...app().settings, licences: { ltx: '2025-01-01', wangp: '1.0' } } }))
    await store.start()
    expect(store.getState().dialog).toMatchObject({ which: 'ltx' })
    await store.install()
    expect(store.getState().dialog).toMatchObject({ which: 'wangp' })
  })
  it('does not start when "I agree" could not be kept', async () => {
    begin(unread())
    fake.answers.agree = () => Promise.resolve({ ok: false, message: 'The settings could not be saved.' })
    await store.start()
    await store.agree('ltx')
    expect(store.getState().dialog).toEqual({ kind: 'license', which: 'ltx', busy: false })
    expect(fake.names()).not.toContain('start')
    expect(texts()).toEqual(['The settings could not be saved.'])
  })
  it('does the same for the engine', async () => {
    begin(unread())
    await store.install()
    expect(fake.names()).not.toContain('install')
    await store.agree('wangp')
    expect(fake.names().slice(-2)).toEqual(['agree', 'install'])
  })
  it('says what is missing instead of starting', async () => {
    begin(app({ engine: engine({ status: 'missing' }) }))
    await store.start()
    expect(fake.names()).not.toContain('start')
    expect(texts()).toEqual(['The engine is not set up yet.'])
  })
  it('starts once for two presses', async () => {
    await Promise.all([store.start(), store.start()])
    expect(fake.names().filter((n) => n === 'start')).toHaveLength(1)
    expect(store.getState().starting).toBe(false)
  })
})

describe('a render', () => {
  it('remembers when Stop was pressed and forgets it when the render ends', async () => {
    fake.push(app({ seq: 2, job: job() }))
    now = 1234
    await store.stop(false)
    expect(store.getState().stopAsked).toEqual({ job: 'j1', at: 1234 })
    expect(fake.calls.at(-1)).toEqual(['stop', false])
    await store.stop(true)
    expect(fake.calls.at(-1)).toEqual(['stop', true])
    fake.push(app({ seq: 3, job: job({ state: 'stopped' }) }))
    expect(store.getState().stopAsked).toBeNull()
  })
  it('tells on another page that it ended', () => {
    fake.push(app({ seq: 2, job: job() }))
    fake.push(app({ seq: 3, job: job({ state: 'done' }) }))
    expect(texts()).toEqual([])
    store.go('engine')
    fake.push(app({ seq: 4, job: job({ id: 'j2' }) }))
    fake.push(app({ seq: 5, job: job({ id: 'j2', state: 'error', error: 'The disk is full.' }) }))
    fake.push(app({ seq: 6, job: job({ id: 'j2', state: 'error', error: 'The disk is full.' }) }))
    expect(texts()).toEqual(['clip.mp4 did not finish. The disk is full.'])
  })
  it('tells on the first page too when no file is open any more', () => {
    fake.push(app({ seq: 2, job: job(), source: null }))
    fake.push(app({ seq: 3, job: job({ state: 'done' }), source: null }))
    expect(texts()).toEqual(['clip.mp4 is finished. You find it on the Results page.'])
  })
})

describe('results', () => {
  it('go back to the list when the shown one is removed', async () => {
    store.compare('r1')
    expect(store.getState()).toMatchObject({ page: 'results', resultId: 'r1' })
    await store.removeResult('r1', true)
    expect(fake.calls.at(-1)).toEqual(['removeResult', 'r1', true])
    expect(store.getState().resultId).toBeNull()
  })
  it('come back to the list with a second press on Results', () => {
    store.compare('r1')
    store.go('engine')
    store.go('results')
    expect(store.getState().resultId).toBe('r1')
    store.go('results')
    expect(store.getState().resultId).toBeNull()
  })
})

describe('messages', () => {
  it('show the sentence of a call that did not work, and one for a call that broke', async () => {
    fake.answers.findCuts = () => Promise.resolve({ ok: false, message: 'The file is gone.' })
    await store.findCuts()
    fake.answers.openLink = () => Promise.reject(new Error('gone'))
    store.openLink('wiki')
    await settle()
    expect(texts()).toEqual(['The file is gone.', expect.stringContaining('did not work')])
  })
  it('do not pile up', () => {
    for (let i = 0; i < 9; i++) store.info(`Message ${i % 6}`)
    expect(texts()).toEqual(['Message 5', 'Message 0', 'Message 1', 'Message 2'])
    store.closeToast(store.getState().toasts[0]!.id)
    expect(texts()).toHaveLength(3)
  })
  it('fill the log dialog, unless it was closed in the meantime', async () => {
    fake.answers.engineLog = () => Promise.resolve({ ok: true, value: ['one', 'two'] })
    store.showLog()
    await settle()
    expect(store.getState().dialog).toEqual({ kind: 'log', lines: ['one', 'two'], problem: null })
    store.showLog()
    store.openDialog(null)
    await settle()
    expect(store.getState().dialog).toBeNull()
  })
})
