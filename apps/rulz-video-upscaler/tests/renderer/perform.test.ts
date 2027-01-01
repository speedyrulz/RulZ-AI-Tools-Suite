// Commands from outside, all the way through the store: what changes, what is said, one step of Undo each, and main has it before the answer.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { askedFrame, COMMANDS, type Command, type CommandArgs, type CommandName, type ProjectView } from '@shared/commands'
import { MAX_BOXES } from '@shared/geometry'
import type { AppState, Project } from '@shared/types'
import { Store } from '@renderer/store'
import { app, box, engine, fakeApi, info, picture, project, settle, source, type FakeApi } from './make'

let fake: FakeApi
let store: Store

function begin(first: AppState): void {
  fake = fakeApi(first)
  store = new Store(fake.api, first, () => 0)
  store.listen()
}
const withProject = (more: Partial<Project>, file = info()): void => begin(app({ source: source({ info: file, project: project(more) }) }))
const saved = (): Project[] => fake.calls.filter((c) => c[0] === 'saveProject').map((c) => c[1] as Project)
const now = (): Project => store.getState().project as Project
const ask = (cmd: CommandName, args: CommandArgs = {}): Promise<{ ok: boolean; value?: unknown; message?: string }> => fake.send({ cmd, args })
async function did(cmd: CommandName, args: CommandArgs = {}): Promise<ProjectView> {
  const a = await ask(cmd, args)
  if (!a.ok) throw new Error(a.message)
  return a.value as ProjectView
}
const refused = async (cmd: CommandName, args: CommandArgs = {}): Promise<string> => {
  const before = store.getState()
  const a = await ask(cmd, args)
  expect(a.ok).toBe(false)
  expect(store.getState()).toMatchObject({ project: before.project, canUndo: before.canUndo })
  expect(store.getState().toasts).toEqual(before.toasts)
  return a.message as string
}
/** What the project was before, and that one Undo brings all of it back. */
async function oneStep(cmd: CommandName, args: CommandArgs): Promise<ProjectView> {
  const before = now()
  const undo = store.getState().canUndo
  const view = await did(cmd, args)
  const after = now()
  expect(after).not.toEqual(before)
  expect(saved().at(-1)).toEqual(after)
  store.undo()
  expect(now()).toEqual(before)
  expect(store.getState().canUndo).toBe(undo)
  store.redo()
  expect(now()).toEqual(after)
  return view
}
const followed = { keys: { '0': [400, 300], '59': [700, 300] }, size: 0.3, from: 0, to: 59, tooLarge: false, ends: [null, null] }

beforeEach(() => begin(app()))
afterEach(() => vi.useRealTimers())

describe('show', () => {
  it('tells everything in the numbers the window shows', async () => {
    withProject({ skipped: [60], boxes: [box({ moves: true, keys: { '0': [320, 360], '30': [960, 360] } }), box({ id: 'b2', name: '', trust: 0.8, keys: { '70': [0, 0] } })] })
    store.player.seek(20)
    const view = await did('show')
    expect(view).toEqual({
      file: { name: 'clip.mp4', kind: 'video', width: 1280, height: 720, frames: 144, fps: 24, seconds: 6, hdr: false },
      frame: 21, mode: 'upscale', speed: 'fast', size: 'fullhd', result: { width: 1920, height: 1088 }, save: 'one', faithful: true,
      shots: [{ number: 1, from: 1, to: 60, seconds: 2.5, on: true }, { number: 2, from: 61, to: 108, seconds: 2, on: false }, { number: 3, from: 109, to: 144, seconds: 1.5, on: true }],
      boxes: [
        { id: 'b1', name: 'Boat', text: '', photo: false, shot: 1, x: 25, y: 50, width: 25, trust: 100, moves: 'glides', places: 2 },
        { id: 'b2', name: '', text: '', photo: false, shot: 2, x: 12.5, y: 12.5, width: 25, trust: 80, moves: 'still', places: 1 }
      ],
      skin: now().skin, taomate: { text: '', repaint: 65, photos: 0 }, problem: null, undo: false, redo: false, step: null
    })
    expect(saved()).toEqual([])
  })
  it('hands over what still waits before it answers', async () => {
    store.choose({ size: '2k' })
    expect((await did('show')).size).toBe('2k')
    expect(fake.names().filter((n) => n !== 'thumbs')).toEqual(['saveProject', 'commandDone'])
  })
  it('says why a render could not start, and the size TaoMate makes', async () => {
    begin(app({ engine: engine({ status: 'missing' }), source: source({ project: project({ mode: 'taomate' }) }) }))
    expect(await did('show')).toMatchObject({ problem: 'The engine is not set up yet.', result: { width: 1920, height: 1080 } })
  })
  it('says which license is missing, as start would', async () => {
    const licences = (ltx: string | null) => ({ settings: { ...app().settings, licences: { ltx, wangp: null } } })
    begin(app({ ...licences(null) }))
    expect((await did('show')).problem).toMatch(/license of the LTX models/)
    expect((await did('set', { mode: 'skin' })).problem).toBeNull()
    expect((await did('set', { mode: 'taomate' })).problem).toMatch(/license of MiniMax H3/)
  })
  it('needs a file', async () => {
    begin(app({ source: null }))
    expect(await ask('show')).toEqual({ ok: false, message: 'No video or picture is open. Open one first.' })
  })
  it('knows a picture', async () => {
    withProject({ cuts: [0] }, picture())
    expect(await did('show')).toMatchObject({ file: { kind: 'image', seconds: 0 }, shots: [{ from: 1, to: 1, seconds: 0, on: true }] })
  })
  it('takes the newest state of main first, which is sent with a delay', async () => {
    const other = app({ seq: 2, source: source({ info: info({ stamp: 'other', name: 'other.mp4', path: 'C:\\other.mp4' }), project: project({ stamp: 'other' }) }) })
    vi.spyOn(fake.api, 'state').mockResolvedValue(other)
    expect((await did('add-box', { x: 50, y: 50 })).file.name).toBe('other.mp4')
    expect(saved().every((p) => p.stamp === 'other')).toBe(true)
  })
})

describe('only', () => {
  it('is looked at again here, because another file can come while the command is on its way', async () => {
    begin(app({ source: source({ turn: 4, project: project({ boxes: [box()] }) }) }))
    expect((await fake.send({ cmd: 'set', args: { size: '2k' }, only: { open: 4 } })).ok).toBe(true)
    // Another project for the same video: the same file, another opening.
    vi.spyOn(fake.api, 'state').mockResolvedValue(app({ seq: 2, source: source({ turn: 5, revision: 2, project: project({ boxes: [box({ name: 'Other' })] }) }) }))
    const before = saved().length
    for (const command of [{ cmd: 'set', args: { size: '2k' } }, { cmd: 'box-photo', args: { box: 'b1', id: 'p', name: 'n', url: 'u' } }] as Command[]) {
      expect(await fake.send({ ...command, only: { open: 4 } })).toEqual({ ok: false, message: 'Another file or project was opened meanwhile, so nothing was changed.' })
    }
    expect([now().size, now().boxes[0]?.photo, saved().length]).toEqual(['fullhd', null, before])
  })
})

describe('a project file', () => {
  it('can be taken back with the mode, size and so on that it changed', () => {
    const mine = project({ mode: 'objects', size: '2k', speed: 'full', how: 'apart', boxes: [box()] })
    const theirs = project({ boxes: [box({ name: 'Theirs' })] })
    const choices = (p: Project) => [p.mode, p.size, p.speed, p.how, p.boxes[0]?.name]
    // Over the open video, and over one that was not open.
    for (const first of [source({ project: mine }), null]) {
      begin(app({ source: first }))
      fake.push(app({ seq: 2, source: source({ turn: 2, revision: 2, project: theirs, opened: { revision: 2, before: mine } }) }))
      expect(choices(now())).toEqual(choices(theirs))
      store.undo()
      expect(choices(now())).toEqual(choices(mine))
      store.redo()
      expect(choices(now())).toEqual(choices(theirs))
    }
  })
})

describe('saving', () => {
  it('that did not work is the answer, and the next command tries it again', async () => {
    fake.answers.saveProject = () => Promise.resolve({ ok: false, message: 'The disk is full.' })
    expect(await ask('set', { size: '2k' })).toEqual({ ok: false, message: 'The disk is full.' })
    expect(await ask('show')).toEqual({ ok: false, message: 'The disk is full.' })
    delete fake.answers.saveProject
    expect((await did('show')).size).toBe('2k')
    expect(saved()).toHaveLength(3)
    await did('show')
    expect(saved()).toHaveLength(3)
  })
  it('is over before the answer comes', async () => {
    let end: () => void = () => undefined
    fake.answers.saveProject = () => new Promise((r) => (end = () => r({ ok: true, value: null })))
    let answered = false
    void ask('set', { size: '2k' }).then(() => (answered = true))
    await settle()
    expect([saved().length, answered]).toEqual([1, false])
    end()
    await settle()
    expect(answered).toBe(true)
  })
})

describe('set', () => {
  it('changes what is named as one step, and leaves the steps before it alone', async () => {
    store.addBoxAt([640, 360])
    const view = await oneStep('set', { mode: 'objects', speed: 'full', save: 'apart', faithful: false })
    expect(view).toMatchObject({ mode: 'objects', speed: 'full', save: 'apart', faithful: false, said: 'Changed: mode is objects, speed is full, save is apart and faithful is off. The speed counts only with the mode upscale.' })
    expect(view.result).toEqual({ width: 1280, height: 720 })
  })
  it('is taken back without what the person chose after it', async () => {
    await did('set', { mode: 'objects' })
    store.choose({ size: '2k' })
    await did('undo')
    expect(now()).toMatchObject({ mode: 'upscale', size: '2k' })
    await did('redo')
    expect(now()).toMatchObject({ mode: 'objects', size: '2k' })
  })
  it('makes no step when nothing changes', async () => {
    expect(await did('set', { mode: 'upscale' })).toMatchObject({ said: 'Nothing changed: it was set like that already.', undo: false })
  })
  it('refuses what the window does not offer', async () => {
    expect(await refused('set')).toBe('Say what set has to change: mode, speed, size, save or faithful.')
    withProject({}, info({ hdr: true }))
    expect(await refused('set', { mode: 'hdr' })).toBe('This video is already HDR.')
    expect(await refused('set', { mode: 'taomate' })).toBe('TaoMate does not take HDR videos.')
    expect(await refused('set', { mode: 'skin' })).toBe('Real skin by itself does not take HDR videos.')
    withProject({ cuts: [0] }, picture())
    expect(await refused('set', { mode: 'hdr' })).toBe('HDR is for videos only.')
    expect(await refused('set', { save: 'apart' })).toMatch(/always saved as one file/)
  })
  it('puts a chosen box away with a mode that has none', async () => {
    store.addBoxAt([640, 360])
    await did('set', { mode: 'hdr' })
    expect(store.getState().boxId).toBeNull()
  })
})

describe('add-box', () => {
  it('takes percent, makes one step, chooses the box and shows its frame', async () => {
    const view = await oneStep('add-box', { x: 25, y: 50, width: 30, frame: 71, name: 'Ana', text: 'a woman' })
    expect(view).toMatchObject({ said: 'Ana (b1) was added in shot 2 on frame 71.', frame: 71, undo: true, boxes: [{ name: 'Ana', text: 'a woman', shot: 2, x: 25, y: 50, width: 30 }] })
    expect(now().boxes[0]!.keys).toEqual({ '70': [320, 360] })
    await did('add-box', { x: 50, y: 50 })
    expect(store.getState().boxId).toBe('b2')
    // Without a frame it is the one that is shown.
    expect(now().boxes[1]).toMatchObject({ name: 'Box 1', size: 0.2, keys: { '70': [640, 360] } })
  })
  it('says when it was pushed into the picture or is less wide', async () => {
    const view = await did('add-box', { x: 0, y: 100, width: 20 })
    expect(view.said).toBe('Box 1 (b1) was added in shot 1 on frame 1. Its middle is at x 10, y 90, so that all of it is in the picture.')
    expect(view.boxes[0]).toMatchObject({ x: 10, y: 90 })
    withProject({}, info({ width: 2400, height: 600 }))
    expect((await did('add-box', { x: 50, y: 50, width: 90 })).said).toContain('It is 45 percent wide, the most that fits in this picture.')
  })
  it('says when its shot is left out', async () => {
    withProject({ skipped: [60] })
    expect((await did('add-box', { x: 50, y: 50, second: 3 })).said).toMatch(/This shot is left out, so the box is not rendered\.$/)
  })
  it('refuses one too many, a frame that is not there, and a mode without boxes', async () => {
    withProject({ boxes: Array.from({ length: MAX_BOXES }, (_v, i) => box({ id: `b${i + 1}` })) })
    expect(await refused('add-box', { x: 50, y: 50 })).toBe(`A project holds up to ${MAX_BOXES} boxes. Remove one first.`)
    begin(app())
    expect(await refused('add-box', { x: 50, y: 50, frame: 145 })).toBe('There is no frame 145. The video has 144 frames.')
    store.choose({ mode: 'hdr' })
    expect(await refused('add-box', { x: 50, y: 50 })).toMatch(/only with the modes upscale and objects/)
  })
  it('follows the face in it and is still one step', async () => {
    fake.answers.followFace = () => Promise.resolve({ ok: true, value: followed })
    const view = await oneStep('add-box', { x: 50, y: 50, width: 25, frame: 21, follow: true })
    expect(fake.calls.find((c) => c[0] === 'followFace')![1]).toEqual({ box: 'b1', frame: 20, shot: [0, 60], centre: [640, 360], size: 0.25 })
    expect(view).toMatchObject({ said: 'Box 1 (b1) was added in shot 1 on frame 21. The face is followed through the whole shot. The box was made larger so that the whole face fits.', boxes: [{ moves: 'glides', places: 2, width: 30 }] })
  })
  it('stays when there is no face to follow, and says so', async () => {
    fake.answers.followFace = () => Promise.resolve({ ok: false, message: 'There is no face in this box.' })
    const view = await did('add-box', { x: 50, y: 50, follow: true })
    expect(view.said).toBe('Box 1 (b1) was added in shot 1 on frame 1. It does not follow a face: There is no face in this box.')
    expect(view.boxes).toHaveLength(1)
    expect(store.getState().toasts).toEqual([])
    withProject({ cuts: [0] }, picture())
    expect((await did('add-box', { x: 50, y: 50, follow: true })).said).toBe('Box 1 (b1) was added. It does not follow a face: A picture does not move.')
  })
})

describe('box', () => {
  beforeEach(() => withProject({ boxes: [box(), box({ id: 'b2', name: 'Ana', moves: true, keys: { '70': [640, 360] } }), box({ id: 'b3', name: 'ana', keys: { '110': [640, 360] } })] }))

  it('is found by its id or its name', async () => {
    expect((await did('box', { box: 'BOAT', name: 'Sail' })).said).toBe('Changed Boat (b1): it is called Sail.')
    expect((await did('box', { box: 'b3', name: 'Bo' })).boxes[2]!.name).toBe('Bo')
  })
  it('has to be one box', async () => {
    expect(await refused('box', { box: 'Ana', width: 30 })).toBe('2 boxes are called "Ana": b2 in shot 2 and b3 in shot 3. Name the one you mean by its id.')
    expect(await refused('remove-box', { box: 'b9' })).toBe('There is no box "b9". The boxes are Boat (b1), Ana (b2) and ana (b3).')
    begin(app())
    expect(await refused('remove-box', { box: 'b9' })).toBe('There is no box "b9". This file has no boxes yet.')
  })
  it('changes all that is named in one step', async () => {
    const view = await oneStep('box', { box: 'b1', text: 'a boat', width: 40, trust: 55, x: 0, y: 50 })
    expect(view.said).toBe('Changed Boat (b1): it has new words, it is 40 percent wide, it keeps 55 percent to the video and its middle is at x 20, y 50. It cannot get closer to that place: all of it stays in the picture.')
    expect(view.boxes[0]).toMatchObject({ text: 'a boat', width: 40, trust: 55, x: 20, y: 50 })
    expect(now().boxes[0]!.trust).toBe(0.55)
  })
  it('gets a place on a frame of its shot when it moves', async () => {
    const view = await did('box', { box: 'b2', x: 25, y: 50, frame: 101 })
    expect(now().boxes[1]!.keys).toEqual({ '70': [640, 360], '100': [320, 360] })
    expect(view).toMatchObject({ said: 'Changed Ana (b2): its middle is at x 25, y 50 on frame 101.', frame: 101 })
    expect(await refused('box', { box: 'b2', x: 25, y: 50, frame: 1 })).toBe('Frame 1 is not in shot 2, where Ana (b2) is. This shot goes from frame 61 to 108.')
    // The frame that is shown is in another shot, so its own first place counts.
    store.player.seek(0)
    await did('box', { box: 'b2', x: 75, y: 50 })
    expect(now().boxes[1]!.keys['70']).toEqual([960, 360])
  })
  it('does not take half of a place, a frame alone, or nothing', async () => {
    expect(await refused('box', { box: 'b1', x: 25 })).toBe('A new place needs both x and y.')
    expect(await refused('box', { box: 'b1', width: 30, frame: 3 })).toBe('A frame or a second counts only together with x and y.')
    expect(await refused('box', { box: 'b1' })).toMatch(/^Say what box has to change: name, text, width, trust, x or y\.$/)
  })
  it('makes no step when it was like that', async () => {
    expect(await did('box', { box: 'b1', width: 25, trust: 100 })).toMatchObject({ said: 'Nothing changed: Boat (b1) was like that already.', undo: false })
  })
  it('gets the photo that main kept', async () => {
    const photo = { id: 'p1', name: 'boat.png', url: 'photo://p1' }
    const view = await oneStep('box-photo', { box: 'boat', ...photo })
    expect(view).toMatchObject({ said: 'Boat (b1) has the photo boat.png now.', boxes: [{ photo: true }, {}, {}] })
    expect(now().boxes[0]!.photo).toEqual(photo)
    expect(await did('box-photo', { box: 'boat', ...photo })).toMatchObject({ said: expect.stringMatching(/^Nothing changed/) })
  })
  it('is removed', async () => {
    store.chooseBox('b1')
    expect((await oneStep('remove-box', { box: 'b1' })).said).toBe('Boat (b1) was removed. There are 2 boxes left.')
    expect(store.getState().boxId).toBeNull()
  })
})

describe('follow', () => {
  beforeEach(() => withProject({ boxes: [box(), box({ id: 'b2', name: 'Ana', keys: { '70': [640, 360] } })] }))

  it('waits for the end and says how it went', async () => {
    let end: (v: unknown) => void = () => undefined
    fake.answers.followFace = () => new Promise((r) => (end = (value) => r({ ok: true, value })))
    let answer: unknown = null
    const asked = ask('follow', { box: 'b1', second: 1 }).then((a) => (answer = a))
    await settle()
    expect(answer).toBeNull()
    expect(fake.calls.at(-1)![1]).toMatchObject({ box: 'b1', frame: 24 })
    expect(await ask('follow', { box: 'b2' })).toEqual({ ok: false, message: 'Another face is being followed. Wait until that is done.' })
    end(followed)
    await asked
    expect(answer).toMatchObject({ ok: true, value: { said: expect.stringMatching(/^The face is followed through the whole shot\./), undo: true } })
    store.undo()
    expect(store.getState().canUndo).toBe(false)
  })
  it('looks at a place of the box when another shot is shown', async () => {
    fake.answers.followFace = () => Promise.resolve({ ok: false, message: 'There is no face in this box.' })
    expect(await refused('follow', { box: 'b2' })).toBe('There is no face in this box.')
    expect(fake.calls.find((c) => c[0] === 'followFace')![1]).toMatchObject({ frame: 70, shot: [60, 108] })
  })
  it('says when it was cancelled or the box was changed', async () => {
    fake.answers.followFace = () => Promise.resolve({ ok: true, value: null })
    expect(await refused('follow', { box: 'b1' })).toMatch(/was cancelled/)
    fake.answers.followFace = () => (store.moveBox('b1', [300, 300], null), Promise.resolve({ ok: true, value: followed }))
    expect(await ask('follow', { box: 'b1' })).toEqual({ ok: false, message: 'The box was changed meanwhile, so it was left as it is.' })
  })
  it('waits for the cuts', async () => {
    begin(app({ source: source({ looking: true, project: project({ boxes: [box()] }) }) }))
    expect(await refused('follow', { box: 'b1' })).toMatch(/still looking for the cuts/)
  })
})

describe('shots', () => {
  it('are switched on and off', async () => {
    expect(await oneStep('shot', { number: 2, on: false })).toMatchObject({ said: 'Shot 2 is left out now.', shots: [{ on: true }, { on: false }, { on: true }] })
    expect((await did('shot', { number: 2, on: false })).said).toBe('Nothing changed: shot 2 is left out already.')
    await did('shot', { number: 1, on: false })
    expect(await did('shot', { number: 3, on: false })).toMatchObject({ said: 'Shot 3 is left out now. Every shot is left out now.', problem: expect.stringMatching(/Every shot is left out/) })
    expect(await refused('shot', { number: 4, on: true })).toBe('There is no shot 4. The video has 3.')
    store.choose({ mode: 'hdr' })
    expect(await refused('shot', { number: 1, on: true })).toMatch(/HDR always takes the whole video/)
  })
  it('that are alone stay on', async () => {
    withProject({ cuts: [0] })
    expect(await refused('shot', { number: 1, on: false })).toBe('This is the only shot, so it cannot be left out.')
  })
  it('are cut and joined, each in one step', async () => {
    expect(await oneStep('cut', { second: 1.25 })).toMatchObject({ said: 'Frame 31 is the first one of shot 2. There are 4 shots now.', frame: 31, shots: [{ to: 30 }, { from: 31 }, {}, {}] })
    expect((await oneStep('join', { number: 2 })).said).toBe('Shot 2 is part of shot 1 now. There are 3 shots now.')
  })
  it('are not cut too short, in a picture, or while the cuts are looked for', async () => {
    expect(await refused('cut', { frame: 17 })).toMatch(/at least 17 frames/)
    expect((await did('cut', { frame: 18 })).shots).toHaveLength(4)
    expect(await refused('cut', { frame: 61 })).toBe('This frame is already the first one of a shot.')
    expect(await refused('join', { number: 9 })).toBe('There is no shot 9. The video has 4.')
    begin(app({ source: source({ looking: true }) }))
    expect(await refused('cut', { frame: 31 })).toMatch(/still looking for the cuts/)
    expect(await refused('join', { number: 2 })).toMatch(/still looking for the cuts/)
    withProject({ cuts: [0] }, picture())
    expect(await refused('cut')).toBe('A picture has no shots to cut or to join.')
  })
})

describe('skin and taomate', () => {
  it('change what is named and say when it does not count', async () => {
    expect(await oneStep('skin', { on: true, who: 'man-50', pores: 1.234 })).toMatchObject({ said: 'Real skin was changed: it is on, who is man-50 and pores is 1.23.', skin: { on: true, who: 'man-50', pores: 1.23, sharp: 0.3 } })
    expect((await did('skin', { on: true })).said).toMatch(/^Nothing changed/)
    expect((await did('skin', { sharp: 0, strength: 0 })).said).toMatch(/Every slider is at zero/)
    expect((await did('skin', { on: false })).said).toBe('Real skin was changed: it is off.')
    expect((await did('skin', { lines: 1 })).said).toMatch(/It is off\.$/)
    store.choose({ mode: 'hdr' })
    expect(await did('skin', { on: true })).toMatchObject({ said: expect.stringMatching(/does not count with the mode hdr/), skin: { on: true } })
    store.choose({ mode: 'skin' })
    expect(await did('skin', { on: false })).toMatchObject({ said: expect.stringMatching(/laid on all the same/), skin: { on: false } })
    expect(await refused('skin')).toMatch(/^Say what skin has to change: on, who/)
  })
  it('closes the look at a face when the skin is switched off', async () => {
    store.patchSkin({ on: true })
    store.lookAtSkin(true)
    await did('skin', { lines: 1 })
    expect(store.getState().skinLook).toBe(true)
    await did('skin', { on: false })
    expect(store.getState().skinLook).toBe(false)
  })
  it('take how much is drawn anew in percent', async () => {
    const view = await oneStep('taomate', { text: 'a woman sings', repaint: 55 })
    expect(view).toMatchObject({ said: 'TaoMate was changed: it has new words and it draws 55 percent anew. This counts only with the mode taomate.', taomate: { text: 'a woman sings', repaint: 55 } })
    expect(now().taomate.repaint).toBe(0.55)
    store.choose({ mode: 'taomate' })
    expect((await did('taomate', { repaint: 55 })).said).toBe('Nothing changed: TaoMate was set like that already.')
  })
})

describe('undo and redo', () => {
  it('say what happened, also when there was nothing', async () => {
    expect(await did('undo')).toMatchObject({ said: 'Nothing changed: there is nothing to undo.', undo: false })
    store.addBoxAt([640, 360])
    expect(await did('undo')).toMatchObject({ said: 'The last change was taken back.', boxes: [], undo: false, redo: true })
    expect(saved().at(-1)!.boxes).toEqual([])
    expect(await did('redo')).toMatchObject({ boxes: [{}], undo: true, redo: false })
    expect((await did('redo')).said).toBe('Nothing changed: there is nothing to redo.')
  })
})

describe('the person at the window', () => {
  beforeEach(() => withProject({ boxes: [box()] }))

  it('keeps the typing before and after a command as steps of their own', async () => {
    store.patchBox('b1', { name: 'S' })
    await did('box', { box: 'b1', text: 'a boat' })
    store.patchBox('b1', { name: 'Sa' })
    store.undo()
    expect(now().boxes[0]).toMatchObject({ name: 'S', text: 'a boat' })
    store.undo()
    expect(now().boxes[0]).toMatchObject({ name: 'S', text: '' })
    store.undo()
    expect(now().boxes[0]).toMatchObject({ name: 'Boat' })
  })
  it('ends a drag first', async () => {
    store.hold(true)
    store.moveBox('b1', [300, 300], 'drag-1')
    let answered = false
    const asked = did('add-box', { x: 50, y: 50 }).then(() => (answered = true))
    await settle()
    expect([answered, now().boxes.length]).toEqual([false, 1])
    store.moveBox('b1', [400, 300], 'drag-1')
    store.hold(false)
    await asked
    store.undo()
    expect(now().boxes).toMatchObject([{ keys: { '0': [400, 300] } }])
    store.undo()
    expect(now().boxes[0]!.keys).toEqual({ '0': [640, 360] })
  })
  it('stays where the keyboard is, on the same page', async () => {
    store.chooseBox('b1')
    store.handsOn = () => true
    await did('add-box', { x: 50, y: 50, frame: 71 })
    expect([store.getState().boxId, store.player.getState().frame]).toEqual(['b1', 0])
    store.handsOn = () => false
    store.arm(true)
    await did('box', { box: 'b2', width: 30 })
    expect(store.getState()).toMatchObject({ adding: true, boxId: null })
    store.go('results')
    await did('box', { box: 'b2', width: 35 })
    expect(store.getState()).toMatchObject({ page: 'results', boxId: 'b2' })
  })
})

describe('the window', () => {
  it('can do every command on its side', async () => {
    withProject({ boxes: [box()] })
    const names = (Object.keys(COMMANDS) as CommandName[]).filter((cmd) => COMMANDS[cmd].side === 'window')
    for (const cmd of names) expect((await ask(cmd, { box: 'b1', number: 2, on: true, x: 50, y: 50 })).message ?? '').not.toMatch(/cannot do|did not work/)
    expect(await ask('quit')).toEqual({ ok: false, message: 'The window cannot do quit.' })
  })
  it('answers even when something broke, and listens no more when it is gone', async () => {
    vi.spyOn(store, 'shots').mockImplementation(() => { throw new Error('gone') })
    expect(await ask('add-box', { x: 50, y: 50 })).toMatchObject({ ok: false, message: expect.stringMatching(/did not work/) })
    store.dispose()
    await expect(ask('show')).rejects.toThrow()
  })
})

describe('a frame or a second', () => {
  const file = { kind: 'video' as const, frames: 144, fps: 24 }
  it('is the frame whose time the window shows', () => {
    for (const fps of [23.976, 24, 25, 30, 50]) {
      for (let f = 0; f < 144; f++) {
        expect(askedFrame({ second: Math.floor((f / fps) * 100) / 100 }, { ...file, fps })).toEqual({ ok: true, frame: f })
        expect(askedFrame({ second: f / fps }, { ...file, fps })).toEqual({ ok: true, frame: f })
      }
    }
  })
  it('ends with the video', () => {
    expect(askedFrame({}, file)).toEqual({ ok: true, frame: null })
    expect(askedFrame({ frame: 144 }, file)).toEqual({ ok: true, frame: 143 })
    expect(askedFrame({ second: 6 }, file)).toEqual({ ok: true, frame: 143 })
    expect(askedFrame({ second: 7 }, file)).toEqual({ ok: false, message: 'The video ends at second 6.00.' })
    expect(askedFrame({ frame: 2 }, { kind: 'image', frames: 1, fps: 0 })).toEqual({ ok: false, message: 'A picture has only one frame.' })
    expect(askedFrame({ second: 0 }, { kind: 'image', frames: 1, fps: 0 })).toEqual({ ok: true, frame: 0 })
  })
})
