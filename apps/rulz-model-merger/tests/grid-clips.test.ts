// "Keep video clips" in the main process: the real GridService with real files over a ComfyUI that makes video. Two rules are
// looked at everywhere: a clip never costs an image, and nothing stays behind or is removed that should not be.
import { existsSync } from 'node:fs'
import { mkdir, readdir, readFile, rm, stat, symlink, truncate, unlink, writeFile } from 'node:fs/promises'
import * as nativePath from 'node:path'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridAxis, GridCell, GridJob, GridRecord, GridRequest } from '@shared/grid'
import {
  CLIP_FAILED,
  CLIP_GONE,
  CLIP_MAX_BYTES,
  CLIP_TOO_LARGE,
  CLIPS_MAX_BYTES,
  CLIPS_NO_FOLDERS,
  CLIPS_NO_NODES,
  CLIPS_NO_SOUND,
  CLIPS_NOT_OWN,
  CLIPS_RATE_ASSUMED,
  CLIPS_TOO_MANY,
  dropDamagedClips,
  fetchServerClip,
  newServerClip,
  removeServerClip,
  storeClip,
  wholeMp4
} from '../src/main/grid/clips'
import type { OwnFolders } from '../src/main/grid/inputs'
import { GridService, type GridServiceDeps } from '../src/main/grid/service'
import { clipNode, mp4, OLD_NODES, VIDEO_WORKFLOW, VideoComfy, type Prompt } from './fixtures/videoComfy'
import { makeRig, until, WORKFLOW, type Rig } from './fixtures/twoGpu'

const hooks = vi.hoisted(() => ({ write: null as ((path: string) => Promise<void> | void) | null }))
type Fs = typeof import('node:fs/promises')
vi.mock('node:fs/promises', async (original) => {
  const real = await original<Fs>()
  return {
    ...real,
    writeFile: async (path: string, ...rest: unknown[]) => {
      await hooks.write?.(String(path))
      return (real.writeFile as (...a: unknown[]) => Promise<void>)(path, ...rest)
    }
  }
})

vi.setConfig({ testTimeout: 60_000, hookTimeout: 30_000 })

let r: Rig
let templatePath: string
let comfy: VideoComfy
let comfy2: VideoComfy

const folders = (): OwnFolders => ({ base: join(r.root, 'base'), comfy: join(r.root, 'comfy'), models: join(r.root, 'models'), path: nativePath })

/** A service as after a start of the app. */
function restart(extra: Partial<GridServiceDeps> = {}): GridService {
  const deps = (r.grids as unknown as { d: GridServiceDeps }).d
  r.grids = new GridService({
    ...deps,
    client: (url) => (new URL(url).port === String(r.first.state().port) || r.live.mode === 'url' ? comfy.client : comfy2.client),
    ownFolders: folders,
    ...extra
  })
  r.grids.on('job', (j: GridJob) => r.jobs.push(j))
  return r.grids
}

beforeEach(async () => {
  r = await makeRig()
  comfy = new VideoComfy(join(r.root, 'base'))
  comfy2 = new VideoComfy(join(r.root, 'base-2'))
  templatePath = join(r.root, 'video.json')
  await writeFile(templatePath, JSON.stringify(VIDEO_WORKFLOW))
  restart()
  await r.startFirst()
})
afterEach(async () => {
  hooks.write = null
  await r.cleanUp()
})

const ratio = (values: number[]): GridAxis => ({ kind: 'ratio', loraIndex: null, values })
const sweep = (over: Partial<GridRequest> = {}): GridRequest => r.oneCard({ axis: ratio([0, 1]), prompts: ['one', 'two'], templatePath, clips: true, ...over })
const run = async (req = sweep()): Promise<GridJob> => r.ended((await r.grids.start(req)).id)
const dir = (id: string): string => join(r.gridsDir, id)
const names = async (id: string): Promise<string[]> => (await readdir(dir(id))).sort()
const clips = async (id: string): Promise<string[]> => (await names(id)).filter((n) => /mp4|rulz-clip/.test(n))
/** What is in the app's subfolder of a server's output folder. */
const left = (c = comfy): Promise<string[]> => readdir(join(c.base, 'output', 'rulz-clips')).catch(() => [])
const emptied = (c = comfy): Promise<void> => until(async () => (await left(c)).length === 0, 'the clips to be removed from the output folder')
const record = async (id: string): Promise<GridRecord> => JSON.parse(await readFile(join(dir(id), 'grid.json'), 'utf8')) as GridRecord
const change = async (id: string, fn: (rec: GridRecord) => void): Promise<void> => {
  const rec = await record(id)
  fn(rec)
  await writeFile(join(dir(id), 'grid.json'), JSON.stringify(rec))
}
/** Both with every question answered (these sweeps have no file records). */
async function finish(id: string): Promise<GridJob> {
  const plan = await r.grids.finishPlan(id)
  expect(plan.blocks).toEqual([])
  await r.grids.finishMissing(id, plan.confirms.map((c) => c.code))
  return r.ended(id)
}
async function add(id: string, values: number[]): Promise<GridJob> {
  const plan = await r.grids.addPlan(id, { values })
  expect(plan.blocks).toEqual([])
  return r.ended((await r.grids.addTo(id, { values }, plan.confirms.map((c) => c.code))).id)
}
const at = (job: GridJob, col: number, row: number): GridCell => job.cells.find((c) => c.col === col && c.row === row) as GridCell
const clipOf = (text: string): { bytes: number } => ({ bytes: mp4(`clip of ${text}`).length })
const ALL = ['c0-r0.mp4', 'c0-r1.mp4', 'c1-r0.mp4', 'c1-r1.mp4']
/** Every image is there and right, whatever became of the clips. */
async function imagesFine(job: GridJob): Promise<void> {
  expect(job.status, job.error ?? '').toBe('done')
  for (const c of job.cells) {
    expect(c).toMatchObject({ status: 'done', file: `c${c.col}-r${c.row}.png`, error: null })
    const text = (await readFile(join(dir(job.id), c.file as string))).toString('latin1')
    expect(text).toContain(job.request.prompts[c.row])
    expect(text).toContain(`"ratio":${job.request.axis.values[c.col]}`)
  }
}
const noClips = async (job: GridJob, note: string | null): Promise<void> => {
  await imagesFine(job)
  expect(job.cells.every((c) => !('clip' in c))).toBe(true)
  expect(await clips(job.id)).toEqual([])
  if (note === null) expect(job.notes).toBeUndefined()
  else expect((job.notes ?? []).filter((n) => n.startsWith(note))).toHaveLength(1)
}

describe('a sweep with clips', () => {
  it('keeps one next to every image and leaves nothing in the output folder', async () => {
    const job = await run()
    await imagesFine(job)
    expect(job.notes).toBeUndefined()
    expect(await clips(job.id)).toEqual(ALL)
    expect(at(job, 1, 1).clip).toEqual({ file: 'c1-r1.mp4', ...clipOf('two') })
    for (const c of job.cells) expect(await readFile(join(dir(job.id), `c${c.col}-r${c.row}.mp4`))).toEqual(mp4(`clip of ${job.request.prompts[c.row]}`))
    // One prompt per image, each with a file of its own.
    expect(comfy.sent).toHaveLength(4)
    expect(new Set(comfy.sent.map((p) => clipNode(p)?.inputs.filename_prefix)).size).toBe(4)
    await emptied()
    // As after a restart, and no version that would hide the sweep from an older app.
    expect(await restart().getJob(job.id)).toEqual(job)
    expect((await record(job.id)).version).toBeUndefined()
    expect(Buffer.from(await r.grids.clip(job.id, 'c0-r1.mp4'))).toEqual(mp4('clip of two'))
    expect(await r.grids.image(job.id, 'c0-r1.png')).toMatch(/^data:image\/png/)
  })

  it('shows the image before the clip is there', async () => {
    const job = await run(sweep({ prompts: ['one'] }))
    const first = r.jobs.filter((j) => j.id === job.id && at(j, 0, 0).status === 'done')[0]
    expect(at(first, 0, 0).file).toBe('c0-r0.png')
    expect(at(first, 0, 0).clip).toBeUndefined()
  })

  it('says when the frame rate is assumed, and passes the sound along', async () => {
    const w: Prompt = { ...VIDEO_WORKFLOW, '9': { class_type: 'VHS_VideoCombine', inputs: { images: ['8', 0], audio: ['20', 0] } }, '20': { class_type: 'LoadAudio', inputs: { audio: 'song.wav' } } }
    await writeFile(templatePath, JSON.stringify(w))
    comfy.info.LoadAudio = { input: { required: {} } }
    await mkdir(join(r.root, 'comfy', 'input'), { recursive: true })
    await writeFile(join(r.root, 'comfy', 'input', 'song.wav'), 'la')
    const job = await run()
    await imagesFine(job)
    expect(job.notes).toEqual([CLIPS_RATE_ASSUMED])
    expect(job.cells.every((c) => c.clip?.sound === true)).toBe(true)
    // The own server reads another input folder, so the sound file was brought over. It is no file the images depend on.
    const staged = comfy.sent[0]['20'].inputs.audio as string
    expect(staged).toMatch(/^rulz_.*song\.wav$/)
    expect(existsSync(join(comfy.base, 'input', staged))).toBe(true)
    expect(job.files?.some((f) => f.name === 'song.wav')).toBeFalsy()
  })

  it.each(['the file', 'the node'])('goes on without sound when %s is missing', async (what) => {
    const w: Prompt = { ...VIDEO_WORKFLOW, '9': { class_type: 'VHS_VideoCombine', inputs: { images: ['8', 0], frame_rate: 8, audio: ['20', 0] } }, '20': { class_type: 'LoadAudio', inputs: { audio: 'song.wav' } } }
    await writeFile(templatePath, JSON.stringify(w))
    if (what === 'the file') comfy.info.LoadAudio = { input: { required: {} } }
    else {
      await mkdir(join(comfy.base, 'input'), { recursive: true })
      await writeFile(join(comfy.base, 'input', 'song.wav'), 'la')
    }
    const job = await run()
    await imagesFine(job)
    expect(job.notes).toEqual([CLIPS_NO_SOUND])
    expect(job.cells.every((c) => c.clip && c.clip.sound === undefined)).toBe(true)
    expect(comfy.sent.every((p) => !p['20'])).toBe(true)
  })

  it('works with the nodes of an older ComfyUI', async () => {
    comfy.info = { ...comfy.info, ...OLD_NODES, ResizeImageMaskNode: undefined }
    const job = await run()
    expect(await clips(job.id)).toEqual(ALL)
    expect(clipNode(comfy.sent[0])?.inputs).toMatchObject({ format: 'mp4', codec: 'h264' })
  })
})

describe('no clips, and the images as always', () => {
  it('when they are not wanted: absent and false send the same prompts', async () => {
    const { clips: _, ...req } = sweep()
    const old = await run(req)
    await noClips(old, null)
    const before = comfy.sent.splice(0).map((p) => JSON.stringify(p))
    await noClips(await run(sweep({ clips: false })), null)
    expect(comfy.sent.splice(0).map((p) => JSON.stringify(p))).toEqual(before)
    // With clips the image comes from the same nodes: the text in it is the prompt without the clip's part.
    const job = await run()
    for (const c of job.cells) expect(await readFile(join(dir(job.id), c.file as string))).toEqual(await readFile(join(dir(old.id), c.file as string)))
  })

  it('when the workflow makes an image or a single frame', async () => {
    for (const w of [WORKFLOW, { ...VIDEO_WORKFLOW, '5': { class_type: 'EmptyHunyuanLatentVideo', inputs: { width: 64, height: 64, length: 1 } } }]) {
      await writeFile(templatePath, JSON.stringify(w))
      await noClips(await run(), null)
    }
    expect(comfy.sent.every((p) => !clipNode(p))).toBe(true)
  })

  it('when only the run shows that there is one frame', async () => {
    comfy.frames = 1
    await noClips(await run(), null)
    await emptied()
  })

  it('on a server reached by URL, and says why', async () => {
    r.live.mode = 'url'
    await noClips(await run(), CLIPS_NOT_OWN)
    expect(comfy.sent.every((p) => !clipNode(p))).toBe(true)
  })

  it('when the folders are not known or the nodes are missing', async () => {
    restart({ ownFolders: () => null })
    await noClips(await run(), CLIPS_NO_FOLDERS)
    restart()
    delete comfy.info.SaveVideo
    r.grids.clearObjectInfoCache()
    await noClips(await run(), CLIPS_NO_NODES)
    expect(comfy.sent.every((p) => !clipNode(p))).toBe(true)
  })

  it('when the clip fails: the image comes from the same prompt', async () => {
    comfy.clip = 'fail'
    const job = await run()
    await noClips(job, CLIP_FAILED)
    expect(job.notes?.[0]).toContain('no encoder')
    expect(comfy.sent).toHaveLength(4)
  })

  it('when it fails before the image is there: the image is made on its own', async () => {
    comfy.clip = 'late'
    await noClips(await run(), CLIP_FAILED)
    expect(comfy.sent.map((p) => !!clipNode(p))).toEqual([true, false, true, false, true, false, true, false])
  })

  it('when the server refuses the prompt: no more clips are asked for', async () => {
    comfy.clip = 'refused'
    await noClips(await run(), CLIP_FAILED)
    expect(comfy.sent.map((p) => !!clipNode(p))).toEqual([true, false, false, false, false])
  })

  it('when nothing or no whole file was saved', async () => {
    comfy.clip = 'nothing'
    await noClips(await run(), CLIP_FAILED)
    comfy.clip = 'ok'
    comfy.bytes = () => mp4('half a clip').subarray(0, -3)
    await noClips(await run(), CLIP_FAILED)
    await emptied()
  })

  it('when it cannot be written: the note says why, once', async () => {
    hooks.write = (path) => {
      if (/rulz-clip-/.test(path)) throw new Error('the disk is full')
    }
    const job = await run()
    await noClips(job, CLIP_FAILED)
    expect(job.notes?.[0]).toContain('the disk is full')
    await emptied()
  })
})

describe('limits', () => {
  it('leaves out a clip of more than 100 MB', async () => {
    comfy.onFile = async (file) => {
      if ((await readFile(file)).includes('clip of two')) await truncate(file, CLIP_MAX_BYTES + 1)
    }
    const job = await run()
    await imagesFine(job)
    expect(job.notes).toEqual([CLIP_TOO_LARGE])
    expect(await clips(job.id)).toEqual(['c0-r0.mp4', 'c1-r0.mp4'])
    await emptied()
  })

  it('leaves out what goes over 2 GB for the sweep, counting the clips that are there', async () => {
    const job = await run(sweep({ axis: ratio([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1]), prompts: ['one', 'two', 'three'] }))
    const one = mp4('clip of three').length
    const gone = [at(job, 6, 2), at(job, 7, 2)]
    await change(job.id, (rec) => {
      // Room for one more clip of this size, not for two.
      let sum = CLIPS_MAX_BYTES - one
      for (const c of rec.job.cells) {
        if (!c.clip || gone.some((g) => g.col === c.col && g.row === c.row)) continue
        c.clip.bytes = Math.max(1, Math.min(CLIP_MAX_BYTES, sum - 100))
        sum -= c.clip.bytes
      }
      const small = rec.job.cells.flatMap((c) => c.clip ?? []).sort((a, b) => a.bytes - b.bytes)[0]
      small.bytes += sum
    })
    for (const c of gone) await unlink(join(dir(job.id), c.file as string))
    restart()
    const done = await finish(job.id)
    await imagesFine(done)
    expect(at(done, 6, 2).clip).toBeDefined()
    expect(at(done, 7, 2).clip).toBeUndefined()
    expect(done.notes).toContain(CLIPS_TOO_MANY)
  })
})

describe('cancel and quit', () => {
  it('a cancel while ComfyUI still saves the clip: its file goes once the server is done with it', async () => {
    comfy.hold = true
    comfy.slowToStop = true
    const { id } = await r.grids.start(sweep())
    await until(() => comfy.holding === 1)
    const job = await r.grids.cancel(id)
    expect(job.status).toBe('cancelled')
    await comfy.finishEncoding()
    await emptied()
    expect(await names(id)).toEqual(['grid.json', 'template.json'])
  })

  it('a cancel while the clip is fetched keeps the image and no half file', async () => {
    let job: GridJob | null = null
    let id = ''
    hooks.write = async (path) => {
      if (/rulz-clip-/.test(path) && !job) job = await r.grids.cancel(id)
    }
    comfy.hold = true
    id = (await r.grids.start(sweep())).id
    await until(() => comfy.holding === 1)
    comfy.release()
    await until(() => job !== null)
    await emptied()
    await until(async () => (await clips(id)).length === 0)
    const after = await r.ended(id)
    expect(after.status).toBe('cancelled')
    expect(at(after, 0, 0)).toMatchObject({ status: 'done', file: 'c0-r0.png' })
    expect(at(after, 0, 0).clip).toBeUndefined()
    expect(await names(id)).toEqual(['c0-r0.png', 'grid.json', 'template.json'])
  })

  it('a quit while the clip is fetched: clipsIdle waits and leaves nothing', async () => {
    let closed = false
    const { id } = await r.grids.start(sweep())
    hooks.write = (path) => {
      if (!/rulz-clip-/.test(path) || closed) return
      closed = true
      r.grids.close()
    }
    await until(() => closed)
    await r.grids.clipsIdle()
    expect(await names(id)).toEqual(['c0-r0.png', 'grid.json', 'template.json'])
    expect(await left()).toEqual([])
  })

  it('a quit while ComfyUI makes the clip: what it wrote goes when its server has stopped', async () => {
    comfy.hold = true
    comfy.slowToStop = true
    const { id } = await r.grids.start(sweep())
    await until(() => comfy.holding === 1)
    await r.grids.cancel(id)
    r.grids.close()
    await comfy.finishEncoding()
    expect(await left()).toHaveLength(1)
    await r.grids.clipsIdle()
    expect(await left()).toEqual([])
  })

  it('a lost connection removes the file too', async () => {
    comfy.hold = true
    const { id } = await r.grids.start(sweep())
    await until(() => comfy.holding === 1)
    const prefix = clipNode(comfy.sent[0])?.inputs.filename_prefix as string
    await mkdir(join(comfy.base, 'output', 'rulz-clips'), { recursive: true })
    await writeFile(join(comfy.base, 'output', ...`${prefix}_00001_.mp4`.split('/')), 'half')
    comfy.dead = true
    expect((await r.ended(id)).status).toBe('error')
    await emptied()
  })

  it('a crash in the middle of a copy: the leftover goes when the sweep is read again', async () => {
    const job = await run()
    const part = '.rulz-clip-0123456789abcdef.tmp'
    await writeFile(join(dir(job.id), part), 'half')
    await restart().getJob(job.id)
    expect(await clips(job.id)).toContain(part)
    await change(job.id, (rec) => {
      rec.job.status = 'running'
    })
    expect((await r.grids.getJob(job.id))?.status).toBe('cancelled')
    expect(await clips(job.id)).toEqual(ALL)
  })
})

describe('the sweeps made from others', () => {
  it('finish missing images: the new image gets its clip, a sweep without clips stays without', async () => {
    const job = await run()
    const plain = await run(sweep({ clips: false }))
    for (const j of [job, plain]) await unlink(join(dir(j.id), 'c1-r0.png'))
    restart()
    for (const j of [job, plain]) {
      comfy.sent.length = 0
      const done = await finish(j.id)
      await imagesFine(done)
      expect(comfy.sent).toHaveLength(1)
      expect(await clips(j.id)).toEqual(j === job ? ALL : [])
      expect(done.cells.filter((c) => c.clip)).toHaveLength(j === job ? 4 : 0)
    }
  })

  it('finish: the old clip of a lost image does not stay when the new one fails', async () => {
    const job = await run()
    await unlink(join(dir(job.id), 'c1-r0.png'))
    comfy.clip = 'fail'
    const done = await finish(job.id)
    await imagesFine(done)
    expect(at(done, 1, 0).clip).toBeUndefined()
    expect(await clips(job.id)).toEqual(['c0-r0.mp4', 'c0-r1.mp4', 'c1-r1.mp4'])
  })

  it('add to a sweep: the clips come along, a missing or damaged one does not stop its image', async () => {
    const job = await run()
    await unlink(join(dir(job.id), 'c0-r0.mp4'))
    await writeFile(join(dir(job.id), 'c1-r0.mp4'), 'damaged')
    comfy.sent.length = 0
    const added = await add(job.id, [0.5, 1, 0])
    await imagesFine(added)
    expect(comfy.sent).toHaveLength(2)
    expect(added.continuedFrom?.reused).toBe(4)
    expect(await clips(added.id)).toEqual(['c0-r0.mp4', 'c0-r1.mp4', 'c1-r1.mp4', 'c2-r1.mp4'])
    expect(at(added, 1, 1)).toMatchObject({ reused: true, clip: { file: 'c1-r1.mp4', ...clipOf('two') } })
    expect(at(added, 2, 0)).toMatchObject({ reused: true, status: 'done' })
    expect(at(added, 2, 0).clip).toBeUndefined()
    expect(await readFile(join(dir(added.id), 'c2-r1.mp4'))).toEqual(mp4('clip of two'))
    expect(await restart().getJob(added.id)).toEqual(added)
  })

  it('add: a clip that cannot be copied is left out, and a start that fails leaves no folder', async () => {
    const job = await run()
    hooks.write = (path) => {
      if (/rulz-clip-/.test(path)) throw new Error('the disk is full')
    }
    const added = await add(job.id, [0, 1, 0.5])
    await noClips(added, CLIP_FAILED)
    hooks.write = (path) => {
      if (path.endsWith('c1-r1.png')) throw new Error('the disk is full')
    }
    const have = (await readdir(r.gridsDir)).sort()
    await expect(add(job.id, [0, 1, 0.5])).rejects.toThrow('could not be copied')
    expect((await readdir(r.gridsDir)).sort()).toEqual(have)
  })

  it('zoom keeps the setting', async () => {
    const [job, plain] = [await run(), await run(sweep({ clips: false }))]
    const zoomed = await r.ended((await r.grids.zoom(job.id, { values: [0.4, 0.6] })).id)
    expect(await clips(zoomed.id)).toEqual(ALL)
    await noClips(await r.ended((await r.grids.zoom(plain.id, { values: [0.4, 0.6] })).id), null)
  })

  it('delete moves the folder with the clips to the Recycle Bin', async () => {
    const job = await run()
    const seen: string[][] = []
    ;(r.grids as unknown as { d: GridServiceDeps }).d.trashItem = async (path) => {
      seen.push(await clips(job.id))
      await rm(path, { recursive: true })
    }
    await r.grids.delete(job.id)
    expect(seen).toEqual([ALL])
    await expect(r.grids.clip(job.id, 'c0-r0.mp4')).rejects.toThrow()
  })

  it('two cards: each server saves in its own folder, and Model A alone has no clip', async () => {
    const job = await run({ ...sweep(), twoGpus: r.req({}, { references: true }).twoGpus })
    await imagesFine(job)
    expect(job.referencesError).toBeNull()
    expect(await clips(job.id)).toEqual(ALL)
    expect([comfy, comfy2].map((c) => c.sent.filter((p) => clipNode(p)).length)).toEqual([2, 2])
    expect([comfy, comfy2].map((c) => c.sent.filter((p) => !clipNode(p)).length)).toEqual([1, 1])
    await emptied()
    await emptied(comfy2)
    expect((await names(job.id)).filter((n) => n.startsWith('ref-a'))).toHaveLength(2)
  })
})

describe('the copy in the output folder', () => {
  const place = async (name: string, text = 'x'): Promise<string> => {
    const file = join(folders().base, 'output', 'rulz-clips', name)
    await mkdir(dirname(file), { recursive: true })
    await writeFile(file, text)
    return file
  }

  it('is the only file that is ever removed', async () => {
    const clip = newServerClip(folders())
    expect(clip.name).toBe(`${clip.prefix.slice('rulz-clips/'.length)}_00001_.mp4`)
    const [mine, other] = [await place(clip.name), await place('other.mp4')]
    const outside = join(folders().base, 'output', 'mine.mp4')
    await writeFile(outside, 'x')
    for (const name of ['../mine.mp4', 'other.mp4', '..\\mine.mp4', outside, '', '.']) expect(await removeServerClip({ ...clip, name })).toBe(false)
    expect([mine, other, outside].every(existsSync)).toBe(true)
    expect(await removeServerClip(clip)).toBe(true)
    expect([mine, other, outside].map(existsSync)).toEqual([false, true, true])
    // A second time there is nothing to do.
    expect(await removeServerClip(clip)).toBe(true)
  })

  it('is not followed through a link that leaves the folder', async () => {
    const clip = newServerClip(folders())
    const elsewhere = join(r.root, 'elsewhere')
    await mkdir(elsewhere)
    await mkdir(join(folders().base, 'output'), { recursive: true })
    await writeFile(join(elsewhere, clip.name), mp4('private'))
    // A junction needs no special right on Windows.
    await symlink(elsewhere, join(folders().base, 'output', 'rulz-clips'), 'junction')
    expect(await removeServerClip(clip)).toBe(false)
    await expect(fetchServerClip(clip, 1e9)).rejects.toThrow('not a plain folder')
    expect(existsSync(join(elsewhere, clip.name))).toBe(true)
  })

  it('is found when the user has made the output folder itself a link', async () => {
    const clip = newServerClip(folders())
    const big = join(r.root, 'big-disk')
    await mkdir(join(big, 'rulz-clips'), { recursive: true })
    await mkdir(folders().base, { recursive: true })
    await symlink(big, join(folders().base, 'output'), 'junction')
    await writeFile(join(big, 'rulz-clips', clip.name), mp4('x'))
    expect(await fetchServerClip(clip, 1e9)).toEqual(mp4('x'))
    expect(await removeServerClip(clip)).toBe(true)
    expect(existsSync(join(big, 'rulz-clips', clip.name))).toBe(false)
  })

  it('is taken only when it fits', async () => {
    const clip = newServerClip(folders())
    await expect(fetchServerClip(clip, 1e9)).rejects.toThrow('did not save a clip')
    await writeFile(await place(clip.name), mp4('x'))
    const size = mp4('x').length
    await expect(fetchServerClip(clip, size - 1)).rejects.toThrow(CLIPS_TOO_MANY)
    expect(await fetchServerClip(clip, size)).toEqual(mp4('x'))
  })
})

describe('what is read back', () => {
  it('a whole mp4 is told from a damaged one', () => {
    expect(wholeMp4(mp4('some video'))).toBe(true)
    for (const bad of [Buffer.alloc(0), Buffer.from('ftyp'), mp4('x').subarray(0, -1), Buffer.concat([mp4('x'), Buffer.from('more')]), mp4('x').subarray(12), mp4('x').subarray(0, 21), Buffer.alloc(100)]) expect(wholeMp4(bad)).toBe(false)
    // Sizes in 64 bits, and one that goes to the end.
    const long = Buffer.concat([mp4('x'), Buffer.from([0, 0, 0, 1]), Buffer.from('free'), Buffer.from([0, 0, 0, 0, 0, 0, 0, 20]), Buffer.from('1234')])
    expect(wholeMp4(long)).toBe(true)
    expect(wholeMp4(Buffer.concat([mp4('x'), Buffer.from([0, 0, 0, 0]), Buffer.from('free and the rest')]))).toBe(true)
    expect(wholeMp4(new Uint8Array(new Uint8Array([9, 9, ...mp4('x')]).buffer, 2))).toBe(true)
  })

  it('damaged words about clips are dropped, never the sweep or an image', async () => {
    const job = await run()
    const whole = at(job, 0, 0).clip
    for (const bad of [null, 'c0-r0.mp4', {}, [], { file: 'c1-r0.mp4', bytes: 5 }, { file: '../../c0-r0.mp4', bytes: 5 }, { file: 'c0-r0.png', bytes: 5 }, { file: 'c0-r0.mp4' }, { file: 'c0-r0.mp4', bytes: -1 }, { file: 'c0-r0.mp4', bytes: 1.5 }, { file: 'c0-r0.mp4', bytes: 1e12 }]) {
      await change(job.id, (rec) => {
        ;(at(rec.job, 0, 0) as { clip: unknown }).clip = bad
        ;(rec.job.request as { clips: unknown }).clips = 'yes'
      })
      const read = (await restart().getJob(job.id)) as GridJob
      const { clip: _, ...rest } = at(job, 0, 0)
      expect(at(read, 0, 0), JSON.stringify(bad)).toEqual(rest)
      expect(at(read, 1, 0).clip).toEqual(at(job, 1, 0).clip)
      expect(read.request.clips).toBeUndefined()
    }
    await change(job.id, (rec) => {
      ;(at(rec.job, 0, 0) as { clip: unknown }).clip = { ...whole, sound: 'loud', more: 1 }
    })
    expect(at((await restart().getJob(job.id)) as GridJob, 0, 0).clip).toEqual(whole)
    // A cell without an image has no clip either, and one with an odd place no name.
    const cells = [{ ...at(job, 0, 0), status: 'cancelled', file: null }, { ...at(job, 0, 0), col: '../x', clip: { file: 'c../x-r0.mp4', bytes: 1 } }] as unknown as GridCell[]
    dropDamagedClips({ ...job, cells })
    expect(cells.map((c) => c.clip)).toEqual([undefined, undefined])
  })

  it('a clip that is gone or damaged says so, and only clips are given out', async () => {
    const job = await run()
    await unlink(join(dir(job.id), 'c0-r0.mp4'))
    await writeFile(join(dir(job.id), 'c0-r1.mp4'), 'x')
    for (const n of ['c0-r0.mp4', 'c0-r1.mp4']) await expect(r.grids.clip(job.id, n)).rejects.toThrow(CLIP_GONE)
    for (const n of ['grid.json', '../c1-r1.mp4', 'c1-r1.png', 'c1-r1.mp4.tmp', 5]) await expect(r.grids.clip(job.id, n as string)).rejects.toThrow('not the name of a clip')
    await expect(r.grids.clip('nope', 'c1-r1.mp4')).rejects.toThrow('not known')
  })

  it('a clip is written whole or not at all', async () => {
    const d = join(r.root, 'store')
    await mkdir(d)
    expect(await storeClip(d, 'c0-r0.mp4', mp4('x'))).toBe(true)
    for (let steps = 0; steps < 3; steps++) {
      let asked = 0
      expect(await storeClip(d, 'c0-r1.mp4', mp4('y'), () => asked++ >= steps)).toBe(false)
      expect(await readdir(d)).toEqual(['c0-r0.mp4'])
    }
    expect((await stat(join(d, 'c0-r0.mp4'))).size).toBe(mp4('x').length)
  })
})
