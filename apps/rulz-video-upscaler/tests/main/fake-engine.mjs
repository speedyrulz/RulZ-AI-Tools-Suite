// A stand-in for engine/service.py that speaks its protocol (docs/engine-protocol.md) without Python or WanGP. The variable
// FAKE_ENGINE holds a JSON object that changes what it does; see `how` below.
import { existsSync, mkdirSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { basename, extname, join } from 'node:path'
import { createInterface } from 'node:readline'

const how = {
  /** ok, none, or another protocol number. */
  hello: 'ok',
  /** done, error, crash, memory, hang (never ends), deaf (does not even answer stop). */
  job: 'done',
  /** Milliseconds before cuts and preview are answered. */
  slow: 0,
  /** true: cuts and preview are only answered once the test says so (`release` in helpers.ts). A time would be too short on a busy PC. */
  hold: false,
  /** How often the engine ends instead of answering cuts. */
  ends: 0,
  /** How often the engine ends instead of following a face, and 'hang': it follows until nobody waits any more. */
  loses: 0,
  follow: 'ok',
  /** false: the face is larger than any box. */
  fits: true,
  /** Milliseconds before faces and models are answered, and what models says. */
  faceMs: 0,
  modelMs: 0,
  models: null,
  held: true,
  ...JSON.parse(process.env.FAKE_ENGINE ?? '{}')
}
const args = process.argv.slice(2)
const work = args[args.indexOf('--work') + 1]
mkdirSync(work, { recursive: true })
const wait = (ms) => new Promise((done) => setTimeout(done, ms))
rmSync(join(work, 'go'), { force: true })
/** Before cuts and preview are answered. */
const slowly = async () => {
  await wait(how.slow)
  while (how.hold && !existsSync(join(work, 'go'))) await wait(5)
}
const say = (message) => process.stdout.write(`${JSON.stringify(message)}\n`)

let running = null
let made = 0
let forgotten = false
const file = (name, content = 'x') => {
  const path = join(work, name)
  writeFileSync(path, content)
  return path
}
const fail = (kind, message) => {
  throw Object.assign(new Error(message), { kind })
}

async function render(job) {
  const id = `r${++made}`
  running = { id, stop: false }
  const me = running
  const base = { id, stage: 'The whole picture', detail: '', elapsed: 1, left: null, part: { n: 1, of: 2 }, shot: { n: 1, of: 1 }, download: null, kept: 0, result: null, error: null }
  const tell = (more) => say({ event: 'job', job: { ...base, ...more } })
  // The events of a render start after the answer to the command.
  setTimeout(async () => {
    tell({ state: 'starting', progress: 0 })
    say({ event: 'engine', loaded: true, held: how.held })
    tell({ state: 'running', progress: 0.5, detail: 'Denoising 3/8', download: { name: 'model.safetensors', done: 5, total: 10, speed: 2 } })
    tell({ state: 'running', progress: 0.4, left: 12 })
    if (how.job === 'crash' || how.job === 'memory') {
      process.stderr.write('Traceback (most recent call last):\n  File "a.py", line 1\n')
      process.stderr.write(how.job === 'memory' ? 'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB\n' : 'ValueError: something broke\n 42%|####      | 3/8 [00:01<00:02, 1.5it/s]\r')
      process.stderr.write('', () => process.exit(9))
      return
    }
    while ((how.job === 'hang' || how.job === 'deaf') && !me.stop) await wait(10)
    if (running === me) running = null
    if (me.stop) return tell({ state: 'stopped', progress: 0.5 })
    if (how.job === 'error') return tell({ state: 'error', progress: 0.5, error: 'The model file is damaged.' })
    const image = !['.mp4', '.mkv'].includes(extname(job.source))
    const out = join(job.output, `${basename(job.source, extname(job.source))}_${job.size}${image ? '.png' : '.mp4'}`)
    writeFileSync(out, 'result')
    const spots = job.boxes.map((b) => ({ name: b.name, width: b.size, points: [[0, 0.5, 0.5]] }))
    tell({ state: 'done', progress: 1, elapsed: 90, result: { files: [out], before: job.source, kind: image ? 'image' : 'video', width: 1920, height: 1088, hdr: false, playable: true, spots, skin: Boolean(job.skin), note: null } })
  }, 5)
  return { job: id }
}

const commands = {
  open({ path }) {
    if (path.includes('broken')) fail('user', `Could not open ${basename(path)}.`)
    const found = statSync(path)
    const image = !['.mp4', '.mkv'].includes(extname(path))
    return {
      path,
      name: basename(path),
      kind: image ? 'image' : 'video',
      width: 1280,
      height: 720,
      frames: image ? 1 : 240,
      fps: 24,
      start: 0,
      seconds: 10,
      counted: how.known ?? true,
      ...how.told,
      audio: !image,
      hdr: false,
      playable: extname(path) !== '.mkv',
      bytes: found.size,
      stamp: `${basename(path)}|${found.size}|${Math.floor(found.mtimeMs / 1000)}`
    }
  },
  async cuts() {
    const before = readdirSync(work).filter((name) => name.startsWith('ended-')).length
    if (before < how.ends) {
      file(`ended-${before}`)
      process.exit(5)
    }
    await slowly()
    // The last one is too close to the end for a shot of its own.
    return { cuts: [0, 120, 235], frames: how.counted ?? 240, ...how.clock }
  },
  thumbs: ({ frames, width }) => ({ files: frames.map((f) => (f === 13 ? null : file(`thumb-${f}-${width}.jpg`))) }),
  skin({ frame, shot, skin, width, face }) {
    if (frame === 13) throw new Error('No face in this picture is big enough.')
    process.stderr.write(`skin ${JSON.stringify({ frame, shot, skin, width, face })}\n`)
    return { before: file('before.png'), after: file(`after-${skin.who}.png`), width: 900, height: 600, faces: [{ x: 0.5, y: 0.4, width: 0.1, height: 0.2 }], face: 0, frame }
  },
  async preview() {
    await slowly()
    return { file: file('preview.mp4') }
  },
  async follow({ shot, frame, centre, size }) {
    process.stderr.write(`follow ${JSON.stringify({ shot, frame, centre, size })}\n`)
    if (readdirSync(work).filter((name) => name.startsWith('lost-')).length < how.loses) {
      file(`lost-${frame}`)
      process.exit(5)
    }
    say({ event: 'follow', share: 0.5 })
    if (frame === 13) fail('user', 'No face was found in this box.')
    forgotten = false
    while (how.follow === 'hang' && !forgotten) await wait(5)
    if (forgotten) fail('user', 'Stopped.')
    return { keys: { [shot[0]]: centre, [shot[1] - 1]: [99999, 50], [shot[1]]: [1, 1], x: [2, 2], [shot[0] + 1]: ['a', 2] }, size: 0.3, from: 0, to: 9999, fits: how.fits, ends: [null, 'near'] }
  },
  async faces({ path, frame }) {
    process.stderr.write(`faces ${basename(path)} ${frame}\n`)
    await wait(how.faceMs)
    if (frame === 13) fail('user', 'This frame is not in the video.')
    // Not from left to right, and the last one is no face at all.
    return { faces: [{ x: 960, y: 180, size: 640 }, { x: 320, y: 360, size: 128 }, { x: 1300, y: 720, size: 4 }, { x: 'a', y: 1, size: 1 }] }
  },
  forget({ path, only }) {
    forgotten = true
    process.stderr.write(`forgets ${basename(path)}${only ? ` (${only})` : ''}\n`)
    return {}
  },
  warm: () => ({ version: '24.11' }),
  models: async () => {
    await wait(how.modelMs)
    say({ event: 'engine', loaded: true, held: how.held })
    return how.models ?? { state: 'partial', missing: [{ name: 'a.safetensors', bytes: 5 }, { name: 'b.safetensors', bytes: null }], hdr: [{ name: 'h.safetensors', bytes: 3 }], taomate: [{ name: 't.safetensors', bytes: 4 }] }
  },
  start({ job }) {
    if (running) fail('busy', 'A render is running.')
    return render(job)
  },
  stop() {
    if (running) running.stop = true
    return { stopping: running !== null }
  },
  release() {
    if (running) fail('busy', 'A render is running.')
    say({ event: 'engine', loaded: true, held: false })
    return { held: false }
  },
  usage: () => ({ bytes: 12345 }),
  clear: () => ({ bytes: 12345 }),
  echo: ({ text }) => ({ text, args, hub: [process.env.HF_HOME, process.env.HF_HUB_CACHE, process.env.HF_XET_CACHE] }),
  never: () => new Promise(() => undefined),
  exit: () => process.exit(7)
}

process.stderr.write('WanGP says hello\n')
if (how.hello !== 'none') say({ event: 'hello', protocol: how.hello === 'ok' ? 1 : how.hello, pid: process.pid, python: '3.11.14' })

createInterface({ input: process.stdin })
  .on('line', (line) => {
    const { id, cmd, ...rest } = JSON.parse(line)
    if (cmd === 'stop' && how.job === 'deaf') return
    Promise.resolve()
      .then(() => commands[cmd](rest))
      .then((result) => say({ id, ok: true, result }))
      .catch((e) => say({ id, ok: false, error: { kind: e.kind ?? 'bug', message: e.message } }))
  })
  .on('close', () => how.stay || process.exit(0))
if (how.stay) setInterval(() => undefined, 1000)
