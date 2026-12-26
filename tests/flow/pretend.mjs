// A pretend job command that follows docs/job-contract.md. `pretend` is the command itself; the tests run it inside their
// own world with a clock that can be moved, or as a real program (see the end of the file). What it does wrong is set
// with a plan for each kind: one entry for each run, the last one for all that follow.
import { spawn } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import { appendFileSync, existsSync, mkdirSync, readFileSync, realpathSync, renameSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const sha = (x) => createHash('sha256').update(x).digest('hex')
const KEY = () => `rulz-flow-${randomBytes(8).toString('hex')}`

function writeFile(dir, name, text) {
  const file = join(dir, name)
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(`${file}.part`, text)
  renameSync(`${file}.part`, file)
  return sha(text)
}

const read = (file) => JSON.parse(readFileSync(file, 'utf8'))

/** Runs the command. Answers its exit code. */
export async function pretend(argv, host) {
  const verb = argv[0]
  const of = (flag) => argv[argv.indexOf(flag) + 1]
  const kind = of('--kind')
  const say = (event, more = {}) => host.print(`@rulz-job ${JSON.stringify({ event, ...more })}`)
  const error = (code, message, retry = false) => {
    say('error', { code, message, retry })
    return 2
  }
  const plan = host.plan(verb, kind)
  const request = read(of('--request'))

  if (verb === 'check') {
    if (plan.hang) for (;;) await host.sleep(1000)
    if (plan.crash) return 1
    if (plan.error) return error(plan.error, 'The app said no.', !!plan.retry)
    await host.sleep(200)
    say('check', { contract: 1, version: '1.0.0', problems: plan.problems ?? [], needs: plan.needs ?? { vramMb: 0, diskMb: 0 } })
    say('done')
    return 0
  }

  const out = of('--out')
  mkdirSync(out, { recursive: true })
  const stopped = () => existsSync(join(out, 'STOP'))
  const jobFile = join(out, 'job.json')
  const job = () => (existsSync(jobFile) ? read(jobFile) : null)
  const saveJob = (j) => writeFile(out, 'job.json', JSON.stringify(j))
  const open = () => ['asked', 'started'].includes(job()?.state)

  // (one that ignores everything does so from the start)
  if (plan.hang && !(plan.hang === 'once' && stopped())) {
    if (plan.child) host.child()
    for (;;) await host.sleep(1000)
  }
  for (let n = 0; !(await host.lock(out)); n++) {
    if (n >= 60) return error('busy', 'Another command still works in this folder.', true)
    await host.sleep(1000)
  }
  try {
    if (stopped()) {
      if (plan.stop === 'error') return error('failed', 'The training run could not be ended.')
      if (plan.stop === 'lie') return 3
      if (open()) {
        host.long.stop(job().key)
        saveJob({ ...job(), state: 'ended' })
      }
      return 3
    }
    if (plan.rubbish) {
      host.print('not an event')
      host.print('@rulz-job {"event":"progress","text":')
      host.print('@rulz-job {"event":"from-the-future","x":1}')
      host.print(`@rulz-job ${'x'.repeat(200_000)}`)
    }
    if (plan.error) return error(plan.error, 'The app said no.', !!plan.retry)
    if (plan.exit !== undefined) return plan.exit
    if (plan.crash === 'start') {
      if (plan.child) host.child()
      return 1
    }

    const { leaveOut, captions } = request.input ?? { leaveOut: [], captions: {} }
    const work = sha(JSON.stringify([request.input, request.settings]))
    const lines = join(out, 'items.jsonl')
    if (!existsSync(lines)) writeFileSync(lines, `${JSON.stringify({ contract: 1, work })}\n`)
    const [first, ...rest] = readFileSync(lines, 'utf8').split('\n')
    if (JSON.parse(first).work !== work) return error('bad-request', 'This folder belongs to other work.')
    const finished = new Map()
    for (const l of rest) {
      try {
        const i = JSON.parse(l)
        finished.set(i.id, i)
      } catch {
        // cut off
      }
    }

    // What outlives the command: the training itself.
    // (a finished one is not trained again: its saves are all there)
    if (kind === 'train' && (open() || finished.size < (plan.items ?? 3))) {
      let j = job()
      if (!open()) {
        j = { contract: 1, key: KEY(), state: 'asked', programs: [], rentals: [] }
        saveJob(j)
      }
      await host.sleep(100)
      if (j.state === 'asked') {
        if (!host.long.state(j.key)) host.long.start(j.key, plan.longMs ?? 60_000)
        j = { ...j, state: 'started', programs: [host.long.program(j.key)] }
        saveJob(j)
      }
      if (plan.badJob) writeFileSync(jobFile, '{')
      if (plan.crash === 'long') return 1
      if (plan.quit) return 3
      for (let n = 0; host.long.state(j.key) !== 'done'; n++) {
        if (!host.long.state(j.key)) return error('job-lost', 'The training run is gone.')
        if (plan.busyLong) return error('busy', 'The app is busy.', true)
        if (plan.early) break
        if (!plan.deaf && stopped()) {
          if (plan.stop === 'lie') return 3
          await host.sleep(plan.slowStop ?? 0)
          host.long.stop(j.key)
          saveJob({ ...j, state: 'ended' })
          return 3
        }
        if (host.inputClosed() && !plan.deaf) return 3
        say('progress', { text: 'Training', done: n, total: 1000 })
        await host.sleep(1000)
      }
    }

    const made = []
    const put = async (id, from, extra = {}, text = `${kind} ${id} ${JSON.stringify(request.settings)}`) => {
      const was = finished.get(id)
      if (was && existsSync(join(out, was.file)) && sha(readFileSync(join(out, was.file))) === was.sha256) {
        made.push(was)
        return
      }
      await host.sleep(1000)
      const item = { id, state: 'done', file: `${id}.png`, sha256: writeFile(out, `${id}.png`, text), from, ...extra }
      appendFileSync(lines, `${JSON.stringify({ ...item, source: null })}\n`)
      host.made(out, id)
      made.push(item)
      say('item', { id, state: 'done', file: item.file })
    }
    const ids = ['crawl', 'train', 'lora-test'].includes(kind)
      ? Array.from({ length: plan.items ?? 3 }, (_, n) => [`000${n + 1}`, null])
      : read(join(request.input.folder, 'result.json')).items.filter((i) => i.state === 'done').map((i) => [i.id, i.id])
    for (const [n, [id, from]] of ids.entries()) {
      if (stopped() || host.inputClosed()) return 3
      if (plan.crash === 'mid' && n === 1) return 1
      say('progress', { text: 'Working', done: n, total: ids.length })
      if (from && leaveOut.includes(from)) made.push({ id, state: 'left-out', from, reason: 'left out by you' })
      else if (kind === 'caption' || kind === 'dataset-check') {
        const text = captions[from] ?? `a caption for ${id}`
        await put(id, from, { caption: { file: `${id}.txt`, sha256: writeFile(out, `${id}.txt`, text), problems: [] } })
      } else if (kind === 'lora-test') await put(id, from, { save: '0001', strength: 1, prompt: 'a portrait' })
      else await put(id, from)
    }
    const summary =
      kind === 'dataset-check'
        ? { verdict: plan.verdict ?? 'ok', reasons: plan.verdict && plan.verdict !== 'ok' ? ['Too few pictures.'] : [] }
        : kind === 'train' ? { best: '0001' } : kind === 'lora-test' ? { best: null } : {}
    let items = made.map(({ source: _, ...i }) => i)
    if (plan.result) items = plan.result(items, out)
    if (plan.noResult) return (say('done'), 0)
    writeFile(out, 'result.json', JSON.stringify({ contract: 1, kind, version: '1.0.0', items, summary }))
    if (kind === 'train' && !plan.early) saveJob({ ...job(), state: 'ended' })
    say('done')
    return 0
  } finally {
    host.unlock(out)
  }
}

// ---------- As a real program: `node pretend.mjs run --kind ...`, in the folder that holds pretend.json ----------

const alive = (pid) => {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

const self = fileURLToPath(import.meta.url)

/** Starts this file again, and writes down which program that is, so that the tests can end it. */
function startOwn(args, options) {
  const child = spawn(process.execPath, [self, ...args], { windowsHide: true, ...options })
  child.unref()
  const program = { pid: child.pid, startedAt: Date.now(), exe: 'node.exe' }
  appendFileSync(join(process.cwd(), 'started.jsonl'), `${JSON.stringify({ ...program, args })}\n`)
  return program
}

/**
 * Takes the folder for this program: null when another one has it. A pipe, as the runner's own lock, because the system
 * frees it when its program ends in any way. Not a file with the program's id: Windows soon gives the id of an ended
 * program to another one, and then the folder would stay busy for as long as that one runs.
 */
function takeFolder(out) {
  const name = `rulz-pretend-${sha(resolve(out).toLowerCase()).slice(0, 24)}`
  return new Promise((done, fail) => {
    const server = createServer((socket) => socket.destroy())
    server.once('error', (e) => (e.code === 'EADDRINUSE' || e.code === 'EACCES' ? done(null) : fail(e)))
    // (elsewhere than on Windows: an abstract socket of Linux, which leaves no file behind)
    server.listen(process.platform === 'win32' ? `\\\\.\\pipe\\${name}` : `\0${name}`, () => done(server))
  })
}

function realHost() {
  let closed = false
  process.stdin.on('end', () => (closed = true)).on('close', () => (closed = true)).on('error', () => (closed = true))
  process.stdin.resume()
  const queue = (key) => join(process.cwd(), `${key}.long.json`)
  const held = []
  return {
    print: (line) => void process.stdout.write(`${line}\n`),
    sleep: (ms) => new Promise((r) => setTimeout(r, Math.min(ms, 50))),
    inputClosed: () => closed,
    plan(verb, kind) {
      const all = existsSync('pretend.json') ? read('pretend.json') : {}
      const list = all[`${verb} ${kind}`] ?? [{}]
      const count = `${verb}-${kind}.count`
      const n = existsSync(count) ? Number(readFileSync(count, 'utf8')) : 0
      writeFileSync(count, String(n + 1))
      return list[Math.min(n, list.length - 1)]
    },
    made: (out, id) => appendFileSync('made.txt', `${out} ${id}\n`),
    // (detached: else Windows would end it with this program)
    child: () => startOwn(['talk'], { detached: true, stdio: ['ignore', 'inherit', 'inherit'] }),
    async lock(out) {
      const server = await takeFolder(out)
      if (server) held.push(server)
      return !!server
    },
    unlock: () => held.forEach((s) => s.close()),
    long: {
      start: (key, ms) => writeFileSync(queue(key), JSON.stringify(startOwn(['long', queue(key), String(ms)], { detached: true, stdio: 'ignore' }))),
      program: (key) => {
        const { done: _, ...p } = read(queue(key))
        return p
      },
      state: (key) => (existsSync(queue(key)) ? (read(queue(key)).done ? 'done' : alive(read(queue(key)).pid) ? 'running' : null) : null),
      stop: (key) => {
        const { pid } = read(queue(key))
        if (alive(pid)) process.kill(pid)
      }
    }
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === realpathSync(self)) {
  const argv = process.argv.slice(2)
  if (argv[0] === 'talk') {
    // Left behind, and goes on printing as if it were the command.
    setInterval(() => process.stdout.write('@rulz-job {"event":"progress","text":"Left behind"}\n'), 100)
    setTimeout(() => process.exit(0), 60_000)
  }
  else if (argv[0] === 'starter') {
    // As the python.exe of a Python environment: the real program behind it ends with it.
    const real = spawn(process.execPath, [self, ...argv.slice(1)], { stdio: 'inherit', windowsHide: true })
    real.on('exit', (code) => process.exit(code ?? 1))
  } else if (argv[0] === 'named') {
    // (the time Windows has, not the time when this line is reached)
    writeFileSync(argv[1], JSON.stringify({ pid: process.pid, startedAt: Math.round(Date.now() - process.uptime() * 1000), exe: 'node.exe' }))
    setTimeout(() => undefined, 60_000)
  } else if (argv[0] === 'tree') {
    // A command that started a helper, and behind a starter its long job.
    startOwn(['named', 'helper.pid'], { detached: true, stdio: 'ignore' })
    startOwn(['starter', 'named', 'long.pid'], { detached: true, stdio: 'ignore' })
    writeFileSync('command.pid', JSON.stringify({ pid: process.pid, startedAt: Math.round(Date.now() - process.uptime() * 1000) }))
    setTimeout(() => undefined, 60_000)
  }
  else if (argv[0] === 'env') {
    const pick = ['RULZ_BACKGROUND', 'PYTHONUTF8', 'PYTHONUNBUFFERED', 'ELECTRON_RUN_AS_NODE'].map((k) => [k, process.env[k] ?? null])
    process.stdout.write(`${JSON.stringify(Object.fromEntries(pick))}\n`)
    const open = setTimeout(() => process.stdout.write('input open\n'), 300)
    process.stdin.on('end', () => {
      clearTimeout(open)
      process.stdout.write('input closed\n')
      process.exit(3)
    }).resume()
  } else if (argv[0] === 'long') {
    setTimeout(() => {
      writeFileSync(argv[1], JSON.stringify({ ...read(argv[1]), done: true }))
      setTimeout(() => undefined, 60_000)
    }, Number(argv[2]))
  } else {
    appendFileSync('calls.jsonl', `${JSON.stringify(argv)}\n`)
    void pretend(argv, realHost()).then((code) => {
      // (the last lines first: an exit at once can cut them off)
      process.stdout.write('', () => process.exit(code))
    })
  }
}
