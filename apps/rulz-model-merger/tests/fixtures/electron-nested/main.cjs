// The main process of a tiny app without a window: starts the bundled workers from its own folder (app.asar) with the
// jobs of a file, as the services do, and writes what they answered to another file. Also runs in plain node, where it
// checks everything but Electron and the archive. See tests/electron-nested-worker.test.ts.
const { readFileSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')
const { Worker } = require('node:worker_threads')

const app = process.versions.electron ? require('electron').app : null
const { jobs, resultPath, userData } = JSON.parse(readFileSync(process.env.RULZ_NESTED_JOBS, 'utf8'))
const answers = {}

function finish(error) {
  const about = { dir: __dirname, electron: process.versions.electron ?? null, type: process.type ?? null }
  writeFileSync(resultPath, JSON.stringify({ ...about, error, answers }))
  if (app) app.exit(error ? 1 : 0)
  else process.exit(error ? 1 : 0)
}

function run({ worker, data }) {
  const workerPath = join(__dirname, worker)
  return new Promise((resolve) => {
    const w = new Worker(workerPath, { workerData: { ...data, workerPath } })
    let last = null
    w.on('message', (m) => {
      if (m.type === 'progress') return
      last = m
      resolve(m)
    })
    w.on('error', (e) => resolve({ type: 'error', message: `worker error: ${e.stack || e}` }))
    w.on('exit', (code) => last || resolve({ type: 'error', message: `The worker stopped with code ${code}.` }))
  })
}

async function main() {
  if (app) await app.whenReady()
  for (const job of jobs) answers[job.name] = await run(job)
}

if (app) {
  app.setPath('userData', userData)
  app.disableHardwareAcceleration()
}
setTimeout(() => finish('The workers did not answer in time.'), 90_000)
main().then(
  () => finish(null),
  (e) => finish(String(e.stack || e))
)
