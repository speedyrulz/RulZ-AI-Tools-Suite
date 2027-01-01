// The program behind rulz-upscale.cmd. It runs in the app's own Electron as plain Node, so nothing here may import electron.
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { EXIT } from './errors'
import { run } from './run'
import { appProgram, dataFolder, startApp } from './startApp'

const installed = /[\\/]app\.asar[\\/]/.test(__dirname)
const { version } = JSON.parse(readFileSync(join(__dirname, '../../package.json'), 'utf8')) as { version: string }

const stop = new AbortController()
// The first Ctrl+C ends the waiting with a sentence, the second one ends this program at once.
process.once('SIGINT', () => stop.abort())

// Whoever read the output may be gone, and a program without a console may have none: that is no reason to fail.
for (const stream of [process.stdout, process.stderr]) stream.on('error', () => undefined)

run(process.argv.slice(2), {
  cwd: process.cwd(),
  dataDir: dataFolder(process.env),
  version,
  program: installed ? `"${join(dirname(process.execPath), 'rulz-upscale.cmd')}"` : `node "${__filename}"`,
  startApp: () => startApp(appProgram(process.env, __dirname, process.execPath), process.env),
  out: (text) => void process.stdout.write(text),
  err: (text) => void process.stderr.write(text),
  terminal: process.stderr.isTTY === true && process.env.TERM !== 'dumb',
  columns: () => process.stderr.columns || 80,
  signal: stop.signal
}).then(
  // Not process.exit: what is still on its way into a pipe would be lost.
  (code) => (process.exitCode = code),
  (e) => {
    console.error('rulz-upscale:', e)
    process.exitCode = EXIT.no
  }
)
