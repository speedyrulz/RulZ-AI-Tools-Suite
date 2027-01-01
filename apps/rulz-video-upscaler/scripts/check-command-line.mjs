// After the setup program was made: uses the finished app's own rulz-upscale.cmd the way a person does. Only Windows can show that cmd
// waits for the program, that its output and exit code arrive, and that the pipe works. Runs in CI only, because it starts the app.
// The app gets a folder of its own for its data, so no setup of a person is touched.
import { spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const program = join(root, 'dist', 'win-unpacked', 'rulz-upscale.cmd')
const { version } = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'))

if (process.platform !== 'win32' || !process.env.CI) {
  console.log('The command line of the finished app is only checked on the Windows build machine.')
  process.exit(0)
}

const work = mkdtempSync(join(tmpdir(), 'rulz upscale '))
// Letters that cmd or a code page could spoil.
const films = join(work, 'Été 100% neu!')
mkdirSync(films)
const env = { ...process.env, RULZ_UPSCALER_DATA: join(work, 'data'), RULZ_BACKGROUND: '1' }
const failures = []

/** `line`: what stands after the name of the program, as typed. */
function run(line) {
  const r = spawnSync('cmd.exe', ['/d', '/s', '/c', `""${program}" ${line}"`], { cwd: films, env, encoding: 'utf8', timeout: 120_000, windowsVerbatimArguments: true })
  console.log(`> rulz-upscale ${line}\n  exit ${r.status}${r.error ? ` (${r.error.message})` : ''}\n  out: ${r.stdout?.trim().slice(0, 600)}\n  err: ${r.stderr?.trim().slice(0, 600)}`)
  return r
}
function check(what, good) {
  console.log(`  ${good ? 'ok' : 'WRONG'}: ${what}`)
  if (!good) failures.push(what)
}
function json(r) {
  try {
    return JSON.parse(r.stdout)
  } catch {
    return {}
  }
}

try {
  let r = run('--version')
  check('the version is shown', r.status === 0 && r.stdout.includes(version))
  r = run('no-such-command')
  check('a command that does not exist ends with 2', r.status === 2 && r.stderr.length > 0)
  r = run('status --json')
  check('the app is started and answers through the pipe', r.status === 0 && json(r).ok === true && json(r).value?.version === version)
  check('the key is in the data folder', existsSync(join(env.RULZ_UPSCALER_DATA, 'command-line.json')))
  r = run('open "kein Film & mehr.mp4" --json')
  check('a file that is not there ends with 1, and its name arrives whole', r.status === 1 && json(r).ok === false && json(r).message?.includes('kein Film & mehr.mp4'))
  // The answer names only the file, so the folder's letters are seen in a name too.
  r = run('open "Été 100% neu!.mp4" --json')
  check('accents, % and ! arrive whole', r.status === 1 && json(r).message?.includes('Été 100% neu!.mp4'))
  r = run('status > "status.txt"')
  check('the output goes into a file', r.status === 0 && existsSync(join(films, 'status.txt')) && readFileSync(join(films, 'status.txt'), 'utf8').trim().length > 0)
  r = run('start')
  check('a start without a file is refused', r.status === 1 && r.stderr.length > 0)
  r = run('quit')
  check('the app closes', r.status === 0)
  const until = Date.now() + 20_000
  while (existsSync(join(env.RULZ_UPSCALER_DATA, 'command-line.json')) && Date.now() < until) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 250)
  check('the key is gone afterwards', !existsSync(join(env.RULZ_UPSCALER_DATA, 'command-line.json')))
} finally {
  try {
    rmSync(work, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 })
  } catch (e) {
    console.log(`The temporary folder stays: ${e.message}`)
  }
}
if (failures.length > 0) {
  console.error(`\nThe command line of the finished app does not work: ${failures.join('; ')}.`)
  process.exit(1)
}
console.log('\nThe command line of the finished app works.')
