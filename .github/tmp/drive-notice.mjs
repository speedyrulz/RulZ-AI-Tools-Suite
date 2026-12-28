// One-off check on a real Windows: does RulZ File Manager show a new drive at once when a window comes back to the front?
// It starts the built app, attaches a virtual disk and asks for the drives the way the window does. Not part of the app.
import { execFileSync } from 'node:child_process'
import { existsSync, writeFileSync, rmSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron } from 'playwright'

const app = resolve(process.argv[2])
const windows = process.platform === 'win32'
const disk = join(tmpdir(), 'rulz-notice.vhd')
const LETTER = 'R'
const diskpart = (...lines) => {
  const script = join(tmpdir(), 'rulz-notice.txt')
  writeFileSync(script, lines.join('\r\n') + '\r\n')
  return execFileSync('diskpart', ['/s', script], { encoding: 'utf8' })
}
const wait = (ms) => new Promise((r) => setTimeout(r, ms))
const powershell = (code) => execFileSync('powershell', ['-NoProfile', '-Command', `$ErrorActionPreference = 'Stop'; ${code}`], { encoding: 'utf8' })
/** Attach or detach, and wait until Windows itself has the drive or no longer has it. */
async function put(there) {
  const image = `-ImagePath '${disk}'`
  if (there !== (powershell(`(Get-DiskImage ${image}).Attached`).trim() === 'True')) powershell(`${there ? 'Mount' : 'Dismount'}-DiskImage ${image} | Out-Null`)
  for (let i = 0; existsSync(`${LETTER}:\\`) !== there; i++) {
    if (i === 100) throw new Error(`${LETTER}: is ${there ? 'not there' : 'still there'} after 20 s`)
    await wait(200)
  }
}
const attach = () => put(true)
const detach = () => put(false)
let failed = 0
const check = (ok, what, more = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'}  ${what}${more ? `  (${more})` : ''}`)
  if (!ok) failed++
}

if (windows) {
  rmSync(disk, { force: true })
  diskpart(`create vdisk file="${disk}" maximum=64 type=fixed`, `select vdisk file="${disk}"`, 'attach vdisk',
    'create partition primary', 'format fs=ntfs label=RULZTEST quick', `assign letter=${LETTER}`)
  await detach()
}
const executablePath = createRequire(join(app, 'package.json'))('electron') // fetches the program when it is not there yet
const run = await _electron.launch({ executablePath, args: [...(windows ? [] : ['--no-sandbox']), app], cwd: app })
const page = await run.firstWindow()
await page.waitForFunction(() => Boolean(window.files))
const drives = async (spaceOnly) => {
  const start = performance.now()
  const list = await page.evaluate((only) => window.files.drives(only), spaceOnly)
  return { ms: Math.round(performance.now() - start), all: list.map((d) => d.path).join(' '), there: list.some((d) => d.path.startsWith(LETTER)) }
}
const show = (r) => `${r.ms} ms: ${r.all}`

if (!windows) {
  console.log('the app starts, its drives:', await drives(false).catch((e) => String(e).slice(0, 200)))
} else {
  await wait(5000) // what the start itself asks for
  let full = await drives(false)
  let since = performance.now()
  check(!full.there, 'the disk is not there yet', show(full))
  for (let i = 0; i < 3; i++) {
    const again = await drives(true)
    check(again.all === full.all && again.ms < full.ms, `back to the front, nothing changed (${i + 1})`, show(again))
  }
  await attach()
  await wait(1500)
  const added = await drives(true)
  let age = Math.round((performance.now() - since) / 1000)
  check(added.there, 'a new drive shows at once', `${show(added)}; the list was ${age} s old`)
  check(age < 55, 'and not because the list was a minute old')

  await detach()
  await wait(1500)
  const gone = await drives(true)
  check(!gone.there, 'a removed drive is gone at once', show(gone))

  // The other way round: without the message from Windows the same steps must not show it, or the check proves nothing.
  await run.evaluate(({ BrowserWindow }) => { for (const w of BrowserWindow.getAllWindows()) w.unhookWindowMessage(0x0219) })
  full = await drives(false)
  since = performance.now()
  await attach()
  await wait(1500)
  const deaf = await drives(true)
  age = Math.round((performance.now() - since) / 1000)
  check(!deaf.there && age < 55, 'without the message it does not show yet', `${show(deaf)}; the list was ${age} s old`)
  await detach()
}
await run.close()
if (windows) rmSync(disk, { force: true })
console.log(failed ? `${failed} failed` : 'all ok')
process.exit(failed ? 1 : 0)
