// A demo profile for the launcher's own screenshots: made-up installs, so nothing that is really installed on the PC
// appears in a picture or can be started from it (in Tiles view one click starts an installed app).
//
//   node make_demo_launcher_profile.mjs <profileDir> <installRoot> [--installed all|none|id,id,...] [--not id,id,...]
//        [--theme dark|light] [--view grid|tiles|list] [--version x.y.z]
//
// "--version" gives every install that version; capture_launcher_restore.mjs needs one, or the restore list says that
// versions can't be compared. Without it the cards say "Installed" and no update is offered.
// "--installed none" is a launcher nobody has installed anything with: its home page shows the Start here panel.
// <profileDir> must be new or empty; it becomes the launcher's --user-data-dir. Each "install" is an empty folder
// under <installRoot> whose program is a batch file that does nothing. Every catalog id goes into detect-hidden.json,
// which keeps the launcher from listing the real installs it would otherwise find. Without --theme the launcher
// starts with its "Choose your look" dialog. Needs a Node that can import TypeScript (22.18 or newer).
import { existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const args = process.argv.slice(2)
const flag = (name) => {
  const i = args.indexOf(`--${name}`)
  return i < 0 ? undefined : args.splice(i, 2)[1]
}
const installedArg = flag('installed') ?? 'all'
const notArg = flag('not') ?? ''
const theme = flag('theme')
const view = flag('view')
const version = flag('version') ?? null
const [profileArg, rootArg] = args
if (!profileArg || !rootArg) throw new Error('usage: make_demo_launcher_profile.mjs <profileDir> <installRoot> [options]')
const profile = resolve(profileArg)
const installRoot = resolve(rootArg)
if (existsSync(profile) && readdirSync(profile).length) throw new Error(`${profile} is not empty: give a new folder`)

const suite = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..')
const { CATALOG } = await import(pathToFileURL(join(suite, 'src', 'shared', 'catalog.ts')).href)
const ids = CATALOG.map((a) => a.id)
const list = (text) => text.split(',').map((s) => s.trim()).filter(Boolean)
const named = installedArg === 'all' || installedArg === 'none' ? [] : list(installedArg)
const unknown = [...list(notArg), ...named].filter((id) => !ids.includes(id))
if (unknown.length) throw new Error(`not in the catalog: ${unknown.join(', ')}`)
const wanted = (installedArg === 'all' ? ids : named).filter((id) => !list(notArg).includes(id))

mkdirSync(profile, { recursive: true })
mkdirSync(installRoot, { recursive: true })
const program = join(installRoot, 'demo-app.cmd')
writeFileSync(program, '@echo off\r\n')
const installed = {}
for (const app of CATALOG) {
  if (!wanted.includes(app.id)) continue
  const dir = join(installRoot, app.name)
  mkdirSync(dir, { recursive: true })
  installed[app.id] = {
    dir,
    launchPath: program,
    launchArgs: [],
    // No version: the card says "Installed", and no update is ever offered for it.
    version,
    method: 'zip',
    managed: true,
    installedAt: '2026-01-01T00:00:00.000Z',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false
  }
}
const settings = { installRoot, seenApps: ids }
if (theme) settings.theme = theme
if (view) settings.homeView = view
const json = (name, value) => writeFileSync(join(profile, name), JSON.stringify(value, null, 2) + '\n')
json('settings.json', settings)
json('installed.json', installed)
json('detect-hidden.json', ids)
console.log(`demo profile: ${Object.keys(installed).length} of ${ids.length} apps installed, in ${profile}`)
