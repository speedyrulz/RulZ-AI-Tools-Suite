// Trying out a desktop (Electron) app the agent wrote: the parts that start nothing. Whether the project is such an
// app and how to start it, where its code saves things a trial can't keep apart, the environment and the two small
// scripts it gets, and reading what it answers (which it controls, so nothing in it is trusted).
import { createHash } from 'node:crypto'
import { promises as fs, type Dirent } from 'node:fs'
import { dirname, extname, join, relative, resolve, sep } from 'node:path'
import type { PageCandidate, PageCollected, PageReport } from '../agent/pageCheck'
import { commandEnv } from '../agent/commands'
import { isInside } from '../agent/pathGuard'

// ---- Which app ----

export interface DesktopTarget {
  /** The project folder. */
  root: string
  /** The Electron program in the project's own node_modules (its real path). */
  program: string
  /** The folder Electron is started with (the one with package.json). */
  entry: string
  /** The app allows only one copy of itself (requestSingleInstanceLock). */
  onlyOneCopy: boolean
  /** It moves its data folder (app.setPath), so a trial and the owner's own copy use the same one. */
  movesData: boolean
}

export interface DesktopBuild {
  /** PowerShell command to run in the project folder. Never run here: the owner is asked first. */
  command: string
  /** For the question to the owner. */
  why: string
}

export type DesktopApp = { ok: true; target: DesktopTarget; build?: DesktopBuild } | { ok: false; why: string }

interface PackageJson {
  main?: unknown
  scripts?: Record<string, unknown>
  dependencies?: Record<string, unknown>
  devDependencies?: Record<string, unknown>
}

const MAX_PACKAGE_JSON = 1024 * 1024

async function readSmall(path: string, max: number): Promise<string | null> {
  const st = await fs.stat(path).catch(() => null)
  if (!st?.isFile() || st.size > max) return null
  return fs.readFile(path, 'utf8').then((t) => t.replace(/^\uFEFF/, ''), () => null)
}

const isFile = (p: string): Promise<boolean> => fs.stat(p).then((s) => s.isFile(), () => false)
const isFolder = (p: string): Promise<boolean> => fs.stat(p).then((s) => s.isDirectory(), () => false)

/** The real path of `path` when it is inside the real path of `root` (links are followed first), else null. */
export async function realInside(root: string, path: string): Promise<string | null> {
  const [r, p] = await Promise.all([fs.realpath(root).catch(() => null), fs.realpath(path).catch(() => null)])
  return r && p && isInside(r, p) ? p : null
}

/** Where Electron's own package keeps its program. Its path.txt is not used: a project could make it name anything. */
const electronFile = (platform: NodeJS.Platform): string => (platform === 'win32' ? 'electron.exe' : platform === 'darwin' ? 'Electron.app/Contents/MacOS/Electron' : 'electron')

/** Why a project that isn't an Electron app can't be tried out, in plain words. */
async function otherKind(root: string, deps: Record<string, unknown>): Promise<string> {
  if ((await isFolder(join(root, 'src-tauri'))) || Object.keys(deps).some((d) => d.startsWith('@tauri-apps/'))) {
    return "This is a Tauri app. Only desktop apps made with Electron can be tried out automatically, so please try this one yourself."
  }
  const names = await fs.readdir(root).catch((): string[] => [])
  if (names.some((n) => /\.pyw?$/i.test(n) || /^(requirements\.txt|pyproject\.toml)$/i.test(n))) {
    return "This is a Python program. Its windows can't be tried out automatically (only desktop apps made with Electron can), so please try it yourself."
  }
  if (names.some((n) => /\.(csproj|sln|vbproj)$/i.test(n))) return "This is a .NET program. Only desktop apps made with Electron can be tried out automatically, so please try it yourself."
  if (names.includes('pubspec.yaml')) return "This is a Flutter app. Only desktop apps made with Electron can be tried out automatically, so please try it yourself."
  if (names.some((n) => /\.html?$/i.test(n)) || names.includes('package.json')) return "This project isn't a desktop app made with Electron, so there is no desktop app to try out. A web page can be tried out with check_page."
  return "There is no desktop app made with Electron in this project's folder."
}

/** Whether this project is an Electron app that can be tried out, how it is started, and what must be built first. Starts nothing. */
export async function findDesktopApp(root: string, platform: NodeJS.Platform = process.platform): Promise<DesktopApp> {
  const no = (why: string): DesktopApp => ({ ok: false, why })
  const text = await readSmall(join(root, 'package.json'), MAX_PACKAGE_JSON)
  let pkg: PackageJson | null = null
  if (text !== null) {
    try {
      pkg = JSON.parse(text) as PackageJson
    } catch {
      return no("The project's package.json can't be read (it isn't valid JSON), so its app can't be started.")
    }
  }
  const deps = { ...asObject(pkg?.dependencies), ...asObject(pkg?.devDependencies) }
  if (!pkg || typeof pkg !== 'object' || !('electron' in deps)) return no(await otherKind(root, deps))

  const folder = join(root, 'node_modules', 'electron')
  if (!(await isFolder(folder))) return no("Electron isn't installed in this project's folder yet. Install the project's packages first (npm install), then the app can be tried out.")
  const file = join(folder, 'dist', electronFile(platform))
  if (!(await isFile(file))) {
    // Not "npm rebuild electron": since version 42 the package has no install step, it downloads its program at the first start.
    return no("Electron's own program is missing from this project: it isn't downloaded yet, or the download was cut off. Download it with node node_modules/electron/install.js in the project's folder, then the app can be tried out.")
  }
  const program = await realInside(root, file)
  if (!program) return no("This project uses an Electron that is kept outside its own folder. Only one inside the project's own folder is started here.")

  const main = mainName(pkg)
  const found = await mainFile(root, main)
  if (found === 'outside') return no(`The app's main file (${plainText(main, 100)}) is outside the project's folder, so it isn't started.`)
  // Reads all the project's code, so only for an answer that needs it: this is asked after every step of the agent.
  const target = async (): Promise<DesktopTarget> => {
    const code = await scanSource(root, found, false)
    return { root, program, entry: root, onlyOneCopy: code.onlyOneCopy, movesData: code.movesData }
  }

  const names = await fs.readdir(root).catch((): string[] => [])
  if ('electron-vite' in deps || names.some((n) => /^electron\.vite\.config\.\w+$/.test(n))) {
    if (!(await isFolder(join(root, 'node_modules', 'electron-vite')))) return no("electron-vite isn't installed in this project's folder yet. Install the project's packages first (npm install), then the app can be tried out.")
    // --no-install: npx must use the project's own copy, never download one.
    return { ok: true, target: await target(), build: { command: 'npx --no-install electron-vite build', why: 'The app has to be built before it can be tried out, so the trial uses its newest code.' } }
  }
  const inOutput = /^(\.[\\/])?(dist|out|build|lib|\.vite|\.webpack)[^\\/]*[\\/]/i.test(main)
  // Written in TypeScript and built next to it.
  const besideSource = /\.[cm]?js$/i.test(main) && (await isFile(resolve(root, main.replace(/js$/i, 'ts'))))
  if (!found || inOutput || besideSource) {
    const how = await buildCommand(root, asObject(pkg.scripts))
    if (how.command) return { ok: true, target: await target(), build: { command: how.command, why: 'The app has to be built before it can be tried out, so the trial uses its newest code.' } }
    if (inOutput && Object.keys(deps).some((d) => d.startsWith('@electron-forge/'))) {
      return no("This app is made with Electron Forge, which builds it only while it starts or packs it, so it can't be tried out automatically. Start it and read its output for errors instead.")
    }
    // What is there may be old, and a report on old code would lead to wrong repairs.
    if ((inOutput || besideSource) && (how.builds || names.some((n) => /^(?:tsconfig.*\.json|vite\..*|webpack\..*)$/i.test(n)))) {
      return no('The app has to be built first, or old code would be tried out, but package.json has no "build" script that only builds it. Give it one (putting it in an installer belongs in a script of its own, such as "dist"), then the app can be tried out.')
    }
  }
  if (!found) return no(`The app's main file (${plainText(main, 100)}, named in package.json) isn't there, so the app can't be started.`)
  return { ok: true, target: await target() }
}

const mainName = (pkg: PackageJson | null): string => (typeof pkg?.main === 'string' && pkg.main.trim() ? pkg.main.trim() : 'index.js')

async function readPackage(root: string): Promise<PackageJson | null> {
  try {
    const pkg = JSON.parse((await readSmall(join(root, 'package.json'), MAX_PACKAGE_JSON)) ?? '') as PackageJson
    return pkg && typeof pkg === 'object' ? pkg : null
  } catch {
    return null
  }
}

/** The app's main file when it is in the project, else null. */
async function mainOf(root: string): Promise<string | null> {
  const pkg = await readPackage(root)
  const found = pkg && (await mainFile(root, mainName(pkg)))
  return found === 'outside' ? null : found
}

/** Whether the app's main file is in the project now (asked after a build, which should have made it). */
export const mainIsThere = async (root: string): Promise<boolean> => (await mainOf(root)) !== null

/** Whether the project is made with Electron, also when its app can't be started here. */
export async function usesElectron(root: string): Promise<boolean> {
  const pkg = await readPackage(root)
  return 'electron' in { ...asObject(pkg?.dependencies), ...asObject(pkg?.devDependencies) }
}

/** Electron itself or a tool that starts it, as a word of a command. */
const STARTS_ELECTRON = /(?:^|[\s"'`\\/(=])(?:electron(?:mon)?|electron-(?:vite|forge))(?:\.cmd|\.exe|[\\/]cli\.js)?(?=$|[\s"'`)])/i
/** The same tools when they only build, pack or say something. */
const ONLY_BUILDS = /\belectron-vite(?:\.cmd)?["']?\s+build\b|\belectron-forge(?:\.cmd)?["']?\s+(?:package|make|publish|import|init)\b|\s(?:--version|-v|--help)\s*$/i

/** Whether a command starts this project's desktop app, itself or through the package.json scripts it runs. */
export async function startsApp(root: string, command: string): Promise<boolean> {
  const scripts = asObject((await readPackage(root))?.scripts)
  const seen = new Set<string>()
  const starts = (text: string): boolean =>
    text.split(/[;&|\n]+/).some((part) => {
      if (/\b(?:npm|pnpm|yarn)(?:\.cmd)?\s+(?:i|install|ci|add|remove|uninstall)\b/i.test(part)) return false
      if (STARTS_ELECTRON.test(part) && !ONLY_BUILDS.test(part)) return true
      return [...part.matchAll(/\b(?:npm|pnpm|yarn)(?:\.cmd)?\s+(?:run(?:-script)?\s+)?([\w:.-]+)|\bnpm:([\w:.-]+)/gi)].some((m) => {
        const name = m[1] ?? m[2]
        if (seen.has(name)) return false
        seen.add(name)
        return [`pre${name}`, name, `post${name}`].some((n) => Object.hasOwn(scripts, n) && typeof scripts[n] === 'string' && starts(scripts[n]))
      })
    })
  return starts(command)
}

const PACKS = /\belectron-(?:builder|forge|packager)\b/

/**
 * The command that builds the app without packing it into an installer. `builds` without a command: the build script
 * does build something, but what can't be told apart from the packing for certain.
 */
async function buildCommand(root: string, scripts: Record<string, unknown>): Promise<{ command?: string; builds: boolean }> {
  const textOf = (name: string): string => (Object.hasOwn(scripts, name) && typeof scripts[name] === 'string' ? scripts[name].trim() : '')
  const script = textOf('build')
  if (!script) return { builds: false }
  const seen = new Set<string>()
  /** Whether a script packs the app, itself or through another one it runs. */
  const packs = (text: string): boolean =>
    PACKS.test(text) ||
    [...text.matchAll(/\b(?:npm|pnpm|yarn)\s+(?:run\s+)?([\w:.-]+)/g)].some((m) => {
      if (seen.has(m[1])) return false
      seen.add(m[1])
      return packs(textOf(m[1]))
    })
  const isPacking = (text: string): boolean => {
    seen.clear()
    return packs(text)
  }
  if (!isPacking(script) && !isPacking(textOf('postbuild'))) return { command: 'npm run build', builds: true }
  const parts = script.split('&&').map((p) => p.trim()).filter((p) => !isPacking(p))
  if (!parts.length) return { builds: false }
  if (textOf('prebuild')) parts.unshift('npm run prebuild')
  const commands: string[] = []
  for (const part of parts) {
    // Only plain words mean the same in PowerShell as in the shell npm uses.
    if (!/^[\w./:=+-]+(?: +[\w./:=+-]+)*$/.test(part) || isPacking(part)) return { builds: true }
    const first = part.split(' ')[0]
    if (first === 'npm' || first === 'node') commands.push(part)
    else if (/^[\w.-]+$/.test(first) && ((await isFile(join(root, 'node_modules', '.bin', first))) || (await isFile(join(root, 'node_modules', '.bin', `${first}.cmd`))))) commands.push(`npx --no-install ${part}`)
    else return { builds: true }
  }
  // Windows' own PowerShell has no "&&".
  return { command: commands.reduceRight((rest, c) => `${c}; if ($LASTEXITCODE -eq 0) { ${rest} }`), builds: true }
}

const asObject = (v: unknown): Record<string, unknown> => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {})

/** The app's main file as Electron looks for it, null when it isn't there, 'outside' when it leads out of the project. */
export async function mainFile(root: string, main: string): Promise<string | 'outside' | null> {
  const base = resolve(root, main)
  if (!isInside(root, base)) return 'outside'
  for (const p of [base, `${base}.js`, `${base}.cjs`, join(base, 'index.js')]) {
    if (await isFile(p)) return (await realInside(root, p)) ? p : 'outside'
  }
  return null
}

// ---- Where its code saves things a trial can't keep apart ----

export interface SavedPlace {
  /** With forward slashes, relative to the project. */
  file: string
  line: number
  kind: 'folder' | 'own folder' | 'data folder' | 'web' | 'windows' | 'programs'
  /** For the question to the owner: "your Documents folder". */
  what: string
}

export interface SavedPlaces {
  places: SavedPlace[]
  /** False when the project was too big to look at all of it, or not all of what was found is listed. */
  complete: boolean
  /** Changes when the app's code or package.json does, so a yes to the one can be kept from starting the other. */
  code: string
  /** One plain sentence about what the look can and can't tell. Never says that a trial is safe. */
  note: string
}

const SOURCE = new Set(['.js', '.cjs', '.mjs', '.jsx', '.ts', '.cts', '.mts', '.tsx', '.vue', '.svelte', '.html', '.htm'])
const SKIP_FOLDERS = new Set(['node_modules', 'out', 'dist', 'build', 'release', 'coverage', 'test', 'tests', '__tests__'])
const MAX_FILES = 2000
const MAX_FILE_BYTES = 512 * 1024
const MAX_ENTRIES = 20_000
const MAX_PLACES = 40
/** A longer line is packed code; only its start is looked at, so no pattern has to go through all of it. */
const MAX_LINE = 2000

const APP_FOLDERS: Record<string, string> = {
  documents: 'your Documents folder',
  desktop: 'your Desktop',
  downloads: 'your Downloads folder',
  home: 'your user folder',
  music: 'your Music folder',
  pictures: 'your Pictures folder',
  videos: 'your Videos folder',
  appdata: "Windows' folder for app data (AppData)",
  exe: "Electron's own folder",
  module: "Electron's own folder"
}
const ENV_FOLDERS: Record<string, string> = {
  APPDATA: APP_FOLDERS.appdata,
  LOCALAPPDATA: APP_FOLDERS.appdata,
  USERPROFILE: APP_FOLDERS.home,
  HOME: APP_FOLDERS.home,
  HOMEPATH: APP_FOLDERS.home,
  ONEDRIVE: 'your OneDrive folder',
  PUBLIC: 'the shared Public folder',
  PROGRAMDATA: "Windows' shared folder for app data (ProgramData)"
}
const OWN_FOLDER = "the app's own folder (its project)"
const FIXED_PLACE = 'a fixed place on this computer'
/** The names Electron knows for setPath. Any other word there is only the code's, and is not repeated to the owner. */
const PATH_NAMES = new Set(['home', 'appData', 'userData', 'sessionData', 'temp', 'exe', 'module', 'desktop', 'documents', 'downloads', 'music', 'pictures', 'videos', 'recent', 'logs', 'crashDumps', 'assets'])
/** Code can name any number of addresses and paths; more different ones than this are not kept. */
const MAX_KINDS = 1000
const WRITE_CALL = String.raw`\b(?:writeFile|appendFile|createWriteStream|outputFile|outputJson|writeJson|mkdir|mkdtemp|rm|rmdir|unlink|rename|copyFile|cp|truncate|symlink)(?:Sync)?\s*\(|\bnew\s+(?:Database|DatabaseSync|sqlite3\.Database|Low|JSONFile|Store)\b`
const WRITES = new RegExp(WRITE_CALL)
/** Writing to a name with no folder in front, which lands in the folder the app was started from. */
const WRITES_PLAIN = new RegExp(`(?:${WRITE_CALL})\\s*\\(?\\s*['"\`](?![A-Za-z]:|:)[\\w. -]`)
const OWN_PATH = /\b__dirname\b|\bprocess\.cwd\s*\(|\bimport\.meta\.(?:dirname|filename|url)\b|\bapp\.getAppPath\s*\(/
const SENDS = /\bfetch\s*\(|\baxios\b|\bXMLHttpRequest\b|\bWebSocket\b|\bEventSource\b|\bsendBeacon\b|\bhttps?\.(?:request|get|post)\b|\bnet\.(?:request|fetch)\b|\bgot\s*[.(]|\bky\s*[.(]|\bsuperagent\b|\bloadURL\s*\(/

/** What may stand between a call's name, its bracket and its first argument: line ends (formatters wrap long lines) and remarks. */
const GAP = String.raw`(?:\s|\/\/[^\n]*\n|\/\*[^*]*\*\/){0,500}`
const SET_PATH = new RegExp(String.raw`\bsetPath${GAP}\(${GAP}['"\`](\w+)['"\`]`, 'g')
/** With a name that is only known while the app runs. Only app's own: other code has functions called setPath too. */
const SET_SOME_PATH = new RegExp(String.raw`\bapp\s*\.\s*setPath${GAP}\(${GAP}(?!['"\`\s/])`, 'g')
const GET_PATH = new RegExp(String.raw`\bgetPath${GAP}\(${GAP}['"\`](\w+)['"\`]`, 'g')
/** Also when it only gets another name here ("homedir as x"). */
const HOMEDIR = /\bhomedir\s*(?:\(|:\s*[\w$]|\bas\b)|\.homedir\b(?!\s*\()/g
/** A call that goes on is followed this many lines further. */
const MAX_CALL_LINES = 6

interface SourceScan {
  places: SavedPlace[]
  complete: boolean
  onlyOneCopy: boolean
  movesData: boolean
  /** Changes when any of the code that was looked at does. */
  code: string
}

/** What was found so far, in the order it was found. */
interface Finds extends Omit<SourceScan, 'code'> {
  /** Every `what` found, so each of them can be listed before any is listed twice. */
  kinds: Set<string>
  repeats: number
}

const isSkipped = (name: string): boolean => name.startsWith('.') || SKIP_FOLDERS.has(name.toLowerCase())

/** What the owner should read first: real folders and settings, then places the code names itself, then web addresses. */
export const placeRank = (p: SavedPlace): number => (p.kind === 'web' ? 2 : p.what.startsWith(FIXED_PLACE) ? 1 : 0)

/**
 * Looks at the project's code. The folders for built files are left out, unless the app's main file (`main`) is in one:
 * then that is what really runs. All of that folder when nothing builds it; the main file's own part when a build made it
 * from code that is looked at anyway (`built`), since the rest is packed code of others.
 */
async function scanSource(root: string, main: string | null, built: boolean): Promise<SourceScan> {
  const finds: Finds = { places: [], complete: true, onlyOneCopy: false, movesData: false, kinds: new Set(), repeats: 0 }
  const seen = new Set<string>()
  const read = new Set<string>()
  const hash = createHash('sha256')

  const walk = async (from: string, skip: (name: string) => boolean, known?: ReadonlySet<string>): Promise<void> => {
    let files = 0
    let entries = 0
    const queue = [from]
    for (let dir = queue.shift(); dir !== undefined; dir = queue.shift()) {
      const list = await fs.readdir(dir, { withFileTypes: true }).catch((): Dirent[] => {
        finds.complete = false
        return []
      })
      for (const e of list.sort((a, b) => (a.name < b.name ? -1 : 1))) {
        if (++entries > MAX_ENTRIES) return void (finds.complete = false)
        const abs = join(dir, e.name)
        // Links are never followed: they can lead anywhere, or in a circle.
        if (e.isDirectory()) {
          if (!skip(e.name)) queue.push(abs)
          continue
        }
        if (!e.isFile() || !SOURCE.has(extname(e.name).toLowerCase())) continue
        if (++files > MAX_FILES) return void (finds.complete = false)
        const text = await readSmall(abs, MAX_FILE_BYTES)
        const name = relative(root, abs).split(sep).join('/')
        hash.update(`\0${name}\0`)
        if (text === null) {
          finds.complete = false
          const st = await fs.stat(abs).catch(() => null)
          hash.update(`${st?.size} ${st?.mtimeMs}`)
          continue
        }
        hash.update(text)
        read.add(abs.toLowerCase())
        scanFile(text, name, finds, seen, known)
      }
    }
  }

  await walk(root, isSkipped)
  if (main) {
    const folders = relative(root, main).split(sep).slice(0, -1)
    const first = folders.findIndex(isSkipped)
    if (first >= 0) await walk(built ? dirname(main) : join(root, ...folders.slice(0, first + 1)), (name) => name === 'node_modules', new Set(finds.kinds))
    // The one file that certainly runs.
    if (!read.has(main.toLowerCase())) finds.complete = false
  }

  const listed = new Set<string>()
  const first = finds.places.filter((p) => !listed.has(p.what) && listed.add(p.what))
  const again = finds.places.filter((p) => !first.includes(p))
  const all = [...first.sort((a, b) => placeRank(a) - placeRank(b)), ...again]
  if (all.length > MAX_PLACES) finds.complete = false
  const kept = new Set(all.slice(0, MAX_PLACES))
  const { complete, onlyOneCopy, movesData } = finds
  return { places: finds.places.filter((p) => kept.has(p)), complete, onlyOneCopy, movesData, code: hash.digest('hex') }
}

/** `known`: what the project's own code was found to use already, which is not told again for a built copy of it. */
function scanFile(text: string, file: string, out: Finds, seen: Set<string>, known?: ReadonlySet<string>): void {
  const lines = text.split(/\r?\n/).map((l) => l.slice(0, MAX_LINE))
  const code = lines.map((l) => (/^\s*(?:\/\/|\*|\/\*.*\*\/\s*$|<!--.*-->\s*$)/.test(l) ? '' : l))
  const found: SavedPlace[] = []
  const add = (i: number, kind: SavedPlace['kind'], what: string): void => {
    const key = `${file}:${i}:${what}`
    if (seen.has(key)) return
    seen.add(key)
    found.push({ file, line: i + 1, kind, what })
  }
  const whole = code.join('\n')
  /** Every match in the whole file, with the line it starts on. */
  const each = (re: RegExp, then: (m: RegExpMatchArray, line: number) => void): void => {
    let line = 0
    let end = code[0].length
    for (const m of whole.matchAll(re)) {
      while (end < m.index) end += 1 + code[++line].length
      then(m, line)
    }
  }
  /** Line `i`, with the lines after it while its call or value goes on there. */
  const statement = (i: number): string => {
    let s = code[i]
    for (let k = i + 1; k < code.length && k < i + MAX_CALL_LINES && (/=\s*$/.test(s) || s.split('(').length > s.split(')').length); k++) s += `\n${code[k]}`
    return s
  }
  const sends = code.some((l) => SENDS.test(l))
  /** Names given to a path in the app's own folder, to find the line that writes there. */
  const ownNames = new Set<string>()
  code.forEach((l, i) => {
    const names = [...l.matchAll(/\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=/g)]
    if (names.length && OWN_PATH.test(statement(i))) for (const m of names) if (ownNames.size < 50) ownNames.add(m[1])
  })
  each(SET_PATH, (m, i) => {
    if (m[1] === 'userData' || m[1] === 'sessionData' || m[1] === 'appData') out.movesData = true
    add(i, 'data folder', m[1] === 'userData' ? 'a data folder the app picks itself' : `a folder the app picks itself${PATH_NAMES.has(m[1]) ? ` (for "${m[1]}")` : ''}`)
  })
  each(SET_SOME_PATH, (_m, i) => {
    out.movesData = true
    add(i, 'data folder', 'a data folder the app picks itself')
  })
  each(GET_PATH, (m, i) => Object.hasOwn(APP_FOLDERS, m[1].toLowerCase()) && add(i, 'folder', APP_FOLDERS[m[1].toLowerCase()]))
  each(HOMEDIR, (_m, i) => add(i, 'folder', APP_FOLDERS.home))
  const variable = (name: string, i: number): void => {
    if (Object.hasOwn(ENV_FOLDERS, name.toUpperCase())) add(i, 'folder', ENV_FOLDERS[name.toUpperCase()])
  }
  each(/\bprocess\.env(?:\.(\w+)|\[\s*['"`](\w+)['"`]\s*\])/g, (m, i) => variable(m[1] ?? m[2], i))
  each(/\{([^{}]{0,300})\}\s*=\s*process\.env\b(?!\s*[.[])/g, (m, i) => {
    for (const part of m[1].split(',')) variable(part.split(/[:=]/)[0].trim(), i)
  })
  code.forEach((l, i) => {
    if (!l) return
    if (/\brequestSingleInstanceLock\b/.test(l)) out.onlyOneCopy = true
    if (WRITES.test(l)) {
      const call = statement(i)
      const own = OWN_PATH.test(call) || [...call.matchAll(/[A-Za-z_$][\w$]*/g)].some((m) => ownNames.has(m[0]))
      if (own || WRITES_PLAIN.test(call)) add(i, 'own folder', OWN_FOLDER)
      // Only the start of the path: the rest is text of the code's, which could say anything in the question to the owner.
      const fixed = /['"`]([A-Za-z]):[\\/]+([\p{L}\p{N}_.-]{0,24})/u.exec(call)
      if (fixed) add(i, 'folder', `${FIXED_PLACE} (${fixed[2] ? `${fixed[1].toUpperCase()}:\\${fixed[2]}…` : `drive ${fixed[1].toUpperCase()}:`})`)
    }
    if (/\b(?:setLoginItemSettings|setAsDefaultProtocolClient|setUserTasks|setJumpList)\s*\(/.test(l)) add(i, 'windows', "Windows' own settings (such as starting with Windows)")
    if (/['"`](?:(?:node:)?child_process|execa|cross-spawn)['"`]/.test(l)) add(i, 'programs', 'other programs on this computer, which it starts')
    if (/\btrashItem\s*\(/.test(l)) add(i, 'folder', 'your Recycle Bin')
    if (sends) {
      for (const m of l.matchAll(/\b(?:https?|wss?):\/\/([A-Za-z0-9.-]+)/g)) {
        const host = m[1].toLowerCase().replace(/\.$/, '')
        if (!/^(?:localhost|127\.[\d.]+|0\.0\.0\.0|(?:www\.)?w3\.org|schemas\..*)$/.test(host) && !/<a\s[^>]*href=['"][^'"]*$/i.test(l.slice(0, m.index))) add(i, 'web', `the web address ${plainText(host, 100)}`)
      }
    }
  })
  for (const p of found.sort((a, b) => a.line - b.line)) {
    if (known?.has(p.what)) continue
    const repeat = out.kinds.has(p.what)
    if (repeat ? ++out.repeats > MAX_PLACES : placeRank(p) > 0 && out.kinds.size >= MAX_KINDS) {
      out.complete = false
      continue
    }
    out.kinds.add(p.what)
    out.places.push(p)
  }
}

/**
 * Places in the project's own code that a trial's temporary data folder does not cover, for the question to the owner.
 * A quick look, so only a hint: finding nothing does not mean there is nothing. `built`: a build made the main file.
 */
export async function savedPlaces(root: string, built = false): Promise<SavedPlaces> {
  const { places, complete, code } = await scanSource(root, await mainOf(root), built)
  const cant = "This is a quick look at the app's code and can miss things."
  const note = places.length
    ? `The trial gives the app an empty data folder of its own, but its code also seems to use these places, which are the real ones. ${cant}`
    : `The trial gives the app an empty data folder of its own. I saw no other place in its code where it saves or sends things. ${cant}`
  const all = createHash('sha256').update(code).update((await readSmall(join(root, 'package.json'), MAX_PACKAGE_JSON)) ?? '').digest('hex')
  return { places, complete, code: all, note: complete ? note : `${note} Not all of the code was looked at or listed.` }
}

// ---- What the app gets ----

/** Names of variables that hold keys and passwords. The short words only count on their own (MONKEY, AUTHOR); PWD and OLDPWD are the current folder. */
const SECRET_NAME = /TOKEN(?!IZ)|SECRET|PASSW(?:OR)?D|PASSPHRASE|CREDENTIAL|(?:API|ACCESS|PRIVATE)[_-]?KEY|CONNECTION[_-]?STR|WEBHOOK|PASS$|(?<=.)(?<!^OLD)PWD$|(?:^|[_-])(?:KEYS?|PAT|PASS|AUTH|DSN|COOKIES?)(?:[_-]|$)/i
/** An address with a name or password in it, a database's login, a private key, or a key of a well-known service. */
const SECRET_VALUE = /:\/\/[^/\s@]+@|\b(?:password|pwd|accountkey|sharedaccesskey)\s*=|-----BEGIN [A-Z ]*PRIVATE KEY|^["'\s]*(?:gh[oprsu]_|github_pat_|sk-|hf_|xox[a-z]-|glpat-|AKIA|AIza|eyJ)[\w.-]{10}/i

/**
 * The environment for the app: a command's (no ELECTRON_ settings of ours, no NODE_OPTIONS), without this program's own
 * variables, npm's settings and anything that looks like a key or password. An app being tried out never needs those
 * to show its windows, and must not be able to use or send them.
 */
export function desktopEnv(base: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = {}
  for (const [k, v] of Object.entries(commandEnv(base))) {
    if (v === undefined || /^(?:RULZ|npm_|VITE|VITEST)/i.test(k) || SECRET_NAME.test(k) || SECRET_VALUE.test(v)) continue
    out[k] = v
  }
  return out
}

/** What HOOK_SCRIPT reports, in the app's error output. */
export interface HookNote {
  kind: 'error' | 'load' | 'box' | 'boxend' | 'relaunch' | 'open' | 'window'
  id: number
  text: string
  /** For a box: what it is ("message box"). For an address that did not load (`text`): why. For a window: its DevTools target. */
  what: string
  /** For a window: it is on the screen. */
  shown?: boolean
  /** For a box: the app's main process stands still until it is answered. */
  blocks: boolean
}

/**
 * Loaded by Electron before the app (its own "-r" option, which only works for an app that isn't packaged). It answers
 * no box and changes no result. It reports what can't be seen from outside: an error in the main process (Electron
 * shows a box for it, with no other trace), why a page did not load, message and file boxes, and which windows are on
 * the screen. "Leave site?" is answered Leave, as check_page does. Two things are reported but not done: a restart of
 * the app, because the new copy would run outside the check, and opening a link or file in another program: when the
 * owner's browser isn't open yet it would start as part of the app, and be ended with it. `linkFile`: linkScript's file.
 */
export function hookScript(token: string, linkFile = ''): string {
  return `'use strict'
const TOKEN = ${JSON.stringify(token)}
const { writeSync } = require('node:fs')
let last = 0
const say = (note) => { try { writeSync(2, '\\n' + TOKEN + JSON.stringify(note) + '\\n') } catch (e) {} }
const LINK_FILE = ${JSON.stringify(linkFile)}
const str = (v) => (typeof v === 'string' ? v : '')
try {
  // The app sees the arguments it would normally get.
  const at = process.argv.indexOf(__filename)
  if (at > 0) process.argv.splice(1, at)
} catch (e) {}
process.on('uncaughtExceptionMonitor', (e) => { let text = ''; try { text = String((e && e.stack) || e) } catch (x) {} say({ kind: 'error', text: text.slice(0, 3000) }) })
try {
  const { app, dialog, shell } = require('electron')
  const boxes = { showMessageBox: 'message box', showErrorBox: 'error box', showOpenDialog: 'box to choose a file', showSaveDialog: 'box to save a file' }
  for (const [name, what] of Object.entries(boxes)) for (const fn of [name, name + 'Sync']) {
    const real = dialog[fn]
    if (typeof real !== 'function') continue
    const blocks = fn !== name || name === 'showErrorBox'
    dialog[fn] = function (...args) {
      const id = ++last
      try {
        const o = args.find((a) => a && typeof a === 'object' && Object.getPrototypeOf(a) === Object.prototype) || {}
        const text = name === 'showErrorBox' ? [args[0], args[1]] : [o.title, o.message, o.detail]
        say({ kind: 'box', id, what, blocks, text: text.map(str).filter(Boolean).join(': ').slice(0, 1000) })
      } catch (e) {}
      const end = () => say({ kind: 'boxend', id })
      let result
      try { result = real.apply(this, args) } catch (e) { end(); throw e }
      if (result && typeof result.then === 'function') result.then(end, end)
      else end()
      return result
    }
  }
  app.relaunch = () => say({ kind: 'relaunch' })
  for (const fn of ['openExternal', 'openPath', 'showItemInFolder']) shell[fn] = (what) => {
    say({ kind: 'open', text: str(what).slice(0, 500) })
    return fn === 'openExternal' ? Promise.resolve() : fn === 'openPath' ? Promise.resolve('') : undefined
  }
  if (LINK_FILE) app.on('session-created', (s) => {
    if (s.registerPreloadScript) s.registerPreloadScript({ type: 'frame', filePath: LINK_FILE })
    else s.setPreloads([...s.getPreloads(), LINK_FILE])
  })
  app.on('browser-window-created', (_e, w) => {
    // Not before its page is there: asking a new window for its target keeps the check from seeing its first requests.
    let ready = false
    const tell = () => { try { if (ready) say({ kind: 'window', what: w.webContents.getOrCreateDevToolsTargetId(), shown: w.isVisible() }) } catch (e) {} }
    w.on('show', tell)
    w.on('hide', tell)
    for (const name of ['dom-ready', 'did-stop-loading']) w.webContents.once(name, () => { ready = true; tell() })
  })
  app.on('web-contents-created', (_e, wc) => {
    wc.on('will-prevent-unload', (e) => e.preventDefault())
    // -3: it moved on to another address by itself.
    wc.on('did-fail-load', (_ev, code, why, url, main) => { if (main && code !== -3) say({ kind: 'load', what: str(why) || 'error ' + code, text: str(url).slice(0, 500) }) })
  })
} catch (e) {}
`
}

/** Loaded before a page's preload script: the same for a link that code in the window opens itself (only possible without the sandbox). */
export function linkScript(token: string): string {
  return `'use strict'
try {
  const { shell } = require('electron')
  const log = console.debug.bind(console)
  if (shell) for (const fn of ['openExternal', 'openPath', 'showItemInFolder']) shell[fn] = (what) => {
    log(${JSON.stringify(token)} + JSON.stringify({ kind: 'open', message: typeof what === 'string' ? what.slice(0, 500) : '' }))
    return fn === 'openExternal' ? Promise.resolve() : fn === 'openPath' ? Promise.resolve('') : undefined
  }
} catch (e) {}
`
}

/** Reads one line of the app's error output as a note of hookScript, or null when it is something else. */
export function readHookNote(line: string, token: string): HookNote | null {
  if (!line.startsWith(token)) return null
  try {
    const o = asObject(JSON.parse(line.slice(token.length)))
    const kind = o.kind
    if (kind !== 'error' && kind !== 'load' && kind !== 'box' && kind !== 'boxend' && kind !== 'relaunch' && kind !== 'open' && kind !== 'window') return null
    return { kind, id: typeof o.id === 'number' ? o.id : 0, text: plainText(o.text, 3000), what: plainText(o.what, 100) || 'box', blocks: o.blocks === true, ...(kind === 'window' ? { shown: o.shown === true } : {}) }
  } catch {
    return null
  }
}

/**
 * Runs in every frame before the page's own scripts, like check_page's popupScript: alert and confirm (OK), printing
 * and the page's file pickers are answered without showing anything. Unlike there, prompt() is left alone (Electron has
 * none, and the app should be seen to fail on it), and so are WebRTC and service workers, which desktop apps may use.
 */
export function boxScript(token: string): string {
  return `(() => {
  const log = console.debug.bind(console)
  const tell = (kind, message, answer) => log(${JSON.stringify(token)} + JSON.stringify({ kind, message: String(message === undefined ? '' : message).slice(0, 1000), answer }))
  window.alert = function alert(message) { tell('alert', message) }
  window.confirm = function confirm(message) { tell('confirm', message, 'OK'); return true }
  window.print = function print() { tell('print', ''); for (const type of ['beforeprint', 'afterprint']) window.dispatchEvent(new Event(type)) }
  for (const name of ['showOpenFilePicker', 'showSaveFilePicker', 'showDirectoryPicker']) if (name in window) window[name] = function () { tell('file', ''); return Promise.reject(new DOMException('The user aborted a request.', 'AbortError')) }
})()`
}

// ---- Reading what the app answers ----

/** `v` as text of at most `max` characters, without control characters or half characters (which a model's server refuses). '' for anything that isn't text. */
export function plainText(v: unknown, max: number): string {
  if (typeof v !== 'string') return ''
  const cut = v.length > max ? `${v.slice(0, max)}…` : v
  // eslint-disable-next-line no-control-regex
  return Buffer.from(cut, 'utf8').toString('utf8').replace(/[\u0000-\u0008\u000b-\u001f\u007f\u202a-\u202e\u2066-\u2069]/g, '')
}

const list = (v: unknown, max: number): unknown[] => (Array.isArray(v) ? v.slice(0, max) : [])
const texts = (v: unknown, count: number, max: number): string[] => list(v, count).map((x) => plainText(x, max)).filter(Boolean)

/** PAGE_SNAPSHOT_SCRIPT's answer, with the limits the script itself keeps to. */
export function readSnapshot(v: unknown): Pick<PageReport, 'title' | 'text' | 'controls' | 'visuals'> {
  const o = asObject(v)
  // Not Number(): that throws on an object made for it.
  const visuals = typeof o.visuals === 'number' ? o.visuals : 0
  return {
    title: plainText(o.title, 300),
    text: plainText(o.text, 20_000),
    controls: texts(o.controls, 60, 100),
    visuals: Number.isFinite(visuals) && visuals > 0 ? Math.min(Math.trunc(visuals), 100_000) : 0
  }
}

const candidate = (v: unknown): PageCandidate => {
  const o = asObject(v)
  return { kind: plainText(o.kind, 40), shown: plainText(o.shown, 100), names: texts(o.names, 20, 300), near: plainText(o.near, 100), nearby: texts(o.nearby, 4, 100), visible: o.visible === true }
}

/** PAGE_COLLECT_SCRIPT's answer. */
export function readCollected(v: unknown): PageCollected {
  const o = asObject(v)
  const css = asObject(o.css)
  return { controls: list(o.controls, 300).map(candidate), css: { valid: css.valid === true, items: list(css.items, 50).map(candidate) } }
}

/** PAGE_ACT_SCRIPT's answer. */
export function readOutcome(v: unknown): { ok: boolean; error?: string; notes?: string[] } {
  const o = asObject(v)
  if (o.ok === true) return { ok: true, notes: texts(o.notes, 5, 500) }
  return { ok: false, error: plainText(o.error, 2000) || 'the window gave no readable answer' }
}

/** One message of the DevTools protocol; everything in `params` and `result` is the app's word. */
export interface Incoming {
  id?: number
  method?: string
  sessionId?: string
  params: Record<string, unknown>
  result: Record<string, unknown>
  error?: string
}

/** Cuts the app's stream into messages (each ends with a NUL). A message that is broken or bigger than `maxMessage` is skipped. */
export class MessageReader {
  private chunks: Buffer[] = []
  private size = 0
  private skipping = false
  total = 0

  constructor(
    private readonly onMessage: (m: Incoming) => void,
    private readonly maxMessage = 48 * 1024 * 1024
  ) {}

  push(data: Buffer): void {
    this.total += data.length
    let from = 0
    for (let end = data.indexOf(0); end >= 0; end = data.indexOf(0, from)) {
      this.keep(data.subarray(from, end))
      from = end + 1
      const whole = this.skipping ? null : Buffer.concat(this.chunks)
      this.chunks = []
      this.size = 0
      this.skipping = false
      const m = whole && parseIncoming(whole)
      if (m) this.onMessage(m)
    }
    this.keep(data.subarray(from))
  }

  private keep(part: Buffer): void {
    if (this.skipping || !part.length) return
    this.size += part.length
    if (this.size > this.maxMessage) {
      this.skipping = true
      this.chunks = []
    } else this.chunks.push(part)
  }
}

function parseIncoming(raw: Buffer): Incoming | null {
  try {
    const o = JSON.parse(raw.toString('utf8')) as unknown
    if (!o || typeof o !== 'object' || Array.isArray(o)) return null
    const m = o as Record<string, unknown>
    return {
      id: typeof m.id === 'number' ? m.id : undefined,
      method: typeof m.method === 'string' ? m.method : undefined,
      sessionId: typeof m.sessionId === 'string' ? m.sessionId : undefined,
      params: asObject(m.params),
      result: asObject(m.result),
      ...(m.error ? { error: plainText(asObject(m.error).message, 500) || 'unknown error' } : {})
    }
  } catch {
    return null
  }
}

/** Lines Electron, Chromium and Linux's desktop libraries write by themselves; they say nothing about the app. */
const NOISE = /^\[\d+:\d+\/\d|^\[\d+:\d{4}\/|^\(\S+:\d+\): [\w-]+-(?:WARNING|CRITICAL)|^DevTools listening on|^\(Use `[^`]+` to show where|^libva |^MESA/
const MAIN_ERROR = /^(?:Uncaught\b|Error occurred in handler for\b|(?:App threw an error|Error launching app)\b|\(node:\d+\) UnhandledPromiseRejectionWarning: (?!Unhandled promise rejection\.)|(?:[A-Z]\w*)?Error(?: \[\w+\])?:)/

/** What a line of the app's main process in its error output is: something to report as an error, a line to keep, or noise (null). */
export function mainLine(line: string): 'error' | 'line' | null {
  if (!line.trim() || NOISE.test(line)) return null
  return MAIN_ERROR.test(line) ? 'error' : 'line'
}

/** JSON.stringify gives up on a value that is nested very deep. */
function written(v: unknown): string {
  try {
    return JSON.stringify(v) ?? ''
  } catch {
    return '(a value that is too deep to show)'
  }
}

/** The text of a console message's arguments, without the "%c" styles. */
export function consoleText(args: unknown): string {
  const all = list(args, 20).map(asObject)
  const words: string[] = []
  for (let i = 0; i < all.length; i++) {
    const a = all[i]
    let s = 'value' in a ? (typeof a.value === 'string' ? a.value : written(a.value)) : plainText(a.description, 2000) || plainText(a.type, 40)
    if (i === 0) {
      const styles = s.slice(0, 2000).split('%c').length - 1
      if (styles > 0) {
        s = s.replaceAll('%c', '')
        i += styles
      }
    }
    words.push(plainText(s, 2000))
  }
  return plainText(words.join(' '), 2000)
}
