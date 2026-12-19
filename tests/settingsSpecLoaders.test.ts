// The field table against the apps' own loaders: a file that holds one valid value for every field of the table (and a
// marker where a key would be) is read by the app's real loader, in a child process with an isolated environment, and
// every value must arrive unchanged and no file may be moved aside. The test runs twice per app with different values
// (so that a value that equals the app's default is not mistaken for a value that was loaded).
//
// Nothing here touches real settings: every folder is under one temp folder, the child gets a fresh environment built from
// nothing (no tokens, no keys) and every home and data folder it knows points into the temp folder.
import { spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import type { CollectionSpec, FieldKind, StoreSpec } from '@shared/settingsBackup'
import { SETTINGS_SPEC } from '@shared/settingsSpec'
import type { AppView } from '@shared/types'
import { SettingsBackup } from '../src/main/settingsBackup'
import { normalizeSettings } from '../apps/rulz-model-merger/src/main/settings'

const ROOT = join(__dirname, '..')
const APPS = join(ROOT, 'apps')
const MARKER = 'SECRET-MARKER-do-not-load'

// ---------- Python, if there is one ----------

function findPython(): string | null {
  for (const name of ['python', 'py']) {
    const r = spawnSync(name, ['--version'], { encoding: 'utf8', windowsHide: true, timeout: 15000 })
    if (r.status === 0 && /Python 3\.\d+/.test(`${r.stdout}${r.stderr}`)) return name
  }
  return null
}

const PYTHON = findPython()
const TMP = mkdtempSync(join(tmpdir(), 'rulz-settings-spec-'))
afterAll(() => rmSync(TMP, { recursive: true, force: true }))

// ---------- Values that are valid for a kind ----------

type Json = string | number | boolean | null | Json[] | { [k: string]: Json }

/** One valid value; `variant` 0 and 1 give different values, so a default cannot pass by luck. */
function valueFor(kind: FieldKind, name: string, variant: number, tmp: string): Json {
  switch (kind.t) {
    case 'bool':
      return variant === 0
    case 'int': {
      const span = kind.max - kind.min
      return variant === 0 ? kind.min + Math.ceil(span / 3) : kind.max - Math.floor(span / 3)
    }
    case 'num': {
      const span = kind.max - kind.min
      const v = variant === 0 ? kind.min + span / 4 : kind.max - span / 4
      return Math.round(v * 1000) / 1000
    }
    case 'enum':
      return kind.values[variant === 0 ? kind.values.length - 1 : 0]
    case 'text': {
      const raw = kind.lines ? `line-one-${name}\nline-two` : `sample-${name}-${variant}`
      return raw.slice(0, kind.max)
    }
    case 'path':
      return join(tmp, `${name}-${variant}`)
    case 'wslPath':
      return `/home/someone/${name}`
    case 'url': {
      const one = `http://127.0.0.1:${8000 + variant}/v1`
      return kind.lines ? `${one}\nhttp://127.0.0.1:${9000 + variant}/v1` : one
    }
    case 'list':
      return [valueFor(kind.of, name, variant, tmp), valueFor(kind.of, `${name}-b`, variant, tmp)]
  }
}

function setAt(obj: Record<string, Json>, path: readonly string[], value: Json): void {
  let cur = obj
  for (const part of path.slice(0, -1)) {
    cur[part] = (cur[part] as Record<string, Json> | undefined) ?? {}
    cur = cur[part] as Record<string, Json>
  }
  cur[path[path.length - 1]] = value
}

function getAt(obj: unknown, path: readonly string[]): unknown {
  let cur: unknown = obj
  for (const part of path) {
    if (typeof cur !== 'object' || cur === null) return undefined
    cur = (cur as Record<string, unknown>)[part]
  }
  return cur
}

interface Input {
  /** the file content per store */
  files: Record<string, Json>
  /** the expected value per store and dotted path */
  expect: Record<string, Record<string, Json>>
  /** the expected entries per store and collection */
  entries: Record<string, Record<string, Record<string, Json>[]>>
  paths: Record<string, string[][]>
}

function entryFor(c: CollectionSpec, variant: number, tmp: string, index: number): Record<string, Json> {
  const entry: Record<string, Json> = {}
  for (const f of c.fields) setAt(entry, f.path, valueFor(f.kind, `${f.path.join('-')}${index}`, variant, tmp))
  return entry
}

/** The file for one store, filled with one valid value for every field and a marker at every plain secret. */
function buildInput(stores: readonly StoreSpec[], variant: number, tmp: string): Input {
  const out: Input = { files: {}, expect: {}, entries: {}, paths: {} }
  for (const store of stores) {
    const file: Record<string, Json> = {}
    const want: Record<string, Json> = {}
    for (const f of store.fields) {
      const v = valueFor(f.kind, f.path.join('-'), variant, tmp)
      setAt(file, f.path, v)
      want[f.path.join('.')] = v
    }
    for (const s of store.secrets) if (!s.includes('*')) setAt(file, s, MARKER)
    out.paths[store.id] = store.fields.map((f) => [...f.path])
    out.expect[store.id] = want
    const entries: Record<string, Record<string, Json>[]> = {}
    for (const c of store.collections ?? []) {
      const list = [entryFor(c, variant, tmp, 1), entryFor(c, variant, tmp, 2)]
      // an entry also needs the id that the app writes
      const withId = list.map((e, n) => (c.newId ? { ...e, [c.newId.path[0]]: `abcdef0${n}` } : e))
      entries[c.path.join('.')] = list
      if (c.path.length === 0) {
        out.files[store.id] = withId
      } else setAt(file, c.path, withId)
    }
    if (!(store.id in out.files)) out.files[store.id] = file
    out.entries[store.id] = entries
  }
  return out
}

// ---------- The child process ----------

// The Python side: one adapter per app. It sets the app's own override variable, writes the file where the app looks,
// calls the app's own loader and prints what came back as JSON. No backticks or dollar-brace in here (it is a template).
const HARNESS = String.raw`
import sys, os, json
sys.dont_write_bytecode = True
APPS, TMP, APP, SPEC = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
spec = json.load(open(SPEC, encoding='utf-8'))
files, paths = spec['files'], spec['paths']
HERE = os.path.join(TMP, APP)
os.makedirs(HERE, exist_ok=True)

def appdir(name):
    p = os.path.join(APPS, name)
    sys.path.insert(0, p)
    return p

def put(rel, data):
    p = os.path.join(HERE, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        f.write(json.dumps(data))
    return p

def dig(obj, path):
    cur = obj
    for k in path:
        if isinstance(cur, dict):
            cur = cur.get(k)
        else:
            cur = getattr(cur, k, None)
    return cur

def pull(store, getter):
    out = {}
    for p in paths[store]:
        cur = out
        for k in p[:-1]:
            cur = cur.setdefault(k, {})
        cur[p[-1]] = getter(p)
    return out

def plain(o):
    if hasattr(o, 'to_dict'):
        return o.to_dict()
    return dict(vars(o))

result = {}

def run_hf():
    d = os.path.join(HERE, 'cfg')
    os.environ['RULZ_HF_CONFIG_DIR'] = d
    put('cfg/settings.json', files['settings'])
    appdir('RulZ-Huggingface-Manager')
    from rulz_hf_manager import config
    s = config.get()
    result['settings'] = pull('settings', lambda p: getattr(s, p[0]))

def run_captioner():
    d = os.path.join(HERE, 'cfg')
    os.environ['RULZ_CAPTIONER_DIR'] = d
    put('cfg/settings.json', files['settings'])
    put('cfg/prompts.json', files['prompts'])
    appdir('Rulz-Training-Captioner')
    from captioner import config
    s = config.load_settings()
    result['settings'] = pull('settings', lambda p: s.get(p[0]))
    result['prompts'] = {'': config.load_prompts()}

def run_optimizer():
    d = os.path.join(HERE, 'cfg')
    os.environ['RULZ_OPT_CONFIG_DIR'] = d
    put('cfg/settings.json', files['settings'])
    appdir('RulZ-AI-Trainer-Optimizer')
    from rulz_optimizer import settings
    s = settings.get()
    result['settings'] = pull('settings', lambda p: getattr(s, p[0]))

def run_llm_trainer():
    d = os.path.join(HERE, 'cfg')
    os.environ['RULZLLM_APP_DIR'] = d
    put('cfg/.webui_settings.json', files['settings'])
    appdir('rulz-llm-trainer')
    from pathlib import Path
    from rulzllm.webui import settings
    s = settings.load(Path(d))
    result['settings'] = pull('settings', lambda p: getattr(s, p[0]))

def run_music():
    d = os.path.join(HERE, 'cfg')
    os.environ['RULZMUSIC_APP_DIR'] = d
    os.environ['RULZMUSIC_VAST_HOME'] = os.path.join(HERE, 'vast')
    put('cfg/.webui_settings.json', files['settings'])
    lp = put('vast/ledger_settings.json', files['ledger'])
    appdir('rulz-music-trainer')
    from pathlib import Path
    from rulzmusic.webui import settings
    from rulzmusic import ledger
    s = settings.load(Path(d))
    result['settings'] = pull('settings', lambda p: getattr(s, p[0]))
    l = ledger.load_settings(lp)
    result['ledger'] = pull('ledger', lambda p: l.get(p[0]))

def run_trainer():
    os.environ['RULZ_VAST_HOME'] = os.path.join(HERE, 'vast')
    sp = put('.rulz_settings.json', files['settings'])
    mp = put('vast/market.json', files['market'])
    root = appdir('RulzTrainer')
    sys.path.insert(0, os.path.join(root, 'scripts', 'vast'))
    from rulztrainer import comfycopy, ledger, modelstore
    c = comfycopy.load_settings(sp)
    l = ledger.load_settings(sp)
    m = modelstore.load_settings(sp)
    def get(p):
        if p[0] == 'ledger':
            return l.get(p[1])
        if p[0] == 'model_cleanup':
            return m.get(p[1])
        return c.get(p[0])
    result['settings'] = pull('settings', get)
    import rulz_market
    from pathlib import Path
    data = rulz_market._load_json(Path(mp), {})
    out = rulz_market._prefs_out(data)
    result['market'] = pull('market', lambda p: dig(out, p[1:]))

def run_model_library():
    d = os.path.join(HERE, 'cfg')
    os.environ['RULZ_ML_HOME'] = d
    put('cfg/settings.json', files['settings'])
    appdir('RulZ-Model-Library')
    from pathlib import Path
    from rulz_model_library import config
    s, st = config.read_settings(Path(d))
    result['status'] = st.state
    result['settings'] = pull('settings', lambda p: getattr(s, p[0]))
    result['collections'] = {
        'roots': [plain(r) for r in s.roots],
        'workflow_folders': [plain(r) for r in s.workflow_folders],
    }

def run_pose():
    d = os.path.join(HERE, 'cfg')
    os.makedirs(d, exist_ok=True)
    appdir('RulZ-Pose-and-Body-Match')
    from posematch.ui import settings
    sp = settings.settings_path(d)
    os.makedirs(os.path.dirname(str(sp)), exist_ok=True)
    with open(str(sp), 'w', encoding='utf-8') as f:
        f.write(json.dumps(files['settings']))
    s, warnings = settings.load(d)
    result['warnings'] = warnings
    result['settings'] = pull('settings', lambda p: getattr(s, p[0]))

def run_image_organizer():
    d = os.path.join(HERE, 'cfg')
    os.environ['RULZ_DATA_DIR'] = d
    put('cfg/ai_settings.json', files['ai'])
    appdir('RulZ-Image-Organizer')
    from rulz.ai import settings
    s = settings.load()
    result['ai'] = pull('ai', lambda p: s.get(p[0]))

def run_quantization_optimizer():
    d = os.path.join(HERE, 'cfg')  # MQO_APP_DATA in the app; the manager is given the folder directly
    put('cfg/settings.json', files['settings'])
    appdir('RulZ-Model-Quantization-Optimizer')
    from pathlib import Path
    from mqo.app.jobs import JobManager
    m = JobManager(Path(d))
    result['settings'] = pull('settings', lambda p: m.settings.get(p[0]))

def run_comfy():
    cp = put('cfg/config.json', files['config'])
    appdir('RulZ-ComfyUI-Launcher')
    from rulz_comfy_launcher.model import ConfigStore
    store = ConfigStore(cp)
    store.load()
    st = store.settings.to_dict()
    result['config'] = pull('config', lambda p: dig(st, p[1:]))
    result['collections'] = {'profiles': [p.to_dict() for p in store.profiles]}

RUNNERS = {
    'hf-manager': run_hf, 'training-captioner': run_captioner, 'trainer-optimizer': run_optimizer,
    'llm-trainer': run_llm_trainer, 'music-trainer': run_music, 'rulz-trainer': run_trainer,
    'model-library': run_model_library, 'pose-match': run_pose, 'image-organizer': run_image_organizer,
    'comfyui-launcher': run_comfy, 'quantization-optimizer': run_quantization_optimizer,
}
RUNNERS[APP]()
print('RESULT-START')
print(json.dumps(result))
`

/** The apps whose loader is read here (the others need Qt, a registry, Electron or heavy packages, see the report). */
const PYTHON_APPS = [
  'hf-manager', 'training-captioner', 'trainer-optimizer', 'llm-trainer', 'music-trainer', 'rulz-trainer', 'model-library',
  'pose-match', 'image-organizer', 'comfyui-launcher', 'quantization-optimizer'
]

/** The stores of an app that the child reads. */
function storesOf(appId: string): StoreSpec[] {
  const app = SETTINGS_SPEC.find((a) => a.appId === appId)!
  // image-organizer's look is a Qt ini file, read only inside the Qt app
  return appId === 'image-organizer' ? app.stores.filter((s) => s.id === 'ai') : [...app.stores]
}

function listFiles(dir: string): string[] {
  if (!existsSync(dir)) return []
  const out: string[] = []
  for (const name of readdirSync(dir)) {
    const p = join(dir, name)
    if (statSync(p).isDirectory()) out.push(...listFiles(p))
    else out.push(p)
  }
  return out.sort()
}

interface Child {
  status: number | null
  stderr: string
  result: Record<string, unknown> | null
}

/** Makes the folders and files that a value names: a restore uses only those that are there. */
function makePaths(kind: FieldKind, value: unknown): void {
  if (kind.t === 'list' && Array.isArray(value)) value.forEach((v) => makePaths(kind.of, v))
  else if (kind.t === 'path' && typeof value === 'string') {
    if (kind.of === 'folder') mkdirSync(value, { recursive: true })
    else writeFileSync(value, '')
  }
}

/** The files as the launcher writes them: `files` are saved on one made-up PC and restored, all rows ticked, on an empty one. */
async function throughBackup(appId: string, files: Record<string, Json>, base: string): Promise<Record<string, Json>> {
  const stores = storesOf(appId)
  const pc = (name: string): string => join(base, name)
  const fileOf = (name: string, s: StoreSpec): string => join(pc(name), s.place!.base, s.place!.rel)
  for (const s of stores) {
    for (const f of s.fields) makePaths(f.kind, getAt(files[s.id], f.path))
    for (const c of s.collections ?? []) {
      const list = (c.path.length ? getAt(files[s.id], c.path) : files[s.id]) as unknown[]
      for (const entry of list) for (const f of c.fields) makePaths(f.kind, getAt(entry, f.path))
    }
    for (const name of ['from', 'to']) mkdirSync(dirname(fileOf(name, s)), { recursive: true })
    writeFileSync(fileOf('from', s), JSON.stringify(files[s.id]))
    writeFileSync(fileOf('to', s), Array.isArray(files[s.id]) ? '[]' : '{}')
  }
  const backup = join(base, 'backup.json')
  const engine = (name: string): SettingsBackup =>
    new SettingsBackup({
      spec: [{ appId, stores, notIncluded: '' }],
      env: {},
      home: join(pc(name), 'home'),
      appData: join(pc(name), 'appData'),
      localAppData: join(pc(name), 'localAppData'),
      registry: null,
      userData: join(pc(name), 'launcher'),
      launcherVersion: '1.0.0',
      now: () => Date.now(),
      views: () => [{ app: { id: appId, name: appId }, missing: false, installed: { dir: join(pc(name), 'install'), version: 'v1.0.0' } } as unknown as AppView],
      runsNow: async (ids) => new Map(ids.map((id) => [id, false])),
      anyBusy: () => false,
      setLock: () => undefined,
      holdLaunch: () => undefined,
      saveDialog: async () => backup,
      openDialog: async () => backup
    })
  const saved = await engine('from').backup()
  expect(saved).toMatchObject({ ok: true })
  expect(readFileSync(backup, 'utf8')).not.toContain(MARKER)
  const to = engine('to')
  const opened = await to.preview()
  if (!opened.ok) throw new Error(opened.message)
  const [view] = opened.preview.apps
  expect(view.skipped).toEqual([])
  const done = await to.restore(opened.preview.confirmId, [{ appId, rows: view.rows.map((r) => r.id), newerOk: false, closedByOwner: false }])
  expect(done.apps).toMatchObject([{ ok: true, message: null }])
  return Object.fromEntries(stores.map((s) => [s.id, JSON.parse(readFileSync(fileOf('to', s), 'utf8')) as Json]))
}

async function runChild(appId: string, variant: number, restored: boolean): Promise<{ input: Input; child: Child; after: string[] }> {
  const base = join(TMP, `${appId}-${variant}${restored ? '-restored' : ''}`)
  const home = join(base, 'home')
  mkdirSync(home, { recursive: true })
  const input = buildInput(storesOf(appId), variant, base)
  if (restored) input.files = await throughBackup(appId, input.files, base)
  const specFile = join(base, 'spec.json')
  const harness = join(base, 'harness.py')
  writeFileSync(specFile, JSON.stringify(input), 'utf8')
  writeFileSync(harness, HARNESS, 'utf8')
  // The environment is built from nothing: no token, key or other variable of this PC gets in.
  const env: Record<string, string> = {
    SystemRoot: process.env.SystemRoot ?? 'C:\\Windows',
    PATH: process.env.PATH ?? '',
    HOME: home,
    USERPROFILE: home,
    APPDATA: join(home, 'AppData', 'Roaming'),
    LOCALAPPDATA: join(home, 'AppData', 'Local'),
    HF_HOME: join(home, 'hf'),
    TEMP: join(base, 'temp'),
    TMP: join(base, 'temp'),
    PYTHONUTF8: '1',
    PYTHONDONTWRITEBYTECODE: '1'
  }
  mkdirSync(env.TEMP, { recursive: true })
  const run = (): ReturnType<typeof spawnSync> =>
    spawnSync(PYTHON!, ['-I', harness, APPS, base, appId, specFile], { env, encoding: 'utf8', windowsHide: true, timeout: 45000 })
  const r = run()
  const out = String(r.stdout ?? '')
  const at = out.indexOf('RESULT-START')
  const result = at >= 0 ? (JSON.parse(out.slice(at + 'RESULT-START'.length).trim()) as Record<string, unknown>) : null
  const after = listFiles(base).filter((p) => !/[\\/](harness\.py|spec\.json)$/.test(p) && !p.includes(`${join(base, 'temp')}`))
  return { input, child: { status: r.status, stderr: String(r.stderr ?? ''), result }, after }
}

const sameNumber = (a: unknown, b: unknown): boolean =>
  typeof a === 'number' && typeof b === 'number' ? Math.abs(a - b) < 1e-9 : JSON.stringify(a) === JSON.stringify(b)

describe.skipIf(PYTHON === null)('the field table against the apps own loaders (Python)', () => {
  for (const appId of PYTHON_APPS) {
    // Files the test wrote with two sets of values, and files that a backup and a restore made of the second set.
    for (const [variant, restored] of [[0, false], [1, false], [1, true]] as const) {
      it(`${appId} (values ${variant === 0 ? 'one' : 'two'}${restored ? ', restored' : ''}): every value arrives unchanged and no file is moved aside`, async () => {
        const { input, child, after } = await runChild(appId, variant, restored)
        expect(child.status, `${appId} stderr: ${child.stderr.slice(-1500)}`).toBe(0)
        const result = child.result!
        expect(result, child.stderr).not.toBeNull()
        for (const store of storesOf(appId)) {
          const got = result[store.id]
          for (const f of store.fields) {
            const want = input.expect[store.id][f.path.join('.')]
            const have = getAt(got, f.path)
            expect(sameNumber(have, want), `${appId}/${store.id}: ${f.path.join('.')} wanted ${JSON.stringify(want)} got ${JSON.stringify(have)}`).toBe(true)
          }
        }
        // collections: every entry we wrote comes back with its fields unchanged (matched on the first required field)
        const collections = (result.collections ?? {}) as Record<string, Record<string, unknown>[]>
        for (const store of storesOf(appId)) {
          for (const c of store.collections ?? []) {
            const key = c.path.join('.')
            const back = (collections[key] ?? (result[store.id] as Record<string, Record<string, unknown>[]> | undefined)?.[key]) as Record<string, unknown>[]
            expect(Array.isArray(back), `${appId}/${store.id}: collection ${key} is not in the answer`).toBe(true)
            const wanted = input.entries[store.id][key]
            const idPath = c.required[0]
            for (const w of wanted) {
              const found = back.find((e) => getAt(e, idPath) === getAt(w, idPath))
              expect(found, `${appId}/${store.id}/${key}: entry ${String(getAt(w, idPath))} is missing`).toBeDefined()
              for (const f of c.fields) {
                const want = getAt(w, f.path)
                const have = getAt(found, f.path)
                expect(sameNumber(have, want), `${appId}/${store.id}/${key}: ${f.path.join('.')} wanted ${JSON.stringify(want)} got ${JSON.stringify(have)}`).toBe(true)
              }
            }
          }
        }
        // no file was moved aside: the files are exactly the ones that were written, and none has a broken, corrupt or unreadable name
        for (const p of after) expect(p, 'a file was moved aside').not.toMatch(/\.(broken|corrupt|unreadable|bad|old)[-.]|\.bak$|-aside/i)
        expect(JSON.stringify(result)).not.toContain(MARKER)
        if (appId === 'pose-match') expect(result.warnings).toEqual([])
        if (appId === 'model-library') expect(result.status).toBe('ok')
      }, 50000)
    }
  }

})

// ---------- Model Merger: its own function, read without Electron ----------

describe('the field table against the Model Merger loader (TypeScript)', () => {
  const store = SETTINGS_SPEC.find((a) => a.appId === 'model-merger')!.stores[0]

  for (const variant of [0, 1]) {
    it(`gives back every value unchanged (values ${variant === 0 ? 'one' : 'two'})`, () => {
      const input = buildInput([store], variant, TMP)
      const settings = normalizeSettings(input.files[store.id])
      const cpu = input.expect[store.id]['ownServer.device.kind'] === 'cpu'
      for (const f of store.fields) {
        // the app keeps a card number and name only for a graphics card; they travel with the kind and are dropped for the processor
        if (cpu && /^ownServer\.device\.(index|name)$/.test(f.path.join('.'))) continue
        const want = input.expect[store.id][f.path.join('.')]
        const have = getAt(settings, f.path)
        expect(sameNumber(have, want), `${f.path.join('.')} wanted ${JSON.stringify(want)} got ${JSON.stringify(have)}`).toBe(true)
      }
      // extraArgs is kept by the app as it was; it is a named secret of the table, so a backup never carries it
      expect(store.secrets.map((x) => x.join('.'))).toContain('ownServer.extraArgs')
    })
  }
})

// ---------- What cannot be read here ----------

describe('the apps whose loader is not run here', () => {
  it('is every app of the table that has no loader test above, each for a reason that is written down', () => {
    const reasons: Record<string, string> = {
      'image-preparer': 'Qt settings in the Windows registry (the test may not touch the registry)',
      'clip-extractor': 'Qt settings in the Windows registry (the test may not touch the registry)',
      'rulz-image-crawler': 'the loader needs fastapi and PIL',
      'rulz-studio': 'imports the launcher-like @shared alias of its own app, which collides with this one',
      'llm-suite': 'needs zod 4 and the @shared alias of its own app',
      'coding-agent': 'needs zod 4 and the @shared alias of its own app',
      'image-tournament': 'C# (a .NET app)',
      'image-grid': 'C# (a .NET app)'
    }
    const tested = new Set([...PYTHON_APPS, 'model-merger'])
    const left = SETTINGS_SPEC.map((a) => a.appId).filter((id) => !tested.has(id))
    expect(left.sort()).toEqual(Object.keys(reasons).sort())
  })
})
