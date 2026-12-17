// The setup scripts: the text itself, and the bash it contains run for real against fake curl, git, uv and python.
// Nothing here reaches a network, a GPU or a ComfyUI server: the fakes are first on PATH and serve files from a folder.
import { spawn, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { delimiter, dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'
import { loadConstraints, loadManifest, type ManifestPins } from '../src/main/rental/manifest'
import {
  SetupScriptError,
  downloadScript,
  fileId,
  firstFailure,
  installScript,
  installSteps,
  isSetupDone,
  parseLaunchResult,
  parseStatus,
  rootProbeScript,
  setupStatusScript,
  shq,
  startComfyScript,
  stopComfyScript,
  type DownloadItem
} from '../src/main/rental/setupScript'

const RENTALS_DIR = join(dirname(fileURLToPath(import.meta.url)), '..', 'rentals')
const manifest = loadManifest(RENTALS_DIR)
const constraints = loadConstraints(RENTALS_DIR)
const pins: ManifestPins = manifest.pins

// ---------------------------------------------------------------------------------------------------------------------
// Finding a real bash (never the WSL launcher in WindowsApps)
// ---------------------------------------------------------------------------------------------------------------------

function findBash(): string | undefined {
  const fromEnv = process.env.RZ_TEST_BASH
  if (fromEnv && existsSync(fromEnv)) return fromEnv
  if (process.platform === 'win32') {
    const roots = [process.env.ProgramFiles, process.env['ProgramFiles(x86)'], 'C:\\Program Files'].filter((x): x is string => !!x)
    for (const r of roots) for (const rel of ['Git\\bin\\bash.exe', 'Git\\usr\\bin\\bash.exe']) if (existsSync(join(r, rel))) return join(r, rel)
    return undefined
  }
  return spawnSync('bash', ['-c', 'exit 0']).status === 0 ? 'bash' : undefined
}
const BASH = findBash()
/** Directories that hold the Unix tools next to a Git for Windows bash. */
function toolDirs(): string[] {
  if (process.platform !== 'win32' || !BASH) return []
  const git = dirname(dirname(BASH)).replace(/[\\/]usr$/, '')
  return [join(git, 'usr', 'bin'), join(git, 'mingw64', 'bin')].filter(existsSync)
}
const slash = (p: string): string => p.replaceAll('\\', '/')

// ---------------------------------------------------------------------------------------------------------------------
// The fakes
// ---------------------------------------------------------------------------------------------------------------------

const FAKE_CURL = `#!/usr/bin/env bash
# fake curl: reads the link from the -K file, serves files from $FAKE_DIR/serve, logs what it was asked
echo "curl $*" >> "$FAKE_DIR/curl.argv"
cfg=""; out=""; resume=0; url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -K) cfg="$2"; shift 2 ;;
    -o) out="$2"; shift 2 ;;
    -C) resume=1; shift 2 ;;
    --retry|--retry-delay|--connect-timeout|--speed-limit|--speed-time|--max-time) shift 2 ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
if [ -n "$cfg" ]; then
  echo "cfg $(stat -c %a "$cfg")" >> "$FAKE_DIR/curl.argv"
  url=$(sed -n 's/^url = "\\(.*\\)"$/\\1/p' "$cfg")
fi
case "$url" in http://127.0.0.1:*) [ -f "$FAKE_DIR/comfy_up" ] && exit 0; exit 7 ;; esac
key=$(printf '%s' "$url" | sha256sum | cut -c1-16)
src="$FAKE_DIR/serve/$key"
[ -f "$src" ] || exit 22
[ -f "$FAKE_DIR/refuse.$key" ] && exit 22
off=0
if [ "$resume" = 1 ] && [ -f "$out" ]; then off=$(stat -c %s "$out"); else : > "$out"; fi
total=$(stat -c %s "$src")
echo "offset $key $off" >> "$FAKE_DIR/curl.argv"
while [ -f "$FAKE_DIR/slow.$key" ]; do sleep 0.1; done
if [ -f "$FAKE_DIR/break_always.$key" ] || [ -f "$FAKE_DIR/break_once.$key" ]; then
  rm -f "$FAKE_DIR/break_once.$key"
  half=$(( (total - off) / 2 ))
  tail -c +$((off + 1)) "$src" | head -c "$half" >> "$out"
  exit 18
fi
if [ -f "$FAKE_DIR/corrupt_always.$key" ] || [ -f "$FAKE_DIR/corrupt_once.$key" ]; then
  rm -f "$FAKE_DIR/corrupt_once.$key"
  head -c $((total - off)) /dev/zero | tr '\\0' 'x' >> "$out"
  exit 0
fi
tail -c +$((off + 1)) "$src" >> "$out"
exit 0
`

const FAKE_GIT = `#!/usr/bin/env bash
echo "git $*" >> "$FAKE_DIR/git.log"
d=""
if [ "$1" = "-C" ]; then d="$2"; shift 2; fi
case "$1" in
  init) shift; [ "$1" = "-q" ] && shift; mkdir -p "$1/.git"; exit 0 ;;
  fetch)
    if [ -n "$FAKE_GIT_FAIL" ]; then case "$*" in *"$FAKE_GIT_FAIL"*) echo "fatal: unable to access" >&2; exit 128 ;; esac; fi
    echo "\${@: -1}" > "$d/.fetched"; exit 0 ;;
  checkout) cp "$d/.fetched" "$d/COMMIT"; echo numpy > "$d/requirements.txt"; : > "$d/main.py"; exit 0 ;;
esac
exit 0
`

const FAKE_UV = `#!/usr/bin/env bash
echo "uv $*" >> "$FAKE_DIR/uv.log"
if [ "$1" = "venv" ]; then
  d="\${@: -1}"; mkdir -p "$d/bin"; cp "$FAKE_DIR/python.sh" "$d/bin/python"; chmod +x "$d/bin/python"; exit 0
fi
if [ "$1" = "pip" ]; then
  if [ -n "$FAKE_UV_FAIL" ]; then case "$*" in *"$FAKE_UV_FAIL"*) echo "error: could not resolve" >&2; exit 1 ;; esac; fi
  exit 0
fi
exit 0
`

const FAKE_PYTHON = `#!/usr/bin/env bash
echo "python $*" >> "$FAKE_DIR/python.log"
case "$1" in
  -c) [ -f "$FAKE_DIR/nogpu" ] && { echo "no cuda" >&2; exit 1; }; echo "2.15.0+cu132 FakeGPU"; exit 0 ;;
  main.py)
    echo "OMP=$OMP_NUM_THREADS ARGS=$*" >> "$FAKE_DIR/comfy.starts"
    if [ -f "$FAKE_DIR/comfy_crashes" ]; then
      n=$(cat "$FAKE_DIR/comfy_crashes")
      if [ "$n" -gt 0 ]; then echo $((n - 1)) > "$FAKE_DIR/comfy_crashes"; exit 3; fi
    fi
    touch "$FAKE_DIR/comfy_up"
    while true; do sleep 0.2; done ;;
esac
exit 0
`

// ---------------------------------------------------------------------------------------------------------------------
// A rental on this machine: a root folder, the fakes, a way to run scripts
// ---------------------------------------------------------------------------------------------------------------------

interface Run {
  code: number | null
  out: string
  err: string
}

class FakeRental {
  readonly base = mkdtempSync(join(tmpdir(), 'rz-setup-'))
  readonly root = slash(join(this.base, 'root'))
  readonly fake = slash(join(this.base, 'fake'))
  readonly serve = join(this.fake, 'serve')
  readonly extraEnv: Record<string, string> = {}

  constructor() {
    mkdirSync(this.serve, { recursive: true })
    const put = (name: string, text: string): void => {
      writeFileSync(join(this.fake, name), text, { encoding: 'utf8' })
      chmodSync(join(this.fake, name), 0o755)
    }
    put('curl', FAKE_CURL)
    put('git', FAKE_GIT)
    put('uv', FAKE_UV)
    put('python.sh', FAKE_PYTHON)
    // anything else that could reach out: loud and harmless
    for (const n of ['wget', 'ssh', 'scp', 'vastai', 'nvidia-smi']) put(n, `#!/usr/bin/env bash\necho "${n} was called: $*" >> "$FAKE_DIR/forbidden.log"\nexit 99\n`)
  }

  /** Git Bash puts its own tools ahead of PATH, so the fakes are put in front inside the script. If a real curl, git or
   *  uv would still win, the script stops before it does anything. */
  private guard(script: string): string {
    return [
      'FD=$(cd "$FAKE_DIR" && pwd); export PATH="$FD:$PATH"',
      'for t in curl git uv wget ssh vastai; do [ "$(command -v $t)" = "$FD/$t" ] || { echo "TEST SETUP: the real $t would run" >&2; exit 97; }; done',
      script
    ].join('\n')
  }

  env(): NodeJS.ProcessEnv {
    return {
      ...process.env,
      PATH: [this.fake, ...toolDirs(), process.env.PATH ?? ''].join(delimiter),
      FAKE_DIR: this.fake,
      RZ_ROOT: this.root,
      RZ_BEAT_SECS: '1',
      RZ_RESTART_DELAY: '0',
      ...this.extraEnv
    }
  }

  /** Sends the script text to `bash -s` on stdin, like ssh does. */
  run(script: string, extra: Record<string, string> = {}, timeoutMs = 90_000): Promise<Run> {
    return new Promise((resolve, reject) => {
      const p = spawn(BASH!, ['-s'], { env: { ...this.env(), ...extra }, stdio: ['pipe', 'pipe', 'pipe'] })
      let out = ''
      let err = ''
      p.stdout.on('data', (d: Buffer) => (out += d.toString()))
      p.stderr.on('data', (d: Buffer) => (err += d.toString()))
      const t = setTimeout(() => {
        p.kill()
        reject(new Error(`script timed out\n${out}\n${err}`))
      }, timeoutMs)
      p.on('close', (code) => {
        clearTimeout(t)
        resolve({ code, out, err })
      })
      p.stdin.end(this.guard(script))
    })
  }

  path(...p: string[]): string {
    return join(this.root, ...p)
  }
  fakeFile(name: string): string {
    return join(this.fake, name)
  }
  flag(name: string, on = true): void {
    if (on) writeFileSync(this.fakeFile(name), '1')
    else rmSync(this.fakeFile(name), { force: true })
  }
  log(name: string): string[] {
    return existsSync(this.fakeFile(name)) ? readFileSync(this.fakeFile(name), 'utf8').split('\n').filter(Boolean) : []
  }

  /** Puts a file where the fake curl will find it for this link; returns the flag key. */
  offer(url: string, content: Buffer): string {
    const key = createHash('sha256').update(url).digest('hex').slice(0, 16)
    writeFileSync(join(this.serve, key), content)
    return key
  }

  /** Waits until no worker holds the named lock. */
  async idle(name: string, ms = 240_000): Promise<void> {
    const dir = this.path('lock', name)
    const end = Date.now() + ms
    while (existsSync(dir)) {
      if (Date.now() > end) throw new Error(`the ${name} worker is still running\n${this.logText()}`)
      await new Promise((r) => setTimeout(r, 100))
    }
  }

  async waitFor(what: () => boolean, ms = 60_000): Promise<void> {
    const end = Date.now() + ms
    while (!what()) {
      if (Date.now() > end) throw new Error(`timed out waiting\n${this.logText()}`)
      await new Promise((r) => setTimeout(r, 100))
    }
  }

  async status(steps = installSteps(pins, constraints), files: DownloadItem[] = []) {
    const r = await this.run(setupStatusScript(steps, files))
    expect(r.code, r.err).toBe(0)
    return parseStatus(r.out)
  }

  logText(): string {
    const dir = this.path('log')
    if (!existsSync(dir)) return ''
    return readdirSync(dir).map((f) => `--- ${f}\n${readFileSync(join(dir, f), 'utf8')}`).join('\n')
  }

  /** Every file under the root, as text, for searching. */
  allText(): string {
    const parts: string[] = []
    const walk = (d: string): void => {
      for (const n of readdirSync(d)) {
        const p = join(d, n)
        const s = statSync(p)
        if (s.isDirectory()) walk(p)
        else if (s.size < 200_000) parts.push(readFileSync(p, 'utf8'))
      }
    }
    if (existsSync(this.root)) walk(this.root)
    return parts.join('\n')
  }

  async cleanup(): Promise<void> {
    if (BASH && existsSync(this.path('lock'))) {
      // stop anything still running: the workers are told to end through their lock files
      await this.run('for d in "$RZ_ROOT"/lock/*/; do p=$(cat "$d/pid" 2>/dev/null); [ -n "$p" ] && kill "$p" 2>/dev/null; done; for p in $(cat "$RZ_ROOT"/state/comfy.pid 2>/dev/null); do kill "$p" 2>/dev/null; done; sleep 0.5', {}, 20_000).catch(() => undefined)
    }
    try {
      rmSync(this.base, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
    } catch {
      // a worker may still hold a file for a moment; the folder is in the system's temp folder
    }
  }
}

const content = (n: number, seed: number): Buffer => {
  const b = Buffer.alloc(n)
  for (let i = 0; i < n; i++) b[i] = (i * 31 + seed * 17 + (i >> 8)) & 255
  return b
}
const sha256 = (b: Buffer): string => createHash('sha256').update(b).digest('hex')

// ---------------------------------------------------------------------------------------------------------------------
// Text only
// ---------------------------------------------------------------------------------------------------------------------

describe('script text', () => {
  const items: DownloadItem[] = [
    { folder: 'diffusion_models', name: 'krea2/a.safetensors', url: 'https://huggingface.co/Comfy-Org/Krea-2/resolve/588feaf955b08b9ac4723eeb751752ab045dba71/a.safetensors', size: 1000, sha256: 'a'.repeat(64) },
    { folder: 'vae', name: 'b.safetensors', url: 'https://cas-bridge.xethub.hf.co/signed/b?X-Amz-Signature=SECRETSIG123&x=1', size: 2000, sha256: 'b'.repeat(64) }
  ]

  it('shq single-quotes every value, including a quote inside it', () => {
    expect(shq('plain')).toBe("'plain'")
    expect(shq("it's")).toBe("'it'\\''s'")
    expect(shq('a b; rm -rf /')).toBe("'a b; rm -rf /'")
    expect(() => shq('a\0b')).toThrow(SetupScriptError)
  })

  it('install steps keep a chain of keys: a change in one step changes it and every step after it', () => {
    const a = installSteps(pins, constraints)
    expect(a.map((s) => s.name)).toEqual(['venv', 'comfyui', 'pack-ComfyUI-RulZnodes', 'pack-was-node-suite-comfyui', 'pack-ComfyUI-Inpaint-CropAndStitch', 'torch', 'requirements', 'check'])
    const moved = installSteps({ ...pins, comfyui: { ...pins.comfyui, commit: 'e'.repeat(40) } }, constraints)
    expect(moved[0].key).toBe(a[0].key)
    for (let i = 1; i < a.length; i++) expect(moved[i].key, a[i].name).not.toBe(a[i].key)
    const newReqs = installSteps(pins, `${constraints}extra-package==1.0\n`)
    for (let i = 0; i < 6; i++) expect(newReqs[i].key, a[i].name).toBe(a[i].key)
    expect(newReqs[6].key).not.toBe(a[6].key)
    expect(new Set(a.map((s) => s.key)).size).toBe(a.length)
  })

  it('refuses pins and constraints that are not plain', () => {
    expect(() => installScript({ ...pins, comfyui: { ...pins.comfyui, commit: 'main; id' } }, constraints)).toThrow(/commit/)
    expect(() => installScript({ ...pins, image: "x'; id #" }, constraints)).toThrow(/image/)
    expect(() => installScript(pins, `${constraints}numpy @ file:///tmp/x\n`)).toThrow(/name==version/)
    expect(() => installScript(pins, `${constraints}$(id)==1\n`)).toThrow(/name==version/)
  })

  it('refuses download items that are not plain', () => {
    const bad = (change: Partial<DownloadItem>): (() => string) => () => downloadScript([{ ...items[0], ...change }])
    expect(bad({ url: 'http://huggingface.co/x' })).toThrow(/https/)
    expect(bad({ url: 'https://evil.example/x' })).toThrow(/Hugging Face/)
    expect(bad({ url: 'https://huggingface.co.evil.example/x' })).toThrow(/Hugging Face/)
    expect(bad({ url: 'https://huggingface.co/x"; id #' })).toThrow(/plain https/)
    expect(bad({ url: 'https://huggingface.co/x y' })).toThrow(/plain https/)
    expect(bad({ url: 'https://huggingface.co/x\nurl = "https://evil.example"' })).toThrow(/plain https/)
    expect(bad({ url: 'https://huggingface.co/x`id`' })).toThrow(/plain https/)
    expect(bad({ name: '../x.safetensors' })).toThrow(/relative path/)
    expect(bad({ name: '/etc/x' })).toThrow(/relative path/)
    expect(bad({ folder: 'etc' })).toThrow(/folder/)
    expect(bad({ sha256: 'z'.repeat(64) })).toThrow(/checksum/)
    expect(bad({ size: 0 })).toThrow(/size/)
    expect(() => downloadScript([])).toThrow(/no files/)
    expect(() => downloadScript([items[0], items[0]])).toThrow(/twice/)
    expect(() => downloadScript(items, { parallel: 0 })).toThrow(/parallel/)
  })

  it('puts each link only in a curl config here-document, never on a command line', () => {
    const text = downloadScript(items)
    const lines = text.split('\n')
    for (const it of items) {
      const hits = lines.filter((l) => l.includes(it.url))
      expect(hits, it.name).toEqual([`url = "${it.url}"`])
    }
    // the worker file and the list carry no link at all
    expect(text.split('SECRETSIG123').length - 1).toBe(1)
    expect(text).toContain('-K "$cfg"')
    expect(text).not.toMatch(/curl[^\n]*https:/)
  })

  it('the download worker checks size and SHA-256 before the rename and resumes with -C -', () => {
    const text = downloadScript(items)
    expect(text).toContain('-C -')
    expect(text).toContain('sha256sum')
    expect(text.indexOf('x=$(sha256sum "$part"')).toBeLessThan(text.indexOf('mv -f "$part" "$dest"'))
    expect(text).toContain('PARALLEL=4')
  })

  it('the ComfyUI script listens on 127.0.0.1 with the E1 flags and reads the CPU quota', () => {
    const text = startComfyScript()
    for (const s of ['--listen 127.0.0.1', '--port "$PORT"', '--models-directory "$R/models"', '--use-ck-attention', '--disable-auto-launch', 'OMP_NUM_THREADS', '/sys/fs/cgroup/cpu.max', 'PORT=8188']) expect(text).toContain(s)
    expect(text).not.toContain('0.0.0.0')
    expect(() => startComfyScript({ port: 80 })).toThrow(/port/)
    expect(() => startComfyScript({ port: 8188.5 })).toThrow(/port/)
    expect(() => startComfyScript({ waitSeconds: -1 })).toThrow(/wait/)
    expect(startComfyScript({ waitSeconds: 0 })).not.toContain('system_stats')
  })

  it('the root is /workspace/rulz-studio, or /root/rulz-studio without /workspace', () => {
    const text = rootProbeScript()
    expect(text).toContain('R=/workspace/rulz-studio')
    expect(text).toContain('R=/root/rulz-studio')
    expect(text).toContain('RZ_ROOT')
  })

  it('everything the installation downloads has a time limit', () => {
    const lines = installScript(pins, constraints).split('\n').filter((l) => /\b(uv (venv|pip)|git -C "\$t" fetch)\b/.test(l))
    expect(lines).toHaveLength(4)
    for (const l of lines) expect(l).toMatch(/^\s*timeout -k 10 \d+ /)
  })

  it('every script is valid bash', () => {
    if (!BASH) return
    const scripts = [installScript(pins, constraints), downloadScript(items), startComfyScript(), stopComfyScript(), setupStatusScript(installSteps(pins, constraints), items), rootProbeScript()]
    for (const s of scripts) {
      const r = spawnSync(BASH, ['-n', '-s'], { input: s, env: { ...process.env, PATH: [...toolDirs(), process.env.PATH ?? ''].join(delimiter) }, encoding: 'utf8' })
      expect(r.stderr).toBe('')
      expect(r.status).toBe(0)
    }
  })
})

describe('parseStatus and parseLaunchResult', () => {
  const sample = [
    'Welcome to the rental',
    'RZS\tstep\tvenv\tdone\t',
    'RZS\tstep\ttorch\tfailed\tCould not install PyTorch.',
    'RZS\tstep\tcheck\twaiting\t',
    'RZS\tfile\tdiffusion_models\tkrea2/a.safetensors\trunning\t500\t1000\t',
    'RZS\tfile\tvae\tb.safetensors\tfailed\t0\t2000\tThe download timed out.',
    'RZS\tfile\tvae\tc.safetensors\tdone\t5\t5\t',
    'RZS\tfile\tvae\td.safetensors\twaiting\t0\t7\t',
    'RZS\tworker\tinstall\t1',
    'RZS\tworker\tdownload\t0',
    'RZS\tworker\tcomfy\t1',
    'RZS\tcomfy-gaveup\tComfyUI stopped 6 times.',
    'RZS\tbusy\t42',
    'RZS\tdisk\t123456',
    'RZS\tend'
  ].join('\r\n')

  it('reads every kind of line, per step and per file', () => {
    const st = parseStatus(sample)
    expect(st.complete).toBe(true)
    expect(st.steps).toEqual([
      { name: 'venv', state: 'done' },
      { name: 'torch', state: 'failed', reason: 'Could not install PyTorch.' },
      { name: 'check', state: 'waiting' }
    ])
    expect(st.files).toEqual([
      { folder: 'diffusion_models', name: 'krea2/a.safetensors', state: 'running', bytes: 500, size: 1000 },
      { folder: 'vae', name: 'b.safetensors', state: 'failed', bytes: 0, size: 2000, reason: 'The download timed out.' },
      { folder: 'vae', name: 'c.safetensors', state: 'done', bytes: 5, size: 5 },
      { folder: 'vae', name: 'd.safetensors', state: 'waiting', bytes: 0, size: 7 }
    ])
    expect(st).toMatchObject({ installRunning: true, downloadRunning: false, comfyRunning: true, comfyGaveUp: 'ComfyUI stopped 6 times.', busyAgeSeconds: 42, diskFreeBytes: 123456 })
    expect(isSetupDone(st)).toBe(false)
    expect(firstFailure(st)).toBe('Could not install PyTorch.')
  })

  it('says when the output was cut short', () => {
    const st = parseStatus(sample.split('RZS\tbusy')[0])
    expect(st.complete).toBe(false)
    expect(isSetupDone(st)).toBe(false)
    expect(parseStatus('').steps).toEqual([])
    expect(parseStatus('RZS\tbusy\t-1\nRZS\tend').busyAgeSeconds).toBeNull()
  })

  it('a failed file is the first failure when no step failed', () => {
    const st = parseStatus('RZS\tfile\tvae\tb.safetensors\tfailed\t0\t2\tThe download timed out.\nRZS\tend')
    expect(firstFailure(st)).toBe('b.safetensors: The download timed out.')
  })

  it('reads the last RZ_RESULT line', () => {
    expect(parseLaunchResult('x\nRZ_RESULT started\n')).toEqual({ result: 'started', detail: '' })
    expect(parseLaunchResult('RZ_RESULT started\nRZ_RESULT up 12\n')).toEqual({ result: 'up', detail: '12' })
    expect(parseLaunchResult('RZ_RESULT not-up ComfyUI stopped.\r\n')).toEqual({ result: 'not-up', detail: 'ComfyUI stopped.' })
    expect(parseLaunchResult('nothing')).toBeUndefined()
  })

  it('file ids are stable and differ by folder and name', () => {
    expect(fileId('vae', 'a')).toMatch(/^[0-9a-f]{16}$/)
    expect(fileId('vae', 'a')).toBe(fileId('vae', 'a'))
    expect(fileId('vae', 'a')).not.toBe(fileId('loras', 'a'))
    expect(fileId('vae', 'a/b')).not.toBe(fileId('vae', 'a__b'))
  })
})

// ---------------------------------------------------------------------------------------------------------------------
// The bash, run for real against the fakes
// ---------------------------------------------------------------------------------------------------------------------

describe.skipIf(!BASH)('the scripts run against fakes', () => {
  let rental: FakeRental
  beforeEach(() => {
    rental = new FakeRental()
  })
  afterEach(async () => {
    await rental.cleanup()
  })

  // A Windows machine pays for every process the scripts start, so these runs are slow there.
  const LONG = 300_000

  describe('install', () => {
    it('runs every step in order with the pins, then a second run does nothing again', async () => {
      const r1 = await rental.run(installScript(pins, constraints))
      expect(r1.code, r1.err).toBe(0)
      expect(parseLaunchResult(r1.out)?.result).toBe('started')
      await rental.idle('install')

      const st = await rental.status()
      expect(st.steps.map((s) => `${s.name}:${s.state}`)).toEqual(installSteps(pins, constraints).map((s) => `${s.name}:done`))
      expect(isSetupDone(st)).toBe(true)
      expect(st.installRunning).toBe(false)

      // what was run: ComfyUI and the three packs at their commits, then PyTorch at its pins from the cu132 index
      const git = rental.log('git.log').filter((l) => l.includes(' fetch '))
      expect(git.map((l) => l.split(' ').slice(-2).join(' '))).toEqual([
        'https://github.com/speedyrulz/ComfyUI c39f2c1664df498d8ee0a45b708d8168b9424e74',
        'https://github.com/speedyrulz/ComfyUI-RulZnodes f7a675b37a7b8d8bc4e2095f2b3702f97db4efae',
        'https://github.com/WASasquatch/was-node-suite-comfyui 9b3d8a791059796bc8d1f21b446e37f33e1d28bf',
        'https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch 6005efc02f7745649118edd89cdd084c2b9bd3ae'
      ])
      expect(readFileSync(rental.path('ComfyUI', 'COMMIT'), 'utf8').trim()).toBe(pins.comfyui.commit)
      expect(existsSync(rental.path('ComfyUI', 'custom_nodes', 'ComfyUI-RulZnodes', 'requirements.txt'))).toBe(true)
      const uv = rental.log('uv.log')
      expect(uv[0]).toBe(`uv venv -q --python 3.12 --seed ${rental.root}/venv`)
      expect(uv[1]).toContain('pip install -q --python')
      expect(uv[1]).toContain('torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cu132')
      expect(uv[2]).toContain('-r requirements.txt -r custom_nodes/ComfyUI-RulZnodes/requirements.txt -c')
      expect(uv[2]).not.toContain('was-node-suite')
      expect(readFileSync(rental.path('install', 'constraints.txt'), 'utf8')).toBe(constraints)
      expect(rental.log('python.log')[0]).toContain('-c import sys, torch')
      // the watchdog's file
      expect(existsSync(rental.path('busy'))).toBe(true)

      const before = { git: rental.log('git.log').length, uv: rental.log('uv.log').length, py: rental.log('python.log').length }
      const r2 = await rental.run(installScript(pins, constraints))
      expect(parseLaunchResult(r2.out)?.result).toBe('started')
      await rental.idle('install')
      expect({ git: rental.log('git.log').length, uv: rental.log('uv.log').length, py: rental.log('python.log').length }).toEqual(before)
      expect(isSetupDone(await rental.status())).toBe(true)
      expect(rental.logText()).toContain('venv: already done')
    }, LONG)

    it('stops at the step that fails, says why in plain words, and resumes from there', async () => {
      rental.extraEnv.FAKE_UV_FAIL = 'torch=='
      await rental.run(installScript(pins, constraints))
      await rental.idle('install')
      let st = await rental.status()
      const by = (n: string) => st.steps.find((s) => s.name === n)!
      expect(by('venv').state).toBe('done')
      expect(by('comfyui').state).toBe('done')
      expect(by('torch')).toEqual({ name: 'torch', state: 'failed', reason: 'Could not install PyTorch.' })
      expect(by('requirements').state).toBe('waiting')
      expect(by('check').state).toBe('waiting')
      expect(firstFailure(st)).toBe('Could not install PyTorch.')
      expect(isSetupDone(st)).toBe(false)
      const gitCalls = rental.log('git.log').length

      delete rental.extraEnv.FAKE_UV_FAIL
      await rental.run(installScript(pins, constraints))
      await rental.idle('install')
      st = await rental.status()
      expect(isSetupDone(st)).toBe(true)
      expect(rental.log('git.log').length).toBe(gitCalls) // ComfyUI and the packs were not fetched again
      expect(rental.log('uv.log').filter((l) => l.startsWith('uv venv'))).toHaveLength(1)
    }, LONG)

    it('names the pack that could not be downloaded', async () => {
      rental.extraEnv.FAKE_GIT_FAIL = 'was-node-suite-comfyui'
      await rental.run(installScript(pins, constraints))
      await rental.idle('install')
      const st = await rental.status()
      expect(st.steps.find((s) => s.name === 'pack-was-node-suite-comfyui')).toEqual({ name: 'pack-was-node-suite-comfyui', state: 'failed', reason: 'Could not download was-node-suite-comfyui from GitHub.' })
      expect(st.steps.find((s) => s.name === 'pack-ComfyUI-Inpaint-CropAndStitch')?.state).toBe('waiting')
      expect(existsSync(rental.path('ComfyUI', 'custom_nodes', 'was-node-suite-comfyui'))).toBe(false) // no half-finished folder
    }, LONG)

    it('fails the last step when PyTorch cannot see the card', async () => {
      rental.flag('nogpu')
      await rental.run(installScript(pins, constraints))
      await rental.idle('install')
      const st = await rental.status()
      expect(st.steps.find((s) => s.name === 'check')).toEqual({ name: 'check', state: 'failed', reason: 'PyTorch cannot see the graphics card on this rental.' })
      expect(st.steps.filter((s) => s.state === 'done')).toHaveLength(st.steps.length - 1)
    }, LONG)

    it('does the changed steps again when a pin moves', async () => {
      await rental.run(installScript(pins, constraints))
      await rental.idle('install')
      const moved: ManifestPins = { ...pins, comfyui: { ...pins.comfyui, commit: 'e'.repeat(40) } }
      const stale = await rental.status(installSteps(moved, constraints))
      expect(stale.steps.map((s) => s.state)).toEqual(['done', 'waiting', 'waiting', 'waiting', 'waiting', 'waiting', 'waiting', 'waiting'])
      await rental.run(installScript(moved, constraints))
      await rental.idle('install')
      expect(isSetupDone(await rental.status(installSteps(moved, constraints)))).toBe(true)
      expect(readFileSync(rental.path('ComfyUI', 'COMMIT'), 'utf8').trim()).toBe('e'.repeat(40))
      expect(rental.log('uv.log').filter((l) => l.startsWith('uv venv'))).toHaveLength(1)
    }, LONG)

    it('a worker that does not start leaves the links of a running download alone; a failed download removes them', async () => {
      const link = rental.path('secret', 'x.curl')
      // a worker that never says it is ready
      const launch = (name: string): string =>
        `${rootProbeScript()}
mkdir -p "$R/secret" "$R/bin" "$R/log"; echo x > "$R/secret/x.curl"
echo 'sleep 60' > "$R/bin/stuck.sh"
rz_begin ${name} && rz_launch ${name} "$R/bin/stuck.sh" "$R/log/stuck.log"`
      expect(parseLaunchResult((await rental.run(launch('install'))).out)?.result).toBe('failed-to-start')
      expect(existsSync(link)).toBe(true)
      expect(parseLaunchResult((await rental.run(launch('download'))).out)?.result).toBe('failed-to-start')
      expect(existsSync(link)).toBe(false)
    }, LONG)

    it('two copies sent at once start one worker', async () => {
      const results = await Promise.all([rental.run(installScript(pins, constraints)), rental.run(installScript(pins, constraints))])
      const names = results.map((r) => parseLaunchResult(r.out)?.result).sort()
      expect(names).toEqual(['already-running', 'started'])
      await rental.idle('install')
      expect(isSetupDone(await rental.status())).toBe(true)
      expect(rental.log('uv.log').filter((l) => l.startsWith('uv venv'))).toHaveLength(1)
      expect(rental.log('git.log').filter((l) => l.includes(' fetch '))).toHaveLength(4)
    }, LONG)
  })

  describe('downloads', () => {
    const SIGNED = 'https://cas-bridge.xethub.hf.co/signed/ideogram?X-Amz-Signature=SECRETSIG123&Expires=99'
    const A = content(40_000, 1)
    const B = content(30_001, 2)
    const C = content(5_000, 3)
    const D = content(12_345, 4)
    const mk = (folder: string, name: string, url: string, data: Buffer): DownloadItem => ({ folder, name, url, size: data.length, sha256: sha256(data) })
    const itemA = mk('diffusion_models', 'krea2/a.safetensors', 'https://huggingface.co/Comfy-Org/Krea-2/resolve/588feaf955b08b9ac4723eeb751752ab045dba71/a.safetensors', A)
    const itemB = mk('vae', 'b.safetensors', 'https://huggingface.co/Comfy-Org/Krea-2/resolve/588feaf955b08b9ac4723eeb751752ab045dba71/b.safetensors', B)
    const itemC = mk('text_encoders', 'c.safetensors', SIGNED, C) // a gated file: a signed link
    const itemD = mk('loras', 'h3video/d.safetensors', 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/d.safetensors', D)
    const all = [itemA, itemB, itemC, itemD]
    const keys: Record<string, string> = {}
    beforeEach(() => {
      keys.A = rental.offer(itemA.url, A)
      keys.B = rental.offer(itemB.url, B)
      keys.C = rental.offer(itemC.url, C)
      keys.D = rental.offer(itemD.url, D)
    })
    const dest = (it: DownloadItem): string => rental.path('models', it.folder, it.name)
    const send = async (items: DownloadItem[] = all) => {
      const r = await rental.run(downloadScript(items))
      expect(r.code, r.err).toBe(0)
      return parseLaunchResult(r.out)?.result
    }

    it('downloads every file to its folder and subfolder, 4 at a time, and checks them', async () => {
      expect(await send()).toBe('started')
      await rental.idle('download')
      const st = await rental.status(installSteps(pins, constraints), all)
      expect(st.files.map((f) => `${f.name}:${f.state}:${f.bytes}/${f.size}`)).toEqual(all.map((it) => `${it.name}:done:${it.size}/${it.size}`))
      expect(readFileSync(dest(itemA)).equals(A)).toBe(true)
      expect(readFileSync(dest(itemB)).equals(B)).toBe(true)
      expect(readFileSync(dest(itemC)).equals(C)).toBe(true)
      expect(readFileSync(dest(itemD)).equals(D)).toBe(true)
      expect(existsSync(`${dest(itemA)}.part`)).toBe(false)
      expect(st.downloadRunning).toBe(false)
      expect(existsSync(rental.path('busy'))).toBe(true)
      expect(rental.log('curl.argv').filter((l) => l.startsWith('curl ')).every((l) => l.includes('-C -') && l.includes('-K '))).toBe(true)
    }, LONG)

    it('keeps a signed link out of every command line, log and file, and deletes its config file', async () => {
      await send()
      await rental.idle('download')
      const argv = rental.log('curl.argv').join('\n')
      expect(argv).not.toContain('SECRETSIG123')
      expect(argv).not.toContain('https://')
      if (process.platform !== 'win32') expect(argv).toContain('cfg 600') // a mode-600 file (Windows keeps no modes)
      expect(rental.allText()).not.toContain('SECRETSIG123')
      expect(readdirSync(rental.path('secret'))).toEqual([])
    }, LONG)

    it('removes the config files of files it never got to when a download fails', async () => {
      rental.flag(`refuse.${keys.C}`)
      await send()
      await rental.idle('download')
      expect(readdirSync(rental.path('secret'))).toEqual([])
      expect(rental.allText()).not.toContain('SECRETSIG123')
    }, LONG)

    it('a second run skips what is done: no curl at all', async () => {
      await send()
      await rental.idle('download')
      const calls = rental.log('curl.argv').length
      expect(await send()).toBe('started')
      await rental.idle('download')
      expect(rental.log('curl.argv').length).toBe(calls)
      expect(rental.logText()).toContain('already done')
    }, LONG)

    it('resumes with -C - after the connection drops, in the same run', async () => {
      rental.flag(`break_once.${keys.A}`)
      await send([itemA])
      await rental.idle('download')
      const offsets = rental.log('curl.argv').filter((l) => l.startsWith(`offset ${keys.A}`)).map((l) => Number(l.split(' ')[2]))
      expect(offsets).toHaveLength(2)
      expect(offsets[0]).toBe(0)
      expect(offsets[1]).toBe(Math.floor(A.length / 2))
      expect(readFileSync(dest(itemA)).equals(A)).toBe(true)
    }, LONG)

    it('keeps the .part when it gives up and carries on from it in the next run', async () => {
      rental.flag(`break_always.${keys.A}`)
      await send([itemA])
      await rental.idle('download')
      let st = await rental.status(installSteps(pins, constraints), [itemA])
      expect(st.files[0].state).toBe('failed')
      expect(st.files[0].reason).toBe('The connection dropped too often during the download.')
      expect(st.files[0].bytes).toBeGreaterThan(A.length / 2)
      expect(existsSync(dest(itemA))).toBe(false)
      const kept = statSync(`${dest(itemA)}.part`).size
      expect(kept).toBeLessThan(A.length)

      rental.flag(`break_always.${keys.A}`, false)
      const callsBefore = rental.log('curl.argv').filter((l) => l.startsWith(`offset ${keys.A}`)).length
      await send([itemA])
      await rental.idle('download')
      const offsets = rental.log('curl.argv').filter((l) => l.startsWith(`offset ${keys.A}`)).map((l) => Number(l.split(' ')[2]))
      expect(offsets[callsBefore]).toBe(kept) // the first call of the new run resumed where the old one stopped
      st = await rental.status(installSteps(pins, constraints), [itemA])
      expect(st.files[0].state).toBe('done')
      expect(readFileSync(dest(itemA)).equals(A)).toBe(true)
    }, LONG)

    it('deletes a .part with the wrong hash and fetches the file again, once', async () => {
      rental.flag(`corrupt_once.${keys.B}`)
      await send([itemB])
      await rental.idle('download')
      const offsets = rental.log('curl.argv').filter((l) => l.startsWith(`offset ${keys.B}`)).map((l) => Number(l.split(' ')[2]))
      expect(offsets).toEqual([0, 0]) // the second fetch started from nothing
      expect(readFileSync(dest(itemB)).equals(B)).toBe(true)
      expect(existsSync(`${dest(itemB)}.part`)).toBe(false)
      expect(rental.logText()).toContain('wrong checksum on try 1')
    }, LONG)

    it('fails with a plain reason when the hash is wrong twice, and leaves no file under the real name', async () => {
      rental.flag(`corrupt_always.${keys.B}`)
      await send([itemB])
      await rental.idle('download')
      const st = await rental.status(installSteps(pins, constraints), [itemB])
      expect(st.files[0]).toMatchObject({ state: 'failed', reason: 'The file did not match its expected checksum after two tries.' })
      expect(existsSync(dest(itemB))).toBe(false)
      expect(existsSync(`${dest(itemB)}.part`)).toBe(false)
      expect(rental.log('curl.argv').filter((l) => l.startsWith(`offset ${keys.B}`))).toHaveLength(2)
      expect(firstFailure(st)).toContain('did not match')
    }, LONG)

    it('says why when the server refuses a link, and tries again on the next run', async () => {
      rental.flag(`refuse.${keys.C}`)
      await send([itemC, itemD])
      await rental.idle('download')
      let st = await rental.status(installSteps(pins, constraints), [itemC, itemD])
      expect(st.files.find((f) => f.name === 'c.safetensors')).toMatchObject({ state: 'failed', reason: 'The model server refused the download. The link may have expired, or the file needs a licence click.' })
      expect(st.files.find((f) => f.name === 'h3video/d.safetensors')?.state).toBe('done') // the others carry on
      rental.flag(`refuse.${keys.C}`, false)
      await send([itemC, itemD])
      await rental.idle('download')
      st = await rental.status(installSteps(pins, constraints), [itemC, itemD])
      expect(st.files.every((f) => f.state === 'done')).toBe(true)
      expect(readFileSync(dest(itemC)).equals(C)).toBe(true)
    }, LONG)

    it('checks a file that is already there by hand: right bytes are kept, wrong bytes are replaced', async () => {
      mkdirSync(join(rental.root, 'models', 'vae'), { recursive: true })
      mkdirSync(join(rental.root, 'models', 'diffusion_models', 'krea2'), { recursive: true })
      writeFileSync(dest(itemB), B) // right
      writeFileSync(dest(itemA), Buffer.alloc(A.length, 7)) // right size, wrong bytes
      await send([itemA, itemB])
      await rental.idle('download')
      const asked = rental.log('curl.argv').filter((l) => l.startsWith('offset '))
      expect(asked.map((l) => l.split(' ')[1])).toEqual([keys.A]) // only A was fetched
      expect(readFileSync(dest(itemA)).equals(A)).toBe(true)
      expect(readFileSync(dest(itemB)).equals(B)).toBe(true)
    }, LONG)

    it('a second copy sent while the first runs changes nothing, and nothing is corrupted', async () => {
      rental.flag(`slow.${keys.A}`)
      expect(await send([itemA, itemB])).toBe('started')
      await rental.waitFor(() => rental.log('curl.argv').some((l) => l.startsWith(`offset ${keys.A}`)))
      const st = await rental.status(installSteps(pins, constraints), [itemA, itemB])
      expect(st.downloadRunning).toBe(true)
      expect(st.files.find((f) => f.name === 'krea2/a.safetensors')?.state).toBe('running')
      expect(st.busyAgeSeconds).not.toBeNull()
      expect(st.busyAgeSeconds!).toBeLessThan(10)
      expect(await send([itemA, itemB])).toBe('already-running')
      expect(await send([itemA, itemB])).toBe('already-running')
      rental.flag(`slow.${keys.A}`, false)
      await rental.idle('download')
      expect(rental.log('curl.argv').filter((l) => l.startsWith(`offset ${keys.A}`))).toHaveLength(1)
      expect(readFileSync(dest(itemA)).equals(A)).toBe(true)
      expect(readFileSync(dest(itemB)).equals(B)).toBe(true)
    }, LONG)

    it('two copies sent at once start one worker', async () => {
      rental.flag(`slow.${keys.A}`)
      const results = await Promise.all([rental.run(downloadScript([itemA, itemB])), rental.run(downloadScript([itemA, itemB]))])
      expect(results.map((r) => parseLaunchResult(r.out)?.result).sort()).toEqual(['already-running', 'started'])
      rental.flag(`slow.${keys.A}`, false)
      await rental.idle('download')
      expect(rental.log('curl.argv').filter((l) => l.startsWith(`offset ${keys.A}`))).toHaveLength(1)
      expect(readFileSync(dest(itemA)).equals(A)).toBe(true)
    }, LONG)

    it('keeps touching busy while it runs', async () => {
      rental.flag(`slow.${keys.A}`)
      await send([itemA])
      await rental.waitFor(() => existsSync(rental.path('busy')))
      const t1 = statSync(rental.path('busy')).mtimeMs
      await rental.waitFor(() => statSync(rental.path('busy')).mtimeMs > t1, 15_000)
      rental.flag(`slow.${keys.A}`, false)
      await rental.idle('download')
    }, LONG)

    it('takes over the lock of a worker that died', async () => {
      mkdirSync(rental.path('lock', 'download'), { recursive: true })
      writeFileSync(rental.path('lock', 'download', 'pid'), '999999\n')
      writeFileSync(rental.path('lock', 'download', 'beat'), '')
      expect(await send([itemD])).toBe('started')
      await rental.idle('download')
      expect(readFileSync(dest(itemD)).equals(D)).toBe(true)
    }, LONG)

    it('reports waiting for files not started, and the bytes of a partial one', async () => {
      mkdirSync(join(rental.root, 'models', 'vae'), { recursive: true })
      writeFileSync(`${dest(itemB)}.part`, B.subarray(0, 100))
      const st = await rental.status(installSteps(pins, constraints), [itemB, itemC])
      expect(st.files).toEqual([
        { folder: 'vae', name: 'b.safetensors', state: 'waiting', bytes: 100, size: B.length },
        { folder: 'text_encoders', name: 'c.safetensors', state: 'waiting', bytes: 0, size: C.length }
      ])
      expect(st.steps.every((s) => s.state === 'waiting')).toBe(true)
      expect(st.complete).toBe(true)
      expect(st.diskFreeBytes).toBeGreaterThan(0)
      expect(st.busyAgeSeconds).toBeNull()
    })
  })

  describe('ComfyUI', () => {
    // One finished install, made once and copied into each test's rental.
    let template: FakeRental
    beforeAll(async () => {
      template = new FakeRental()
      const r = await template.run(installScript(pins, constraints))
      expect(parseLaunchResult(r.out)?.result).toBe('started')
      await template.idle('install', 380_000)
      expect(isSetupDone(await template.status())).toBe(true)
    }, 500_000)
    afterAll(async () => {
      await template.cleanup()
    })
    /** What ComfyUI needs on the rental: what the install leaves. */
    async function installed(): Promise<void> {
      cpSync(template.root, rental.root, { recursive: true })
    }
    const PORT = 18188 // a test port: never 8188, where the owner's own servers listen
    const startOpts = { port: PORT, waitSeconds: 120 } // it returns as soon as ComfyUI answers; the time is for a slow machine
    const stopFake = async (): Promise<void> => {
      await rental.run(stopComfyScript())
    }

    it('says it is not installed before the install ran', async () => {
      const r = await rental.run(startComfyScript(startOpts))
      expect(parseLaunchResult(r.out)?.result).toBe('not-installed')
    })

    it('starts ComfyUI with the E1 flags on 127.0.0.1 and waits until it answers', async () => {
      await installed()
      const r = await rental.run(startComfyScript(startOpts), { RZ_CPU_MAX: join(rental.base, 'cpu.max') })
      expect(parseLaunchResult(r.out)?.result).toBe('up')
      const starts = rental.log('comfy.starts')
      expect(starts).toHaveLength(1)
      expect(starts[0]).toContain(`ARGS=main.py --listen 127.0.0.1 --port ${PORT} --models-directory ${rental.root}/models --use-ck-attention --disable-auto-launch`)
      const st = await rental.status()
      expect(st.comfyRunning).toBe(true)
      expect(st.comfyGaveUp).toBeUndefined()
      // the supervisor's own heartbeat is not "busy": an idle ComfyUI must not keep the rental alive
      await stopFake()
    }, LONG)

    it('sets OMP_NUM_THREADS from the CPU quota: 11 of 48 visible gives 11, no limit gives the visible count', async () => {
      await installed()
      const nproc = Number(spawnSync(BASH!, ['-c', 'nproc'], { env: rental.env(), encoding: 'utf8' }).stdout.trim())
      const cases: [string, number][] = [
        ['100000 100000', 1],
        ['230000 100000', Math.min(2, nproc)],
        ['1150000 100000', Math.min(11, nproc)],
        ['max 100000', nproc]
      ]
      for (const [text, want] of cases) {
        writeFileSync(join(rental.base, 'cpu.max'), `${text}\n`)
        rental.flag('comfy_up', false)
        const r = await rental.run(startComfyScript(startOpts), { RZ_CPU_MAX: slash(join(rental.base, 'cpu.max')) })
        expect(parseLaunchResult(r.out)?.result, text).toBe('up')
        expect(rental.log('comfy.starts').at(-1), text).toContain(`OMP=${want} `)
        await stopFake()
        rental.flag('comfy_up', false)
      }
    }, LONG)

    it('a second start while it runs changes nothing; stop ends it; start works again with nothing left behind', async () => {
      await installed()
      expect(parseLaunchResult((await rental.run(startComfyScript(startOpts))).out)?.result).toBe('up')
      expect(parseLaunchResult((await rental.run(startComfyScript(startOpts))).out)?.result).toBe('already-running')
      expect(rental.log('comfy.starts')).toHaveLength(1)
      const s = await rental.run(stopComfyScript())
      expect(parseLaunchResult(s.out)?.result).toBe('stopped')
      expect(existsSync(rental.path('lock', 'comfy'))).toBe(false)
      expect(existsSync(rental.path('state', 'comfy.pid'))).toBe(false)
      expect((await rental.status()).comfyRunning).toBe(false)
      expect(parseLaunchResult((await rental.run(stopComfyScript())).out)?.result).toBe('not-running')
      rental.flag('comfy_up', false)
      expect(parseLaunchResult((await rental.run(startComfyScript(startOpts))).out)?.result).toBe('up')
      expect(rental.log('comfy.starts')).toHaveLength(2)
      await stopFake()
    }, LONG)

    it('restarts it after a crash, and it stays up', async () => {
      await installed()
      writeFileSync(rental.fakeFile('comfy_crashes'), '2')
      const r = await rental.run(startComfyScript(startOpts))
      expect(parseLaunchResult(r.out)?.result).toBe('up')
      expect(rental.log('comfy.starts')).toHaveLength(3)
      expect((await rental.status()).comfyRunning).toBe(true)
      await stopFake()
    }, LONG)

    it('gives up after 5 restarts in 10 minutes and says so', async () => {
      await installed()
      writeFileSync(rental.fakeFile('comfy_crashes'), '99')
      const r = await rental.run(startComfyScript(startOpts))
      const res = parseLaunchResult(r.out)
      expect(res?.result).toBe('not-up')
      expect(res?.detail).toContain('ComfyUI stopped 6 times within 10 minutes')
      await rental.idle('comfy')
      expect(rental.log('comfy.starts')).toHaveLength(6) // the first start and 5 restarts
      const st = await rental.status()
      expect(st.comfyRunning).toBe(false)
      expect(st.comfyGaveUp).toContain('stopped 6 times')
      // a fresh start clears the note and tries again
      writeFileSync(rental.fakeFile('comfy_crashes'), '0')
      expect(parseLaunchResult((await rental.run(startComfyScript(startOpts))).out)?.result).toBe('up')
      expect((await rental.status()).comfyGaveUp).toBeUndefined()
      await stopFake()
    }, LONG)

    it('forgets restarts older than the window', async () => {
      await installed()
      // 2 restarts allowed per 3 seconds; each crash is followed by a 1.5 s pause, so the old ones age out
      writeFileSync(rental.fakeFile('comfy_crashes'), '5')
      const r = await rental.run(startComfyScript({ port: PORT, waitSeconds: 180 }), { RZ_RESTART_MAX: '2', RZ_RESTART_WINDOW: '3', RZ_RESTART_DELAY: '1.5' })
      expect(parseLaunchResult(r.out)?.result).toBe('up')
      expect(rental.log('comfy.starts')).toHaveLength(6)
      await stopFake()
    }, LONG)
  })

  describe('root', () => {
    it('uses RZ_ROOT when set', async () => {
      const r = await rental.run(rootProbeScript())
      expect(r.out).toContain(`RZ_ROOT=${rental.root}`)
    })

    it('status on an empty rental lists everything as waiting and changes nothing but the folders', async () => {
      const st = await rental.status()
      expect(st.complete).toBe(true)
      expect(st.steps.every((s) => s.state === 'waiting')).toBe(true)
      expect(st).toMatchObject({ installRunning: false, downloadRunning: false, comfyRunning: false })
    })
  })
})
