// Tests for the fixes from the launcher audit of 2026-12-23.
import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { newState, type Workflow } from '@shared/flow/run'
import { CATALOG } from '@shared/catalog'
import { refsForInstalled, statusFor } from '@shared/requirements'
import { rentalApp } from '@shared/rentals'
import { shownName } from '@shared/settingsCheck'
import type { InstalledInfo } from '@shared/types'
import { corrections } from '../src/renderer/src/flow/model'

const m = vi.hoisted(() => ({ home: '', broken: false, lnkOk: true, wins: [] as unknown[], execs: [] as string[][], toasts: [] as string[], winget: 0 }))
vi.mock('electron', async () => {
  const { EventEmitter } = await import('node:events')
  class BrowserWindow extends EventEmitter {
    visible = false
    dead = false
    webContents = Object.assign(new EventEmitter(), { send() {}, setWindowOpenHandler() {} })
    constructor() {
      super()
      m.wins.push(this)
    }
    isDestroyed = (): boolean => this.dead
    isVisible = (): boolean => this.visible
    show(): void { this.visible = true }
    hide(): void { this.visible = false }
    focus(): void {}
    destroy(): void {
      this.dead = true
      this.emit('closed')
    }
    setBounds(): void {}
    getBounds = (): object => ({ x: 0, y: 0 })
    setAlwaysOnTop(): void {}
    async loadFile(): Promise<void> {}
  }
  return {
    BrowserWindow,
    ipcMain: {},
    screen: { getCursorScreenPoint: () => ({}), getDisplayNearestPoint: () => ({ workArea: { x: 0, y: 0, width: 1920, height: 1080 } }) },
    shell: { writeShortcutLink: () => m.lnkOk },
    app: {
      quit() {},
      getPath: (name: string) => {
        if (m.broken && (name === 'documents' || name === 'desktop')) throw new Error(`Failed to get '${name}' path`)
        return join(m.home, name)
      }
    }
  }
})
vi.mock('sonner', () => ({ toast: { error: (t: string) => void m.toasts.push(t), success() {}, warning() {} } }))
// (its drive-letter rule cannot pass on another system than Windows)
vi.mock('@shared/sendTo', async (original) => ({ ...(await original<object>()), sendPathOk: () => true }))
vi.mock('node:child_process', async (original) => {
  const real = await original<typeof import('node:child_process')>()
  return { ...real, execFile: (_f: string, args: string[], _o: unknown, done: (e: Error | null, r: object) => void) => { m.execs.push(args); done(null, { stdout: '', stderr: '' }) } }
})
// winget is there, Python is not, and an install goes on until it is cancelled.
vi.mock('../src/main/process', async (original) => ({
  ...(await original<object>()),
  refreshPath: async () => undefined,
  capture: async (file: string) => (file === 'winget' ? 'v1.9' : null),
  runCommand: (_run: string[], o: { signal?: AbortSignal }) =>
    new Promise((_done, fail) => {
      m.winget++
      o.signal?.addEventListener('abort', () => fail(new Error('Cancelled')))
    })
}))
vi.mock('../src/main/download', async (original) => ({ ...(await original<object>()), download: async () => undefined, publishedSha256: async () => null }))

const { extractZip, isLinkEntry } = await import('../src/main/archive')
const { AppManager } = await import('../src/main/apps')
const { Flow } = await import('../src/main/flow')
const { CAPTION_MAX, itemsOf, ResultCache } = await import('../src/main/flowFiles')
const { QuickBox } = await import('../src/main/quickBox')
const { installRequirement, venvVersion } = await import('../src/main/requirements')
const { installSelfUpdate } = await import('../src/main/selfUpdate')
const { knownFolder, shortcutPaths } = await import('../src/main/shortcuts')
const { Store } = await import('../src/main/store')
const { PAGE_RELOAD_WINDOW_MS, PAGE_RELOADS, pageReloads } = await import('../src/main/windowState')
const { realDisk } = await import('../src/runner/files')

let dir: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-audit-'))
  Object.assign(m, { home: dir, broken: false, lnkOk: true, winget: 0 })
  m.wins.length = m.execs.length = m.toasts.length = 0
})
afterEach(() => {
  vi.unstubAllGlobals()
  rmSync(dir, { recursive: true, force: true })
})

describe('starting', () => {
  it("uses the profile's folders when Windows can't give Documents or the Desktop", () => {
    expect(knownFolder('documents')).toBe(join(dir, 'documents'))
    m.broken = true
    expect(knownFolder('documents')).toBe(join(dir, 'home', 'Documents'))
    expect(shortcutPaths('X').desktop).toBe(join(dir, 'home', 'Desktop', 'X.lnk'))
  })

  it.each([['blue', undefined], [5, undefined], ['light', 'light'], ['dark', 'dark']])('reads the theme %j from the settings file as %j', async (theme, read) => {
    writeFileSync(join(dir, 'settings.json'), JSON.stringify({ theme }))
    const store = new Store(dir)
    await store.init()
    expect(store.getSettings().theme).toBe(read)
    store.dispose()
  })

  it.each([[null], [5], ['  ']])('replaces the install folder %j', async (installRoot) => {
    writeFileSync(join(dir, 'settings.json'), JSON.stringify({ installRoot }))
    const store = new Store(dir)
    await store.init()
    expect(store.getSettings().installRoot).toMatch(/RulZ AI Tools$/)
    store.dispose()
  })
})

describe('the Python an app needs', () => {
  const ref = (id: string) => CATALOG.find((a) => a.id === id)!.requirements.find((r) => r.id === 'python')!
  const path310 = { id: 'python' as const, label: 'Python', ok: true, detail: '', version: '3.10.11', canInstall: true, helpUrl: '' }

  it('is the one in an environment the setup keeps, on an update', () => {
    const venv = join(dir, '.venv')
    mkdirSync(join(venv, 'Scripts'), { recursive: true })
    const updated = () => statusFor(refsForInstalled([ref('pose-match')], () => venvVersion(venv))[0], path310)?.ok
    expect(updated()).toBe(false)
    writeFileSync(join(venv, 'pyvenv.cfg'), 'home = C:\\Python312\r\nversion = 3.12.4\r\n')
    expect(updated()).toBe(false) // no python.exe: the setup makes a new one
    writeFileSync(join(venv, 'Scripts', 'python.exe'), '')
    expect(updated()).toBe(true)
    writeFileSync(join(venv, 'pyvenv.cfg'), 'version = 3.10.11\n')
    expect(updated()).toBe(false)
    // Its setup makes the environment again with the Python on PATH, so that one counts.
    expect(statusFor(refsForInstalled([ref('model-library')], () => '3.12.4')[0], path310)?.ok).toBe(false)
  })

  it('may come from the py launcher only where the setup looks there', () => {
    const both = { ...path310, pyVersion: '3.12.4' }
    expect(statusFor(ref('pose-match'), both)?.ok).toBe(true)
    expect(statusFor(ref('pose-match'), { ...path310, pyVersion: '3.11.1' })?.ok).toBe(false)
    expect(statusFor(ref('llm-trainer'), both)?.ok).toBe(false)
  })
})

describe('a page that crashed', () => {
  it('is loaded again a few times a minute, not for ever', () => {
    let now = 0
    const may = pageReloads(() => now)
    for (let i = 0; i < PAGE_RELOADS; i++) expect(may()).toBe(true)
    expect(may()).toBe(false)
    now = PAGE_RELOAD_WINDOW_MS
    expect(may()).toBe(true)
  })

  it('gives the quick-launch box a new window at the next press', () => {
    const box = new QuickBox({ isDev: false, theme: () => 'dark', realQuit: () => false, sessionEnding() {}, keepOnBlur: false })
    box.toggle()
    const first = m.wins[0] as EventEmitter & { webContents: EventEmitter; dead: boolean }
    first.emit('ready-to-show')
    box.hide()
    first.webContents.emit('render-process-gone', {}, { reason: 'crashed' })
    expect(first.dead).toBe(true)
    box.toggle()
    expect(m.wins).toHaveLength(2)
  })
})

/** A zip with stored entries; `mode` is the Unix file mode. */
function zip(entries: { name: string; text: string; mode: number }[]): Buffer {
  const table = Array.from({ length: 256 }, (_, n) => {
    for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1
    return n >>> 0
  })
  const crc = (b: Buffer): number => (b.reduce((c, x) => table[(c ^ x) & 255] ^ (c >>> 8), 0xffffffff) ^ 0xffffffff) >>> 0
  const files: Buffer[] = []
  const list: Buffer[] = []
  let at = 0
  for (const e of entries) {
    const name = Buffer.from(e.name)
    const data = Buffer.from(e.text)
    const common = Buffer.alloc(26)
    common.writeUInt16LE(20, 0)
    common.writeUInt32LE(crc(data), 10)
    common.writeUInt32LE(data.length, 14)
    common.writeUInt32LE(data.length, 18)
    common.writeUInt16LE(name.length, 22)
    files.push(Buffer.from('PK\x03\x04'), common, name, data)
    const rest = Buffer.alloc(14)
    rest.writeUInt32LE((e.mode << 16) >>> 0, 6)
    rest.writeUInt32LE(at, 10)
    list.push(Buffer.from('PK\x01\x02'), Buffer.from([20, 3]), common, rest, name)
    at += 30 + name.length + data.length
  }
  const directory = Buffer.concat(list)
  const end = Buffer.alloc(18)
  end.writeUInt16LE(entries.length, 4)
  end.writeUInt16LE(entries.length, 6)
  end.writeUInt32LE(directory.length, 8)
  end.writeUInt32LE(at, 12)
  return Buffer.concat([...files, directory, Buffer.from('PK\x05\x06'), end])
}

describe('unpacking a download', () => {
  it('unpacks plain files', async () => {
    writeFileSync(join(dir, 'a.zip'), zip([{ name: 'App/run.bat', text: 'run', mode: 0o100644 }]))
    await extractZip(join(dir, 'a.zip'), join(dir, 'out'))
    expect(readFileSync(join(dir, 'out', 'App', 'run.bat'), 'utf8')).toBe('run')
  })

  it('refuses a zip with a link, before anything is written through it', async () => {
    const outside = join(dir, 'outside.txt')
    writeFileSync(join(dir, 'a.zip'), zip([{ name: 'x', text: outside, mode: 0o120777 }, { name: 'x', text: 'written outside', mode: 0o100644 }]))
    await expect(extractZip(join(dir, 'a.zip'), join(dir, 'out'))).rejects.toThrow('holds a link (x)')
    expect(existsSync(outside)).toBe(false)
    expect(readdirSync(join(dir, 'out'))).toEqual([])
    expect(isLinkEntry({ externalFileAttributes: 0x20 })).toBe(false)
  })
})

describe('installing', () => {
  it('goes on for the app that waits when the one that started winget is cancelled', async () => {
    const [a, b, c] = [new AbortController(), new AbortController(), new AbortController()]
    const none = (): void => undefined
    const first = installRequirement('python', none, a.signal).catch((e: Error) => e.message)
    const second = installRequirement('python', none, b.signal).catch((e: Error) => e.message)
    const third = installRequirement('python', none, c.signal).catch((e: Error) => e.message)
    expect(m.winget).toBe(1)
    a.abort()
    expect(await first).toBe('Cancelled')
    // The two that wait share one new install, and their own Cancel still works.
    await vi.waitFor(() => expect(m.winget).toBe(2))
    expect(await Promise.race([second, third, new Promise((r) => setTimeout(() => r('still installing'), 50))])).toBe('still installing')
    c.abort()
    expect(await third).toBe('Cancelled')
    b.abort()
    expect(await second).toBe('Cancelled')
    await new Promise((r) => setTimeout(r, 20))
    expect(m.winget).toBe(2)
  })

  it('keeps a shortcut on record that could not be made again', async () => {
    const run = (desktop: string | null): Promise<InstalledInfo['shortcuts']> =>
      (AppManager.prototype as unknown as { applyShortcuts(...a: unknown[]): Promise<InstalledInfo['shortcuts']> }).applyShortcuts.call(
        { shortcutIcon: async () => undefined }, { name: 'X', tagline: '' }, { launchPath: 'x.exe', launchArgs: [], dir, shortcuts: { desktop, startMenu: null } },
        { desktop: true, startMenu: false }, () => undefined
      )
    m.lnkOk = false
    expect(await run('old.lnk')).toEqual({ desktop: 'old.lnk', startMenu: null })
    expect(await run(null)).toEqual({ desktop: null, startMenu: null })
  })

  it('starts its own update from a folder with a typographic quote in its name', async () => {
    m.home = join(dir, 'O\u2019Brien')
    await installSelfUpdate({ version: '9.9.9', tag: 'v9.9.9', url: 'https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases/download/v9.9.9/RulZ-AI-Tools-Suite-Setup-9.9.9.exe', size: 1 } as never, () => undefined, () => [])
    const command = m.execs.at(-1)!.at(-1)!
    expect(command).toContain('O\u2019\u2019Brien')
    expect(command.replaceAll('\u2019\u2019', '')).not.toContain('\u2019')
  })
})

describe('workflows', () => {
  const W = { name: 'mira', steps: [{ id: 'collect', type: 'job', app: 'crawler', kind: 'crawl', input: null, where: {}, settings: {} }] }
  const flow = (): InstanceType<typeof Flow> => new Flow({ userData: join(dir, 'data'), program: 'x', runner: 'y', installed: () => null, isBusy: () => false, ask: async () => null } as never)
  const list = (): string => join(dir, 'data', 'flow', 'runs.json')
  const parent = (): string => join(dir, 'runs')

  it('can be made again under the same name after the list could not be read', async () => {
    mkdirSync(list(), { recursive: true }) // reading it fails, as it does while another program holds it
    await expect(flow().create(parent(), W)).rejects.toThrow('The list of workflows cannot be read')
    rmSync(list(), { recursive: true })
    expect(await flow().create(parent(), W)).toBe(join(parent(), 'mira'))
  })

  it('takes a half-made one back when the disk is full', async () => {
    const original = realDisk.writeJson
    realDisk.writeJson = (file, x) => {
      if (file.endsWith('workflow.json')) throw new Error('ENOSPC: no space left on device, write')
      original(file, x)
    }
    try {
      await expect(flow().create(parent(), W)).rejects.toThrow(/cannot be written to .*mira\. Check that its drive has free space/)
    } finally {
      realDisk.writeJson = original
    }
    expect(existsSync(join(parent(), 'mira'))).toBe(false)
    expect(await flow().runs()).toEqual([])
    await flow().create(parent(), W)
    expect(await flow().runs()).toHaveLength(1)
  })

  it('never touches a folder that was there', async () => {
    mkdirSync(join(parent(), 'mira'), { recursive: true })
    writeFileSync(join(parent(), 'mira', 'mine.txt'), 'x')
    await expect(flow().create(parent(), W)).rejects.toThrow('There is already a folder')
    expect(readdirSync(join(parent(), 'mira'))).toEqual(['mine.txt'])
  })

  it('says in a sentence that the folder for new runs is not there', async () => {
    writeFileSync(join(dir, 'file'), '')
    await expect(flow().create(join(dir, 'file', 'runs'), W)).rejects.toThrow(/^The folder .* cannot be made or reached\./)
  })

  it.each([
    ['x'.repeat(CAPTION_MAX), false],
    ['\u{1F600}'.repeat(CAPTION_MAX), false],
    ['x'.repeat(CAPTION_MAX + 1), true],
    ['\u{1F600}'.repeat(CAPTION_MAX + 1), true]
  ])('never sends the shown beginning of a long caption as all of it (%#)', async (text, cut) => {
    const w = { version: 1, name: 'mira', steps: [{ id: 'caption', type: 'job', app: 'a', kind: 'caption', input: 'x', where: {}, settings: {} }] } as unknown as Workflow
    const state = newState(w)
    Object.assign(state.steps.caption, { out: 'steps/caption', attempt: 1 })
    mkdirSync(join(dir, 'steps', 'caption'), { recursive: true })
    writeFileSync(join(dir, 'steps', 'caption', '1.txt'), text)
    const sha256 = 'a'.repeat(64)
    writeFileSync(
      join(dir, 'steps', 'caption', 'result.json'),
      JSON.stringify({ contract: 1, kind: 'caption', version: '1', summary: {}, items: [{ id: '1', state: 'done', file: '1.png', sha256, from: '1', caption: { file: '1.txt', sha256, problems: [] } }] })
    )
    const items = await itemsOf({ folder: dir, workflow: w, state, damaged: false }, 'caption', 'a'.repeat(32), new ResultCache())
    if (typeof items === 'string') throw new Error(items)
    expect(items[0].captionCut).toBe(cut)
    expect(corrections(items, new Set(), { '1': 'changed' }).captions).toEqual(cut ? {} : { '1': 'changed' })
  })
})

describe('the window', () => {
  it('closes the first question when the choice cannot be saved, and says a link that cannot be opened', async () => {
    vi.stubGlobal('location', { search: '' })
    vi.stubGlobal('document', { documentElement: { classList: { toggle() {} }, style: {} } })
    vi.stubGlobal('window', {
      rulz: {
        on: () => () => undefined,
        invoke: async (channel: string) => {
          if (channel === 'settings:get') return { installRoot: 'C:\\x', checkUpdatesOnStart: false }
          if (channel === 'settings:update') throw new Error('EPERM')
          if (channel === 'shell:openExternal') throw new Error('no browser')
          return []
        }
      }
    })
    // (a name the type check does not follow: this file is checked without the browser's types)
    const file: string = '../src/renderer/src/stores/apps'
    const { act, openLink, useApps } = await import(file)
    await useApps.getState().init()
    await act(() => useApps.getState().setTheme('light'))
    expect(useApps.getState().settings?.theme).toBe('light')
    expect(m.toasts).toEqual(['EPERM'])
    openLink('https://example.com/a')
    await vi.waitFor(() => expect(m.toasts).toHaveLength(2))
    expect(m.toasts[1]).toContain('https://example.com/a')
  })
})

describe('text from a backup file', () => {
  it('is shown quickly however long it is, and a key in it stays hidden', () => {
    const t = performance.now()
    expect(shownName('token:'.repeat(170_000))).toMatch(/\.\.\.$/)
    expect(performance.now() - t).toBeLessThan(1000)
    expect(shownName(`name hf_${'a1B2'.repeat(9)}`)).toMatch(/hidden/)
    expect(shownName(`${'n '.repeat(28)}hf_${'a1B2'.repeat(9)}`)).toMatch(/hidden/)
  })
})

describe('rentals', () => {
  it('tells the two apps whose labels start with mqo- apart', () => {
    expect(rentalApp('mqo-flux-mix-0123abcd')).toBe('quantization-optimizer')
    expect(rentalApp('mqo-rmm-job-1-0123abcd')).toBe('model-merger')
    expect(rentalApp('mqo-0123abcd')).toBe(null)
  })
})
