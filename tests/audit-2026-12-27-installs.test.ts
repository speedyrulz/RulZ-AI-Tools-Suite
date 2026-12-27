// Tests for the install and settings backup fixes from the launcher audit of 2026-12-27.
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { crc32, deflateRawSync } from 'node:zlib'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { findApp } from '@shared/catalog'
import type { InstalledInfo, JobState } from '@shared/types'
import { extractZip } from '../src/main/archive'
import { clearEtags, dropSharedLists, getFetch, setFetch } from '../src/main/github'
import { openText, rawNumber } from '../src/main/settingsStores'
import { Store } from '../src/main/store'

const where = vi.hoisted(() => ({ home: '' }))
vi.mock('electron', () => ({ shell: {}, app: { getPath: () => where.home } }))
// No git on this PC, and no program is started.
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  runCommand: async () => 0,
  capture: async () => null,
  programsRunningFrom: async () => []
}))
// (what this PC has is not the subject)
vi.mock('../src/main/requirements', async (original) => ({
  ...(await original<typeof import('../src/main/requirements')>()),
  ensureRequirements: async () => []
}))

const { AppManager } = await import('../src/main/apps')

const original = getFetch()
let dir: string
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-audit-'))
  where.home = dir
  clearEtags()
  dropSharedLists()
})
afterEach(async () => {
  setFetch(original)
  await rm(dir, { recursive: true, force: true, maxRetries: 3 })
})

/** A zip as GitHub's downloads are: every file compressed. */
function zip(files: Record<string, string>): Buffer<ArrayBuffer> {
  const parts: Buffer[] = []
  const list: Buffer[] = []
  let at = 0
  for (const [path, text] of Object.entries(files)) {
    const name = Buffer.from(path)
    const data = deflateRawSync(text)
    const common = Buffer.alloc(26)
    common.writeUInt16LE(20, 0)
    common.writeUInt16LE(8, 4)
    common.writeUInt32LE(crc32(text), 10)
    common.writeUInt32LE(data.length, 14)
    common.writeUInt32LE(Buffer.byteLength(text), 18)
    common.writeUInt16LE(name.length, 22)
    parts.push(Buffer.from('PK\x03\x04'), common, name, data)
    const rest = Buffer.alloc(14)
    rest.writeUInt32LE(at, 10)
    list.push(Buffer.from('PK\x01\x02'), Buffer.from([20, 0]), common, rest, name)
    at += 30 + name.length + data.length
  }
  const directory = Buffer.concat(list)
  const end = Buffer.alloc(18)
  end.writeUInt16LE(list.length / 5, 4)
  end.writeUInt16LE(list.length / 5, 6)
  end.writeUInt32LE(directory.length, 8)
  end.writeUInt32LE(at, 12)
  return Buffer.concat([...parts, directory, Buffer.from('PK\x05\x06'), end])
}

describe('unpacking', () => {
  const big = 'a line of a file\n'.repeat(50_000)

  it('ends with the error when a file cannot be written, instead of waiting for ever', async () => {
    await writeFile(join(dir, 'a.zip'), zip({ 'a.txt': 'a', 'b.bin': big, 'c.txt': 'c' }))
    // A folder in the place of the file: refused on every system, as a full drive or an antivirus refuses it.
    await mkdir(join(dir, 'out', 'b.bin'), { recursive: true })
    await expect(extractZip(join(dir, 'a.zip'), join(dir, 'out'))).rejects.toHaveProperty('code')
    expect(existsSync(join(dir, 'out', 'c.txt'))).toBe(false)
  }, 10_000)

  it('still unpacks every compressed file whole', async () => {
    await writeFile(join(dir, 'a.zip'), zip({ 'a.txt': 'a', 'sub/b.bin': big, 'empty.txt': '' }))
    await extractZip(join(dir, 'a.zip'), join(dir, 'out'))
    expect(await readFile(join(dir, 'out', 'a.txt'), 'utf8')).toBe('a')
    expect((await readFile(join(dir, 'out', 'sub', 'b.bin'), 'utf8')) === big).toBe(true)
    expect(await readFile(join(dir, 'out', 'empty.txt'), 'utf8')).toBe('')
  })
})

describe('an update that fails', () => {
  async function update(appId: string, info: Partial<InstalledInfo>): Promise<JobState> {
    const store = new Store(join(dir, 'data'))
    await store.init()
    const appDir = join(dir, 'apps', 'App')
    await store.setInstalled(appId, {
      dir: appDir,
      launchPath: join(appDir, findApp(appId)!.launch.target),
      launchArgs: [],
      version: 'v1.0.0',
      method: 'zip',
      managed: true,
      installedAt: '',
      shortcuts: { desktop: null, startMenu: null },
      components: [],
      needsSetup: false,
      ...info
    })
    const jobs: JobState[] = []
    const m = new AppManager({
      store,
      catalogDir: join(dir, 'catalog'),
      downloadsDir: join(dir, 'downloads'),
      iconsDir: join(dir, 'icons'),
      emitApps: () => undefined,
      emitJob: (j) => jobs.push(j),
      emitLog: () => undefined
    })
    await m.update(appId)
    return vi.waitFor(
      () => {
        const last = jobs.at(-1)
        if (!last || !['done', 'error', 'cancelled'].includes(last.phase)) throw new Error('still running')
        return last
      },
      { timeout: 10_000, interval: 20 }
    )
  }

  it('removes the unpacked release and keeps the old version', async () => {
    const appDir = join(dir, 'apps', 'App')
    await mkdir(appDir, { recursive: true })
    await writeFile(join(appDir, 'RulZ Image Organizer.exe'), 'old')
    // (without the program file)
    const file = zip({ 'readme.txt': 'x', 'other.txt': 'y' })
    const release = {
      tag_name: 'image-organizer-v2.0.0',
      name: 'v2.0.0',
      published_at: '2026-12-25T00:00:00Z',
      html_url: 'https://e.test/r',
      assets: [{ name: 'RulZ-Image-Organizer-v2.0.0-win64.zip', size: file.length, browser_download_url: 'https://e.test/o.zip' }]
    }
    setFetch(async (url) => {
      if (url === 'https://e.test/o.zip') return new Response(file, { status: 200 })
      return url.startsWith('https://api.github.com/') ? new Response(JSON.stringify([release]), { status: 200 }) : new Response('', { status: 404 })
    })
    const end = await update('image-organizer', {})
    expect(end.phase).toBe('error')
    expect(end.error).toContain("wasn't found")
    expect(await readdir(join(dir, 'apps'))).toEqual(['App'])
    expect(await readFile(join(appDir, 'RulZ Image Organizer.exe'), 'utf8')).toBe('old')
  })

  it('removes the unpacked source files', async () => {
    const appDir = join(dir, 'apps', 'App')
    // A folder where the new version has a file: copying the files over the old ones fails.
    await mkdir(join(appDir, 'main.py'), { recursive: true })
    setFetch(async (url) => {
      if (url.includes('/commits?')) {
        return new Response(JSON.stringify([{ sha: 'b'.repeat(40), commit: { message: 'x', committer: null } }]), { status: 200 })
      }
      if (url.includes('/zipball/')) return new Response(zip({ 'repo-b/main.py': 'new', 'repo-b/z.py': 'z' }), { status: 200 })
      return new Response('', { status: 404 })
    })
    const end = await update('rulz-trainer', { method: 'archive', version: 'a'.repeat(40) })
    expect(end.phase).toBe('error')
    expect(end.error).toMatch(/main\.py/)
    expect(await readdir(join(dir, 'apps'))).toEqual(['App'])
  })
})

describe('the settings backup', () => {
  it('does not take the whole file apart again for every field it looks at', () => {
    const text = JSON.stringify(Object.fromEntries(Array.from({ length: 50 }, (_, n) => [`model ${n}`, { size: n, on: true }])), null, 2)
    const doc = openText('json', text, 'object')
    const parse = vi.spyOn(JSON, 'parse')
    let parsed: number
    try {
      expect(doc.source(['model 7', 'size'])).toBe('7')
      expect(doc.source(['model 7', 'none'])).toBeNull()
      parsed = parse.mock.calls.length
    } finally {
      parse.mockRestore()
    }
    // (every key of the text is read with JSON.parse when it is taken apart)
    expect(parsed).toBe(0)
    // A change is made on its own copy: what source() gives is still the text as it was opened.
    doc.change([{ op: 'set', path: ['model 7', 'size'], value: rawNumber('8') }])
    expect(doc.source(['model 7', 'size'])).toBe('7')
  })
})
