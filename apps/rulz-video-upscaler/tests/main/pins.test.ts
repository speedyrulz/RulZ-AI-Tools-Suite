import { readFileSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { isInstallFolder, isOlder, kernelsFor } from '../../src/main/wangp/pins'
import { commands, placesFor, UvDownloads } from '../../src/main/wangp/steps'
import { LINKS } from '../../src/main/trust'
import { ENGINE_CODE, setup } from './helpers'

const lines = (name: string): string[] => readFileSync(join(ENGINE_CODE, 'setup', `${name}.txt`), 'utf8').replace(/\\\r?\n/g, ' ').split(/\r?\n/).filter((l) => l && !l.startsWith('#'))
const LISTS = ['requirements-win', 'build-win', 'kernels-20', 'kernels-30', 'kernels-50'] as const
const nameOf = (line: string): string => line.split(/[= @]/)[0]

describe('the package lists', () => {
  it('fix every package to one version and its checksum', () => {
    for (const list of LISTS) {
      expect(lines(list).length).toBeGreaterThan(1)
      for (const line of lines(list)) expect(line, list).toMatch(/^[\w.-]+(==\S+| @ https:\/\/github\.com\/\S+\.whl)(\s+--hash=sha256:[0-9a-f]{64})+$/)
      expect(setup.list(list).bytes, list).toBeGreaterThan(100_000)
    }
  })

  it('hold what the engine loads, and leave PyTorch to its own step', () => {
    const names = lines('requirements-win').map(nameOf)
    for (const wanted of ['av', 'opencv-python', 'numpy', 'diffusers', 'transformers', 'imageio-ffmpeg', 'gradio']) expect(names).toContain(wanted)
    for (const list of LISTS) expect(lines(list).map(nameOf).filter((n) => ['torch', 'torchvision', 'torchaudio'].includes(n) || n.startsWith('nvidia-cu'))).toEqual([])
  })

  it('have the compiled parts of wangp.json', () => {
    const kernels = (setup.pins as unknown as { kernels: Record<string, string[]> }).kernels
    for (const [generation, wanted] of Object.entries(kernels)) {
      expect(lines(`kernels-${generation}`).map(nameOf).sort()).toEqual(wanted.map((w) => w.split(/[ ><=@]/)[0]).sort())
    }
    expect(kernelsFor('40')).toBe('kernels-30')
  })

  it('belong to the commit whose license is shown', () => {
    const { wangp } = setup.pins
    expect(wangp.url).toContain(wangp.commit)
    expect(LINKS['wangp-licence']).toContain(wangp.commit)
    expect(wangp.tested).toContain(wangp.version)
  })
})

describe('versions', () => {
  it('are compared by their numbers', () => {
    expect(isOlder('24.9', '24.10')).toBe(true)
    expect(isOlder('24.10', '24.10')).toBe(false)
    expect(isOlder('25.0', '24.10')).toBe(false)
    expect(isOlder('24', '24.1')).toBe(true)
  })

  it('give each install a short folder of its own', () => {
    const folders = (['20', '30', '40', '50'] as const).map((g) => setup.folderFor(g))
    expect(new Set(folders).size).toBe(3)
    expect(folders.every((f) => isInstallFolder(f) && f.length === 13)).toBe(true)
    expect(isInstallFolder('wangp-1234567\\..')).toBe(false)
  })
})

describe('the commands of an install', () => {
  const places = placesFor('E', 'wangp-1234567', '0.12.19', 'win32')
  const list = commands(setup, places, '50', { Path: 'p', PIP_INDEX_URL: 'evil', UV_INDEX: 'evil', PYTHONPATH: 'evil' })

  it('make the environment, then PyTorch, the packages and the parts for the card', () => {
    expect(list.map((c) => c.id)).toEqual(['python', 'torch', 'packages', 'kernels'])
    expect(list.every((c) => c.command === places.uv)).toBe(true)
    expect(list.filter((c) => c.id !== 'packages').every((c) => c.cwd === places.root)).toBe(true)
    expect(list[0].args).toEqual(['venv', '--managed-python', '--python', '3.11.14', '--prompt', 'WanGP', places.environment])
    expect(list[1].args.slice(-5)).toEqual(['--index-url', 'https://download.pytorch.org/whl/cu130', 'torch==2.10.0', 'torchvision==0.25.0', 'torchaudio==2.10.0'])
    for (const c of list.slice(2)) expect(c.args).toEqual(expect.arrayContaining(['--no-deps', '--require-hashes']))
    expect(list[3].args.at(-1)).toMatch(/kernels-50\.txt$/)
  })

  // uv 0.12 cuts this value at every space, and the folder of the installed app is called "RulZ Video Upscaler".
  it('give uv the list for building by its name alone', () => {
    const { args, cwd } = list.find((c) => c.id === 'packages')!
    const path = setup.list('build-win').path
    expect(args[args.indexOf('--build-constraints') + 1]).toBe(basename(path))
    expect(cwd).toBe(dirname(path))
    expect(basename(path)).not.toMatch(/\s/)
  })

  it('stay in the engine folder and read no settings of the person', () => {
    for (const { env } of list) {
      expect(Object.values(env)).not.toContain('evil')
      expect(env).toMatchObject({ Path: 'p', UV_NO_CONFIG: '1', UV_PYTHON_INSTALL_REGISTRY: '0', PYTHONNOUSERSITE: '1' })
      for (const key of ['UV_CACHE_DIR', 'UV_PYTHON_INSTALL_DIR', 'UV_PYTHON_BIN_DIR']) expect(env[key].startsWith('E')).toBe(true)
    }
  })

  it('count what uv says about its downloads', () => {
    const known = new UvDownloads(100 * 1024 ** 2)
    expect(known.read('Resolved 254 packages in 1.87s')).toBe(false)
    expect(known.progress).toBeNull()
    known.read('Downloading av (27.5MiB)')
    known.read('Downloading numpy (12.0MiB)')
    known.read(' Downloaded av')
    known.read(' Downloaded small-one')
    expect(known.progress).toEqual({ done: 27.5 * 1024 ** 2, total: 100 * 1024 ** 2 })
    const unknown = new UvDownloads(null)
    unknown.read('Downloading torch (1.5GiB)')
    unknown.read('Downloading cpython-3.11.14-windows-x86_64-none (download) (24.0MiB)')
    unknown.read(' Downloaded cpython-3.11.14-windows-x86_64-none (download)')
    expect(unknown.progress).toEqual({ done: 24 * 1024 ** 2, total: 1.5 * 1024 ** 3 + 24 * 1024 ** 2 })
  })
})
