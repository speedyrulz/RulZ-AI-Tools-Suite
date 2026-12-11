import { EventEmitter } from 'node:events'
import { describe, expect, it } from 'vitest'
import type { LibraryItem } from '@shared/types'
import { createHandoff, type HandoffDeps } from '../src/main/integrations/handoff'

const APPDATA = 'C:\\AppData'
const LOCAL = 'C:\\Local'
const INSTALLED = `${APPDATA}\\RulZ AI Tools Suite\\installed.json`

function setup(opts: { files?: Record<string, string>; existing?: string[]; spawnError?: boolean } = {}) {
  const files = opts.files ?? {}
  const existing = new Set(opts.existing ?? [])
  const spawned: { command: string; args: string[]; options: unknown }[] = []
  const calls: string[] = []
  const deps: HandoffDeps = {
    library: { filePath: (id) => (id.startsWith('missing') ? null : `D:\\lib\\${id}.${id.startsWith('clip') ? 'mp4' : 'png'}`) },
    openExternal: async (url) => void calls.push(`open ${url}`),
    showItemInFolder: (p) => void calls.push(`show ${p}`),
    spawn: (command, args, options) => {
      spawned.push({ command, args, options })
      const child = Object.assign(new EventEmitter(), { unref: () => void calls.push('unref') })
      setImmediate(() => child.emit(opts.spawnError ? 'error' : 'spawn', opts.spawnError ? new Error('ENOENT') : undefined))
      return child as never
    },
    appData: APPDATA,
    localAppData: LOCAL,
    exists: (p) => existing.has(p) || p.startsWith('D:\\lib\\'),
    readText: (p) => {
      if (p in files) return files[p]
      throw new Error('ENOENT')
    }
  }
  return { handoff: createHandoff(deps), spawned, calls }
}

const installedJson = (obj: unknown): Record<string, string> => ({ [INSTALLED]: JSON.stringify(obj) })

describe('handoff', () => {
  it('finds the apps from the launcher\'s install list, then from the default folder', () => {
    const { handoff } = setup({
      files: installedJson({
        'image-tournament': { launchPath: 'C:\\Apps\\IT\\RulZ Image Tournament.exe', launchArgs: [] },
        'image-grid': { launchPath: 'C:\\Gone\\RulZ Image Grid.exe' }
      }),
      existing: [
        'C:\\Apps\\IT\\RulZ Image Tournament.exe',
        `${LOCAL}\\Programs\\RulZ Image Grid\\RulZ Image Grid.exe`
      ]
    })
    expect(handoff.targets()).toEqual({
      imageTournament: 'C:\\Apps\\IT\\RulZ Image Tournament.exe',
      imageGrid: `${LOCAL}\\Programs\\RulZ Image Grid\\RulZ Image Grid.exe`
    })
  })

  it('finds nothing when nothing is installed or the list is unreadable', () => {
    expect(setup().handoff.targets()).toEqual({})
    expect(setup({ files: { [INSTALLED]: '{broken' } }).handoff.targets()).toEqual({})
  })

  it('starts Image Tournament detached with the picture paths', async () => {
    const exe = 'C:\\Apps\\IT\\RulZ Image Tournament.exe'
    const { handoff, spawned, calls } = setup({
      files: installedJson({ 'image-tournament': { launchPath: exe, launchArgs: ['--x'] } }),
      existing: [exe]
    })
    await handoff.imageTournament(['a-1', 'missing-2', 'b-1'])
    expect(spawned).toHaveLength(1)
    expect(spawned[0].command).toBe(exe)
    expect(spawned[0].args).toEqual(['--x', 'D:\\lib\\a-1.png', 'D:\\lib\\b-1.png'])
    expect(spawned[0].options).toMatchObject({ detached: true, stdio: 'ignore' })
    expect(calls).toContain('unref')
  })

  it('starts Image Grid the same way', async () => {
    const exe = `${LOCAL}\\Programs\\RulZ Image Grid\\RulZ Image Grid.exe`
    const { handoff, spawned } = setup({ existing: [exe] })
    await handoff.imageGrid(['a-1'])
    expect(spawned[0]).toMatchObject({ command: exe, args: ['D:\\lib\\a-1.png'] })
  })

  it('says so when the app is not installed, when no picture exists, when the list is too long, or when the start fails', async () => {
    await expect(setup().handoff.imageGrid(['a-1'])).rejects.toThrow(/not installed/)
    const exe = 'C:\\IG.exe'
    const files = installedJson({ 'image-grid': { launchPath: exe } })
    await expect(setup({ files, existing: [exe] }).handoff.imageGrid(['missing-1'])).rejects.toThrow(/could be found/)
    const many = Array.from({ length: 3000 }, (_, i) => `id-${i}`)
    await expect(setup({ files, existing: [exe] }).handoff.imageGrid(many)).rejects.toThrow(/Too many/)
    await expect(setup({ files, existing: [exe], spawnError: true }).handoff.imageGrid(['a-1'])).rejects.toThrow(/Could not start/)
  })

  it('opens the server page and shows the picture in Explorer', async () => {
    const { handoff, calls } = setup()
    await handoff.openInComfy({ file: 'D:\\lib\\x.png' } as LibraryItem, 'http://127.0.0.1:8188')
    expect(calls).toEqual(['open http://127.0.0.1:8188', 'show D:\\lib\\x.png'])
  })

  it('refuses a video: the two programs open pictures only', async () => {
    const exe = 'C:\\IG.exe'
    const files = installedJson({ 'image-grid': { launchPath: exe }, 'image-tournament': { launchPath: exe } })
    const { handoff, spawned } = setup({ files, existing: [exe] })
    await expect(handoff.imageGrid(['a-1', 'clip-1'])).rejects.toThrow(/Videos cannot be sent to RulZ Image Grid/)
    await expect(handoff.imageTournament(['clip-1'])).rejects.toThrow(/Videos cannot be sent to RulZ Image Tournament/)
    expect(spawned).toHaveLength(0)
  })
})
