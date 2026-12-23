// Tests for the speed fixes of the 2026-12-23 launcher audit: the start with a drive that does not answer, the log view's
// blocks and slack, and when the Workflows window reads a step's items again.
import { mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { RunView } from '@shared/flow/window'
import { appendLogLines } from '@shared/log'
import type { AppView, InstalledInfo } from '@shared/types'
import { itemsKey } from '../src/renderer/src/flow/model'
import { logBlocks } from '../src/renderer/src/lib/logBlocks'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
const { AppManager, FIRST_LOOK_MS } = await import('../src/main/apps')
const { Reach } = await import('../src/main/reach')

describe('the start with an app on a drive that does not answer', () => {
  let root: string
  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), 'rulz-start-'))
  })
  afterEach(() => rm(root, { recursive: true, force: true }))

  it('init waits only a moment, and "Files missing" comes with one later send', async () => {
    await mkdir(join(root, 'catalog'))
    const store = new Store(join(root, 'data'))
    await store.init()
    const dir = '\\\\dead\\share\\image-grid'
    await store.setInstalled('image-grid', {
      dir, launchPath: `${dir}\\RulZ Image Grid.exe`, launchArgs: [], version: 'v1.0.0', method: 'zip', managed: true,
      installedAt: '2026-12-23T00:00:00.000Z', shortcuts: { desktop: null, startMenu: null }, components: [], needsSetup: false
    } as InstalledInfo)
    const sent: AppView[][] = []
    const LIMIT = 1500
    const m = new AppManager({
      store, catalogDir: join(root, 'catalog'), downloadsDir: join(root, 'downloads'), iconsDir: join(root, 'icons'),
      emitApps: (list) => sent.push(list), emitJob: () => undefined, emitLog: () => undefined,
      reach: new Reach({ limitMs: LIMIT, stat: () => new Promise(() => undefined) })
    })
    const missing = (list: AppView[]): boolean => list.find((v) => v.app.id === 'image-grid')!.missing
    const start = performance.now()
    await m.init()
    expect(performance.now() - start).toBeLessThan(LIMIT - 300)
    expect(FIRST_LOOK_MS).toBeLessThan(300)
    expect(missing(m.views())).toBe(false)
    expect(sent).toEqual([])
    // The same look goes on, and tells the window by itself.
    await m.lookAtInstalls()
    expect(sent.length).toBe(1)
    expect(missing(sent[0])).toBe(true)
  })
})

describe('the log view', () => {
  it('shows the same text in blocks, also with empty lines at their edges', () => {
    const lines = Array.from({ length: 450 }, (_, i) => ([199, 200, 399].includes(i) ? '' : `line ${i}`))
    const blocks = logBlocks(lines)
    expect(blocks.length).toBe(3)
    expect(blocks.join('')).toBe(lines.join('\n'))
    expect(blocks[0].endsWith('\n\n')).toBe(true)
    expect(logBlocks([])).toEqual([])
    expect(logBlocks(lines.slice(0, 200))).toEqual([lines.slice(0, 200).join('\n')])
  })

  it('new lines change only the last block', () => {
    const lines = Array.from({ length: 450 }, (_, i) => `line ${i}`)
    expect(logBlocks([...lines, 'new']).slice(0, 2)).toEqual(logBlocks(lines).slice(0, 2))
  })

  it('with slack a full log is cut only once it is that much longer', () => {
    const add = (log: string[], line: string): string[] => appendLogLines({ a: log }, [{ appId: 'a', line }], 5, 2).a
    let log = ['1', '2', '3', '4', '5']
    log = add(add(log, '6'), '7')
    expect(log).toEqual(['1', '2', '3', '4', '5', '6', '7'])
    expect(add(log, '8')).toEqual(['4', '5', '6', '7', '8'])
  })
})

describe('itemsKey: when the items of a step are read again', () => {
  const view = (over: object = {}, corrections: object = {}, train: object = {}): RunView =>
    ({
      state: {
        steps: { collect: { state: 'done', attempt: 1, out: 'steps/1-collect', progress: null, ...over }, train: { state: 'running', attempt: 1, out: null, progress: null, ...train } },
        corrections
      }
    }) as unknown as RunView
  const key = itemsKey(view(), 'collect')

  it('stays the same while another step works', () => {
    expect(key).not.toBeNull()
    expect(itemsKey(view({}, {}, { progress: { text: 'step 40 of 900' } }), 'collect')).toBe(key)
  })

  it('changes with a new attempt, folder or correction', () => {
    expect(itemsKey(view({ attempt: 2 }), 'collect')).not.toBe(key)
    expect(itemsKey(view({ out: 'steps/1-collect-2' }), 'collect')).not.toBe(key)
    expect(itemsKey(view({}, { collect: { leaveOut: ['a'], captions: {} } }), 'collect')).not.toBe(key)
  })

  it('is null (read at every change) while the step works, and without a run or step', () => {
    expect(itemsKey(view(), 'train')).toBeNull()
    expect(itemsKey(view(), 'other')).toBeNull()
    expect(itemsKey(view(), null)).toBeNull()
    expect(itemsKey(null, 'collect')).toBeNull()
  })
})
