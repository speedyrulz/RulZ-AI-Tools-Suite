import { promises, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { AppState, Job } from '@shared/types'
import { pythonEnv, withPath } from '../../src/main/engine/env'
import { explainExit, lastUsefulLine } from '../../src/main/engine/failure'
import { Lines } from '../../src/main/engine/lines'
import { isAtOrInside, isFullPath, JsonFile } from '../../src/main/files'
import { checkEngineFolder, engineFolderIn } from '../../src/main/folders'
import { noteFor, notificationFor } from '../../src/main/jobEnd'
import { quitGuard } from '../../src/main/quit'
import { AppStore } from '../../src/main/store'
import { restoreBounds } from '../../src/main/windowBounds'
import { put, tempFolder } from './helpers'

describe('lines', () => {
  const read = (chunks: Buffer[], progress = false): string[] => {
    const out: string[] = []
    const lines = new Lines((l) => out.push(l), progress)
    chunks.forEach((c) => lines.push(c))
    lines.end()
    return out
  }

  it('puts lines together that come in pieces, also in the middle of a letter', () => {
    const bytes = Buffer.from('{"a":"Größe"}\r\n\n{"b":2}\nrest')
    for (const size of [1, 2, 3, 7]) {
      const chunks = Array.from({ length: Math.ceil(bytes.length / size) }, (_, i) => bytes.subarray(i * size, (i + 1) * size))
      expect(read(chunks)).toEqual(['{"a":"Größe"}', '{"b":2}', 'rest'])
    }
  })

  it('keeps only the last text of a progress bar', () => {
    expect(read([Buffer.from(' 10%|#\r 20%|##\r'), Buffer.from(' 30%|###'), Buffer.from('\r\nnext\n')], true)).toEqual([' 30%|###', 'next'])
  })
})

describe('why the engine ended', () => {
  it('finds the last error among progress bars, warnings and traces', () => {
    const log = ['Loading', 'Traceback (most recent call last):', '  File "x.py", line 3, in f', 'RuntimeError: shapes do not fit', 'UserWarning: old call', ' 50%|#####     | 4/8 [00:01<00:01, 2.1it/s]']
    expect(lastUsefulLine(log)).toBe('RuntimeError: shapes do not fit')
    expect(explainExit(1, log, 'during the render')).toMatch(/stopped unexpectedly during the render.*RuntimeError: shapes do not fit$/)
  })

  it('has a sentence for graphics memory, the paging file, a full drive and a missing library', () => {
    expect(explainExit(1, ['torch.OutOfMemoryError: CUDA out of memory. Tried'], '')).toMatch(/graphics card ran out of memory/)
    expect(explainExit(1, ['OSError: [WinError 1455] The paging file is too small'], '')).toMatch(/paging file is too small/)
    expect(explainExit(1, ['OSError: [Errno 28] No space left on device'], '')).toMatch(/drive is full/)
    expect(explainExit(-1073741515, [], '')).toMatch(/Visual C\+\+ runtime/)
    expect(explainExit(3221225477, [], 'during the render')).toMatch(/left no message \(exit code 3221225477\)/)
  })
})

describe('the environment of Python', () => {
  it('has nothing of other Pythons and only one spelling of a name', () => {
    const env = pythonEnv({ CUDA_VISIBLE_DEVICES: '1' }, { Path: 'C:\\w', PYTHONPATH: 'x', PIP_INDEX_URL: 'x', CONDA_PREFIX: 'x', VIRTUAL_ENV: 'x', UV_CACHE_DIR: 'x', cuda_visible_devices: '0', HF_HOME: 'keep' })
    expect(env).toEqual({ Path: 'C:\\w', HF_HOME: 'keep', PYTHONNOUSERSITE: '1', CUDA_VISIBLE_DEVICES: '1' })
    expect(withPath(env, ['C:\\conda'], ';').Path).toBe('C:\\conda;C:\\w')
  })
})

describe('files', () => {
  it('keeps a damaged file and writes the last of several changes', async () => {
    const path = join(tempFolder(), 'a.json')
    writeFileSync(path, '{"half":')
    const file = new JsonFile(path)
    expect(file.read()).toBeNull()
    expect(readFileSync(`${path}.bak`, 'utf8')).toBe('{"half":')
    await Promise.all([file.write({ n: 1 }), file.write({ n: 2 })])
    expect(new JsonFile(path).read()).toEqual({ n: 2 })
  })

  it('writes only the newest of the changes that wait, and tells everyone when that does not work', async () => {
    const folder = join(tempFolder(), 'data')
    const path = join(folder, 'a.json')
    const file = new JsonFile(path)
    writeFileSync(folder, '') // a file where the folder should be
    const both = await Promise.allSettled([file.write({ n: 1 }), file.write({ n: 2 })])
    expect(both.map((b) => b.status)).toEqual(['rejected', 'rejected'])
    rmSync(folder)
    const write = vi.spyOn(promises, 'writeFile')
    await Promise.all(Array.from({ length: 50 }, (_v, n) => file.write({ n })))
    expect(new JsonFile(path).read()).toEqual({ n: 49 })
    expect(write).toHaveBeenCalledTimes(1)
    write.mockRestore()
  })

  it('knows full paths and what is inside a folder', () => {
    expect(['C:\\a', 'd:/b', '\\\\nas\\share', '\\\\192.168.1.5\\films\\a.mp4', '\\\\nas.local\\films'].every((p) => isFullPath(p, 'win32'))).toBe(true)
    expect(['a.mp4', 'C:a', '\\a', '\\\\?\\C:\\a', '\\\\.\\pipe\\a', '\\\\./pipe/a', '\\\\..\\x\\a', '/a', '', null, 'C:\\a\0b'].some((p) => isFullPath(p, 'win32'))).toBe(false)
    const root = tempFolder()
    expect(isAtOrInside(join(root, 'a', 'b'), root)).toBe(true)
    expect(isAtOrInside(root, join(root, 'a'))).toBe(false)
    expect(isAtOrInside(join(root, '..more'), root)).toBe(true)
  })
})

describe('the engine folder', () => {
  it('is a folder of its own when the picked one has other files in it', async () => {
    const root = tempFolder()
    expect(await engineFolderIn(root)).toBe(root)
    put(join(root, 'photo.png'))
    expect(await engineFolderIn(root)).toBe(join(root, 'RulZ Video Upscaler Engine'))
    put(join(root, 'state.json'))
    expect(await engineFolderIn(root)).toBe(root)
    // An install that did not get to its end.
    const begun = tempFolder()
    put(join(begun, 'cache', 'x'))
    put(join(begun, 'wangp-0a1b2c3', 'wgp.py'))
    expect(await engineFolderIn(begun)).toBe(begun)
    // What an old failed install left does not hide the finished engine beside it.
    put(join(begun, 'RulZ Video Upscaler Engine', 'state.json'))
    expect(await engineFolderIn(begun)).toBe(join(begun, 'RulZ Video Upscaler Engine'))
  })

  it('refuses long paths, the program folder, network drives and folders without write access', async () => {
    const root = tempFolder()
    const rules = { installDir: join(root, 'program'), platform: 'win32', realPath: async (p: string) => p }
    await expect(checkEngineFolder(join(root, 'x'.repeat(100)), rules)).rejects.toThrow(/fewer than 100/)
    await expect(checkEngineFolder(join(root, 'program', 'engine'), rules)).rejects.toThrow(/an update empties it/)
    await expect(checkEngineFolder('\\\\nas\\share\\engine', rules)).rejects.toThrow(/network drive/)
    await expect(checkEngineFolder(join(root, 'e'), { ...rules, realPath: async () => '\\\\nas\\e' })).rejects.toThrow(/network drive/)
    await expect(checkEngineFolder(join(put(join(root, 'file')), 'e'), rules)).rejects.toThrow(/cannot write to/)
    await expect(checkEngineFolder(join(root, 'fine'), rules)).resolves.toBeUndefined()
  })
})

describe('the state for the window', () => {
  it('is sent at most five times a second, and at once when asked', () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] })
    try {
      const sent: AppState[] = []
      const store = new AppStore({ opening: null } as Omit<AppState, 'seq'>, (s) => sent.push(s))
      for (let i = 0; i < 100; i++) {
        store.update({ opening: String(i) })
        vi.advanceTimersByTime(10)
      }
      expect(sent.length).toBeGreaterThanOrEqual(5)
      expect(sent.length).toBeLessThanOrEqual(6)
      store.update({ opening: 'last' })
      store.flush()
      expect(sent.at(-1)).toMatchObject({ opening: 'last', seq: 102 })
      const count = sent.length
      store.flush()
      vi.advanceTimersByTime(1000)
      expect(sent).toHaveLength(count)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('the end of a render', () => {
  const job = { id: 'j', state: 'done', sourceName: 'clip.mp4', elapsed: 61 } as Job

  it('writes a note for the launcher, but not for a render that was stopped', () => {
    expect(noteFor(job, 5)).toMatchObject({ app: 'rulz-video-upscaler', result: 'done', title: 'clip.mp4', where: 'pc', at: 5, seconds: 61 })
    expect(noteFor({ ...job, state: 'error', error: 'secret' }, 5)).toMatchObject({ result: 'failed' })
    expect(JSON.stringify(noteFor({ ...job, state: 'error', error: 'secret' }, 5))).not.toContain('secret')
    expect(noteFor({ ...job, state: 'stopped' }, 5)).toBeNull()
  })

  it('shows a notification after a minute, unless the window is in front', () => {
    expect(notificationFor(job, false)?.body).toBe('clip.mp4')
    expect(notificationFor(job, true)).toBeNull()
    expect(notificationFor({ ...job, elapsed: 59 }, false)).toBeNull()
    expect(notificationFor({ ...job, state: 'error' }, false)?.title).toBe('The render failed')
    expect(notificationFor({ ...job, state: 'stopped' }, false)).toBeNull()
  })
})

describe('the window and the quit', () => {
  it('opens where it was, never smaller than its minimum and never off the screen', () => {
    const screens = [{ x: 0, y: 0, width: 2560, height: 1400 }]
    expect(restoreBounds(null, screens)).toEqual({ width: 1440, height: 900, maximized: false })
    expect(restoreBounds({ x: 10, y: 20, width: 500, height: 400 }, screens)).toEqual({ x: 10, y: 20, width: 1100, height: 720, maximized: false })
    expect(restoreBounds({ x: 9000, y: 20, width: 1200, height: 800, maximized: true }, screens)).toEqual({ width: 1200, height: 800, maximized: true })
  })

  it('holds the quit until the clean-up is over, but not for ever', async () => {
    const quit = vi.fn()
    const event = { preventDefault: vi.fn() }
    let done: () => void = () => undefined
    const hold = quitGuard(quit, 60_000)
    hold(event, () => new Promise<void>((r) => (done = r)))
    hold(event, () => Promise.reject(new Error('only once')))
    expect(event.preventDefault).toHaveBeenCalledTimes(2)
    expect(quit).not.toHaveBeenCalled()
    done()
    await vi.waitFor(() => expect(quit).toHaveBeenCalledTimes(1))
    hold(event, async () => undefined)
    expect(event.preventDefault).toHaveBeenCalledTimes(2)

    const late = vi.fn()
    quitGuard(late, 20)(event, () => new Promise(() => undefined))
    await vi.waitFor(() => expect(late).toHaveBeenCalledTimes(1))
  })
})

