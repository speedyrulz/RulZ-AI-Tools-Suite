// The first file of the app (src/main/boot.ts): the compile cache is on before the app's own program is loaded, and
// nothing that goes wrong with it keeps the app from starting.
import { readFileSync } from 'node:fs'
import { basename, join, resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const seen = vi.hoisted(() => ({ order: [] as string[], userData: '/profile' as string | null, cacheFails: false, appFails: false }))

vi.mock('electron', () => ({
  app: {
    getPath: (name: string) => {
      if (seen.userData === null) throw new Error(`Failed to get '${name}' path`)
      return seen.userData
    }
  }
}))
vi.mock('node:module', () => ({
  enableCompileCache: (dir: string) => {
    seen.order.push(`cache ${dir}`)
    if (seen.cacheFails) throw new Error('no cache')
  }
}))

/** Everything as at a new start: the app's own file (a stand-in) is loaded anew, and says so. */
const fresh = (state: Partial<typeof seen> = {}): void => {
  vi.resetModules()
  Object.assign(seen, { order: [], userData: '/profile', cacheFails: false, appFails: false, ...state })
  vi.doMock('../src/main/index', () => {
    seen.order.push('app')
    if (seen.appFails) throw new Error('the app is broken')
    return {}
  })
}
const boot = async (): Promise<void> => {
  await import('../src/main/boot')
  await vi.waitFor(() => expect(seen.order).toContain('app'))
}

describe('the first file', () => {
  const env = process.env.RULZ_AGENT_USER_DATA
  beforeEach(() => {
    fresh()
    delete process.env.RULZ_AGENT_USER_DATA
  })
  afterEach(() => {
    if (env === undefined) delete process.env.RULZ_AGENT_USER_DATA
    else process.env.RULZ_AGENT_USER_DATA = env
  })

  it('turns on the compile cache in the data folder, then loads the app', async () => {
    await boot()
    expect(seen.order).toEqual([`cache ${join('/profile', 'compile-cache')}`, 'app'])
  })

  it('keeps the cache in the data folder a test gave', async () => {
    process.env.RULZ_AGENT_USER_DATA = 'some/données'
    await boot()
    expect(seen.order).toEqual([`cache ${join(resolve('some/données'), 'compile-cache')}`, 'app'])
  })

  it('starts the app without a cache when there is no data folder, or the cache fails', async () => {
    fresh({ userData: null })
    await boot()
    expect(seen.order).toEqual(['app'])
    fresh({ cacheFails: true })
    await boot()
    expect(seen.order).toHaveLength(2)
  })

  it('leaves an error of the app uncaught, so that Electron shows it', async () => {
    fresh({ appFails: true })
    const thrown: (() => void)[] = []
    const immediate = vi.spyOn(globalThis, 'setImmediate').mockImplementation(((f: () => void) => void thrown.push(f)) as never)
    try {
      await import('../src/main/boot')
      for (let i = 0; i < 100 && !thrown.length; i++) await new Promise((r) => setTimeout(r, 5))
    } finally {
      immediate.mockRestore()
    }
    expect(thrown).toHaveLength(1)
    expect(thrown[0]).toThrow()
  })
})

describe('the build', () => {
  const app = resolve(__dirname, '..')

  it('starts boot.ts, which is a program file apart from the app and the PDF worker', async () => {
    const config = (await import('../electron.vite.config')).default as {
      main: { build: { rollupOptions: { input: Record<string, string> } } }
      renderer: { build?: { minify?: unknown } }
    }
    const input = config.main.build.rollupOptions.input
    expect(Object.entries(input).map(([out, file]) => [out, basename(file)])).toEqual([
      ['index', 'boot.ts'],
      ['agent', 'index.ts'],
      ['pdfWorker', 'worker.ts']
    ])
    expect(JSON.parse(readFileSync(join(app, 'package.json'), 'utf8')).main).toBe('./out/main/index.js')
    // The page's script is half as big, and read at every start.
    expect(config.renderer.build?.minify).toBe('esbuild')
  })

  it('run.bat builds the app when the file it starts is not there', () => {
    // Updated from source with an older build still in out/: a start file under a new name is not in it, and run.bat, which
    // looked for the old name, went on to "Unable to find Electron app".
    const main = (JSON.parse(readFileSync(join(app, 'package.json'), 'utf8')).main as string).replace('./', '').replaceAll('/', '\\')
    expect(readFileSync(join(app, 'run.bat'), 'utf8')).toContain(`if not exist "${main}" goto :build`)
  })
})
