// The first file of the main process turns on the compile cache and then loads the app. It needs Electron and cannot be
// loaded here, so its source is run with fakes.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import ts from 'typescript'
import { describe, expect, it } from 'vitest'
import { PREVIEW_FLAG } from '../src/main/preview/policy'

const app = join(__dirname, '..')

/** Runs boot.ts and returns what it did, in order. */
function boot(o: { argv?: string[]; userData?: () => string; enable?: () => void } = {}): string[] {
  const log: string[] = []
  const js = ts.transpileModule(readFileSync(join(app, 'src/main/boot.ts'), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
  const modules: Record<string, () => unknown> = {
    'node:module': () => ({ enableCompileCache: (dir: string) => (log.push(`cache ${dir}`), o.enable?.()), flushCompileCache: () => undefined }),
    'node:path': () => ({ join: (...parts: string[]) => parts.join('/') }),
    electron: () => ({ app: { getPath: o.userData ?? (() => 'data'), whenReady: () => new Promise(() => undefined) } }),
    './preview/policy': () => ({ PREVIEW_FLAG }),
    './index.js': () => void log.push('app')
  }
  new Function('require', 'exports', 'process', 'console', js)((name: string) => modules[name](), {}, { argv: ['electron', ...(o.argv ?? [])] }, { warn: () => log.push('warned') })
  return log
}

describe('the start of the main process', () => {
  it('turns the compile cache on before the app is loaded', () => {
    expect(boot()).toEqual(['cache data/compile-cache', 'app'])
  })

  it('loads the app without the cache when that fails', () => {
    const fail = (): never => {
      throw new Error('EACCES')
    }
    expect(boot({ userData: fail })).toEqual(['warned', 'app'])
    expect(boot({ enable: fail })).toEqual(['cache data/compile-cache', 'warned', 'app'])
  })

  it('leaves no cache in the folder of a preview', () => {
    expect(boot({ argv: [PREVIEW_FLAG] })).toEqual(['app'])
  })

  it('is what Electron is given, and what run.bat looks for', () => {
    expect(JSON.parse(readFileSync(join(app, 'package.json'), 'utf8')).main).toBe('./out/main/boot.js')
    expect(readFileSync(join(app, 'electron.vite.config.ts'), 'utf8')).toContain("boot: resolve(__dirname, 'src/main/boot.ts')")
    expect(readFileSync(join(app, 'run.bat'), 'utf8')).toContain('if not exist "out\\main\\boot.js" goto :build')
  })
})
