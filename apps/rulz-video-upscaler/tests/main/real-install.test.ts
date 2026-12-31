// The whole install on a real Windows: about 6 GB of downloads and no models. It only runs with RULZ_REAL_INSTALL=1.
// RULZ_REAL_INSTALL_DIR names a short folder to keep, so that the next run goes on with what is there, and
// RULZ_REAL_INSTALL_CARD the generation of the card (20, 30, 40 or 50). The PC needs no card for it.
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { EngineHost } from '../../src/main/engine/host'
import { pythonEnv } from '../../src/main/engine/env'
import type { Generation } from '../../src/main/wangp/gpus'
import { Installer, installProblem } from '../../src/main/wangp/install'
import { Runner } from '../../src/main/wangp/run'
import { placesFor } from '../../src/main/wangp/steps'
import { APP_DIR, ENGINE_CODE, later, setup, tempFolder } from './helpers'

const wanted = process.env.RULZ_REAL_INSTALL === '1' && process.platform === 'win32'

describe.runIf(wanted)('the real install', () => {
  it('ends in an engine that answers', { timeout: 3 * 3600_000 }, async () => {
    const engineDir = process.env.RULZ_REAL_INSTALL_DIR ?? tempFolder()
    const runner = new Runner()
    later(() => runner.killAllSync())
    const { installed, tried } = await new Installer({ setup, run: runner.run, fetch }).install({
      engineDir,
      generation: (process.env.RULZ_REAL_INSTALL_CARD ?? '40') as Generation,
      cudaVars: {},
      signal: new AbortController().signal,
      onProgress: () => undefined,
      onLine: (line) => console.log(line)
    })
    expect(tried).toMatchObject({ python: setup.pins.python, cuda: setup.pins.torch.cuda })
    const places = placesFor(engineDir, installed.dir, setup.pins.uv.version)
    expect(await installProblem(places, setup)).toBeNull()

    const host = new EngineHost()
    later(() => host.dispose())
    const folder = (name: string): string => join(engineDir, name)
    await host.ensure({
      command: places.python,
      args: ['-I', '-u', '-X', 'utf8', join(ENGINE_CODE, 'service.py'), '--work', folder('work'), '--wangp', places.root, '--config', folder('config'), '--models', folder('models'), '--loras', folder('loras')],
      cwd: engineDir,
      env: pythonEnv({})
    })
    expect(await host.request('open', { path: join(APP_DIR, 'build', 'icon.png') })).toMatchObject({ kind: 'image', frames: 1 })
  })
})
