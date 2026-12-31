import { mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { detectOwn, type DetectDeps, type OwnWangp } from '../../src/main/wangp/detect'
import type { Run } from '../../src/main/wangp/run'
import { CARD, clip, pcWith, put, ran, setup, startApp, tempFolder, until } from './helpers'

const python = (folder: string, conda = false): string => (process.platform === 'win32' ? join(folder, ...(conda ? [] : ['Scripts']), 'python.exe') : join(folder, 'bin', 'python'))

/** Answers for every Python like WanGP's own, unless its path holds "empty". */
const inspect =
  (change: Record<string, unknown> = {}): Run =>
  async (command) =>
    ran(`@rulz ${JSON.stringify({ python: '3.11.14', prefix: command, cuda: '13.0', packages: { torch: command.includes('empty') ? null : '2.10.0+cu130' }, ...change })}`)

function wangp(root: string, version = '24.11'): string {
  for (const file of ['setup_config.json', 'shared/api.py']) put(join(root, file), '{}')
  put(join(root, 'wgp.py'), `import os\nWanGP_version = "${version}"\n`)
  return root
}

const look = (picked: string, d: Partial<DetectDeps> = {}): Promise<OwnWangp> => detectOwn(picked, { run: inspect(), pins: setup.pins, ...d })
const envs = (root: string, active: string, list: Record<string, unknown>): void => writeFileSync(join(root, 'envs.json'), JSON.stringify({ active, envs: list }))

describe('a WanGP the person has', () => {
  it('is found in the folder or in its "app" folder', async () => {
    const root = tempFolder()
    wangp(join(root, 'app'))
    put(python(join(root, 'app', 'env_uv')))
    for (const picked of [root, join(root, 'app')]) {
      expect(await look(picked)).toMatchObject({ root: join(root, 'app'), version: '24.11', tested: true, python: python(join(root, 'app', 'env_uv')), path: [], models: [join(root, 'app')], loras: null })
    }
    await expect(look(tempFolder())).rejects.toThrow(/There is no WanGP in .*Choose the folder that holds wgp\.py/)
  })

  it('uses the environment WanGP says it uses', async () => {
    const root = wangp(tempFolder())
    for (const name of ['env_uv', 'env_venv']) put(python(join(root, name)))
    envs(root, 'env_venv', { env_uv: { type: 'uv', path: '.\\env_uv' }, env_venv: { type: 'venv', path: '.\\env_venv' } })
    expect((await look(root)).python).toBe(python(join(root, 'env_venv')))
  })

  it('can have a Conda environment elsewhere', async () => {
    const root = wangp(tempFolder())
    const folder = join(tempFolder(), 'miniconda', 'envs', 'wangp')
    put(python(folder, true))
    envs(root, 'conda', { conda: { type: 'conda', path: folder } })
    const found = await look(root)
    expect(found.python).toBe(python(folder, true))
    expect(found.path).toEqual([folder, join(folder, 'Library', 'bin'), join(folder, 'Scripts')])
  })

  it('must have one working environment', async () => {
    const root = wangp(tempFolder())
    await expect(look(root)).rejects.toThrow(/No working Python environment was found/)
    put(python(join(root, 'env')))
    await expect(look(root, { run: inspect({ packages: { torch: null } }) })).rejects.toThrow(/No working Python environment/)
    put(python(join(root, 'venv')))
    await expect(look(root)).rejects.toThrow(/several Python environments/)
    envs(root, 'none', { none: { type: 'none', path: '' } })
    await expect(look(root)).rejects.toThrow(/Python outside its folder/)
  })

  it('must be new enough, and says when it was not tested', async () => {
    const root = wangp(tempFolder(), '24.9')
    put(python(join(root, 'env_uv')))
    await expect(look(root)).rejects.toThrow('WanGP 24.9 is too old for this app, which needs 24.10 or newer. Update WanGP, or use the copy the app installs.')
    for (const [version, status] of [['24.10', 'warn'], ['24.11', 'ok'], ['25.0', 'warn']]) {
      wangp(root, version)
      const found = await look(root)
      expect(found.tested).toBe(status === 'ok')
      expect(found.checks.find((c) => c.id === 'version')?.status).toBe(status)
    }
    writeFileSync(join(root, 'wgp.py'), 'print("no version")')
    await expect(look(root)).rejects.toThrow(/version of the WanGP in .* could not be read/)
  })

  it('needs a PyTorch for the card', async () => {
    const root = wangp(tempFolder())
    put(python(join(root, 'env_uv')))
    const status = async (change: Record<string, unknown>): Promise<string | undefined> => (await look(root, { run: inspect(change) })).checks.find((c) => c.id === 'python')?.status
    expect(await status({})).toBe('ok')
    expect(await status({ cuda: null })).toBe('fail')
    expect(await status({ cuda: '12.8' })).toBe('warn')
    expect(await status({ python: '3.12.1' })).toBe('warn')
  })

  it('is left alone while its manager works on it', async () => {
    const root = tempFolder()
    wangp(join(root, 'app'))
    put(join(root, '.manager', 'active_operation.json'))
    await expect(look(root)).rejects.toThrow(/WanGP Manager is changing this WanGP/)
  })

  it('shares its model folders', async () => {
    const root = wangp(tempFolder())
    put(python(join(root, 'env_uv')))
    const far = tempFolder()
    mkdirSync(join(root, 'models here'))
    writeFileSync(join(root, 'wgp_config.json'), JSON.stringify({ checkpoints_paths: [far, 'models here', join(far, 'gone'), 5, ''], loras_root: join(far, 'loras') }))
    expect(await look(root)).toMatchObject({ models: [far, join(root, 'models here')], loras: null })
    mkdirSync(join(far, 'loras'))
    expect((await look(root)).loras).toBe(join(far, 'loras'))
    mkdirSync(join(root, 'ckpts'))
    rmSync(join(root, 'wgp_config.json'))
    expect((await look(root)).models).toEqual([join(root, 'ckpts'), root])
  })
})

describe('using it in the app', () => {
  it('needs no install, and goes back to the copy of the app', async () => {
    let looks = 0
    let wait: Promise<unknown> = Promise.resolve()
    const a = await startApp({ deps: { run: pcWith(CARD, async (...call) => (looks++, await wait, inspect()(...call))) } })
    const root = join(a.root, 'mine')
    wangp(join(root, 'app'))
    put(python(join(root, 'app', 'env_uv')))
    mkdirSync(join(root, 'app', 'loras'))
    a.answers.folder = root
    expect(await a.call('pickFolder', 'wangp')).toEqual({ ok: true, value: join(root, 'app') })
    expect(a.state()).toMatchObject({ settings: { engineSource: 'own', ownWangp: join(root, 'app') }, engine: { status: 'ready', source: 'own', folder: join(root, 'app'), updateReady: false } })
    expect((await a.call('install')).message).toMatch(/nothing to install/)

    await a.app.engine.start()
    const { args } = (await a.app.host.request('echo', { text: '' })) as { args: string[] }
    const engine = join(a.root, 'engine')
    expect(args.slice(args.indexOf('--wangp'))).toEqual(['--wangp', join(root, 'app'), '--config', join(engine, 'config'), '--models', join(engine, 'models'), '--loras', join(engine, 'loras'), '--shared-models', join(root, 'app'), '--shared-loras', join(root, 'app', 'loras')])

    // A render that was started while the app looked at the folder goes on.
    await a.call('clearFolder', 'wangp')
    await a.call('openDropped', clip(a.root))
    await until(() => !a.state().source!.looking)
    let goOn: (value?: unknown) => void = () => undefined
    wait = new Promise((done) => (goOn = done))
    looks = 0
    const pick = a.call('pickFolder', 'wangp')
    await until(() => looks)
    expect((await a.call('start')).ok).toBe(true)
    goOn()
    expect((await pick).message).toMatch(/A render is running/)
    expect(a.state().settings.engineSource).toBe('app')
    await until(() => a.state().job?.state === 'done')
    expect((await a.call('pickFolder', 'wangp')).ok).toBe(true)

    rmSync(join(root, 'app', 'wgp.py'))
    await a.call('checkEngine')
    expect(a.state().engine).toMatchObject({ status: 'broken', problem: expect.stringMatching(/There is no WanGP/) })
    expect((await a.call('clearFolder', 'wangp')).ok).toBe(true)
    expect(a.state()).toMatchObject({ settings: { engineSource: 'app', ownWangp: null }, engine: { status: 'ready', source: 'app' } })
  })
})
