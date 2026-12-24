// The input files of a sweep and the records of what it read (src/main/grid/inputs.ts), over real temp folders with the path
// functions of the system the tests run on.
import { createHash } from 'node:crypto'
import { mkdir, mkdtemp, readdir, readFile, rm, stat, symlink, utimes, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import * as path from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import { applyInputNames, modelRecords, ownFoldersOf, stageInputs, type OwnFolders } from '../src/main/grid/inputs'

let root: string
let folders: OwnFolders

const sha = (text: string | Buffer): string => createHash('sha256').update(text).digest('hex')
const staged = (content: string, name: string): string => `rulz_${sha(content).slice(0, 16)}_${name}`

async function put(file: string, content: string | Buffer): Promise<void> {
  await mkdir(path.dirname(file), { recursive: true })
  await writeFile(file, content)
}
const inBase = (...parts: string[]): string => path.join(folders.base, ...parts)
const inComfy = (...parts: string[]): string => path.join(folders.comfy, ...parts)
const inputFiles = async (): Promise<string[]> => (await readdir(inBase('input')).catch(() => [] as string[])).sort()

const load = (image: unknown, classType = 'LoadImage'): { class_type: string; inputs: Record<string, unknown> } => ({ class_type: classType, inputs: { image } })

beforeEach(async () => {
  root = await mkdtemp(path.join(tmpdir(), 'grid-inputs-'))
  folders = { base: path.join(root, 'base'), comfy: path.join(root, 'ComfyUI'), models: path.join(root, 'models'), path }
})
afterEach(async () => {
  await rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 20 })
})

describe('stageInputs', () => {
  it('leaves a file of <base>\\input as it is, also when the ComfyUI folder has another one of that name', async () => {
    await put(inBase('input', 'a.png'), 'base')
    await put(inComfy('input', 'a.png'), 'comfy')
    const found = await stageInputs([{ '1': load('a.png') }], folders)
    expect(found.renames).toEqual([])
    expect(found.records).toEqual([{ kind: 'input', name: 'a.png', size: 4, mtimeMs: (await stat(inBase('input', 'a.png'))).mtimeMs, hash: sha('base') }])
    expect(await inputFiles()).toEqual(['a.png'])
  })

  it('copies a file only the ComfyUI folder has and renames every reader of it', async () => {
    await put(inComfy('input', 'a.png'), 'comfy')
    const prompts = [{ '1': load('a.png'), '2': load('a.png', 'LoadImageMask') }, { '1': load('a.png') }]
    const found = await stageInputs(prompts, folders)
    const name = staged('comfy', 'a.png')
    expect(found.renames).toEqual([
      { nodeId: '1', input: 'image', from: 'a.png', to: name },
      { nodeId: '2', input: 'image', from: 'a.png', to: name }
    ])
    expect(await inputFiles()).toEqual([name])
    expect(await readFile(inBase('input', name), 'utf8')).toBe('comfy')
    expect(found.records).toMatchObject([{ kind: 'input', name: 'a.png', size: 5, hash: sha('comfy') }])
    const sent = applyInputNames(prompts[0], found.renames)
    expect(sent).toMatchObject({ '1': { inputs: { image: name } }, '2': { inputs: { image: name } } })
    // The prompt that was passed in is not changed.
    expect(prompts[0]['1'].inputs.image).toBe('a.png')
  })

  it('finds a file in a sub-folder, written with either slash', async () => {
    await put(inComfy('input', 'sub', 'clip.mp4'), 'video')
    const prompt = { '1': { class_type: 'LoadVideo', inputs: { file: 'sub\\clip.mp4' } }, '2': { class_type: 'VHS_LoadVideo', inputs: { video: 'sub/clip.mp4' } } }
    const found = await stageInputs([prompt], folders)
    const name = staged('video', 'clip.mp4')
    expect(found.renames.map((r) => [r.nodeId, r.to])).toEqual([['1', name], ['2', name]])
    expect(await inputFiles()).toEqual([name])
    expect(found.records).toMatchObject([{ name: 'sub/clip.mp4' }])
  })

  it('always copies output and temp files into input, from the base folder first', async () => {
    await put(inBase('input', 'x.png'), 'the input one')
    await put(inBase('output', 'x.png'), 'own output')
    await put(inComfy('output', 'x.png'), 'comfy output')
    await put(inComfy('temp', 't.png'), 'temp one')
    const found = await stageInputs([{ '1': load('x.png [output]', 'LoadImageOutput'), '2': load('t.png [temp]') }], folders)
    expect(found.renames).toEqual([
      { nodeId: '1', input: 'image', from: 'x.png [output]', to: `${staged('own output', 'x.png')} [input]` },
      { nodeId: '2', input: 'image', from: 't.png [temp]', to: staged('temp one', 't.png') }
    ])
    expect(await readFile(inBase('input', staged('own output', 'x.png')), 'utf8')).toBe('own output')
    expect(found.records.map((r) => r.name)).toEqual(['x.png [output]', 't.png [temp]'])
  })

  it('keeps files of the same name with other content apart', async () => {
    await put(inComfy('input', 'one', 'p.png'), 'first')
    await put(inComfy('input', 'two', 'p.png'), 'second')
    const found = await stageInputs([{ '1': load('one/p.png'), '2': load('two/p.png') }], folders)
    expect(found.renames.map((r) => r.to)).toEqual([staged('first', 'p.png'), staged('second', 'p.png')])
    expect(await readFile(inBase('input', staged('second', 'p.png')), 'utf8')).toBe('second')
  })

  it('never replaces a file that has the wanted name but other content', async () => {
    await put(inComfy('input', 'a.png'), 'comfy')
    const taken = staged('comfy', 'a.png')
    await put(inBase('input', taken), 'somebody else')
    const found = await stageInputs([{ '1': load('a.png') }], folders)
    const next = `rulz_${sha('comfy').slice(0, 16)}_2_a.png`
    expect(found.renames[0].to).toBe(next)
    expect(await readFile(inBase('input', taken), 'utf8')).toBe('somebody else')
    expect(await readFile(inBase('input', next), 'utf8')).toBe('comfy')
  })

  it('does not copy again what is there already, and leaves no part file', async () => {
    await put(inComfy('input', 'a.png'), 'comfy')
    await stageInputs([{ '1': load('a.png') }], folders)
    const name = staged('comfy', 'a.png')
    const old = new Date('2020-01-01T00:00:00Z')
    await utimes(inBase('input', name), old, old)
    const again = await stageInputs([{ '1': load('a.png') }], folders)
    expect(again.renames[0].to).toBe(name)
    expect((await stat(inBase('input', name))).mtimeMs).toBe(old.getTime())
    expect(await inputFiles()).toEqual([name])
  })

  it('keeps a very long name short enough', async () => {
    const long = `${'n'.repeat(220)}.png`
    await put(inComfy('input', long), 'x')
    const found = await stageInputs([{ '1': load(long) }], folders)
    expect(found.renames[0].to.length).toBeLessThanOrEqual(230)
    expect(found.renames[0].to.endsWith('n.png')).toBe(true)
  })

  it('refuses a missing file, names it and both folders, and copies nothing', async () => {
    await put(inComfy('input', 'here.png'), 'here')
    const err = (await stageInputs([{ '1': load('here.png'), '2': load('gone.png'), '3': load('lost.png [output]') }], folders).catch((e: Error) => e)) as Error
    expect(err.message).toBe(
      `The workflow reads files that were not found: "gone.png" (looked in ${inBase('input')} and ${inComfy('input')}); "lost.png" (looked in ${inBase('output')} and ${inComfy('output')}). Put each file in one of those folders, or change the workflow.`
    )
    expect(await inputFiles()).toEqual([])
  })

  it('removes a partial copy of an earlier run, and nothing else', async () => {
    await put(path.join(folders.base, 'input', '.rulz-input-0123456789abcdef.tmp'), 'half')
    await put(path.join(folders.base, 'input', '.rulz-input-notes.tmp'), 'mine')
    await put(path.join(folders.comfy, 'input', 'new.png'), 'new')
    await stageInputs([{ '1': load('new.png') }], folders)
    const left = await inputFiles()
    expect(left).toHaveLength(2)
    expect(left).toContain('.rulz-input-notes.tmp')
  })

  it('refuses ".." and leaves full paths to ComfyUI', async () => {
    await put(path.join(folders.comfy, 'secret.png'), 'secret')
    for (const name of ['../secret.png', 'sub/../../secret.png', '.. [output]']) {
      await expect(stageInputs([{ '1': load(name) }], folders)).rejects.toThrow('not inside a ComfyUI folder')
    }
    for (const name of ['/etc/secret.png', '\\secret.png', 'C:\\secret.png', path.join(folders.comfy, 'secret.png')]) {
      expect(await stageInputs([{ '1': load(name) }], folders)).toEqual({ renames: [], records: [] })
    }
    expect(await inputFiles()).toEqual([])
  })

  it('refuses a file a link leads to outside its folder', async () => {
    await put(path.join(root, 'private', 'secret.png'), 'secret')
    await mkdir(inComfy('input'), { recursive: true })
    // A junction needs no special right on Windows; elsewhere this is a plain folder link.
    await symlink(path.join(root, 'private'), inComfy('input', 'link'), 'junction')
    await expect(stageInputs([{ '1': load('link/secret.png') }], folders)).rejects.toThrow(`"link/secret.png" in ${inComfy('input')} is a link that leads outside that folder`)
    expect(await inputFiles()).toEqual([])
  })

  it('takes a ComfyUI input folder that is itself a link', async () => {
    await put(path.join(root, 'elsewhere', 'a.png'), 'linked')
    await mkdir(folders.comfy, { recursive: true })
    await symlink(path.join(root, 'elsewhere'), inComfy('input'), 'junction')
    const found = await stageInputs([{ '1': load('a.png') }], folders)
    expect(found.renames[0].to).toBe(staged('linked', 'a.png'))
  })

  it('ignores links, empty values and nodes that load no input file', async () => {
    const prompt = { '1': load(['5', 0]), '2': load(''), '3': load('   '), '4': { class_type: 'SomethingElse', inputs: { image: 'nope.png' } } }
    expect(await stageInputs([prompt], folders)).toEqual({ renames: [], records: [] })
  })
})

/** A .safetensors file with one tensor of one byte. */
function safetensors(tag: string): { bytes: Buffer; header: Buffer } {
  const header = Buffer.from(JSON.stringify({ __metadata__: { tag }, w: { dtype: 'U8', shape: [1], data_offsets: [0, 1] } }))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  return { bytes: Buffer.concat([length, header, Buffer.from([7])]), header }
}

describe('modelRecords', () => {
  it('records each model and LoRA once, with the hash of its header, and leaves out what cannot be read', async () => {
    const a = safetensors('a')
    const l = safetensors('l')
    await put(path.join(folders.models, 'diffusion_models', 'sub', 'a.safetensors'), a.bytes)
    await put(path.join(folders.models, 'loras', 'l.safetensors'), l.bytes)
    await put(path.join(folders.models, 'diffusion_models', 'broken.safetensors'), 'not one')
    const records = await modelRecords(
      {
        models: [
          { kind: 'diffusion', name: 'sub\\a.safetensors' },
          { kind: 'diffusion', name: 'sub/a.safetensors' },
          { kind: 'diffusion', name: 'broken.safetensors' },
          { kind: 'diffusion', name: 'gone.safetensors' },
          { kind: 'diffusion', name: '../outside.safetensors' }
        ],
        loras: ['l.safetensors']
      },
      folders
    )
    expect(records).toEqual([
      { kind: 'model', name: 'sub/a.safetensors', size: a.bytes.length, mtimeMs: expect.any(Number), hash: sha(a.header) },
      { kind: 'lora', name: 'l.safetensors', size: l.bytes.length, mtimeMs: expect.any(Number), hash: sha(l.header) }
    ])
  })

  it('looks checkpoints up in their own folder', async () => {
    await put(path.join(folders.models, 'checkpoints', 'c.safetensors'), safetensors('c').bytes)
    expect(await modelRecords({ models: [{ kind: 'checkpoint', name: 'c.safetensors' }], loras: [] }, folders)).toMatchObject([{ kind: 'model', name: 'c.safetensors' }])
  })
})

describe('ownFoldersOf', () => {
  it('takes the folders of the launch settings, and none without a running server', () => {
    expect(ownFoldersOf(null)).toBeNull()
    expect(ownFoldersOf({ ...DEFAULT_SETTINGS.ownServer, comfyDir: 'C:\\ai\\ComfyUI', baseDir: 'D:\\base', modelsDir: '' })).toEqual({
      base: 'D:\\base',
      comfy: 'C:\\ai\\ComfyUI',
      models: 'C:\\ai\\ComfyUI\\models'
    })
  })
})
