import { createHash } from 'node:crypto'
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { TEST_SET_MAX, testSetNameProblem, type TestSetContent } from '@shared/testSets'
import { TestSetService } from '../src/main/testSets/service'
import { NEWER_TEST_SETS_TEXT, parseTestSetContent } from '../src/main/testSets/store'

const WORKFLOW = {
  '1': { class_type: 'UNETLoader', inputs: { unet_name: 'x.safetensors', weight_dtype: 'default' } },
  '4': { class_type: 'CLIPLoader', inputs: { clip_name: 'te.safetensors', type: 'lumina2' } },
  '5': { class_type: 'CLIPTextEncode', inputs: { text: 'a red fox', clip: ['4', 0] } },
  '6': { class_type: 'CLIPTextEncode', inputs: { text: 'blurry', clip: ['4', 0] } },
  '7': { class_type: 'EmptyLatentImage', inputs: { width: 512, height: 512, batch_size: 1 } },
  '8': { class_type: 'KSampler', inputs: { model: ['1', 0], positive: ['5', 0], negative: ['6', 0], latent_image: ['7', 0], seed: 42, steps: 20, cfg: 4 } },
  '9': { class_type: 'VAELoader', inputs: { vae_name: 'ae.safetensors' } },
  '10': { class_type: 'VAEDecode', inputs: { samples: ['8', 0], vae: ['9', 0] } },
  '11': { class_type: 'SaveImage', inputs: { images: ['10', 0], filename_prefix: 'out' } }
}

function setup() {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-testsets-'))
  const workflow = join(dir, 'flow.json')
  writeFileSync(workflow, JSON.stringify(WORKFLOW))
  const file = join(dir, 'test-sets.json')
  const content = (over: Partial<TestSetContent> = {}): TestSetContent => ({ workflowPath: workflow, rowKind: 'prompts', prompts: ['a', 'b'], seed: 7, seeds: [1, 2], ...over })
  return { dir, workflow, file, content, service: new TestSetService(file, () => 123) }
}

const saved = (file: string): { version: number; app: string; sets: Array<Record<string, unknown>> } => JSON.parse(readFileSync(file, 'utf8'))

describe('test set rules', () => {
  it('names are trimmed, 1 to 80 characters and unique ignoring case', () => {
    const sets = [{ id: '1', name: 'Faces' }]
    expect(testSetNameProblem('   ', sets)).toBe('Give the set a name.')
    expect(testSetNameProblem('x'.repeat(81), sets)).toBe('Use at most 80 characters.')
    expect(testSetNameProblem(`  ${'x'.repeat(80)}  `, sets)).toBeNull()
    expect(testSetNameProblem(' FACES ', sets)).toContain('already exists')
    expect(testSetNameProblem('faces', sets, '1')).toBeNull()
  })

  it('refuses content the Sweep form could not use, and keeps only the known fields', () => {
    const ok: TestSetContent = { workflowPath: 'C:\\w\\flow.json', rowKind: 'prompts', prompts: [' a '], seed: 0, seeds: [] }
    expect(parseTestSetContent({ ...ok, merge: { a: 'x' } })).toEqual({ ...ok, prompts: ['a'] })
    for (const bad of [
      null,
      { ...ok, workflowPath: '' },
      { ...ok, rowKind: 'other' },
      { ...ok, prompts: [] },
      { ...ok, prompts: ['  '] },
      { ...ok, prompts: [1] },
      { ...ok, prompts: ['a', 'b', 'c', 'd', 'e'] },
      { ...ok, prompts: ['x'.repeat(2001)] },
      { ...ok, seed: -1 },
      { ...ok, seed: 1.5 },
      { ...ok, seeds: [1, 1] },
      { ...ok, seeds: [1, 2, 3, 4, 5] },
      { ...ok, rowKind: 'seeds' },
      { ...ok, rowKind: 'seeds', seeds: [1], prompts: ['a', 'b'] }
    ]) {
      expect(() => parseTestSetContent(bad)).toThrow()
    }
  })
})

describe('test sets file', () => {
  it('a missing file is an empty list', async () => {
    const { service } = setup()
    expect(await service.list()).toEqual({ sets: [], notice: null, locked: null })
  })

  it('saves, renames, updates and deletes, and stores the workflow hash it made itself', async () => {
    const { service, file, content, workflow, dir } = setup()
    // A hash handed in by the page is not used.
    const first = await service.save('  One ', { ...content(), workflowSha256: 'forged' } as never)
    const one = first.sets[0]
    expect(one.name).toBe('One')
    expect(one.workflowSha256).toBe(createHash('sha256').update(readFileSync(workflow)).digest('hex'))
    expect(saved(file)).toMatchObject({ version: 1, app: 'RulZ Model Merger', sets: [{ name: 'One' }] })
    await service.save('Two', content({ rowKind: 'seeds', prompts: ['p'] }))
    await expect(service.save('one', content())).rejects.toThrow('already exists')
    await expect(service.rename(one.id, 'TWO')).rejects.toThrow('already exists')
    expect((await service.rename(one.id, 'ONE')).sets[0].name).toBe('ONE')
    const updated = await service.update(one.id, content({ prompts: ['c'] }))
    expect(updated.sets[0]).toMatchObject({ id: one.id, name: 'ONE', prompts: ['c'] })
    expect((await service.delete(one.id)).sets.map((s) => s.name)).toEqual(['Two'])
    await expect(service.delete(one.id)).rejects.toThrow('not known')
    await expect(service.open('nope')).rejects.toThrow('not known')
    expect(readdirSync(dir).filter((n) => n.endsWith('.tmp'))).toEqual([])
  })

  it('runs changes one after another, so none is lost', async () => {
    const { service, content } = setup()
    await Promise.all(['a', 'b', 'c', 'd'].map((n) => service.save(n, content())))
    expect((await service.list()).sets.map((s) => s.name)).toEqual(['a', 'b', 'c', 'd'])
  })

  it(`holds at most ${TEST_SET_MAX} sets`, async () => {
    const { service, file, content } = setup()
    const sets = Array.from({ length: TEST_SET_MAX }, (_, i) => ({ id: `id${i}`, name: `set ${i}`, ...content(), workflowSha256: 'x' }))
    writeFileSync(file, JSON.stringify({ version: 1, sets }))
    await expect(service.save('one more', content())).rejects.toThrow('Delete one first')
    expect((await service.list()).sets).toHaveLength(TEST_SET_MAX)
  })

  it('does not save with a workflow that is missing or has a problem', async () => {
    const { service, content, dir, file } = setup()
    await expect(service.save('a', content({ workflowPath: join(dir, 'gone.json') }))).rejects.toThrow('could not be read')
    await expect(service.save('a', content({ workflowPath: 'flow.json' }))).rejects.toThrow('not valid')
    const bad = join(dir, 'bad.json')
    writeFileSync(bad, '{"nodes": []}')
    await expect(service.save('a', content({ workflowPath: bad }))).rejects.toThrow('problem')
    writeFileSync(bad, 'no')
    await expect(service.save('a', content({ workflowPath: bad }))).rejects.toThrow('not valid JSON')
    await expect(service.save(5 as never, content())).rejects.toThrow('name must be text')
    expect(readdirSync(dir)).not.toContain('test-sets.json')
    expect(await service.list()).toEqual({ sets: [], notice: null, locked: null })
    expect(file).toContain('test-sets.json')
  })

  it('says whether the workflow is the same, changed or missing, and Update stores the new state', async () => {
    const { service, content, workflow } = setup()
    const { sets } = await service.save('a', content())
    const id = sets[0].id
    expect((await service.open(id)).workflow).toBe('same')
    writeFileSync(workflow, JSON.stringify(WORKFLOW, null, 2))
    expect((await service.open(id)).workflow).toBe('changed')
    await service.update(id, content())
    expect((await service.open(id)).workflow).toBe('same')
    unlinkSync(workflow)
    const opened = await service.open(id)
    expect(opened.workflow).toBe('missing')
    expect(opened.set.prompts).toEqual(['a', 'b'])
    mkdirSync(workflow)
    expect((await service.open(id)).workflow).toBe('missing')
  })

  it('sets a damaged file aside and says so for the session', async () => {
    for (const text of ['{ not json', '{"version":1}', '[]']) {
      const { service, file, dir, content } = setup()
      writeFileSync(file, text)
      const list = await service.list()
      expect(list.sets).toEqual([])
      expect(list.notice).toContain('damaged')
      expect(readFileSync(join(dir, 'test-sets.damaged-123.json'), 'utf8')).toBe(text)
      expect((await service.list()).notice).toContain('damaged')
      expect((await service.save('a', content())).sets).toHaveLength(1)
    }
  })

  it('leaves broken sets out and keeps a copy of the old file', async () => {
    const { service, file, dir, content } = setup()
    const good = { id: '1', name: 'ok', ...content(), workflowSha256: 'x' }
    const text = JSON.stringify({ version: 1, sets: [good, null, { id: '2', name: 'no rows' }, { ...good, id: '3', name: 'OK' }, { ...good, name: 'same id' }] })
    writeFileSync(file, text)
    const list = await service.list()
    expect(list.sets.map((s) => s.name)).toEqual(['ok'])
    expect(list.notice).toContain('could not be read')
    expect(readFileSync(join(dir, 'test-sets.damaged-123.json'), 'utf8')).toBe(text)
    expect(saved(file).sets).toHaveLength(1)
  })

  it('neither reads nor changes a file of a newer version', async () => {
    const { service, file, content } = setup()
    const text = '{"version":2,"sets":{"other":"shape"}}'
    writeFileSync(file, text)
    expect(await service.list()).toEqual({ sets: [], notice: null, locked: NEWER_TEST_SETS_TEXT })
    await expect(service.save('a', content())).rejects.toThrow(NEWER_TEST_SETS_TEXT)
    await expect(service.delete('1')).rejects.toThrow(NEWER_TEST_SETS_TEXT)
    await expect(service.open('1')).rejects.toThrow(NEWER_TEST_SETS_TEXT)
    expect(readFileSync(file, 'utf8')).toBe(text)
  })

  it('does not write over a file it cannot read', async () => {
    const { service, file, content } = setup()
    mkdirSync(file)
    expect((await service.list()).locked).toContain('could not be read')
    await expect(service.save('a', content())).rejects.toThrow('could not be read')
  })
})
