// Prompt library (0.72.0): fields, the "/" match, and the store with import and export. Temp folders only.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { cleanPrompt, fillPrompt, matchPrompts, parsePromptFile, promptFields, slashQuery, type SavedPrompt } from '../src/shared/prompts'
import { PromptStore } from '../src/main/prompts/store'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})
const tmp = (): string => {
  const d = mkdtempSync(join(tmpdir(), 'rulz-prompts-'))
  dirs.push(d)
  return d
}

describe('fields', () => {
  it('lists each field once with its default, and knows the built-in ones', () => {
    expect(promptFields('Write {{ length | five }} points for {{audience}} on {{date}}. Again {{Audience}} and {{clipboard}}.')).toEqual([
      { name: 'length', default: 'five', builtin: false },
      { name: 'audience', default: '', builtin: false },
      { name: 'date', default: '', builtin: true },
      { name: 'clipboard', default: '', builtin: true }
    ])
  })

  it('fills by name in any case, falling back to the default, and leaves other braces alone', () => {
    expect(fillPrompt('{{a|x}} {{B}} {{c|z}} {not} {{ 1bad }}', { A: 'one', b: 'two' })).toBe('one two z {not} {{ 1bad }}')
  })
})

describe('the / command', () => {
  const p = (title: string, uses = 0, text = 'x'): SavedPrompt => ({ id: title, title, text, createdAt: 0, updatedAt: 0, uses })

  it('is read only from a box that holds nothing but /word', () => {
    expect(slashQuery('/')).toBe('')
    expect(slashQuery('/sum')).toBe('sum')
    expect(slashQuery('/sum more')).toBeNull()
    expect(slashQuery('hi /sum')).toBeNull()
    expect(slashQuery('/usr/bin')).toBeNull()
  })

  it('lists titles that start with it first, then ones that contain it, the most used first', () => {
    const list = [p('Resummarize'), p('Summary short', 1), p('Summarize', 5), p('Translate', 0, 'then sum it up')]
    expect(matchPrompts(list, 'sum').map((x) => x.title)).toEqual(['Summarize', 'Summary short', 'Resummarize', 'Translate'])
    expect(matchPrompts(list, 'zzz')).toEqual([])
    expect(matchPrompts(list, '', 2).map((x) => x.title)).toEqual(['Summarize', 'Summary short'])
  })
})

describe('the store', () => {
  it('adds, changes, counts uses and deletes, kept between runs', async () => {
    const d = tmp()
    const path = join(d, 'prompts.json')
    const s = new PromptStore(path, () => 1000)
    let list = await s.save({ id: '', title: '  Summarize   this ', text: 'Summarize {{x}}' })
    expect(list).toHaveLength(1)
    const id = list[0].id
    expect(list[0]).toMatchObject({ title: 'Summarize this', uses: 0, createdAt: 1000 })
    list = await s.save({ id, title: 'Summarize', text: 'Summarize {{x|it}}' })
    expect(list[0]).toMatchObject({ id, title: 'Summarize', text: 'Summarize {{x|it}}' })
    await s.used(id)
    const again = new PromptStore(path)
    expect((await again.all())[0]).toMatchObject({ id, uses: 1 })
    await expect(s.save({ id: 'gone', title: 'a', text: 'b' })).rejects.toThrow(/deleted/)
    await expect(s.save({ id: '', title: '', text: 'b' })).rejects.toThrow(/title/)
    expect(await s.remove(id)).toEqual([])
  })

  it('exports without ids and counts, and an import skips prompts that are already there', async () => {
    const d = tmp()
    const s = new PromptStore(join(d, 'p.json'))
    await s.save({ id: '', title: 'A', text: 'one' })
    const out = join(d, 'out.json')
    expect(await s.exportFile(out)).toBe(1)
    const body = JSON.parse(readFileSync(out, 'utf8'))
    expect(body.prompts[0]).toEqual({ title: 'A', text: 'one', createdAt: expect.any(Number), updatedAt: expect.any(Number) })
    writeFileSync(out, JSON.stringify({ prompts: [...body.prompts, { title: 'B', text: 'two' }, { title: '', text: 'bad' }, 'junk'] }))
    const r = await s.importFile(out)
    expect([r.added, r.skipped]).toEqual([1, 1])
    expect(r.list.map((p) => p.title)).toEqual(['A', 'B'])
    writeFileSync(out, 'not json')
    await expect(s.importFile(out)).rejects.toThrow(/not JSON/)
  })

  it('reads a bare list or a { prompts } file, and refuses anything else', () => {
    expect(parsePromptFile([{ title: 'a', text: 'b' }], 0)).toHaveLength(1)
    expect(() => parsePromptFile({ nope: 1 }, 0)).toThrow(/no prompts/)
    expect(cleanPrompt({ title: 'a', text: '   ' }, 0)).toBeNull()
  })
})
