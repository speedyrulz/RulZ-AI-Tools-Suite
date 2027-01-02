// What a book's page shows is read again after every change of the outline: the dates of all scene files and entries.
import { promises as fs, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { NovelStore } from '../src/main/novel/store'

const bases: string[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const b of bases.splice(0)) rmSync(b, { recursive: true, force: true, maxRetries: 5 })
})

describe('the state of a book with many files', () => {
  it('looks at several files at once, and gives each its own words in the order of the outline', async () => {
    const base = mkdtempSync(join(tmpdir(), 'rulz-perf-novel-'))
    bases.push(base)
    const store = new NovelStore({ rootSetting: () => '', documents: () => base, trashItem: async () => undefined, emit: () => undefined, watch: false })
    const made = await store.createProject('Big')
    const scene = made.outline.chapters[0].scenes[0].file
    writeFileSync(join(made.folder, 'manuscript', scene), 'one two three')
    for (let i = 0; i < 20; i++) {
      writeFileSync(join(made.folder, 'manuscript', `loose-${i}.md`), 'word '.repeat(i + 1))
      writeFileSync(join(made.folder, 'bible', `entry-${String(i).padStart(2, '0')}.md`), `---\nname: Entry ${i}\n---\nText ${i}\n`)
    }

    const stat = fs.stat.bind(fs)
    const open = { manuscript: 0, bible: 0 }
    const most = { manuscript: 0, bible: 0 }
    vi.spyOn(fs, 'stat').mockImplementation((async (path: string) => {
      const kind = /[\\/]manuscript[\\/]/.test(path) ? 'manuscript' : /[\\/]bible[\\/]/.test(path) ? 'bible' : null
      if (!kind) return stat(path)
      most[kind] = Math.max(most[kind], ++open[kind])
      try {
        await new Promise((r) => setTimeout(r, 2))
        return await stat(path)
      } finally {
        open[kind]--
      }
    }) as typeof fs.stat)

    const st = await store.openProject(made.folder)
    expect(most.manuscript).toBeGreaterThan(4)
    expect(most.bible).toBeGreaterThan(4)
    // Not all of them: thousands of scenes must not use up the open files.
    expect(most.manuscript).toBeLessThan(21)
    expect(Object.keys(st.words)[0]).toBe(`manuscript/${scene}`)
    expect(st.words[`manuscript/${scene}`]).toBe(3)
    for (let i = 0; i < 20; i++) expect(st.words[`manuscript/loose-${i}.md`]).toBe(i + 1)
    expect(st.bible.map((e) => e.name)).toEqual([...st.bible.map((e) => e.name)].sort())
    expect(st.bible).toHaveLength(20)
  })
})
