import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync, existsSync, statSync, symlinkSync } from 'node:fs'
import { execSync } from 'node:child_process'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { unzipSync } from 'fflate'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { GuidedBookFormat } from '@shared/guided'
import { buildBook, type Book } from '@shared/guidedBook'
import {
  BOOK_FOLDER_MESSAGE,
  BOOK_NO_NAME_MESSAGE,
  BookExportError,
  bookFileName,
  checkExportFolder,
  ensureExportsFolder,
  exportBookFiles,
  findLeftovers,
  orderedFormats,
  publishBookFiles,
  renderBookFile,
  zipParts
} from '../src/main/guided/bookFiles'
import { epubParts } from '@shared/guidedBook'
import { findAll, findOne, parseXml } from './helpers/xmlWellFormed'

const NOW = new Date('2026-12-10T12:00:00Z')
const dec = new TextDecoder()

function makeBook(author: string | null = null, language = 'en'): Book {
  const r = buildBook(
    {
      title: 'The Long Night',
      chapters: [
        {
          chapterId: 'c1',
          heading: 'Chapter 1: Arrival',
          scenes: [{ sceneId: 's1', label: 'Chapter 1, Scene 1', source: 'approved', approvalId: 'a', fileHash: 'h', words: 4 }]
        },
        {
          chapterId: 'c2',
          heading: 'Chapter 2',
          scenes: [{ sceneId: 's2', label: 'Chapter 2, Scene 1', source: 'approved', approvalId: 'b', fileHash: 'i', words: 4 }]
        }
      ]
    },
    { s1: { approved: 'First *scene* text.', file: null }, s2: { approved: 'Second\nscene text.', file: null } },
    { author, language, changed: 'approved', createdAt: '2026-12-01T00:00:00.000Z' }
  )
  if (!r.ok) throw new Error(r.error)
  return r.book
}

let root = ''
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'rulz-book-'))
})
afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

const names = (dir: string): string[] => readdirSync(dir).sort()

describe('EPUB bytes', () => {
  const epub = (author: string | null = null, language = 'en'): Uint8Array => renderBookFile('epub', makeBook(author, language), NOW)

  it('starts with a stored mimetype entry with no extra field', () => {
    const z = Buffer.from(epub())
    expect(z.readUInt32LE(0)).toBe(0x04034b50)
    const flags = z.readUInt16LE(6)
    expect(z.readUInt16LE(8)).toBe(0) // method: stored
    expect(z.readUInt32LE(18)).toBe(20) // compressed size
    expect(z.readUInt32LE(22)).toBe(20) // uncompressed size
    expect(z.readUInt16LE(26)).toBe(8) // name length
    expect(z.readUInt16LE(28)).toBe(0) // extra field length
    expect(flags & 0x08).toBe(0) // sizes are in the header
    expect(z.subarray(30, 38).toString('latin1')).toBe('mimetype')
    expect(z.subarray(38, 58).toString('latin1')).toBe('application/epub+zip')
  })

  it('keeps the entry order and compresses the rest', () => {
    const z = Buffer.from(epub())
    const order: string[] = []
    let off = 0
    while (z.readUInt32LE(off) === 0x04034b50) {
      const method = z.readUInt16LE(off + 8)
      const csize = z.readUInt32LE(off + 18)
      const nlen = z.readUInt16LE(off + 26)
      const xlen = z.readUInt16LE(off + 28)
      order.push(z.subarray(off + 30, off + 30 + nlen).toString('utf8') + (method === 0 ? ':stored' : ':deflate'))
      off += 30 + nlen + xlen + csize
    }
    expect(order[0]).toBe('mimetype:stored')
    expect(order.map((o) => o.split(':')[0])).toEqual([
      'mimetype',
      'META-INF/container.xml',
      'OEBPS/content.opf',
      'OEBPS/nav.xhtml',
      'OEBPS/title.xhtml',
      'OEBPS/chapter-001.xhtml',
      'OEBPS/chapter-002.xhtml',
      'OEBPS/style.css'
    ])
    expect(order.slice(1).every((o) => o.endsWith(':deflate'))).toBe(true)
  })

  it('round-trips and every XML part is well-formed with the required elements', () => {
    const files = unzipSync(epub('Ann Writer', 'de'))
    expect(Object.keys(files)[0]).toBe('mimetype')
    expect(dec.decode(files.mimetype)).toBe('application/epub+zip')
    const container = parseXml(dec.decode(files['META-INF/container.xml']))
    expect(findOne(container, 'rootfile')?.attrs['full-path']).toBe('OEBPS/content.opf')
    expect(findOne(container, 'rootfile')?.attrs['media-type']).toBe('application/oebps-package+xml')
    const opf = parseXml(dec.decode(files['OEBPS/content.opf']))
    expect(opf.attrs['unique-identifier']).toBe('bookid')
    expect(findOne(opf, 'dc:identifier')?.attrs.id).toBe('bookid')
    expect(findOne(opf, 'dc:identifier')?.text).toMatch(/^urn:uuid:/)
    expect(findOne(opf, 'dc:title')?.text).toBe('The Long Night')
    expect(findOne(opf, 'dc:language')?.text).toBe('de')
    expect(findOne(opf, 'dc:creator')?.text).toBe('Ann Writer')
    expect(findAll(opf, 'meta')[0].text).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/)
    expect(findAll(opf, 'item').some((i) => i.attrs.properties === 'nav')).toBe(true)
    expect(findAll(opf, 'itemref').length).toBe(3)
    const hrefs = findAll(opf, 'item').map((i) => i.attrs.href)
    for (const h of hrefs) expect(files[`OEBPS/${h}`], h).toBeDefined()
    for (const name of Object.keys(files)) {
      if (/\.(xhtml|xml|opf)$/.test(name)) {
        const x = parseXml(dec.decode(files[name]))
        if (name.endsWith('.xhtml')) {
          expect(x.attrs['xml:lang']).toBe('de')
          expect(x.attrs.lang).toBe('de')
        }
      }
    }
    expect(dec.decode(files['OEBPS/title.xhtml'])).toContain('by Ann Writer')
  })

  it('has no creator and no by line without an author', () => {
    const files = unzipSync(epub())
    expect(dec.decode(files['OEBPS/content.opf'])).not.toContain('dc:creator')
    expect(dec.decode(files['OEBPS/title.xhtml'])).not.toContain('by ')
  })

  it('zipParts keeps the order of its parts and sets no extra fields', () => {
    const z = Buffer.from(zipParts([{ name: 'b.txt', data: new Uint8Array([1, 2, 3]) }, { name: 'a.txt', data: new Uint8Array([4]) }], NOW))
    expect(z.readUInt16LE(28)).toBe(0)
    expect(Object.keys(unzipSync(new Uint8Array(z)))).toEqual(['b.txt', 'a.txt'])
    // the part list used by the writers is the same one that is zipped
    expect(epubParts(makeBook(), NOW)[0].name).toBe('mimetype')
  })
})

describe('DOCX bytes', () => {
  it('round-trips with the required parts, well-formed, with language and creator rules', () => {
    const files = unzipSync(renderBookFile('docx', makeBook('Ann Writer', 'fr'), NOW))
    expect(Object.keys(files)).toEqual([
      '[Content_Types].xml',
      '_rels/.rels',
      'word/document.xml',
      'word/_rels/document.xml.rels',
      'word/styles.xml',
      'docProps/core.xml'
    ])
    const parsed = Object.fromEntries(Object.entries(files).map(([n, d]) => [n, parseXml(dec.decode(d))]))
    expect(findAll(parsed['[Content_Types].xml'], 'Override').map((o) => o.attrs.PartName)).toEqual([
      '/word/document.xml',
      '/word/styles.xml',
      '/docProps/core.xml'
    ])
    expect(findAll(parsed['_rels/.rels'], 'Relationship').map((r) => r.attrs.Target)).toEqual(['word/document.xml', 'docProps/core.xml'])
    expect(findOne(parsed['word/styles.xml'], 'w:lang')?.attrs['w:val']).toBe('fr')
    expect(findAll(parsed['word/document.xml'], 'w:pageBreakBefore')).toHaveLength(2)
    expect(findOne(parsed['docProps/core.xml'], 'dc:creator')?.text).toBe('Ann Writer')
    expect(findOne(parsed['docProps/core.xml'], 'dc:language')?.text).toBe('fr')
    const noAuthor = unzipSync(renderBookFile('docx', makeBook(null), NOW))
    expect(dec.decode(noAuthor['docProps/core.xml'])).not.toContain('dc:creator')
  })

  it('renders Markdown and text as UTF-8 without BOM and with LF', () => {
    for (const f of ['markdown', 'text'] as const) {
      const bytes = renderBookFile(f, makeBook('Ann'), NOW)
      expect(bytes[0]).not.toBe(0xef)
      const s = dec.decode(bytes)
      expect(s).not.toContain('\r')
      expect(s.endsWith('\n')).toBe(true)
    }
  })
})

describe('folder rules', () => {
  function project(): string {
    const p = join(root, 'project')
    for (const d of ['.rulz', 'manuscript', 'bible', 'Exports', 'other', '.rulz/records', 'Exports/sub', 'manuscript/deep']) {
      mkdirSync(join(p, d), { recursive: true })
    }
    return p
  }

  it('refuses the project root and anything inside .rulz, manuscript and bible', () => {
    const p = project()
    for (const d of ['', '.rulz', 'manuscript', 'bible', '.rulz/records', 'manuscript/deep']) {
      const r = checkExportFolder(p, join(p, d))
      expect(r, d).toEqual({ ok: false, message: BOOK_FOLDER_MESSAGE })
    }
  })

  it('allows Exports, folders inside it and folders outside the project', () => {
    const p = project()
    const outside = join(root, 'elsewhere')
    mkdirSync(outside)
    expect(checkExportFolder(p, join(p, 'Exports')).ok).toBe(true)
    expect(checkExportFolder(p, join(p, 'Exports', 'sub')).ok).toBe(true)
    expect(checkExportFolder(p, outside).ok).toBe(true)
  })

  it('refuses other folders inside the project, missing or relative paths and files', () => {
    const p = project()
    expect(checkExportFolder(p, join(p, 'other')).ok).toBe(false)
    expect(checkExportFolder(p, join(p, 'nope')).ok).toBe(false)
    expect(checkExportFolder(p, 'relative/dir').ok).toBe(false)
    expect(checkExportFolder(p, '').ok).toBe(false)
    writeFileSync(join(root, 'f.txt'), 'x')
    expect(checkExportFolder(p, join(root, 'f.txt')).ok).toBe(false)
  })

  it('a sibling that only shares the project name as a prefix is outside', () => {
    const p = project()
    const sibling = join(root, 'project-copy')
    mkdirSync(sibling)
    expect(checkExportFolder(p, sibling).ok).toBe(true)
  })

  it('creates the Exports folder for the phone', () => {
    const p = join(root, 'fresh')
    mkdirSync(p)
    const dir = ensureExportsFolder(p)
    expect(statSync(dir).isDirectory()).toBe(true)
    expect(ensureExportsFolder(p)).toBe(dir)
    expect(checkExportFolder(p, dir).ok).toBe(true)
  })
})

describe('names and publishing', () => {
  const ALL: GuidedBookFormat[] = ['markdown', 'docx', 'epub', 'text']
  const run = (dir: string, hooks = {}, formats: GuidedBookFormat[] = ALL) =>
    exportBookFiles({ dir, book: makeBook(), formats, now: NOW, hooks })

  it('writes the set under the slug in a fixed format order, file names only', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    const r = await run(dir, {}, ['epub', 'text', 'markdown', 'docx', 'epub'])
    expect(r.files).toEqual(['the-long-night.md', 'the-long-night.docx', 'the-long-night.epub', 'the-long-night.txt'])
    expect(r.warnings).toEqual([])
    expect(names(dir)).toEqual([...r.files].sort())
    expect(r.files.every((f) => !f.includes('/') && !f.includes('\\'))).toBe(true)
    expect(dec.decode(readFileSync(join(dir, 'the-long-night.md')))).toContain('# The Long Night')
  })

  it('moves the whole set to the next suffix when any name exists, and never overwrites', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    writeFileSync(join(dir, 'the-long-night.epub'), 'mine')
    const r = await run(dir)
    expect(r.files).toEqual(['the-long-night (2).md', 'the-long-night (2).docx', 'the-long-night (2).epub', 'the-long-night (2).txt'])
    expect(readFileSync(join(dir, 'the-long-night.epub'), 'utf8')).toBe('mine')
    expect(existsSync(join(dir, 'the-long-night.md'))).toBe(false)
    const r3 = await run(dir)
    expect(r3.files[0]).toBe('the-long-night (3).md')
  })

  it('gives up after 20 names with the sentence', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    writeFileSync(join(dir, 'the-long-night.md'), 'x')
    for (let n = 2; n <= 20; n++) writeFileSync(join(dir, bookFileName('the-long-night', n, 'markdown')), 'x')
    await expect(run(dir, {}, ['markdown'])).rejects.toThrow(BOOK_NO_NAME_MESSAGE)
    expect(names(dir)).toHaveLength(20)
  })

  it('a name taken at the publish moment moves the set on, leaving the outside file untouched', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    let done = false
    const r = await run(dir, {
      beforePublish: (final: string) => {
        if (!done && final.endsWith('the-long-night.docx')) {
          done = true
          writeFileSync(final, 'outside program')
        }
      }
    })
    expect(done).toBe(true)
    expect(readFileSync(join(dir, 'the-long-night.docx'), 'utf8')).toBe('outside program')
    expect(r.files[0]).toBe('the-long-night (2).md')
    // the first set's earlier files were rolled back, only the outside file and the new set remain
    expect(names(dir)).toEqual(['the-long-night (2).docx', 'the-long-night (2).epub', 'the-long-night (2).md', 'the-long-night (2).txt', 'the-long-night.docx'])
  })

  it('does the same on the wx fallback when links are not supported', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    let linkCalls = 0
    let done = false
    const noLink = (_tmp: string, _final: string): Promise<void> => {
      linkCalls++
      return Promise.reject(Object.assign(new Error('not supported'), { code: 'ENOTSUP' }))
    }
    const r = await run(dir, {
      link: noLink,
      beforePublish: (final: string) => {
        if (!done && final.endsWith('the-long-night.txt')) {
          done = true
          writeFileSync(final, 'outside program')
        }
      }
    })
    expect(linkCalls).toBeGreaterThan(4)
    expect(readFileSync(join(dir, 'the-long-night.txt'), 'utf8')).toBe('outside program')
    expect(r.files).toEqual(['the-long-night (2).md', 'the-long-night (2).docx', 'the-long-night (2).epub', 'the-long-night (2).txt'])
    expect(names(dir).filter((n) => n.startsWith('.~'))).toEqual([])
    expect(readFileSync(join(dir, 'the-long-night (2).epub')).length).toBeGreaterThan(100)
  })

  it('falls back for EPERM and EXDEV too, but a real link error fails the export', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    for (const c of ['EPERM', 'EXDEV']) {
      const sub = join(dir, c)
      mkdirSync(sub)
      const r = await run(sub, { link: () => Promise.reject(Object.assign(new Error(c), { code: c })) }, ['markdown'])
      expect(r.files).toEqual(['the-long-night.md'])
    }
    const bad = join(dir, 'bad')
    mkdirSync(bad)
    await expect(
      run(bad, { link: () => Promise.reject(Object.assign(new Error('disk on fire'), { code: 'EIO' })) }, ['epub'])
    ).rejects.toThrow('The export failed while writing the EPUB: disk on fire.')
    expect(names(bad)).toEqual([])
  })

  it('rolls back only what it owns when a later file fails', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    await expect(
      run(dir, {
        afterPublish: (final: string) => {
          if (final.endsWith('.docx')) throw new Error('boom')
        }
      })
    ).rejects.toBeInstanceOf(BookExportError)
    expect(names(dir)).toEqual([])
  })

  it('names the format that failed', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    await expect(
      run(dir, {
        beforePublish: (final: string) => {
          if (final.endsWith('.docx')) throw new Error('no space')
        }
      })
    ).rejects.toThrow('The export failed while writing the Word file: no space.')
  })

  it('does not remove a file an outside program put in its place (other file)', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    await expect(
      run(dir, {
        afterPublish: (final: string) => {
          if (final.endsWith('.md')) {
            rmSync(final)
            writeFileSync(final, 'outside replacement')
          }
          if (final.endsWith('.txt')) throw new Error('boom')
        }
      })
    ).rejects.toThrow('boom')
    expect(readFileSync(join(dir, 'the-long-night.md'), 'utf8')).toBe('outside replacement')
    expect(names(dir)).toEqual(['the-long-night.md'])
  })

  it('does not remove a file with the same id but other bytes (as FAT can give)', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    await expect(
      run(dir, {
        afterPublish: (final: string) => {
          if (final.endsWith('.md')) writeFileSync(final, 'rewritten in place') // same file id, other bytes
          if (final.endsWith('.txt')) throw new Error('boom')
        }
      })
    ).rejects.toThrow('boom')
    expect(readFileSync(join(dir, 'the-long-night.md'), 'utf8')).toBe('rewritten in place')
    expect(names(dir)).toEqual(['the-long-night.md'])
  })

  it('rolls back on the fallback path too', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    await expect(
      run(dir, {
        link: () => Promise.reject(Object.assign(new Error('no'), { code: 'ENOTSUP' })),
        afterPublish: (final: string) => {
          if (final.endsWith('.docx')) throw new Error('boom')
        }
      })
    ).rejects.toThrow('boom')
    expect(names(dir)).toEqual([])
  })

  it('refuses an empty set', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    await expect(publishBookFiles({ dir, slug: 'x', files: [] })).rejects.toBeInstanceOf(BookExportError)
  })
})

describe('leftovers', () => {
  it('lists matching tmp files in one warning and never deletes any', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    const old = ['.~the-long-night.0123abcd.tmp', '.~the-long-night.ffffffff.tmp']
    const other = ['.~the-long-night.xyz.tmp', '.~other-book.0123abcd.tmp', '.~the-long-night.0123abcd.tmp.bak', 'the-long-night.0123abcd.tmp', '.~the-long-night.0123ABCD.tmp']
    for (const n of [...old, ...other]) writeFileSync(join(dir, n), 'x')
    expect(findLeftovers(dir, 'the-long-night').sort()).toEqual(old)
    const r = await exportBookFiles({ dir, book: makeBook(), formats: ['markdown'], now: NOW })
    expect(r.warnings).toEqual(['This folder has 2 unfinished export files from an earlier export (names starting with .~). You can delete them.'])
    for (const n of [...old, ...other]) expect(existsSync(join(dir, n)), n).toBe(true)
    writeFileSync(join(dir, '.~the-long-night.0123abcd.tmp'), 'x')
    rmSync(join(dir, old[1]))
    const r2 = await exportBookFiles({ dir, book: makeBook(), formats: ['markdown'], now: NOW })
    expect(r2.warnings[0]).toContain('1 unfinished export file from')
  })

  it('gives no warning when there are none', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    expect((await exportBookFiles({ dir, book: makeBook(), formats: ['text'], now: NOW })).warnings).toEqual([])
  })
})

describe('orderedFormats', () => {
  it('orders, dedupes and drops unknown values', () => {
    expect(orderedFormats(['epub', 'bogus', 'markdown', 'epub'])).toEqual(['markdown', 'epub'])
    expect(orderedFormats([])).toEqual([])
  })
})

describe('partial files on a failed write', () => {
  const partial = async (path: string, fh: { write: (b: Uint8Array) => Promise<unknown> }, data: Uint8Array): Promise<void> => {
    await fh.write(data.subarray(0, Math.max(1, Math.floor(data.length / 2))))
    throw new Error('disk full')
    void path
  }

  it('removes a truncated tmp file on the link path', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    await expect(
      exportBookFiles({ dir, book: makeBook(), formats: ['epub'], now: NOW, hooks: { write: partial } })
    ).rejects.toThrow('The export failed while writing the EPUB: disk full.')
    expect(names(dir)).toEqual([])
  })

  it('removes a truncated final file on the wx fallback and the files published before it', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    await expect(
      exportBookFiles({
        dir,
        book: makeBook(),
        formats: ['markdown', 'epub'],
        now: NOW,
        hooks: {
          link: () => Promise.reject(Object.assign(new Error('no'), { code: 'ENOTSUP' })),
          write: (path, fh, data) => (path.endsWith('.epub') ? partial(path, fh, data) : fh.writeFile(data))
        }
      })
    ).rejects.toThrow('disk full')
    expect(names(dir)).toEqual([])
  })
})

describe('no identity, no unlink', () => {
  it('leaves a file whose handle id cannot be read and names it in a warning', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    const err = await exportBookFiles({
      dir,
      book: makeBook(),
      formats: ['markdown'],
      now: NOW,
      hooks: { stat: () => Promise.reject(new Error('fstat failed')) }
    }).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(BookExportError)
    const left = names(dir)
    expect(left).toHaveLength(1)
    expect(left[0]).toMatch(/^\.~the-long-night\.[0-9a-f]{8}\.tmp$/)
    const warning = `A part-written file was left: ${left[0]}. Delete it if you don't need it.`
    expect((err as BookExportError).warnings).toEqual([warning])
    expect((err as BookExportError).message).toContain('fstat failed')
    expect((err as BookExportError).message).toContain(warning)
  })

  it('does the same on the fallback path for the final name', async () => {
    const dir = join(root, 'out')
    mkdirSync(dir)
    const err = await exportBookFiles({
      dir,
      book: makeBook(),
      formats: ['text'],
      now: NOW,
      hooks: {
        link: () => Promise.reject(Object.assign(new Error('no'), { code: 'ENOTSUP' })),
        stat: (fh) => (existsSync(join(dir, 'the-long-night.txt')) ? Promise.reject(new Error('fstat failed')) : fh.stat({ bigint: true }))
      }
    }).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(BookExportError)
    expect(names(dir)).toEqual(['the-long-night.txt'])
    expect((err as BookExportError).warnings).toEqual(["A part-written file was left: the-long-night.txt. Delete it if you don't need it."])
  })
})

describe('folder rules: links and short names', () => {
  function link(target: string, at: string): boolean {
    try {
      symlinkSync(target, at, 'junction')
      return true
    } catch {
      return false
    }
  }
  const project = (): string => {
    const p = join(root, 'project')
    for (const d of ['.rulz', 'manuscript', 'bible']) mkdirSync(join(p, d), { recursive: true })
    return p
  }

  it('refuses a folder that is the target of a protected folder which is itself a link', () => {
    const p = join(root, 'project')
    mkdirSync(p)
    const real = join(root, 'elsewhere-bible')
    mkdirSync(join(real, 'sub'), { recursive: true })
    for (const d of ['.rulz', 'manuscript']) mkdirSync(join(p, d))
    if (!link(real, join(p, 'bible'))) return
    expect(checkExportFolder(p, real)).toEqual({ ok: false, message: BOOK_FOLDER_MESSAGE })
    expect(checkExportFolder(p, join(real, 'sub')).ok).toBe(false)
    expect(checkExportFolder(p, join(p, 'bible', 'sub')).ok).toBe(false)
  })

  it('refuses an Exports folder that resolves into a protected folder', () => {
    const p = project()
    if (!link(join(p, '.rulz'), join(p, 'Exports'))) return
    expect(() => ensureExportsFolder(p)).toThrow(BOOK_FOLDER_MESSAGE)
    expect(checkExportFolder(p, join(p, 'Exports')).ok).toBe(false)
  })

  it('refuses an Exports folder that resolves to the project root', () => {
    const p = project()
    if (!link(p, join(p, 'Exports'))) return
    expect(() => ensureExportsFolder(p)).toThrow(BOOK_FOLDER_MESSAGE)
  })

  it('allows an Exports folder that links to a folder outside the project', () => {
    const p = project()
    const out = join(root, 'drive')
    mkdirSync(out)
    if (!link(out, join(p, 'Exports'))) return
    expect(ensureExportsFolder(p)).toBeTruthy()
    expect(checkExportFolder(p, join(p, 'Exports')).ok).toBe(true)
  })

  it('resolves Windows 8.3 short names of protected folders', () => {
    if (process.platform !== 'win32') return
    const p = project()
    let short = ''
    try {
      short = execSync(`cmd /c for %I in ("${join(p, 'manuscript')}") do @echo %~sI`, { encoding: 'utf8' }).trim()
    } catch {
      return
    }
    if (!short || short.toLowerCase() === join(p, 'manuscript').toLowerCase()) return // short names are off here
    expect(checkExportFolder(p, short)).toEqual({ ok: false, message: BOOK_FOLDER_MESSAGE })
  })
})