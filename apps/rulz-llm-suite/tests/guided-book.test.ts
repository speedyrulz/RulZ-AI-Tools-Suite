import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import type { GuidedBookPreview } from '@shared/guided'
import {
  BOOK_MAX_CHARS,
  BOOK_TOO_LONG_MESSAGE,
  bookBlocks,
  bookIdentifier,
  bookWarnings,
  buildBook,
  countXmlIllegal,
  docxCoreXml,
  docxDocumentXml,
  docxParts,
  epubChapterXhtml,
  epubOpf,
  epubParts,
  markdownBook,
  parseInline,
  plainTextBook,
  sha256Bytes,
  xmlText,
  type Book,
  type BookSceneTexts,
  type BuildBookOptions
} from '@shared/guidedBook'
import { findAll, findOne, parseXml } from './helpers/xmlWellFormed'

const NOW = new Date('2026-12-10T12:34:56.789Z')

type Scene = GuidedBookPreview['chapters'][number]['scenes'][number]
const scene = (id: string, label: string, source: Scene['source'] = 'approved'): Scene => ({
  sceneId: id,
  label,
  source,
  approvalId: `a-${id}`,
  fileHash: `h-${id}`,
  words: 3
})

const preview = (): Pick<GuidedBookPreview, 'title' | 'chapters'> => ({
  title: 'The Long Night',
  chapters: [
    { chapterId: 'c1', heading: 'Chapter 1: Arrival', scenes: [scene('s1', 'Chapter 1, Scene 1'), scene('s2', 'Chapter 1, Scene 2')] },
    { chapterId: 'c2', heading: 'Chapter 2', scenes: [scene('s3', 'Chapter 2, Scene 1')] }
  ]
})

const T = (approved: string | null, file: string | null = approved): BookSceneTexts => ({ approved, file })
const texts = (): Record<string, BookSceneTexts> => ({
  s1: T('The ship came in at dawn.\n\nShe did *not* look back.'),
  s2: T('# A subheading\n\nSecond scene.\nSecond line.'),
  s3: T('Chapter two text with **bold** words.')
})

const opts = (over: Partial<BuildBookOptions> = {}): BuildBookOptions => ({
  author: null,
  language: 'en',
  changed: 'approved',
  createdAt: '2026-12-01T00:00:00.000Z',
  ...over
})

function book(over: Partial<BuildBookOptions> = {}, p = preview(), t = texts()): Book {
  const r = buildBook(p, t, opts(over))
  if (!r.ok) throw new Error(r.error)
  return r.book
}

describe('sha256 and identifier', () => {
  it('matches node crypto', () => {
    for (const s of ['', 'abc', 'x'.repeat(55), 'x'.repeat(56), 'x'.repeat(64), 'x'.repeat(1000), 'héllo']) {
      const data = new TextEncoder().encode(s)
      const mine = Buffer.from(sha256Bytes(data)).toString('hex')
      expect(mine).toBe(createHash('sha256').update(data).digest('hex'))
    }
  })

  it('is a stable uuid urn that holds no path or name', () => {
    const a = bookIdentifier('2026-12-01T00:00:00.000Z')
    expect(a).toMatch(/^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-5[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/)
    expect(bookIdentifier('2026-12-01T00:00:00.000Z')).toBe(a)
    expect(bookIdentifier('2026-12-02T00:00:00.000Z')).not.toBe(a)
    expect(book().identifier).toBe(a)
  })
})

describe('buildBook', () => {
  it('uses chapter headings, scene order and the approved text', () => {
    const b = book()
    expect(b.title).toBe('The Long Night')
    expect(b.chapters.map((c) => c.heading)).toEqual(['Chapter 1: Arrival', 'Chapter 2'])
    expect(b.chapters[0].scenes.map((s) => s.label)).toEqual(['Chapter 1, Scene 1', 'Chapter 1, Scene 2'])
    expect(b.author).toBeNull()
    expect(b.language).toBe('en')
    expect(b.words).toBeGreaterThan(10)
  })

  it('picks the text per source and per choice', () => {
    const p = preview()
    p.chapters[0].scenes[0].source = 'changed'
    p.chapters[0].scenes[1].source = 'unreadable'
    const t = texts()
    t.s1 = T('approved one', 'file one')
    t.s2 = T(null, 'file two')
    const approved = book({ changed: 'approved' }, p, t)
    expect(approved.chapters[0].scenes[0].text).toBe('approved one')
    expect(approved.chapters[0].scenes[1].text).toBe('file two') // unreadable always uses its file
    const file = book({ changed: 'file' }, p, t)
    expect(file.chapters[0].scenes[0].text).toBe('file one')
    expect(file.chapters[0].scenes[1].text).toBe('file two')
  })

  it('never uses the file text of an approved scene', () => {
    const t = texts()
    t.s1 = T('the approved words', 'edited later')
    expect(book({ changed: 'file' }, preview(), t).chapters[0].scenes[0].text).toBe('the approved words')
  })

  it('fails with the scene name when a text cannot be read', () => {
    const t = texts()
    t.s2 = T(null, null)
    const r = buildBook(preview(), t, opts())
    expect(r.ok).toBe(false)
    if (!r.ok) expect(r.error).toContain('Chapter 1, Scene 2')
    const missing = texts()
    delete missing.s3
    const r2 = buildBook(preview(), missing, opts())
    expect(r2.ok).toBe(false)
  })

  it('refuses a book with no chapters and a book over the limit', () => {
    const r = buildBook({ title: 'x', chapters: [] }, {}, opts())
    expect(r.ok).toBe(false)
    const t = texts()
    t.s1 = T('a'.repeat(BOOK_MAX_CHARS + 1))
    const r2 = buildBook(preview(), t, opts())
    expect(r2).toEqual({ ok: false, error: BOOK_TOO_LONG_MESSAGE })
  })

  it('trims the author, treats blank as none and normalizes line endings', () => {
    expect(book({ author: '  Ann Writer  ' }).author).toBe('Ann Writer')
    expect(book({ author: '   ' }).author).toBeNull()
    const t = texts()
    t.s1 = T('one\r\ntwo\rthree')
    expect(book({}, preview(), t).chapters[0].scenes[0].text).toBe('one\ntwo\nthree')
  })

  it('counts illegal characters once over title, author, headings and texts', () => {
    const p = preview()
    p.title = 'T\u0001itle'
    p.chapters[1].heading = 'Chapter 2\u000b'
    const t = texts()
    t.s1 = T('a\u0000b￾c')
    const b = book({ author: 'Au\u0002thor' }, p, t)
    expect(b.illegalChars).toBe(5)
    expect(bookWarnings(b, ['docx'])).toEqual(['5 characters that Word and EPUB cannot hold were left out.'])
    expect(bookWarnings(b, ['epub', 'markdown'])).toHaveLength(1)
    expect(bookWarnings(b, ['markdown', 'text'])).toEqual([])
    expect(bookWarnings({ ...b, illegalChars: 1 }, ['docx'])).toEqual(['1 character that Word and EPUB cannot hold was left out.'])
    expect(bookWarnings({ ...b, illegalChars: 0 }, ['docx'])).toEqual([])
  })
})

describe('xmlText', () => {
  it('escapes and drops illegal characters, counting them', () => {
    const c = { n: 0 }
    expect(xmlText(`a & b < c > d "e" 'f'`)).toBe('a &amp; b &lt; c &gt; d &quot;e&quot; &apos;f&apos;')
    expect(xmlText('x\u0000y\u0008z\u000bw\u000cv\u000eu\u001ft￾s￿r', c)).toBe('xyzwvutsr')
    expect(c.n).toBe(8)
  })

  it('keeps tab, newline, carriage return and valid surrogate pairs; drops lone surrogates', () => {
    const c = { n: 0 }
    expect(xmlText('a\tb\nc\rd\u{1F600}e', c)).toBe('a\tb\nc\rd\u{1F600}e')
    expect(c.n).toBe(0)
    expect(xmlText('x\uD800y\uDC00z', c)).toBe('xyz')
    expect(c.n).toBe(2)
    expect(countXmlIllegal('x\uD800y\u0001')).toBe(2)
  })
})

describe('parseInline', () => {
  const flat = (s: string): string => parseInline(s).map((r) => `${r.b ? 'B' : ''}${r.i ? 'I' : ''}[${r.t}]`).join('')

  it('reads bold and italic', () => {
    expect(flat('a **b** c')).toBe('[a ]B[b][ c]')
    expect(flat('a __b__ c')).toBe('[a ]B[b][ c]')
    expect(flat('a *b* c')).toBe('[a ]I[b][ c]')
    expect(flat('a _b_ c')).toBe('[a ]I[b][ c]')
    expect(flat('***both***')).toBe('BI[both]')
    expect(flat('**bold with *italic* inside**')).toBe('B[bold with ]BI[italic]B[ inside]')
  })

  it('leaves unmatched markers literal', () => {
    expect(flat('a * b')).toBe('[a * b]')
    expect(flat('2 * 3 * 4')).toBe('[2 * 3 * 4]')
    expect(flat('**no close')).toBe('[**no close]')
    expect(flat('*no close')).toBe('[*no close]')
    expect(flat('_no close')).toBe('[_no close]')
    expect(flat('** spaced **')).toBe('[** spaced **]')
  })

  it('treats underscore as a marker only at word edges', () => {
    expect(flat('snake_case_word')).toBe('[snake_case_word]')
    expect(flat('use _this_ here')).toBe('[use ]I[this][ here]')
    expect(flat('(_this_)')).toBe('[(]I[this][)]')
    expect(flat('foo__bar__baz')).toBe('[foo__bar__baz]')
  })

  it('handles escapes', () => {
    expect(flat('\\*not italic\\*')).toBe('[*not italic*]')
    expect(flat('\\_x\\_')).toBe('[_x_]')
    expect(flat('\\# not a heading')).toBe('[# not a heading]')
    expect(flat('back\\slash')).toBe('[back\\slash]')
  })
})

describe('bookBlocks', () => {
  it('splits blocks on blank lines and keeps single line breaks inside a block', () => {
    const b = bookBlocks('one\ntwo\n\n\n  \nthree')
    expect(b).toHaveLength(2)
    expect(b[0].kind === 'p' && b[0].lines.length).toBe(2)
  })

  it('reads breaks, headings and everything else as paragraphs', () => {
    const kinds = bookBlocks('***\n\n* * *\n\n---\n\n___\n\n### Head *x*\n\n- list item\n\n<b>html</b>\n\n--\n\n****').map((b) => b.kind)
    expect(kinds).toEqual(['break', 'break', 'break', 'break', 'h', 'p', 'p', 'p', 'p'])
    const h = bookBlocks('### Head *x*')[0]
    expect(h.kind === 'h' && h.level).toBe(3)
    expect(h.kind === 'h' && h.runs.map((r) => r.t).join('')).toBe('Head x')
  })

  it('needs a space after the hashes and at most six', () => {
    expect(bookBlocks('#nospace')[0].kind).toBe('p')
    expect(bookBlocks('####### seven')[0].kind).toBe('p')
    expect(bookBlocks('###### six')[0].kind).toBe('h')
  })

  it('splits a heading line from the lines after it', () => {
    const b = bookBlocks('# Title\nbody line')
    expect(b.map((x) => x.kind)).toEqual(['h', 'p'])
  })

  it('normalizes CRLF and ignores a BOM', () => {
    expect(bookBlocks('﻿a\r\n\r\nb')).toHaveLength(2)
  })
})

describe('Markdown and plain text writers', () => {
  it('writes the Markdown book with no author', () => {
    expect(markdownBook(book())).toBe(
      [
        '# The Long Night',
        '',
        '## Chapter 1: Arrival',
        '',
        'The ship came in at dawn.',
        '',
        'She did *not* look back.',
        '',
        '* * *',
        '',
        '# A subheading',
        '',
        'Second scene.',
        'Second line.',
        '',
        '## Chapter 2',
        '',
        'Chapter two text with **bold** words.',
        ''
      ].join('\n')
    )
  })

  it('writes "by <author>" only when set, and never the language or scene titles', () => {
    const md = markdownBook(book({ author: 'Ann Writer', language: 'de' }))
    expect(md.startsWith('# The Long Night\nby Ann Writer\n\n## Chapter 1: Arrival')).toBe(true)
    expect(md).not.toContain('Scene 1')
    expect(markdownBook(book())).not.toContain('by ')
  })

  it('writes plain text without markers', () => {
    expect(plainTextBook(book({ author: 'Ann Writer' }))).toBe(
      [
        'The Long Night',
        'by Ann Writer',
        '',
        'Chapter 1: Arrival',
        '',
        'The ship came in at dawn.',
        '',
        'She did not look back.',
        '',
        '* * *',
        '',
        'A subheading',
        '',
        'Second scene.',
        'Second line.',
        '',
        'Chapter 2',
        '',
        'Chapter two text with bold words.',
        ''
      ].join('\n')
    )
  })

  it('turns a break inside a scene into * * * in plain text and keeps it in Markdown', () => {
    const t = texts()
    t.s3 = T('before\n\n---\n\nafter\n\n\\*literal\\*')
    const b = book({}, preview(), t)
    expect(plainTextBook(b)).toContain('before\n\n* * *\n\nafter\n\n*literal*')
    expect(markdownBook(b)).toContain('before\n\n---\n\nafter\n\n\\*literal\\*')
  })

  it('keeps tabs, illegal characters and LF only', () => {
    const t = texts()
    t.s3 = T('a\tb\u0001c\r\nd')
    const b = book({}, preview(), t)
    const md = markdownBook(b)
    const txt = plainTextBook(b)
    for (const out of [md, txt]) {
      expect(out).toContain('a\tb\u0001c')
      expect(out).not.toContain('\r')
    }
  })

  it('skips empty scenes without an extra break', () => {
    const t = texts()
    t.s2 = T('  \n\n')
    const md = markdownBook(book({}, preview(), t))
    expect(md).not.toContain('* * *')
    expect(plainTextBook(book({}, preview(), t))).not.toContain('* * *')
  })
})

describe('Word parts', () => {
  const doc = (b: Book): string => docxDocumentXml(b)

  it('has headings, paragraphs, a page break per chapter and run styles', () => {
    const x = doc(book({ author: 'Ann Writer' }))
    const root = parseXml(x)
    const paras = findAll(root, 'w:p')
    const styles = paras.map((p) => findOne(p, 'w:pStyle')?.attrs['w:val'] ?? 'Normal')
    expect(styles[0]).toBe('Title')
    expect(styles[1]).toBe('Subtitle')
    expect(styles.filter((s) => s === 'Heading1')).toHaveLength(2)
    expect(styles).toContain('Heading2')
    expect(styles).toContain('SceneBreak')
    expect(findAll(root, 'w:pageBreakBefore')).toHaveLength(2)
    expect(x).toContain('<w:i/>')
    expect(x).toContain('<w:b/>')
    expect(x).toContain('by Ann Writer')
    expect(x).not.toContain('<w:sectPr')
    expect(x).toContain('<w:br/>') // the line break inside the second scene
  })

  it('has no author line without an author', () => {
    const x = doc(book())
    expect(x).not.toContain('Subtitle')
    expect(x).not.toContain('by ')
  })

  it('writes tabs as w:tab and keeps spaces', () => {
    const t = texts()
    t.s3 = T('a\tb  c')
    const x = doc(book({}, preview(), t))
    expect(x).toContain('<w:t xml:space="preserve">a</w:t><w:tab/><w:t xml:space="preserve">b  c</w:t>')
    parseXml(x)
  })

  it('escapes names and drops illegal characters so the XML stays well-formed', () => {
    const p = preview()
    p.title = 'Tom & "Jerry" <1>\u0001'
    const b = book({ author: `O'Brien & <Co> "x"` }, p, texts())
    for (const part of docxParts(b, NOW)) {
      if (part.name.endsWith('.xml') || part.name.endsWith('.rels')) parseXml(new TextDecoder().decode(part.data))
    }
    const core = parseXml(docxCoreXml(b, NOW))
    expect(findOne(core, 'dc:creator')?.text).toBe(`O'Brien & <Co> "x"`)
    expect(findOne(core, 'dc:title')?.text).toBe('Tom & "Jerry" <1>')
  })

  it('carries the language in styles.xml and core.xml, and the creator only when set', () => {
    const parts = Object.fromEntries(docxParts(book({ language: 'de' }), NOW).map((p) => [p.name, new TextDecoder().decode(p.data)]))
    expect(Object.keys(parts)).toEqual([
      '[Content_Types].xml',
      '_rels/.rels',
      'word/document.xml',
      'word/_rels/document.xml.rels',
      'word/styles.xml',
      'docProps/core.xml'
    ])
    expect(findOne(parseXml(parts['word/styles.xml']), 'w:lang')?.attrs['w:val']).toBe('de')
    const core = parseXml(parts['docProps/core.xml'])
    expect(findOne(core, 'dc:language')?.text).toBe('de')
    expect(findOne(core, 'dc:creator')).toBeUndefined()
    expect(findOne(core, 'dcterms:modified')?.text).toBe('2026-12-10T12:34:56Z')
    expect(parts['docProps/core.xml']).not.toContain('lastModifiedBy')
    const withAuthor = parseXml(new TextDecoder().decode(docxParts(book({ author: 'Ann' }), NOW)[5].data))
    expect(findOne(withAuthor, 'dc:creator')?.text).toBe('Ann')
  })
})

describe('EPUB parts', () => {
  it('lists the parts in order with mimetype first and stored', () => {
    const parts = epubParts(book(), NOW)
    expect(parts.map((p) => p.name)).toEqual([
      'mimetype',
      'META-INF/container.xml',
      'OEBPS/content.opf',
      'OEBPS/nav.xhtml',
      'OEBPS/title.xhtml',
      'OEBPS/chapter-001.xhtml',
      'OEBPS/chapter-002.xhtml',
      'OEBPS/style.css'
    ])
    expect(parts[0].stored).toBe(true)
    expect(new TextDecoder().decode(parts[0].data)).toBe('application/epub+zip')
  })

  it('has the metadata, manifest and spine, and the creator only when set', () => {
    const plain = parseXml(epubOpf(book({ language: 'pt-BR' }), NOW))
    expect(plain.attrs['xml:lang']).toBe('pt-BR')
    expect(plain.attrs.version).toBe('3.0')
    expect(findOne(plain, 'dc:identifier')?.text).toBe(bookIdentifier('2026-12-01T00:00:00.000Z'))
    expect(findOne(plain, 'dc:title')?.text).toBe('The Long Night')
    expect(findOne(plain, 'dc:language')?.text).toBe('pt-BR')
    expect(findOne(plain, 'dc:creator')).toBeUndefined()
    const meta = findAll(plain, 'meta')[0]
    expect(meta.attrs.property).toBe('dcterms:modified')
    expect(meta.text).toBe('2026-12-10T12:34:56Z')
    const items = findAll(plain, 'item')
    expect(items.find((i) => i.attrs.properties === 'nav')?.attrs.href).toBe('nav.xhtml')
    expect(findAll(plain, 'itemref').map((r) => r.attrs.idref)).toEqual(['title', 'ch001', 'ch002'])
    const withAuthor = parseXml(epubOpf(book({ author: 'Ann & Co' }), NOW))
    expect(findOne(withAuthor, 'dc:creator')?.text).toBe('Ann & Co')
  })

  it('writes well-formed XHTML with the language and the inline subset', () => {
    const b = book({ language: 'de', author: 'Ann' })
    const parts = epubParts(b, NOW)
    for (const p of parts) {
      if (/\.(xhtml|xml|opf)$/.test(p.name)) parseXml(new TextDecoder().decode(p.data))
    }
    const ch = parseXml(epubChapterXhtml(b, 0))
    expect(ch.attrs['xml:lang']).toBe('de')
    expect(ch.attrs.lang).toBe('de')
    expect(findOne(ch, 'h2')?.text).toBe('Chapter 1: Arrival')
    expect(findOne(ch, 'h3')?.text).toBe('A subheading')
    expect(findAll(ch, 'hr')[0].attrs.class).toBe('break')
    expect(findOne(ch, 'em')?.text).toBe('not')
    expect(findOne(ch, 'br')).toBeDefined()
    const title = new TextDecoder().decode(parts[4].data)
    expect(title).toContain('by Ann')
    const nav = parseXml(new TextDecoder().decode(parts[3].data))
    const navEl = findOne(nav, 'nav')
    expect(navEl?.attrs['epub:type']).toBe('toc')
    expect(findAll(nav, 'a').map((a) => a.attrs.href)).toEqual(['chapter-001.xhtml', 'chapter-002.xhtml'])
  })

  it('leaves out the author line without an author', () => {
    const parts = epubParts(book(), NOW)
    expect(new TextDecoder().decode(parts[4].data)).not.toContain('by ')
  })

  it('writes a tab as a space and escapes literal markup', () => {
    const t = texts()
    t.s3 = T('a\tb <i>x</i> & [link](http://x)\n\n- item')
    const b = book({}, preview(), t)
    const x = epubChapterXhtml(b, 1)
    parseXml(x)
    expect(x).toContain('a b &lt;i&gt;x&lt;/i&gt; &amp; [link](http://x)')
    expect(x).toContain('<p>- item</p>')
  })
})

describe('the identifier', () => {
  it('is the same for every export of one story and holds no path', () => {
    const a = epubOpf(book(), NOW)
    const b = epubOpf(book({ author: 'Someone' }), new Date('2027-01-01T00:00:00Z'))
    const idOf = (x: string): string => findOne(parseXml(x), 'dc:identifier')?.text ?? ''
    expect(idOf(a)).toBe(idOf(b))
    expect(idOf(a)).toMatch(/^urn:uuid:[0-9a-f-]{36}$/)
  })
})

describe('parseInline stays linear', () => {
  it('handles a 200,000-character line of unmatched markers quickly', () => {
    for (const unit of ['** ', '* ', '_ ', '**a ', '*a ', '__a ', '\\*', '***']) {
      const line = unit.repeat(Math.ceil(200_000 / unit.length))
      const t0 = Date.now()
      const runs = parseInline(line)
      expect(Date.now() - t0, unit).toBeLessThan(1000)
      expect(runs.map((r) => r.t).join('').length).toBeGreaterThan(0)
    }
  })

  it('keeps deep nesting from blowing the stack', () => {
    const line = '*a **b '.repeat(20_000) + 'x' + ' b** a*'.repeat(20_000)
    expect(() => parseInline(line)).not.toThrow()
  })
})