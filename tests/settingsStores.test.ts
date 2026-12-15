import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readdir, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  ABSENT,
  decodeText,
  decodeValue,
  emptyText,
  encodeValue,
  fitsField,
  makeRegFile,
  member,
  openRegistry,
  openText,
  parseExact,
  parseRegFile,
  rawNumber,
  readLive,
  realRegistry,
  replaceFile,
  secretsAt,
  secretsInDamaged,
  type Edit,
  type RegistryValue,
  type StoreDoc
} from '../src/main/settingsStores'

const textOf = (doc: StoreDoc, edits: Edit[]): string => {
  const c = doc.change(edits)
  if (!('text' in c)) throw new Error('not a text')
  return c.text
}
const json = (text: string, edits: Edit[], root: 'object' | 'array' = 'object'): string => textOf(openText('json', text, root), edits)
const ini = (text: string, edits: Edit[], format: 'ini' | 'qtini' = 'ini'): string => textOf(openText(format, text), edits)
const set = (path: string[], value: unknown): Edit => ({ op: 'set', path, value })
const u = (code: string): string => `\\u${code}`
const BOM = String.fromCharCode(0xfeff)

// What a Python, a JavaScript and a careless hand would write: escapes, number forms, odd spaces, keys that JavaScript
// would reorder, a key twice, a key named __proto__.
const ODD = [
  '{',
  `   "name" : "Gr${u('00fc')}n \\/ ${u('00DF')}",`,
  '   "lr":1e-05, "float": 1.0 ,',
  '   "10": "ten", "2": "two",',
  '   "big": 12345678901234567890,',
  '   "__proto__": {"x": 1.0, "constructor": null},',
  '   "twice": 1, "twice": 2,',
  '   "empty": {}, "none": [ ],',
  '   "list": [1.0, 2,3],',
  '   "deep": {"a": {"b": "c"}}',
  '}',
  ''
].join('\n')

describe('json', () => {
  it('changes the named value and not one other character', () => {
    expect(json(ODD, [set(['name'], 'x')])).toBe(ODD.replace(/"Gr.*"(?=,)/, '"x"'))
    expect(json(ODD, [set(['deep', 'a', 'b'], rawNumber('5'))])).toBe(ODD.replace('"c"', '5'))
    expect(json(ODD, [set(['2'], 'zwei')])).toBe(ODD.replace('"two"', '"zwei"'))
    // The one that counts for every reader is the last one.
    expect(json(ODD, [set(['twice'], rawNumber('3'))])).toBe(ODD.replace('"twice": 2', '"twice": 3'))
    expect(json(ODD, [set(['__proto__', 'x'], rawNumber('2.0'))])).toBe(ODD.replace('"x": 1.0', '"x": 2.0'))
  })
  it('keeps a byte order mark, CRLF, tabs and a missing last line break', () => {
    const t = `${BOM}{\r\n\t"a": 1,\r\n\t"b": [\r\n\t\t1\r\n\t]\r\n}`
    expect(json(t, [set(['a'], rawNumber('2')), set(['c'], ['x', 'y'])])).toBe(`${BOM}{\r\n\t"a": 2,\r\n\t"b": [\r\n\t\t1\r\n\t],\r\n\t"c": [\r\n\t\t"x",\r\n\t\t"y"\r\n\t]\r\n}`)
  })
  it('writes new text in plain ASCII when the file is, and as it is when the file is not', () => {
    expect(json('{"a": 1}', [set(['b'], '\u00fc\u{1f600}')])).toBe(`{"a": 1,"b": "${u('00fc')}${u('d83d')}${u('de00')}"}`)
    expect(json('{"a": "\u00e9"}', [set(['b'], '\u00fc')])).toBe('{"a": "\u00e9","b": "\u00fc"}')
  })
  it('makes missing parents, and taking the value away gives the old text', () => {
    for (const t of ['{\n  "a": 1\n}\n', '{}', '{"a":1}', '{\n    "a": {\n        "x": 1\n    }\n}', ODD]) {
      const added = json(t, [set(['p', 'q', 'r'], true), set(['p', 'q', 's'], 'x')])
      expect(member(member(member(parseExact(added), 'p'), 'q'), 'r')).toBe(true)
      expect(json(added, [{ op: 'remove', path: ['p', 'q', 's'], keep: 0 }, { op: 'remove', path: ['p', 'q', 'r'], keep: 0 }])).toBe(t)
    }
  })
  it('keeps parents that were there before', () => {
    expect(json('{"a": {"b": 1}}', [{ op: 'remove', path: ['a', 'b'], keep: 1 }])).toBe('{"a": {}}')
    expect(json('{"a": {"b": 1}}', [{ op: 'remove', path: ['a', 'b'], keep: 0 }])).toBe('{}')
  })
  it('adds to lists and takes entries away again', () => {
    const t = '{\n  "l": [\n    {\n      "n": "a"\n    }\n  ]\n}'
    const added = json(t, [{ op: 'push', path: ['l'], value: { n: 'b', k: rawNumber('1.0') } }, { op: 'push', path: ['l'], value: { n: 'c' } }])
    expect(added).toContain('    {\n      "n": "b",\n      "k": 1.0\n    },\n    {\n      "n": "c"\n    }\n  ]')
    expect(json(added, [{ op: 'remove', path: ['l', '2'], keep: 1 }, { op: 'remove', path: ['l', '1'], keep: 1 }])).toBe(t)
    const fresh = json('{"a":1}', [{ op: 'push', path: ['l'], value: 'x' }])
    expect(JSON.parse(fresh)).toEqual({ a: 1, l: ['x'] })
    expect(json(fresh, [{ op: 'remove', path: ['l', '0'], keep: 0 }])).toBe('{"a":1}')
    expect(json(emptyText('json', 'array'), [{ op: 'push', path: [], value: 'x' }], 'array')).toBe('[\n  "x"\n]\n')
  })
  it('puts back the exact earlier text', () => {
    const t = '{"a": [ 1.0,2 ], "b": "\\u00e9"}'
    const doc = openText('json', t)
    const before = doc.source(['a'])!
    expect(before).toBe('[ 1.0,2 ]')
    const now = json(t, [set(['a'], [rawNumber('3')])])
    expect(json(now, [{ op: 'set', path: ['a'], value: parseExact(before), source: before }])).toBe(t)
  })
  it('refuses damaged text, another root, too much depth and places that are not there', () => {
    expect(() => openText('json', '{"a": 1')).toThrow(/damaged/)
    expect(() => openText('json', '{"a": NaN}')).toThrow(/damaged/)
    expect(() => openText('json', '')).toThrow(/damaged/)
    expect(() => openText('json', '[]')).toThrow(/wrongKind/)
    expect(() => openText('json', '{}', 'array')).toThrow(/wrongKind/)
    expect(() => openText('json', `{"a":${'['.repeat(500)}${']'.repeat(500)}}`)).toThrow(/tooDeep/)
    const doc = openText('json', '{"a": "text", "l": [1]}')
    expect(doc.holds(['a', 'b'])).toBe(false)
    expect(doc.holds(['l', '1', 'x'])).toBe(false)
    expect(doc.holds(['new', 'x'])).toBe(true)
    expect(() => doc.change([set(['a', 'b'], 1)])).toThrow()
    expect(() => doc.change([{ op: 'push', path: ['a'], value: 1 }])).toThrow()
    expect(() => doc.change([{ op: 'remove', path: ['zz'], keep: 0 }])).toThrow()
  })
  it('proves the result: taking away a key that is there twice would bring the first one back', () => {
    expect(() => json('{"a": 1, "a": 2}', [{ op: 'remove', path: ['a'], keep: 0 }])).toThrow(/proof/)
  })
  it('never finds what belongs to JavaScript', () => {
    const doc = openText('json', '{"a": 1}')
    expect(doc.read(['constructor'])).toBe(ABSENT)
    expect(doc.read(['__proto__'])).toBe(ABSENT)
    expect(doc.read(['a', 'toString'])).toBe(ABSENT)
  })
})

describe('key=value files', () => {
  const T = 'x=10\r\nTheme = light\r\n; note\r\n\r\nodd line\r\ntheme=dark \r\nlastFolder=C:\\a=b\r\n'
  it('changes the last line with the key, whatever its case, and nothing else', () => {
    expect(ini(T, [set(['theme'], 'light')])).toBe(T.replace('theme=dark ', 'theme=light'))
    expect(openText('ini', T).read(['LASTFOLDER'])).toBe('C:\\a=b')
    expect(openText('ini', T).read(['theme'])).toBe('dark ')
  })
  it('adds a line, and taking it away gives the old text', () => {
    for (const t of [T, 'a=1', 'a=1\n', '', `${BOM}a=1\r\n`, 'a=1\r\n\r\n']) {
      const added = ini(t, [set(['shuffle'], 'True'), set(['viewMode'], 'Split')])
      expect(openText('ini', added).read(['shuffle'])).toBe('True')
      expect(ini(added, [{ op: 'remove', path: ['viewMode'], keep: 0 }, { op: 'remove', path: ['shuffle'], keep: 0 }])).toBe(t)
      expect(ini(added, [{ op: 'remove', path: ['shuffle'], keep: 0 }, { op: 'remove', path: ['viewMode'], keep: 0 }])).toBe(t)
    }
  })
  it('refuses a value that would break out of its line', () => {
    expect(() => ini(T, [set(['theme'], 'a\r\nloserAction=2')])).toThrow()
    expect(() => ini(T, [set(['a=b'], 'x')])).toThrow()
  })
  it('refuses to take away a key that is there twice', () => {
    expect(() => ini(T, [{ op: 'remove', path: ['theme'], keep: 0 }])).toThrow(/proof/)
  })
})

describe('Qt ini', () => {
  const T = '[General]\r\ngeometry="@ByteArray(\\x1\\xd9;\\0=\\r\\n[x]\\"theme=no)"\r\ntheme=dark\r\n\r\n[Other]\r\ntheme=other\r\n'
  it('knows only [General] and keeps every other byte', () => {
    expect(openText('qtini', T).read(['theme'])).toBe('dark')
    expect(ini(T, [set(['theme'], 'light')], 'qtini')).toBe(T.replace('theme=dark', 'theme=light'))
  })
  it('reads a quoted value over several lines as one', () => {
    const t = '[General]\na="one\ntheme=inside\n"\nb=1\n'
    expect(openText('qtini', t).read(['theme'])).toBe(ABSENT)
    expect(ini(t, [set(['theme'], 'dark')], 'qtini')).toBe(`${t}theme=dark\n`)
  })
  it('adds under [General], making it when it is missing, and back', () => {
    for (const t of [T.replace('theme=dark\r\n', ''), '[Other]\r\na=1\r\n', '', '[General]\r\n[Other]\r\nb=1', `${BOM}[Other]\n`]) {
      const keep = openText('qtini', t).depth(['theme'])
      const added = ini(t, [set(['theme'], 'dark')], 'qtini')
      expect(openText('qtini', added).read(['theme'])).toBe('dark')
      expect(ini(added, [{ op: 'remove', path: ['theme'], keep }], 'qtini')).toBe(t)
    }
  })
  it('takes and gives only plain values', () => {
    const kind = { t: 'text', max: 99 } as const
    for (const bad of ['a;b', 'a,b', 'a"b', 'a\\b', '@x', '\u00e9', ' a', 'a=b', '100%']) {
      expect(encodeValue('qtini', kind, bad, ABSENT, ABSENT), bad).toBeUndefined()
      expect(fitsField('qtini', kind, `"${bad}"`), bad).toBe(false)
    }
    expect(encodeValue('qtini', kind, 'C:/a b', ABSENT, ABSENT)).toBe('C:/a b')
  })
})

describe('the form of a value', () => {
  const num = { t: 'num', min: -99, max: 99 } as const
  const int = { t: 'int', min: -99, max: 99 } as const
  const bool = { t: 'bool' } as const
  const raw = (v: unknown): string => JSON.stringify(v)
  it('json: a whole number is written as the live one was, else as the saved one was', () => {
    expect(raw(encodeValue('json', num, 2, rawNumber('1.0'), rawNumber('2')))).toBe('2.0')
    expect(raw(encodeValue('json', num, 2, rawNumber('1'), rawNumber('2.0')))).toBe('2')
    expect(raw(encodeValue('json', num, 2, ABSENT, rawNumber('2.0')))).toBe('2.0')
    expect(raw(encodeValue('json', num, 2, ABSENT, rawNumber('2')))).toBe('2')
    expect(raw(encodeValue('json', num, 0.00001, rawNumber('1'), ABSENT))).toBe('0.00001')
    expect(raw(encodeValue('json', { t: 'list', of: num, max: 9 }, [1, 2.5], [rawNumber('3.0')], ABSENT))).toBe('[1.0,2.5]')
  })
  it('ini: .NET reads only True and False, so 1 is no switch there', () => {
    expect(encodeValue('ini', bool, true, ABSENT, ABSENT)).toBe('True')
    expect(encodeValue('ini', bool, false, 'True', ABSENT)).toBe('False')
    expect(encodeValue('ini', bool, false, 'true', ABSENT)).toBe('false')
    expect(encodeValue('ini', bool, false, '1', ABSENT)).toBe('False')
    expect(decodeValue('ini', bool, '1')).toBeUndefined()
    expect(decodeValue('ini', { t: 'enum', values: [0, 1, 3] }, '3')).toBe(3)
    expect(decodeValue('ini', { t: 'enum', values: [0, 1, 3] }, '2')).toBe('2')
    expect(encodeValue('ini', { t: 'list', of: num, max: 2 }, [1], ABSENT, ABSENT)).toBeUndefined()
  })
  it('registry: the type that is there stays', () => {
    const sz = (data: string): RegistryValue => ({ type: 'sz', data })
    const dw = (data: number): RegistryValue => ({ type: 'dword', data })
    expect(encodeValue('registry', bool, true, ABSENT, ABSENT)).toEqual(sz('true'))
    expect(encodeValue('registry', bool, true, sz('false'), ABSENT)).toEqual(sz('true'))
    expect(encodeValue('registry', bool, true, sz('0'), ABSENT)).toEqual(sz('1'))
    expect(encodeValue('registry', bool, true, dw(0), ABSENT)).toEqual(dw(1))
    expect(encodeValue('registry', int, -2, ABSENT, ABSENT)).toEqual(dw(0xfffffffe))
    expect(decodeValue('registry', int, dw(0xfffffffe))).toBe(-2)
    expect(encodeValue('registry', num, 2.5, ABSENT, ABSENT)).toEqual(sz('2.5'))
    expect(encodeValue('registry', num, 3, dw(1), ABSENT)).toEqual(dw(3))
    expect(encodeValue('registry', num, 2.5, dw(1), ABSENT)).toBeUndefined()
    expect(fitsField('registry', int, sz('5'))).toBe(false)
    expect(fitsField('registry', { t: 'text', max: 9 }, dw(5))).toBe(false)
    expect(fitsField('registry', { t: 'text', max: 9 }, { type: 'other', data: '2:00' })).toBe(false)
    // Qt marks its own kinds of value with "@".
    expect(encodeValue('registry', { t: 'text', max: 9 }, '@Size(1)', ABSENT, ABSENT)).toBeUndefined()
    expect(fitsField('registry', { t: 'text', max: 9 }, sz('@ByteArray()'))).toBe(false)
  })
  it('json: only the same kind of value is replaced', () => {
    expect(fitsField('json', bool, { a: 1 })).toBe(false)
    expect(fitsField('json', bool, 'yes')).toBe(false)
    expect(fitsField('json', bool, null)).toBe(true)
    expect(fitsField('json', { t: 'list', of: num, max: 9 }, [{ a: 1 }])).toBe(false)
  })
})

describe('secrets', () => {
  it('are found below "*", in lists and maps', () => {
    const t = parseExact('{"k": "one", "s": {"a": {"t": "two", "n": "no"}, "b": {"t": ["three", 12345678]}}, "l": [["X", "four"]]}')
    expect([['k'], ['s', '*', 't'], ['l', '*', '*'], ['zz', '*']].flatMap((p) => secretsAt(t, p))).toEqual(['one', 'two', 'three', '12345678', 'X', 'four'])
  })
  it('are found in a damaged file too', () => {
    expect(secretsInDamaged('{"a": 1, "apiKey": "abc\\"def", "x": {"token" : "tok', [['apiKey'], ['x', 'token']])).toEqual(['abc\\"def', 'abc"def', 'tok', 'tok'])
  })
})

// ---------- reg.exe, never the real one ----------

const KEY = 'Software\\SimpleCut\\SimpleCut'
const REG = [
  'Windows Registry Editor Version 5.00',
  '',
  `[HKEY_CURRENT_USER\\${KEY}]`,
  '@="default"',
  '"volume"=dword:00000050',
  '"output_dir"="D:\\\\Clips \\"new\\""',
  '"two lines"="a',
  'b]',
  '[c"',
  '"wide"=hex(1):64,00,61,00,72,00,\\',
  '  6b,00,00,00',
  '"geo"=hex:01,02,\\',
  '  03',
  '"big"=hex(b):01,00,00,00,00,00,00,00',
  '',
  `[HKEY_CURRENT_USER\\${KEY}\\defaults]`,
  '"a/b"="slash"',
  '"codec"="h264_nvenc"',
  '',
  ''
].join('\r\n')

describe('the registry', () => {
  let dir: string
  beforeEach(async () => (dir = await mkdtemp(join(tmpdir(), 'rulz-stores-'))))
  afterEach(() => rm(dir, { recursive: true, force: true }))

  it('reads an exported file', () => {
    expect([...parseRegFile(REG, KEY)]).toEqual([
      ['volume', { type: 'dword', data: 80 }],
      ['output_dir', { type: 'sz', data: 'D:\\Clips "new"' }],
      ['two lines', { type: 'sz', data: 'a\r\nb]\r\n[c' }],
      ['wide', { type: 'sz', data: 'dark' }],
      ['geo', { type: 'other', data: ':01,02,03' }],
      ['big', { type: 'other', data: 'b:01,00,00,00,00,00,00,00' }],
      ['defaults/a~1b', { type: 'sz', data: 'slash' }],
      ['defaults/codec', { type: 'sz', data: 'h264_nvenc' }]
    ])
  })
  it('refuses a file it does not understand, or of another key', () => {
    for (const bad of ['', 'REGEDIT4\r\n', REG.replace('dword:00000050', 'dword:zz'), REG.replace('"volume"=', '"volume"'), REG.replace(/SimpleCut\]/, 'Other]'), `${REG}"open`]) expect(() => parseRegFile(bad, KEY)).toThrow()
  })
  it('writes texts as bytes, so that none can break out of its line', () => {
    const text = makeRegFile(KEY, new Map<string, RegistryValue | null>([
      ['ui/theme', { type: 'sz', data: 'dark' }],
      ['vol"ume', { type: 'dword', data: 80 }],
      ['gone', null],
      ['long', { type: 'sz', data: 'Gr\u00fc\u00dfe '.repeat(20) }]
    ]))
    expect(text).toContain(`[HKEY_CURRENT_USER\\${KEY}\\ui]\r\n"theme"=hex(1):64,00,61,00,72,00,6b,00,00,00\r\n`)
    expect(text).toContain('"vol\\"ume"=dword:00000050\r\n"gone"=-\r\n')
    // Its own reader understands it.
    expect(parseRegFile(text.replace('"gone"=-\r\n', ''), KEY).get('long')).toEqual({ type: 'sz', data: 'Gr\u00fc\u00dfe '.repeat(20) })
    for (const bad of [['a\r\nb', { type: 'sz', data: 'x' }], ['a]\r/b', { type: 'sz', data: 'x' }], ['sub]/b', { type: 'sz', data: 'x' }], ['a', { type: 'sz', data: 'x\0y' }], ['a', { type: 'other', data: '' }]] as [string, RegistryValue][])
      expect(() => makeRegFile(KEY, new Map([bad]))).toThrow()
    for (const key of ['SYSTEM\\x', 'Software', 'Software\\a]\r\n[b', 'Software\\\\x']) expect(() => makeRegFile(key, new Map([['a', null]]))).toThrow()
  })
  it('goes through reg.exe with one fixed key and leaves no file behind', async () => {
    const calls: string[][] = []
    let written = ''
    const port = realRegistry(async (args) => {
      calls.push(args)
      if (args[0] === 'export') await writeFile(args[2], Buffer.from(BOM + REG, 'utf16le'))
      if (args[0] === 'import') written = (await readFile(args[1])).toString('utf16le')
      return { code: 0 }
    }, dir)
    expect((await port.read(KEY))!.get('volume')).toEqual({ type: 'dword', data: 80 })
    await port.write(KEY, new Map([['volume', { type: 'dword', data: 5 }]]))
    expect(written).toBe(`${BOM}Windows Registry Editor Version 5.00\r\n\r\n[HKEY_CURRENT_USER\\${KEY}]\r\n"volume"=dword:00000005\r\n\r\n`)
    expect(calls.map((c) => c.filter((a) => !a.startsWith(dir)))).toEqual([['export', `HKCU\\${KEY}`, '/y', '/reg:64'], ['import', '/reg:64']])
    expect(await readdir(dir)).toEqual([])
  })
  it('tells "no such key" from "can not be read"', async () => {
    const answers = (codes: Record<string, number>) => realRegistry(async (args) => ({ code: codes[args[0]] }), dir)
    expect(await answers({ export: 1, query: 0 }).read(KEY)).toBeNull()
    await expect(answers({ export: 1, query: 1 }).read(KEY)).rejects.toThrow()
    await expect(answers({ import: 1 }).write(KEY, new Map([['a', null]]))).rejects.toThrow()
    expect(await readdir(dir)).toEqual([])
  })
  it('plans changes of values by name', () => {
    const doc = openRegistry(new Map([['Defaults/Codec', { type: 'sz', data: 'x' }]]))
    expect(doc.source(['defaults', 'codec'])).toBe('["sz","x"]')
    expect(() => doc.fromSource('["other","x"]')).toThrow()
    expect(doc.change([{ op: 'remove', path: ['defaults', 'codec'], keep: 0 }])).toEqual({ registry: new Map([['defaults/codec', null]]) })
  })
})

describe('files', () => {
  let dir: string
  beforeEach(async () => (dir = await mkdtemp(join(tmpdir(), 'rulz-stores-'))))
  afterEach(() => rm(dir, { recursive: true, force: true }))

  it('tells the states of a file apart', async () => {
    const f = join(dir, 'a.json')
    expect((await readLive(f, 2000)).state).toBe('missing')
    expect((await readLive(dir, 2000)).state).toBe('notFile')
    await writeFile(f, 'abc')
    expect(await readLive(f, 2000)).toEqual({ state: 'ok', bytes: Buffer.from('abc') })
    expect((await readLive(f, 2000, 2)).state).toBe('tooBig')
    expect(decodeText(Buffer.from([0x61, 0xe9]))).toBeNull()
    expect(decodeText(Buffer.from(`${BOM}a`))).toBe(`${BOM}a`)
  })
  it('knows a link', async () => {
    // A junction: every Windows account may make one (a link to a file needs a right most accounts lack).
    await symlink(dir, join(dir, 'link.json'), 'junction')
    expect((await readLive(join(dir, 'link.json'), 2000)).state).toBe('link')
  })
  it('asks again before each try of the rename', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'rulz-retry-'))
    try {
      // A folder in the file's place refuses the rename on every try, like a file that another program has open.
      const file = join(dir, 'a.json')
      await mkdir(file)
      let asked = 0
      const r = await replaceFile(file, Buffer.from('x'), async () => (++asked === 3 ? 'changed' : null)).catch(() => 'refused')
      expect([r, asked]).toEqual(['changed', 3])
      expect(await readdir(dir)).toEqual(['a.json'])
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })
  it('replaces a file whole or not at all, and leaves no temporary file', async () => {
    const f = join(dir, 'a.json')
    await writeFile(f, 'old')
    expect(await replaceFile(f, Buffer.from('new'), async () => 'stop')).toBe('stop')
    expect(await readFile(f, 'utf8')).toBe('old')
    await expect(replaceFile(f, Buffer.from('new'), async () => Promise.reject(new Error('x')))).rejects.toThrow()
    expect(await readdir(dir)).toEqual(['a.json'])
    expect(await replaceFile(f, Buffer.from('new'))).toBeNull()
    expect(await readFile(f, 'utf8')).toBe('new')
    await expect(replaceFile(join(dir, 'no', 'a.json'), Buffer.from('x'))).rejects.toThrow()
    expect(existsSync(join(dir, 'no'))).toBe(false)
    expect(await readdir(dir)).toEqual(['a.json'])
  })
})
