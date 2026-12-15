import { describe, expect, it } from 'vitest'
import type { FieldKind } from '../src/shared/settingsBackup'
import {
  checkField,
  checkKey,
  checkUrl,
  hasControl,
  isDrivePath,
  isSecretPath,
  isWslPath,
  joinPath,
  looksLikeKey,
  maskLogin,
  matchPart,
  pathId,
  sameValue,
  shownName,
  shownValue,
  splitPath
} from '../src/shared/settingsCheck'

const check = (kind: FieldKind, value: unknown, more: { emptyOk?: boolean; nullOk?: boolean } = {}): unknown => {
  const c = checkField({ kind, ...more }, value)
  return c.ok ? c.value : c.why
}
const chr = (n: number): string => String.fromCharCode(n)

describe('field paths', () => {
  it('escapes and reads back', () => {
    expect(joinPath(['a/b', 'c~d'])).toBe('a~1b/c~0d')
    expect(splitPath('a~1b/c~0d')).toEqual(['a/b', 'c~d'])
    expect(splitPath(joinPath(['~1', '/']))).toEqual(['~1', '/'])
    expect(splitPath('')).toEqual([])
  })
  it('refuses what joinPath never makes', () => {
    for (const bad of ['a//b', '/a', 'a/', 'a~2', 'a~']) expect(splitPath(bad)).toBeNull()
  })
})

describe('control characters', () => {
  it('are refused everywhere, line breaks only where they belong', () => {
    for (const n of [0, 1, 8, 9, 11, 12, 27, 31, 127, 0x85, 0x9f, 0x2028, 0x2029]) {
      expect(hasControl(`a${chr(n)}b`), `${n}`).toBe(true)
      expect(hasControl(`a${chr(n)}b`, true), `${n}`).toBe(true)
    }
    expect(hasControl('a\r\nb')).toBe(true)
    expect(hasControl('a\r\nb', true)).toBe(false)
    expect(hasControl('Gr\u00fc\u00dfe \u{1f600}')).toBe(false)
    expect(hasControl(`half ${chr(0xd83d)}`)).toBe(true)
  })
  it('hold for texts, map keys and lists', () => {
    expect(check({ t: 'text', max: 50 }, 'a\nb')).toBe('control')
    expect(check({ t: 'text', max: 50, lines: true }, 'a\nb')).toBe('a\nb')
    expect(check({ t: 'list', of: { t: 'text', max: 9 }, max: 3 }, ['a', 'b\0'])).toBe('control')
    expect(checkKey({}, 'a\nb')).toBe(false)
  })
})

describe('what looks like a key', () => {
  // Made up for this test: none of them was ever a real one.
  const made = 'aB3dE5fG7hJ9kL1mN2pQ4rS6tU8vW0xY2z'
  it.each([
    `hf_${made}`,
    'hf_Ab3dEf6hIj',
    `sk-${made}`,
    `sk-ant-api03-${made}`,
    `ghp_${made}`,
    `gho_${made}`,
    `github_pat_11ABCDEFG0${made}`,
    `AIza${made}`,
    'AKIAIOSFODNN7EXAMPLE',
    'xoxb-123456789012-abcdef',
    'glpat-Ab3dEf6hIj9k',
    `r8_${made}`,
    'Bearer abcdef0123456789',
    'Basic dXNlcjpwYXNz',
    '-----BEGIN OPENSSH PRIVATE KEY-----',
    '0123456789abcdef0123456789abcdef',
    'd41d8cd98f00b204e9800998ecf8427e5a1f',
    made,
    'JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP7',
    'http://jeff:hunter22@nas/x',
    'jeff:hunter22@nas.local',
    'https://hooks.slack.com/services/T0/B0/x',
    'https://discord.com/api/webhooks/1/x',
    'api_key = abc12345xyz',
    `Use this one: ${made}, thanks`,
    'kJ8s-Lq2Zx9Vb4Nm7Qw1Er6Ty3Ui0Op5As_dF'
  ])('%s', (text) => {
    expect(looksLikeKey(text)).toBe(true)
    expect(check({ t: 'text', max: 500 }, text)).toBe('key')
    expect(checkKey({}, text)).toBe(false)
  })
  it.each([
    'Qwen/Qwen3-235B-A22B-Instruct-2507-GGUF',
    'lmstudio-community/Qwen2.5-Coder-32B-Instruct-GGUF/Qwen2.5-Coder-32B-Instruct-Q4_K_M-00001-of-00002.gguf',
    'DeepSeek-R1-0528-Qwen3-8B-UD-Q4_K_XL.gguf',
    'ultraRealisticFineTunedCheckpointV20.safetensors',
    'juggernautXL_ragnarokByRunDiffusionPhoto2.safetensors',
    'realisticVisionV60B1_v51HyperVAE',
    'mistral-nemo-instruct-2407-12b-thinking-m-claude-opus-high-reasoning',
    'hf_transformers',
    'models--black-forest-labs--FLUX.1-dev',
    `D:\\hf\\hub\\models--a--b\\snapshots\\${'0123456789abcdef0123'.repeat(2)}\\model.gguf`,
    'A flag bearer standing in basic lighting, soft shadows',
    'task-force-of-elite-soldiers-in-the-rain',
    'masterpiece, (detailed skin:1.2), [blurry:0.5]',
    'Supercalifragilisticexpialidocious is one long word',
    '/home/jeff/ComfyUI/custom_nodes/ComfyUI-RulZnodes',
    'secret garden: a token of love'
  ])('not: %s', (text) => {
    expect(looksLikeKey(text)).toBe(false)
  })
})

describe('addresses', () => {
  it.each([
    ['http://127.0.0.1:8188', 'http://127.0.0.1:8188', true],
    ['http://127.0.0.1:8188/', 'http://127.0.0.1:8188/', true],
    ['HTTP://LocalHost:80/v1', 'http://localhost/v1', true],
    ['http://[::1]:5000', 'http://[::1]:5000', true],
    // Other spellings of 127.0.0.1 are read as what they are, and written in the plain form.
    ['http://2130706433:1', 'http://127.0.0.1:1', true],
    ['http://127.1/', 'http://127.0.0.1/', true],
    ['http://127.0.0.2', 'http://127.0.0.2', false],
    ['http://localhost.evil.com', 'http://localhost.evil.com', false],
    ['http://localhost.', 'http://localhost.', false],
    ['http:\\\\evil.com\\127.0.0.1', 'http://evil.com/127.0.0.1', false],
    ['https://nas.local:8443/api', 'https://nas.local:8443/api', false],
    ['http://0.0.0.0:80', 'http://0.0.0.0', false]
  ])('%s', (input, text, loopback) => {
    expect(checkUrl(input)).toEqual({ text, loopback })
  })
  it.each([
    'file:///c:/x',
    'javascript:alert(1)',
    'ftp://127.0.0.1',
    'localhost:8080',
    '127.0.0.1:8080',
    'http://user@127.0.0.1',
    'http://user:pass@127.0.0.1',
    'http://@127.0.0.1',
    'http://127.0.0.1/?key=1',
    'http://127.0.0.1/?',
    'http://127.0.0.1/#x',
    'http://127.0.0.1@evil.com',
    'http://127.0.0.1\n.evil.com',
    'http://127.0.0.1\t/',
    'http://',
    'nonsense'
  ])('refused: %s', (input) => {
    expect(checkUrl(input)).toBeNull()
    expect(check({ t: 'url' }, input)).not.toBe(input)
  })
  it('says when any of several lines is outside this PC', () => {
    const kind: FieldKind = { t: 'url', lines: true }
    expect(checkField({ kind }, 'http://127.0.0.1:1\r\n\r\nhttp://localhost:2/')).toEqual({ ok: true, value: 'http://127.0.0.1:1\nhttp://localhost:2/', outside: false })
    expect(checkField({ kind }, 'http://127.0.0.1:1\nhttp://evil.com')).toMatchObject({ ok: true, outside: true })
    expect(check(kind, 'http://127.0.0.1:1\nhttp://a:b@x')).toBe('address')
    expect(check({ t: 'url' }, 'http://127.0.0.1:1\nhttp://evil.com')).toBe('control')
    expect(checkField({ kind: { t: 'list', of: { t: 'url' }, max: 3 } }, ['http://127.0.0.1', 'http://x.y'])).toMatchObject({ ok: true, outside: true })
  })
})

describe('paths', () => {
  it.each(['C:\\', 'D:\\a b\\c.txt', 'd:/models/x/', 'E:\\Gr\u00fc\u00dfe', 'C:\\con-air', 'C:\\nullable\\com10'])('ok: %s', (p) => expect(isDrivePath(p)).toBe(true))
  it.each([
    '',
    'models',
    'C:models',
    '\\\\server\\share',
    '//server/share',
    '\\\\?\\C:\\x',
    '\\\\.\\PhysicalDrive0',
    'C:\\\\server',
    'C:\\a\\..\\b',
    'C:\\a\\.. \\b',
    'C:/a/./b',
    'C:\\file.txt:stream',
    'C:\\NUL',
    'C:\\x\\con.txt',
    'C:\\x\\COM1 ',
    'C:\\x\\lpt9.log',
    'C:\\a\\b.',
    'C:\\a?b',
    'C:\\a\0b',
    'C:\\a\nb',
    '/home/x',
    `C:\\${'a'.repeat(1200)}`
  ])('refused: %s', (p) => expect(isDrivePath(p)).toBe(false))
  it('inside WSL', () => {
    expect(isWslPath('/home/jeff/Comfy UI')).toBe(true)
    for (const bad of ['home/x', '~/x', '//srv/x', '/a/../b', '/a;rm -rf /', '/a$(x)', '/a`x`', "/a'b", 'C:\\x', '/a\nb']) expect(isWslPath(bad), bad).toBe(false)
  })
  it('knows one folder in its spellings', () => {
    expect(pathId('D:/Models//x/')).toBe('d:\\models\\x')
    expect(pathId('D:/')).toBe('d:\\')
  })
})

describe('values', () => {
  it('checks kind and range', () => {
    expect(check({ t: 'bool' }, 1)).toBe('form')
    expect(check({ t: 'int', min: 1, max: 5 }, 5)).toBe(5)
    expect(check({ t: 'int', min: 1, max: 5 }, 6)).toBe('form')
    expect(check({ t: 'int', min: 1, max: 5 }, 2.5)).toBe('form')
    expect(check({ t: 'int', min: 1, max: 5 }, '2')).toBe('form')
    expect(check({ t: 'num', min: 0, max: 1 }, Number.NaN)).toBe('form')
    expect(check({ t: 'num', min: 0, max: Infinity }, Infinity)).toBe('form')
    expect(check({ t: 'enum', values: ['a', 0] }, 0)).toBe(0)
    expect(check({ t: 'enum', values: ['a', 0] }, '0')).toBe('form')
    expect(check({ t: 'text', max: 3 }, 'abcd')).toBe('form')
    expect(check({ t: 'list', of: { t: 'bool' }, max: 1 }, [true, true])).toBe('form')
    expect(check({ t: 'list', of: { t: 'bool' }, max: 1 }, [])).toEqual([])
    expect(check({ t: 'bool' }, { a: 1 })).toBe('form')
  })
  it('takes empty and null only where the table says so', () => {
    expect(check({ t: 'text', max: 3 }, '')).toBe('empty')
    expect(check({ t: 'text', max: 3 }, '', { emptyOk: true })).toBe('')
    expect(check({ t: 'path', of: 'folder' }, '', { emptyOk: true })).toBe('')
    expect(check({ t: 'bool' }, null)).toBe('empty')
    expect(check({ t: 'bool' }, null, { nullOk: true })).toBeNull()
    expect(check({ t: 'enum', values: ['', 'a'] }, '')).toBe('')
  })
  it('refuses the names of JavaScript itself as a map key', () => {
    for (const k of ['__proto__', 'constructor', 'prototype', '', 'x'.repeat(201), 5]) expect(checkKey({}, k)).toBe(false)
    expect(checkKey({ keyMax: 3 }, 'abcd')).toBe(false)
    expect(checkKey({}, 'toString')).toBe(true)
  })
  it('compares paths and addresses by what they mean', () => {
    const path: FieldKind = { t: 'path', of: 'folder' }
    expect(sameValue(path, 'D:/A', 'd:\\a\\')).toBe(true)
    expect(sameValue({ t: 'text', max: 9 }, 'D:/A', 'd:\\a')).toBe(false)
    expect(sameValue({ t: 'list', of: path, max: 9 }, ['D:/A'], ['d:\\a'])).toBe(true)
    expect(sameValue({ t: 'list', of: path, max: 9 }, ['D:/A'], ['d:\\a', 'd:\\b'])).toBe(false)
    expect(sameValue({ t: 'url' }, 'http://x', 'http://x/')).toBe(true)
    expect(sameValue(path, '', 'd:\\a')).toBe(false)
    expect(matchPart({ t: 'int', min: 0, max: 9 }, 1)).not.toBe(matchPart({ t: 'text', max: 9 }, '1'))
  })
})

describe('secret fields of the table', () => {
  it('are known at, above and below the named place', () => {
    const store = { secrets: [['apiKey'], ['servers', '*', 'token'], ['env']] }
    expect(isSecretPath(store, ['apiKey'])).toBe(true)
    expect(isSecretPath(store, ['servers', '3', 'token'])).toBe(true)
    expect(isSecretPath(store, ['servers'])).toBe(true)
    expect(isSecretPath(store, ['env', 'X'])).toBe(true)
    expect(isSecretPath(store, ['servers', '3', 'name'])).toBe(false)
    expect(isSecretPath(store, ['theme'])).toBe(false)
  })
})

describe('showing a value', () => {
  it('hides logins, queries and everything that could be a key', () => {
    expect(maskLogin('http://jeff:hunter22@nas/x')).toBe('http://***@nas/x')
    expect(shownValue('http://jeff:hunter22@nas/x')).toBe('http://***@nas/x')
    expect(shownValue('http://nas/x?token=abc')).toBe('http://nas/x?***')
    expect(shownValue('sk-abcdefghijklmnop1234')).toMatch(/hidden/)
    expect(shownValue('my own word', ['own word'])).toMatch(/hidden/)
    expect(shownValue(['a', 'http://u:p@h/'])).toBe('a, http://***@h/')
  })
  it('has a word for each kind', () => {
    expect([true, false, 1.5, '', null, undefined, []].map((v) => shownValue(v))).toEqual(['On', 'Off', '1.5', '(empty)', '(none)', '(not set)', '(empty)'])
    expect(shownValue('x'.repeat(26000))).toMatch(/1000 more characters/)
  })
  it('cleans a name from a file', () => {
    expect(shownName(`a\n\u202eb${'c'.repeat(100)}`, 10)).toBe('a bcccc...')
    expect(shownName('my Bearer abc12345 backup')).toMatch(/hidden/)
  })
})
